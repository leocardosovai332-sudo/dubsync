use crate::audio::wav::{PcmBlockSink, PcmFrameSource};
use crate::cli::DubCodec;
use crate::error::{DubsyncError, Result};
use crate::sync::SyncedDub;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::sync::OnceLock;

/// Where the extracted PCM WAVs live.
#[derive(Debug, Clone)]
pub struct ExtractedAnchors {
    pub master_anchor_wav: PathBuf,
    pub donor_anchor_wav: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ExtractedDub {
    pub donor_index: u32,
    pub wav: PathBuf,
}

/// Output specification for one donor dub track extracted in a single multi-output
/// FFmpeg pass alongside the donor anchor.
#[derive(Debug, Clone, Copy)]
pub struct DonorDubOutput<'a> {
    pub stream_index: u32,
    pub out_path: &'a Path,
}

/// Output specification for the decoupled master subtitle cache (`master_subs.mks`)
/// extracted in `[2/7]` alongside the master anchor.
#[derive(Debug, Clone, Copy)]
pub struct MasterSubsMksOutput<'a> {
    pub out_path: &'a Path,
    /// True when NONE of the master's subtitle streams has `disposition.default == 1`.
    /// Passing `-disposition:s -default` prevents the `ffmpeg` CLI's `set_dispositions`
    /// from auto-marking subtitle #0 as `default=1` in a subtitle-only `.mks` container,
    /// while leaving all other disposition flags (`forced`, `hearing_impaired`, etc.) intact.
    pub clear_default_flag: bool,
}

/// One donor subtitle stream extracted as SRT, ready for offset-map shifting.
/// Phase B input — produced by [`crate::lib::extract_donor_forced_subs`] (an
/// internal helper) and consumed by `remux_final` which reads/shifts/writes
/// the corresponding [`DonorSyncedSub`].
#[derive(Debug, Clone)]
pub struct ExtractedDonorSub {
    pub donor_index: u32,
    pub srt_path: PathBuf,
    pub language: Option<String>,
    pub title: Option<String>,
    pub forced: bool,
    pub default: bool,
}

/// PCM sample encoding used for temporary `donor_dub_*.wav` files extracted in
/// `[1/7]`–`[2/7]` and optionally FPS-adjusted in `[4/7]`.
///
/// - `S16Le` is selected for `DubCodec::Opus` because `PipeAudioEncoder` streams
///   `s16le` directly to `libopus`: extracting dubs as `pcm_s16le` halves temp
///   disk I/O and enables zero-conversion 256 KiB raw passthrough in `[6/7]`.
/// - `F32Le` is kept for all other codecs (`Flac`, `Eac3`, `Ac3`, `Aac`) so
///   24-bit/float headroom is preserved and `[6/7]` streams raw `f32le` directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DubPcmFormat {
    F32Le,
    S16Le,
}

impl DubPcmFormat {
    pub fn for_codec(codec: DubCodec) -> Self {
        match codec {
            DubCodec::Opus => Self::S16Le,
            _ => Self::F32Le,
        }
    }

    pub fn ffmpeg_codec(self) -> &'static str {
        match self {
            Self::F32Le => "pcm_f32le",
            Self::S16Le => "pcm_s16le",
        }
    }

    pub fn raw_pipe_format(self) -> &'static str {
        match self {
            Self::F32Le => "f32le",
            Self::S16Le => "s16le",
        }
    }

    pub fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32Le => 4,
            Self::S16Le => 2,
        }
    }
}

/// Exact `i16 -> f32` PCM normalization factor and helper re-exported from `audio`.
pub use crate::audio::{i16_to_f32, S16_TO_F32_SCALE};

/// Standard PCM pipe user-space buffer size (`256 KiB`) shared by `[2/7]` and `[6-7/7]`.
pub const PCM_PIPE_BUF_BYTES: usize = 256 * 1024;

/// Target Linux/Android kernel pipe capacity (`512 KiB`) applied best-effort via `F_SETPIPE_SZ`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const OS_PIPE_SZ_BYTES: libc::c_int = 524_288;

/// Best-effort resize of a Linux/Android pipe file descriptor to `512 KiB` via
/// `fcntl(fd, libc::F_SETPIPE_SZ, 524_288)`. Permission/limit errors (`EPERM`,
/// `EINVAL`, `EBUSY`) are silently ignored so unprivileged Android builds never fail.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn try_enlarge_pipe_fd<T: std::os::unix::io::AsRawFd>(fd_owner: &T) {
    let fd = fd_owner.as_raw_fd();
    // SAFETY: `fcntl(fd, F_SETPIPE_SZ, size)` operates on a live pipe fd and
    // returns `-1` on error without side effects; we intentionally ignore errors.
    unsafe {
        let _ = libc::fcntl(fd, libc::F_SETPIPE_SZ, OS_PIPE_SZ_BYTES);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) fn try_enlarge_pipe_fd<T>(_fd_owner: &T) {}

/// Fixed chunk size (`256 KiB`) used when streaming raw `s16le` anchor PCM
/// from FFmpeg stdout directly into a pre-allocated `Vec<i16>`.
pub const ANCHOR_PIPE_CHUNK_BYTES: usize = PCM_PIPE_BUF_BYTES;

/// Decode a raw little-endian 16-bit signed PCM stream (`s16le`) in fixed 256 KiB
/// chunks directly into a pre-allocated `Vec<i16>` with zero upfront `f32`
/// conversion. Converting any sample via [`crate::audio::i16_to_f32`] is
/// bit-identical to `hound` / `WavStreamReader` `i16` WAV decoding.
pub fn decode_s16le_stream<R: Read>(
    mut reader: R,
    estimated_samples: usize,
) -> std::io::Result<Vec<i16>> {
    let mut out: Vec<i16> = Vec::with_capacity(estimated_samples);
    let mut buf = vec![0u8; ANCHOR_PIPE_CHUNK_BYTES];
    let mut carry = 0usize;

    loop {
        let n = match reader.read(&mut buf[carry..]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let total = carry + n;
        let even_bytes = total & !1;
        let chunk_samples = even_bytes / 2;
        if chunk_samples > 0 {
            let old_len = out.len();
            out.reserve(chunk_samples);
            #[cfg(target_endian = "little")]
            {
                // SAFETY:
                // - `out` has spare capacity for at least `chunk_samples` `i16`s (`even_bytes` bytes).
                // - `buf[..even_bytes]` contains initialized little-endian `s16le` PCM bytes matching
                //   native `i16` representation on little-endian targets.
                // - `copy_nonoverlapping` handles unaligned byte-to-i16 copies safely.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buf.as_ptr(),
                        out.as_mut_ptr().add(old_len) as *mut u8,
                        even_bytes,
                    );
                    out.set_len(old_len + chunk_samples);
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for pair in buf[..even_bytes].chunks_exact(2) {
                    out.push(i16::from_le_bytes([pair[0], pair[1]]));
                }
            }
        }
        carry = total & 1;
        if carry == 1 {
            buf[0] = buf[even_bytes];
        }
    }

    out.shrink_to_fit();
    Ok(out)
}

fn estimate_anchor_capacity(estimated_duration_s: Option<f64>, anchor_rate: u32) -> usize {
    match estimated_duration_s {
        Some(dur) if dur.is_finite() && dur > 0.0 => {
            // Small +1.5 s headroom (~96 KiB at 16 kHz) prevents a 2x Vec reallocation
            // when the decoded audio stream runs slightly longer than container metadata.
            ((dur + 1.5) * f64::from(anchor_rate)).ceil() as usize
        }
        _ => 0,
    }
}

/// Fast Kaiser-windowed sinc tap count used when resampling anchor tracks
/// (`48 kHz -> 16 kHz`) for correlation / VAD in `[2/7]`.
pub const ANCHOR_RESAMPLE_FILTER_SIZE: u32 = 32;

/// Returns `true` when `codec_name` supports FFmpeg's native AC-3/E-AC-3
/// decoder `-downmix:<stream_index> mono` option (case-insensitive).
/// Other codecs (`aac`, `opus`, `dts`, `flac`, `truehd`, etc.) must NOT receive
/// `-downmix`.
pub fn supports_native_mono_downmix(codec_name: Option<&str>) -> bool {
    codec_name.is_some_and(|c| {
        let trimmed = c.trim();
        trimmed.eq_ignore_ascii_case("ac3") || trimmed.eq_ignore_ascii_case("eac3")
    })
}

/// Returns `true` when native AC-3/E-AC-3 `-downmix:<anchor_stream_index> mono`
/// can be applied safely in a single-pass donor command without altering any
/// dub stream (i.e. anchor codec is `ac3`/`eac3` AND no dub output maps the
/// same stream index as the anchor).
pub fn should_use_native_mono_downmix(
    anchor_codec: Option<&str>,
    anchor_stream_index: u32,
    dub_outputs: &[DonorDubOutput<'_>],
) -> bool {
    supports_native_mono_downmix(anchor_codec)
        && !dub_outputs
            .iter()
            .any(|d| d.stream_index == anchor_stream_index)
}

/// Build the anchor `-af` chain combining float-domain mono downmix and fast
/// resampling (`aresample=<anchor_rate>:filter_size=32`) without duplicating
/// `aresample` when a caller-supplied filter (e.g. FPS normalization) already
/// resamples to `anchor_rate`.
///
/// Keeping `aformat=channel_layouts=mono:sample_fmts=fltp|flt` before
/// `aresample` preserves float-domain rematrix gain for non-AC3/EAC3
/// multichannel streams (avoiding libswresample's `-6/-10.7 dB` integer
/// rematrix attenuation), while acting as a zero-copy no-op when native
/// `-downmix:<idx> mono` already delivers mono `fltp` from the decoder.
fn build_anchor_resample_af(anchor_rate: u32, audio_filter: Option<&str>) -> String {
    let fast_resample = format!("aresample={anchor_rate}:filter_size={ANCHOR_RESAMPLE_FILTER_SIZE}");
    match audio_filter {
        None => format!("aformat=channel_layouts=mono:sample_fmts=fltp|flt,{fast_resample}"),
        Some(af) if af.contains("aresample=") => {
            format!("{af},aformat=channel_layouts=mono:sample_fmts=flt:sample_rates={anchor_rate}")
        }
        Some(af) => {
            format!("{af},aformat=channel_layouts=mono:sample_fmts=fltp|flt,{fast_resample}")
        }
    }
}

/// Build the FFmpeg argument vector for streaming a mono `s16le` anchor directly
/// to `pipe:1` (zero temporary anchor WAV on disk), optionally stream-copying
/// all subtitle streams (`-c:s copy`) into a lightweight Matroska Subtitle cache
/// (`master_subs.mks`) in the exact same demux pass (zero extra master I/O).
/// Places `-threads <N>` and conditional `-downmix:<stream_index> mono` (for
/// `ac3`/`eac3` only) strictly before `-i`.
pub(crate) fn build_extract_anchor_s16le_pipe_with_subs_args(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    threads: Option<u32>,
    audio_filter: Option<&str>,
    anchor_codec: Option<&str>,
    master_subs_out: Option<MasterSubsMksOutput<'_>>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    if supports_native_mono_downmix(anchor_codec) {
        push(&mut args, &format!("-downmix:{stream_index}"));
        push(&mut args, "mono");
    }
    if master_subs_out.is_some() {
        for a in ["-vn", "-dn", "-i"] {
            push(&mut args, a);
        }
    } else {
        for a in ["-vn", "-sn", "-dn", "-i"] {
            push(&mut args, a);
        }
    }
    args.push(src.as_os_str().to_os_string());
    for a in [
        "-map",
        &format!("0:{stream_index}"),
        "-vn",
        "-sn",
        "-dn",
    ] {
        push(&mut args, a);
    }
    let combined_af = build_anchor_resample_af(anchor_rate, audio_filter);
    push(&mut args, "-af");
    push(&mut args, &combined_af);
    for a in [
        "-ac",
        "1",
        "-ar",
        &anchor_rate.to_string(),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ] {
        push(&mut args, a);
    }
    if let Some(subs_out) = master_subs_out {
        for a in [
            "-map",
            "0:s",
            "-vn",
            "-an",
            "-dn",
            "-c:s",
            "copy",
        ] {
            push(&mut args, a);
        }
        if subs_out.clear_default_flag {
            push(&mut args, "-disposition:s");
            push(&mut args, "-default");
        }
        for a in ["-default_mode", "passthrough", "-f", "matroska"] {
            push(&mut args, a);
        }
        args.push(subs_out.out_path.as_os_str().to_os_string());
    }
    args
}

/// Build the FFmpeg argument vector for streaming a mono `s16le` anchor directly
/// to `pipe:1` (zero temporary anchor WAV on disk). Places `-threads <N>` and
/// conditional `-downmix:<stream_index> mono` (for `ac3`/`eac3` only) strictly
/// before `-i`.
pub(crate) fn build_extract_anchor_s16le_pipe_args(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    threads: Option<u32>,
    audio_filter: Option<&str>,
    anchor_codec: Option<&str>,
) -> Vec<OsString> {
    build_extract_anchor_s16le_pipe_with_subs_args(
        src,
        stream_index,
        anchor_rate,
        threads,
        audio_filter,
        anchor_codec,
        None,
    )
}

/// Build the FFmpeg argument vector for single-pass donor extraction where the
/// mono `s16le` anchor streams directly to `pipe:1` (zero anchor WAV on disk)
/// while the dub track(s) are written to their destination WAVs in the same demux.
///
/// When `anchor_audio_filter` is `Some(...)`, it is applied ONLY to Output 0
/// (`pipe:1`), leaving Outputs 1..=N unfiltered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_extract_donor_single_pass_pipe_args(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
    anchor_codec: Option<&str>,
    anchor_audio_filter: Option<&str>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    if should_use_native_mono_downmix(anchor_codec, anchor_stream_index, dub_outputs) {
        push(&mut args, &format!("-downmix:{anchor_stream_index}"));
        push(&mut args, "mono");
    }
    for a in ["-vn", "-sn", "-dn", "-i"] {
        push(&mut args, a);
    }
    args.push(src.as_os_str().to_os_string());

    // Output 0: mono s16le anchor streamed to stdout (pipe:1) with fast resampling
    // (and optional fused FPS filter).
    let anchor_af = build_anchor_resample_af(anchor_rate, anchor_audio_filter);
    for a in [
        "-map",
        &format!("0:{anchor_stream_index}"),
        "-vn",
        "-sn",
        "-dn",
        "-af",
        anchor_af.as_str(),
        "-ac",
        "1",
        "-ar",
        &anchor_rate.to_string(),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ] {
        push(&mut args, a);
    }

    // Outputs 1..=N: native sample rate & channel layout dub WAVs.
    let dub_codec = dub_pcm.ffmpeg_codec();
    for dub in dub_outputs {
        for a in [
            "-map",
            &format!("0:{}", dub.stream_index),
            "-vn",
            "-sn",
            "-dn",
            "-c:a",
            dub_codec,
            "-f",
            "wav",
        ] {
            push(&mut args, a);
        }
        args.push(dub.out_path.as_os_str().to_os_string());
    }
    args
}

/// Build the FFmpeg argument vector for single-pass donor extraction where the
/// mono `s16le` anchor streams directly to `pipe:1` (zero anchor WAV on disk)
/// while each dub track is remuxed losslessly with `-c:a copy` into a lightweight
/// local Matroska Audio (`.mka`) cache inside `$TMPDIR`.
///
/// When `anchor_audio_filter` is `Some(...)`, it is applied ONLY to Output 0
/// (`pipe:1`); Outputs 1..=N remain strictly `-c:a copy` with no audio filter.
///
/// Compared to writing decoded PCM WAVs (`700 MiB..2.02 GiB`), `-c:a copy` uses
/// 0% dub-decode CPU in `[2/7]`, cuts temporary disk writes by ~85–92%, preserves
/// Matroska `CodecDelay`/`DiscardPadding` and exact sample-0 alignment, and avoids
/// ever re-reading the multi-GB donor MKV over Android FUSE in `[6/7]`.
pub(crate) fn build_extract_donor_single_pass_pipe_copy_mka_args(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
    anchor_codec: Option<&str>,
    anchor_audio_filter: Option<&str>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    if should_use_native_mono_downmix(anchor_codec, anchor_stream_index, dub_outputs) {
        push(&mut args, &format!("-downmix:{anchor_stream_index}"));
        push(&mut args, "mono");
    }
    for a in ["-vn", "-sn", "-dn", "-i"] {
        push(&mut args, a);
    }
    args.push(src.as_os_str().to_os_string());

    // Output 0: mono s16le anchor streamed to stdout (pipe:1) with fast resampling
    // (and optional fused FPS filter).
    let anchor_af = build_anchor_resample_af(anchor_rate, anchor_audio_filter);
    for a in [
        "-map",
        &format!("0:{anchor_stream_index}"),
        "-vn",
        "-sn",
        "-dn",
        "-af",
        anchor_af.as_str(),
        "-ac",
        "1",
        "-ar",
        &anchor_rate.to_string(),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ] {
        push(&mut args, a);
    }

    // Outputs 1..=N: compressed audio stream copy into local `.mka` cache.
    for dub in dub_outputs {
        for a in [
            "-map",
            &format!("0:{}", dub.stream_index),
            "-vn",
            "-sn",
            "-dn",
            "-c:a",
            "copy",
            "-f",
            "matroska",
        ] {
            push(&mut args, a);
        }
        args.push(dub.out_path.as_os_str().to_os_string());
    }
    args
}

/// Spawn FFmpeg with the given `pipe:1` `s16le` argument list, concurrently
/// draining `stderr` on a scoped helper thread to prevent pipe deadlocks.
fn run_ffmpeg_s16le_pipe(args: &[OsString], estimated_samples: usize) -> Result<Vec<i16>> {
    let mut child = crate::binpath::ffmpeg_command()
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| DubsyncError::FfmpegFailed {
            stderr: "failed to capture ffmpeg stdout pipe".into(),
        })?;
    try_enlarge_pipe_fd(&stdout);
    let stdout = BufReader::with_capacity(PCM_PIPE_BUF_BYTES, stdout);
    let stderr = child.stderr.take();

    let (decode_res, stderr_text) = std::thread::scope(|scope| {
        let stderr_handle = scope.spawn(move || -> String {
            let mut buf = String::new();
            if let Some(mut err) = stderr {
                let _ = err.read_to_string(&mut buf);
            }
            buf
        });

        let samples_res = decode_s16le_stream(stdout, estimated_samples);
        let stderr_str = stderr_handle.join().unwrap_or_default();
        (samples_res, stderr_str)
    });

    let status = child.wait()?;
    if !status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: stderr_text,
        });
    }
    match decode_res {
        Ok(samples) => Ok(samples),
        Err(io_err) => {
            if !stderr_text.is_empty() {
                Err(DubsyncError::FfmpegFailed {
                    stderr: format!("{io_err}; ffmpeg stderr: {stderr_text}"),
                })
            } else {
                Err(io_err.into())
            }
        }
    }
}

/// Stream one mono `s16le` anchor directly from FFmpeg `pipe:1` into `Vec<i16>`,
/// avoiding any temporary anchor WAV file on disk and upfront `f32` conversion.
pub fn extract_anchor_s16le_pipe_with_threads(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    threads: Option<u32>,
    estimated_duration_s: Option<f64>,
    anchor_codec: Option<&str>,
) -> Result<Vec<i16>> {
    let args = build_extract_anchor_s16le_pipe_args(
        src,
        stream_index,
        anchor_rate,
        threads,
        None,
        anchor_codec,
    );
    let cap = estimate_anchor_capacity(estimated_duration_s, anchor_rate);
    run_ffmpeg_s16le_pipe(&args, cap)
}

/// Stream the master mono `s16le` anchor via `pipe:1` AND, when
/// `master_subs_out` is `Some(path)`, copy all master subtitle streams
/// (`-c:s copy`) into `path` (`.mks`) in the exact same demux pass with zero
/// extra I/O over the multi-GB master container.
///
/// Decoupling master subtitles into a tiny `.mks` file prevents FFmpeg's
/// multithreaded scheduler from reading hundreds of megabytes of video ahead of
/// the dub audio track whenever a sparse forced subtitle has a multi-minute gap.
/// If copying subtitles fails or yields an empty file, removes the partial
/// `.mks` and transparently falls back to standalone anchor extraction so final
/// remux falls back to `-map 0:s`.
#[allow(clippy::too_many_arguments)]
pub fn extract_anchor_s16le_pipe_with_master_subs(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    threads: Option<u32>,
    estimated_duration_s: Option<f64>,
    anchor_codec: Option<&str>,
    master_subs_out: Option<MasterSubsMksOutput<'_>>,
) -> Result<(Vec<i16>, Option<PathBuf>)> {
    let Some(subs_out) = master_subs_out else {
        let samples = extract_anchor_s16le_pipe_with_threads(
            src,
            stream_index,
            anchor_rate,
            threads,
            estimated_duration_s,
            anchor_codec,
        )?;
        return Ok((samples, None));
    };
    let subs_path = subs_out.out_path;

    let args = build_extract_anchor_s16le_pipe_with_subs_args(
        src,
        stream_index,
        anchor_rate,
        threads,
        None,
        anchor_codec,
        Some(subs_out),
    );
    let cap = estimate_anchor_capacity(estimated_duration_s, anchor_rate);
    match run_ffmpeg_s16le_pipe(&args, cap) {
        Ok(samples) => {
            let len = std::fs::metadata(subs_path).map(|m| m.len()).unwrap_or(0);
            if len > 0 {
                tracing::info!(
                    mks = %subs_path.display(),
                    bytes = len,
                    "cached master subtitles into decoupled .mks during [2/7] single-pass demux"
                );
                Ok((samples, Some(subs_path.to_path_buf())))
            } else {
                let _ = std::fs::remove_file(subs_path);
                tracing::warn!(
                    mks = %subs_path.display(),
                    "single-pass master_subs.mks was missing or empty — falling back to -map 0:s at remux"
                );
                Ok((samples, None))
            }
        }
        Err(err) => {
            let _ = std::fs::remove_file(subs_path);
            tracing::warn!(
                error = %err,
                mks = %subs_path.display(),
                "single-pass master anchor + .mks subtitle copy failed — retrying anchor-only and falling back to -map 0:s"
            );
            let samples = extract_anchor_s16le_pipe_with_threads(
                src,
                stream_index,
                anchor_rate,
                threads,
                estimated_duration_s,
                anchor_codec,
            )?;
            Ok((samples, None))
        }
    }
}

/// Stream one mono `s16le` anchor with an audio filter (e.g. FPS normalization)
/// directly from FFmpeg `pipe:1` into `Vec<i16>`, with zero temporary anchor WAV.
pub fn extract_anchor_s16le_pipe_with_filter(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    threads: Option<u32>,
    audio_filter: &str,
    estimated_duration_s: Option<f64>,
    anchor_codec: Option<&str>,
) -> Result<Vec<i16>> {
    let args = build_extract_anchor_s16le_pipe_args(
        src,
        stream_index,
        anchor_rate,
        threads,
        Some(audio_filter),
        anchor_codec,
    );
    let cap = estimate_anchor_capacity(estimated_duration_s, anchor_rate);
    run_ffmpeg_s16le_pipe(&args, cap)
}

/// Extract the donor anchor via `s16le` `pipe:1` (zero anchor WAV on disk) AND
/// one or more donor dub tracks to WAV in a single FFmpeg demux pass.
#[allow(clippy::too_many_arguments)]
pub fn extract_donor_single_pass_pipe_with_options(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
    estimated_duration_s: Option<f64>,
    anchor_codec: Option<&str>,
    anchor_audio_filter: Option<&str>,
) -> Result<Vec<i16>> {
    if dub_outputs.is_empty() {
        return match anchor_audio_filter {
            Some(af) => extract_anchor_s16le_pipe_with_filter(
                src,
                anchor_stream_index,
                anchor_rate,
                threads,
                af,
                estimated_duration_s,
                anchor_codec,
            ),
            None => extract_anchor_s16le_pipe_with_threads(
                src,
                anchor_stream_index,
                anchor_rate,
                threads,
                estimated_duration_s,
                anchor_codec,
            ),
        };
    }

    let mut seen_paths = std::collections::HashSet::with_capacity(dub_outputs.len());
    for dub in dub_outputs {
        if !seen_paths.insert(dub.out_path) {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "duplicate output path in single-pass donor extraction: {}",
                    dub.out_path.display()
                ),
            });
        }
    }

    let downmix_mono =
        should_use_native_mono_downmix(anchor_codec, anchor_stream_index, dub_outputs);
    let args = build_extract_donor_single_pass_pipe_args(
        src,
        anchor_stream_index,
        anchor_rate,
        dub_outputs,
        threads,
        dub_pcm,
        anchor_codec,
        anchor_audio_filter,
    );

    tracing::info!(
        anchor = anchor_stream_index,
        anchor_codec = anchor_codec.unwrap_or("unknown"),
        dubs = dub_outputs.len(),
        dub_pcm = dub_pcm.ffmpeg_codec(),
        downmix_mono,
        filter_size = ANCHOR_RESAMPLE_FILTER_SIZE,
        fps_fused = anchor_audio_filter.is_some(),
        threads = ?threads,
        "extracting donor anchor (s16le pipe) + dub(s) in single ffmpeg pass"
    );
    let cap = estimate_anchor_capacity(estimated_duration_s, anchor_rate);
    run_ffmpeg_s16le_pipe(&args, cap)
}

/// Extract the donor anchor via `s16le` `pipe:1` (zero anchor WAV on disk) AND
/// stream-copy (`-c:a copy`) one or more donor dub tracks into local `.mka`
/// caches inside `$TMPDIR` in a single FFmpeg demux pass over the donor file.
#[allow(clippy::too_many_arguments)]
pub fn extract_donor_single_pass_pipe_copy_mka(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
    estimated_duration_s: Option<f64>,
    anchor_codec: Option<&str>,
    anchor_audio_filter: Option<&str>,
) -> Result<Vec<i16>> {
    if dub_outputs.is_empty() {
        return match anchor_audio_filter {
            Some(af) => extract_anchor_s16le_pipe_with_filter(
                src,
                anchor_stream_index,
                anchor_rate,
                threads,
                af,
                estimated_duration_s,
                anchor_codec,
            ),
            None => extract_anchor_s16le_pipe_with_threads(
                src,
                anchor_stream_index,
                anchor_rate,
                threads,
                estimated_duration_s,
                anchor_codec,
            ),
        };
    }

    let mut seen_paths = std::collections::HashSet::with_capacity(dub_outputs.len());
    for dub in dub_outputs {
        if !seen_paths.insert(dub.out_path) {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "duplicate output path in single-pass donor .mka copy: {}",
                    dub.out_path.display()
                ),
            });
        }
    }

    let downmix_mono =
        should_use_native_mono_downmix(anchor_codec, anchor_stream_index, dub_outputs);
    let args = build_extract_donor_single_pass_pipe_copy_mka_args(
        src,
        anchor_stream_index,
        anchor_rate,
        dub_outputs,
        threads,
        anchor_codec,
        anchor_audio_filter,
    );

    tracing::info!(
        anchor = anchor_stream_index,
        anchor_codec = anchor_codec.unwrap_or("unknown"),
        dubs = dub_outputs.len(),
        downmix_mono,
        filter_size = ANCHOR_RESAMPLE_FILTER_SIZE,
        fps_fused = anchor_audio_filter.is_some(),
        threads = ?threads,
        "extracting donor anchor (s16le pipe) + compressed .mka dub cache(s) in single ffmpeg pass"
    );
    let cap = estimate_anchor_capacity(estimated_duration_s, anchor_rate);
    let samples = run_ffmpeg_s16le_pipe(&args, cap)?;

    for dub in dub_outputs {
        let len = std::fs::metadata(dub.out_path).map(|m| m.len()).unwrap_or(0);
        if len == 0 {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "single-pass ffmpeg produced missing or empty .mka cache: {}",
                    dub.out_path.display()
                ),
            });
        }
    }

    Ok(samples)
}

/// Stream-copy (`-c:a copy`) a single donor dub track into a local `.mka` cache.
///
/// Used as a runtime self-healing path if `$TMPDIR/donor_dub_<track>.mka` was
/// removed externally between `[2/7]` extraction and `[6-7/7]` splicing.
pub fn copy_donor_dub_to_mka(src: &Path, stream_index: u32, out_path: &Path) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut args: Vec<OsString> = Vec::with_capacity(20);
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-vn", "-sn", "-dn", "-i"] {
        push(&mut args, a);
    }
    args.push(src.as_os_str().to_os_string());
    for a in [
        "-map",
        &format!("0:{stream_index}"),
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "copy",
        "-f",
        "matroska",
    ] {
        push(&mut args, a);
    }
    args.push(out_path.as_os_str().to_os_string());

    let output = crate::binpath::ffmpeg_command().args(&args).output()?;
    if !output.status.success() {
        let _ = std::fs::remove_file(out_path);
        return Err(DubsyncError::FfmpegFailed {
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    let len = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        let _ = std::fs::remove_file(out_path);
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "ffmpeg stream copy produced missing or empty .mka cache: {}",
                out_path.display()
            ),
        });
    }
    Ok(())
}

/// Build the FFmpeg argument vector for extracting a mono `f32le` anchor WAV.
/// Places `-threads <N>` strictly before `-i` when set.
pub(crate) fn build_extract_anchor_args(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    out: &Path,
    threads: Option<u32>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    for a in ["-vn", "-sn", "-dn", "-i"] {
        push(&mut args, a);
    }
    args.push(src.as_os_str().to_os_string());
    for a in [
        "-map",
        &format!("0:{stream_index}"),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        &anchor_rate.to_string(),
        "-c:a",
        "pcm_f32le",
        "-f",
        "wav",
    ] {
        push(&mut args, a);
    }
    args.push(out.as_os_str().to_os_string());
    args
}

/// Build the FFmpeg argument vector for single-pass donor anchor + dub extraction.
/// Places `-threads <N>` strictly before `-i` when set.
pub(crate) fn build_extract_donor_single_pass_args(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    anchor_out: &Path,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    for a in ["-vn", "-sn", "-dn", "-i"] {
        push(&mut args, a);
    }
    args.push(src.as_os_str().to_os_string());

    // Output 0: mono f32le anchor WAV at `anchor_rate`.
    for a in [
        "-map",
        &format!("0:{anchor_stream_index}"),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        &anchor_rate.to_string(),
        "-c:a",
        "pcm_f32le",
        "-f",
        "wav",
    ] {
        push(&mut args, a);
    }
    args.push(anchor_out.as_os_str().to_os_string());

    // Outputs 1..=N: native sample rate & channel layout dub WAVs.
    let dub_codec = dub_pcm.ffmpeg_codec();
    for dub in dub_outputs {
        for a in [
            "-map",
            &format!("0:{}", dub.stream_index),
            "-vn",
            "-sn",
            "-dn",
            "-c:a",
            dub_codec,
            "-f",
            "wav",
        ] {
            push(&mut args, a);
        }
        args.push(dub.out_path.as_os_str().to_os_string());
    }
    args
}

/// Build the FFmpeg argument vector for extracting one standalone dub track.
/// Places `-threads <N>` strictly before `-i` when set.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_extract_dub_args(
    src: &Path,
    stream_index: u32,
    out: &Path,
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
) -> Vec<OsString> {
    build_extract_dub_args_with_filter(src, stream_index, out, threads, dub_pcm, None)
}

/// Build the FFmpeg argument vector for extracting one standalone dub track,
/// optionally applying an audio filter (e.g. FPS normalization) in the same pass.
/// Places `-threads <N>` strictly before `-i` when set.
pub(crate) fn build_extract_dub_args_with_filter(
    src: &Path,
    stream_index: u32,
    out: &Path,
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
    audio_filter: Option<&str>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    for a in ["-vn", "-sn", "-dn", "-i"] {
        push(&mut args, a);
    }
    args.push(src.as_os_str().to_os_string());
    for a in ["-map", &format!("0:{stream_index}"), "-vn", "-sn", "-dn"] {
        push(&mut args, a);
    }
    if let Some(af) = audio_filter {
        if !af.is_empty() {
            push(&mut args, "-af");
            push(&mut args, af);
        }
    }
    for a in ["-c:a", dub_pcm.ffmpeg_codec(), "-f", "wav"] {
        push(&mut args, a);
    }
    args.push(out.as_os_str().to_os_string());
    args
}

/// Extract one mono f32le WAV at `anchor_rate` Hz, suitable for FFT correlation.
pub fn extract_anchor(src: &Path, stream_index: u32, anchor_rate: u32, out: &Path) -> Result<()> {
    extract_anchor_with_threads(src, stream_index, anchor_rate, out, None)
}

/// Extract one mono f32le WAV at `anchor_rate` Hz, optionally pinning FFmpeg's
/// `-threads` count (e.g. `Some(2)` during concurrent master + donor extraction).
/// Passes `-vn -sn -dn` at the input level so heavy H.265/H.264 video parsers
/// are never initialized.
pub fn extract_anchor_with_threads(
    src: &Path,
    stream_index: u32,
    anchor_rate: u32,
    out: &Path,
    threads: Option<u32>,
) -> Result<()> {
    let args = build_extract_anchor_args(src, stream_index, anchor_rate, out, threads);
    let status = crate::binpath::ffmpeg_command().args(&args).output()?;
    if !status.status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: String::from_utf8_lossy(&status.stderr).into_owned(),
        });
    }
    Ok(())
}

/// Extract the donor anchor (mono f32le at `anchor_rate` Hz) and one or more
/// donor dub tracks (native sample rate / channel layout f32le) in a SINGLE
/// `ffmpeg` invocation.
///
/// Demuxing a large donor container once instead of `1 + dub_outputs.len()`
/// times avoids repeated full-file reads over slow Android/FUSE storage.
/// Each output carries `-vn -sn -dn` and its own `-map 0:<idx>` block.
pub fn extract_donor_tracks_single_pass(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    anchor_out: &Path,
    dub_outputs: &[DonorDubOutput<'_>],
) -> Result<()> {
    extract_donor_tracks_single_pass_with_options(
        src,
        anchor_stream_index,
        anchor_rate,
        anchor_out,
        dub_outputs,
        None,
        DubPcmFormat::F32Le,
    )
}

/// Same as [`extract_donor_tracks_single_pass`], with an optional `-threads` cap
/// for concurrent master + donor extraction and input-level `-vn -sn -dn`.
pub fn extract_donor_tracks_single_pass_with_threads(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    anchor_out: &Path,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
) -> Result<()> {
    extract_donor_tracks_single_pass_with_options(
        src,
        anchor_stream_index,
        anchor_rate,
        anchor_out,
        dub_outputs,
        threads,
        DubPcmFormat::F32Le,
    )
}

/// Same as [`extract_donor_tracks_single_pass_with_threads`], allowing the caller
/// to choose [`DubPcmFormat::S16Le`] (for zero-conversion Opus passthrough in `[6/7]`)
/// or [`DubPcmFormat::F32Le`].
pub fn extract_donor_tracks_single_pass_with_options(
    src: &Path,
    anchor_stream_index: u32,
    anchor_rate: u32,
    anchor_out: &Path,
    dub_outputs: &[DonorDubOutput<'_>],
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
) -> Result<()> {
    if dub_outputs.is_empty() {
        return extract_anchor_with_threads(
            src,
            anchor_stream_index,
            anchor_rate,
            anchor_out,
            threads,
        );
    }

    // Refuse duplicate destination paths (two FFmpeg outputs writing the same
    // file simultaneously would corrupt it; caller falls back safely).
    let mut seen_paths = std::collections::HashSet::with_capacity(1 + dub_outputs.len());
    seen_paths.insert(anchor_out);
    for dub in dub_outputs {
        if !seen_paths.insert(dub.out_path) {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "duplicate output path in single-pass donor extraction: {}",
                    dub.out_path.display()
                ),
            });
        }
    }

    let args = build_extract_donor_single_pass_args(
        src,
        anchor_stream_index,
        anchor_rate,
        anchor_out,
        dub_outputs,
        threads,
        dub_pcm,
    );

    tracing::info!(
        anchor = anchor_stream_index,
        dubs = dub_outputs.len(),
        dub_pcm = dub_pcm.ffmpeg_codec(),
        threads = ?threads,
        "extracting donor anchor + dub(s) in single ffmpeg pass"
    );
    let status = crate::binpath::ffmpeg_command().args(&args).output()?;
    if !status.status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: String::from_utf8_lossy(&status.stderr).into_owned(),
        });
    }

    let ensure_written = |p: &Path| -> Result<()> {
        let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        if len <= 44 {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "single-pass ffmpeg produced missing or empty WAV: {}",
                    p.display()
                ),
            });
        }
        Ok(())
    };
    ensure_written(anchor_out)?;
    for dub in dub_outputs {
        ensure_written(dub.out_path)?;
    }
    Ok(())
}

/// One synced dub plus its language tag (carried through from the donor stream).
#[derive(Debug, Clone)]
pub struct DubForRemux<'a> {
    pub synced: &'a SyncedDub,
    pub language: Option<String>,
    pub title: Option<String>,
}

/// One donor subtitle stream that's been extracted as SRT, time-shifted through
/// the offset map, and is ready to be muxed into the output. Phase B input.
#[derive(Debug, Clone)]
pub struct DonorSyncedSub {
    pub srt_path: PathBuf,
    pub language: Option<String>,
    pub title: Option<String>,
    pub forced: bool,
    pub default: bool,
}

/// Cached capability flags for FFmpeg's `-thread_queue_size` option.
/// - FFmpeg <= 6: input-only
/// - FFmpeg 7..8: both input and output
/// - FFmpeg >= 9: output-only (scheduler handles input queues dynamically)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ThreadQueueSupport {
    pub(crate) input: bool,
    pub(crate) output: bool,
}

static THREAD_QUEUE_SUPPORT: OnceLock<ThreadQueueSupport> = OnceLock::new();

fn probe_thread_queue_support() -> ThreadQueueSupport {
    let probe = |args: &[&str]| -> bool {
        crate::binpath::ffmpeg_command()
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };
    let input = probe(&[
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-thread_queue_size",
        "64",
        "-i",
        "anullsrc=r=48000:cl=mono",
        "-t",
        "0.01",
        "-f",
        "null",
        "-",
    ]);
    let output = probe(&[
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=mono",
        "-t",
        "0.01",
        "-thread_queue_size",
        "64",
        "-f",
        "null",
        "-",
    ]);
    tracing::debug!(input, output, "probed ffmpeg -thread_queue_size support");
    ThreadQueueSupport { input, output }
}

pub(crate) fn thread_queue_support() -> ThreadQueueSupport {
    *THREAD_QUEUE_SUPPORT.get_or_init(probe_thread_queue_support)
}

/// Hidden single-pass staging path in the exact same parent directory as `output`
/// so FFmpeg writes directly on the target filesystem and commits via O(1)
/// `std::fs::rename` with zero cross-filesystem FUSE copy.
pub(crate) fn remux_staging_path(output: &Path) -> PathBuf {
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let file_name = output
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output.mkv");
    let pid = std::process::id();
    parent.join(format!(".{file_name}.{pid}.part.mkv"))
}

struct StagingFileGuard {
    path: PathBuf,
    committed: bool,
}

impl StagingFileGuard {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            committed: false,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn commit(mut self, final_path: &Path) -> std::io::Result<()> {
        std::fs::rename(&self.path, final_path)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Determine the explicit FFmpeg `-f` muxer name for the final remux target.
///
/// Returns `Some("matroska")` for `.mkv` outputs (including `.part.mkv` staging
/// files) and extensionless paths (dubsync's default container). Explicit
/// non-Matroska extensions (e.g. `.mp4`, `.mov`, `.ts`) return `None` so FFmpeg
/// infers the container from the extension and never receives Matroska-only
/// muxer options.
pub(crate) fn final_mux_container_format(output_target: &Path) -> Option<&'static str> {
    match output_target.extension().and_then(|ext| ext.to_str()) {
        None => Some("matroska"),
        Some(ext) if ext.eq_ignore_ascii_case("mkv") => Some("matroska"),
        Some(_) => None,
    }
}

/// Append final remux output options (`-avoid_negative_ts auto` for Matroska,
/// `make_zero` for non-Matroska containers, Matroska fast-seek/streaming muxer
/// flags when targeting Matroska, optional `-f <fmt>`, and `output_target`) to
/// `args`.
///
/// Used exclusively by the final remux builders (`build_remux_args`,
/// `build_fused_mux_args`, and `build_fused_preencoded_remux_args`) so
/// intermediate PCM pipes and temporary `.mka`/`.mks` caches remain untouched.
pub(crate) fn push_final_mux_output_args(
    args: &mut Vec<OsString>,
    output_target: &Path,
    explicit_format: Option<&str>,
) {
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));

    let is_matroska = explicit_format.is_some_and(|fmt| fmt.eq_ignore_ascii_case("matroska"))
        || (explicit_format.is_none()
            && output_target
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("mkv")));

    // For Matroska, `auto` preserves exact `start_time = 0.000000` without
    // shifting every stream by H.264 B-frame reorder DTS (e.g. +83 ms at 24 fps
    // with `has_b_frames=2`) while still handling codecs with CodecDelay (AC3/Opus).
    // For non-Matroska targets (e.g. MP4), keep `make_zero`.
    push(args, "-avoid_negative_ts");
    push(args, if is_matroska { "auto" } else { "make_zero" });

    // Matroska fast-seek and streaming optimizations (Cues at front with 1000 KiB
    // reserved head space so long multi-sub films never rewrite GBs on FUSE,
    // bounded clusters, passthrough FlagDefault so non-default master subtitles
    // never get promoted to default=1 across FFmpeg versions, and skipping
    // per-cluster CRC32 hashing for faster final mux I/O).
    if is_matroska {
        for a in [
            "-cues_to_front",
            "1",
            "-reserve_index_space",
            "1000k",
            "-cluster_size_limit",
            "2M",
            "-cluster_time_limit",
            "3000",
            "-write_crc32",
            "0",
            "-default_mode",
            "passthrough",
        ] {
            push(args, a);
        }
    }

    if let Some(fmt) = explicit_format {
        push(args, "-f");
        push(args, fmt);
    }
    args.push(output_target.as_os_str().to_os_string());
}

/// Filter `master_subs_mks` at runtime: returns `Some(path)` only when
/// `keep_master_subs && master_sub_count > 0` and the `.mks` file actually
/// exists with non-zero length; otherwise logs a warning (if a path was
/// supplied) and returns `None` so callers fall back cleanly to a decoupled
/// `-vn -an -dn -i <master_file>` subtitle input.
fn validate_runtime_master_subs_mks<'a>(
    keep_master_subs: bool,
    master_sub_count: usize,
    master_subs_mks: Option<&'a Path>,
) -> Option<&'a Path> {
    if !keep_master_subs || master_sub_count == 0 {
        return None;
    }
    let path = master_subs_mks?;
    let len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if len > 0 {
        Some(path)
    } else {
        tracing::warn!(
            mks = %path.display(),
            "master_subs.mks missing or empty at remux time — falling back to decoupled master subtitle input"
        );
        None
    }
}

/// Maximum allowed video-vs-audio PTS skew (`5.0 s`) to qualify a master
/// container for single-input remux (`-sn -i <master_file>`, reading video and
/// original master audio from the same demuxer pointer instead of opening the
/// multi-GB container twice over Android FUSE).
pub const MASTER_INTERLEAVE_MAX_SKEW_S: f64 = 5.0;

/// Probe whether `master_file` interleaves video and `master_anchor_track`
/// within [`MASTER_INTERLEAVE_MAX_SKEW_S`] (`<= 5.0 s`) at the beginning and
/// midpoint of the container.
///
/// Conservative by design: returns `false` (falling back to the decoupled
/// two-input demuxer) on any `ffprobe` error, missing video/audio packets in
/// either 80-packet probe window, or timestamp skew exceeding `5.0 s`.
pub fn probe_master_well_interleaved(
    master_file: &Path,
    master_anchor_track: u32,
    total_duration_s: Option<f64>,
) -> bool {
    let intervals = match total_duration_s {
        Some(dur) if dur.is_finite() && dur >= 120.0 => {
            let mid_s = (dur * 0.5).floor() as u64;
            format!("%+#80,{mid_s}%+#80")
        }
        _ => "%+#80".to_string(),
    };
    let out = match crate::binpath::ffprobe_command()
        .args([
            "-v",
            "error",
            "-read_intervals",
            &intervals,
            "-show_entries",
            "packet=codec_type,stream_index,pts_time,dts_time",
            "-of",
            "compact",
        ])
        .arg(master_file)
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return false,
    };

    let text = String::from_utf8_lossy(&out.stdout);
    let mut packets: Vec<(bool, f64)> = Vec::with_capacity(160);
    for line in text.lines() {
        let mut fields = line.trim().split('|');
        if fields.next() != Some("packet") {
            continue;
        }
        let mut is_video = false;
        let mut stream_idx: Option<u32> = None;
        let mut pts: Option<f64> = None;
        let mut dts: Option<f64> = None;
        for kv in fields {
            if let Some(v) = kv.strip_prefix("codec_type=") {
                is_video = v.trim() == "video";
            } else if let Some(v) = kv.strip_prefix("stream_index=") {
                stream_idx = v.trim().parse::<u32>().ok();
            } else if let Some(v) = kv.strip_prefix("pts_time=") {
                pts = v.trim().parse::<f64>().ok().filter(|x| x.is_finite());
            } else if let Some(v) = kv.strip_prefix("dts_time=") {
                dts = v.trim().parse::<f64>().ok().filter(|x| x.is_finite());
            }
        }
        let Some(t) = pts.or(dts) else {
            continue;
        };
        if is_video {
            packets.push((true, t));
        } else if stream_idx == Some(master_anchor_track) {
            packets.push((false, t));
        }
    }

    if packets.is_empty() {
        return false;
    }

    // Split packets into the probed interval clusters (a jump > 20 s separates the
    // start window from the midpoint window) and verify BOTH video and the target
    // master audio stream appear within `<= MASTER_INTERLEAVE_MAX_SKEW_S` in every
    // probed cluster.
    let check_cluster = |slice: &[(bool, f64)]| -> bool {
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut a_min = f64::INFINITY;
        let mut a_max = f64::NEG_INFINITY;
        let mut v_cnt = 0usize;
        let mut a_cnt = 0usize;
        for &(is_v, t) in slice {
            if is_v {
                v_min = v_min.min(t);
                v_max = v_max.max(t);
                v_cnt += 1;
            } else {
                a_min = a_min.min(t);
                a_max = a_max.max(t);
                a_cnt += 1;
            }
        }
        v_cnt > 0
            && a_cnt > 0
            && (v_max - a_min).abs() <= MASTER_INTERLEAVE_MAX_SKEW_S
            && (a_max - v_min).abs() <= MASTER_INTERLEAVE_MAX_SKEW_S
    };

    let expect_two = total_duration_s.is_some_and(|d| d.is_finite() && d >= 120.0);
    let mut split_at = None;
    for i in 1..packets.len() {
        if (packets[i].1 - packets[i - 1].1).abs() > 20.0 {
            split_at = Some(i);
            break;
        }
    }
    match split_at {
        Some(idx) => check_cluster(&packets[..idx]) && check_cluster(&packets[idx..]),
        None => !expect_two && check_cluster(&packets),
    }
}

/// Push the master container input(s) for final remux:
/// - When `copy_master_audio && single_master_input` (master container probed as
///   well-interleaved, `|pts_v - pts_a| <= 5.0 s`), opens `master_file` ONCE as
///   Input `0` (`-sn -i <master_file>`), returning `Some(0)` so video and original
///   master audio share one sequential read pass (halving FUSE I/O on Android).
/// - Otherwise (misinterleaved master or unknown interleaving), Input `0` is
///   dedicated to video (`-an -sn`) and Input `1` opens `master_file` independently
///   (`-vn -sn -dn`) returning `Some(1)` for O(1)-RAM re-interleaving.
/// - When `copy_master_audio` is `false` (video-only master / `--solo-dub` /
///   `--include-donor-anchor`), returns `None`.
///
/// Neither master input restricts `-probesize` or `-analyzeduration` so HDR10+/DV,
/// TrueHD/Atmos/E-AC-3, PGS, and font headers are probed losslessly.
fn push_master_video_and_audio_inputs(
    args: &mut Vec<OsString>,
    master_file: &Path,
    copy_master_audio: bool,
    single_master_input: bool,
    video_tq: Option<&str>,
    audio_tq: Option<&str>,
) -> Option<usize> {
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));

    if copy_master_audio && single_master_input {
        // Input 0: well-interleaved master video + original audio in one pass
        // (subtitles remain decoupled via `-sn`).
        if let Some(q) = video_tq {
            push(args, "-thread_queue_size");
            push(args, q);
        }
        push(args, "-sn");
        push(args, "-i");
        args.push(master_file.as_os_str().to_os_string());
        return Some(0);
    }

    // Input 0: master video (+ attachments, chapters, global metadata).
    if let Some(q) = video_tq {
        push(args, "-thread_queue_size");
        push(args, q);
    }
    push(args, "-an");
    push(args, "-sn");
    push(args, "-i");
    args.push(master_file.as_os_str().to_os_string());

    if copy_master_audio {
        // Input 1: independent demuxer pointer strictly for original master audio.
        if let Some(q) = audio_tq {
            push(args, "-thread_queue_size");
            push(args, q);
        }
        push(args, "-vn");
        push(args, "-sn");
        push(args, "-dn");
        push(args, "-i");
        args.push(master_file.as_os_str().to_os_string());
        Some(1)
    } else {
        None
    }
}

/// Push the dedicated master subtitle input when `keep_master_subs && master_sub_count > 0`.
/// Prefers the lightweight `.mks` cache extracted in `[2/7]`; otherwise opens a
/// separate `-vn -an -dn -i <master_file>` input so sparse or misinterleaved
/// master subtitles (PGS/VobSub/SRT/ASS) never share the video demuxer pointer.
/// Deliberately omits `-probesize`/`-analyzeduration` caps for bitmap subtitle safety.
fn push_master_subs_input(
    args: &mut Vec<OsString>,
    master_file: &Path,
    keep_master_subs: bool,
    master_sub_count: usize,
    master_subs_mks: Option<&Path>,
    subs_tq: Option<&str>,
    next_input_idx: &mut usize,
) -> Option<usize> {
    if !keep_master_subs || master_sub_count == 0 {
        return None;
    }
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    let idx = *next_input_idx;
    *next_input_idx += 1;
    if let Some(q) = subs_tq {
        push(args, "-thread_queue_size");
        push(args, q);
    }
    if let Some(mks_path) = master_subs_mks {
        push(args, "-i");
        args.push(mks_path.as_os_str().to_os_string());
    } else {
        push(args, "-vn");
        push(args, "-an");
        push(args, "-dn");
        push(args, "-i");
        args.push(master_file.as_os_str().to_os_string());
    }
    Some(idx)
}

/// Build the full FFmpeg argument vector for the `[7/7]` final MKV remux.
/// Extracted so unit tests can inspect exact I/O queue, probe, stream-copy,
/// decoupled master video/audio/subtitle inputs, metadata/chapter/attachment,
/// and output arguments without spawning FFmpeg.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_remux_args(
    master_file: &Path,
    master_anchor_track: Option<u32>,
    master_anchor_lang: Option<&str>,
    synced: &[DubForRemux<'_>],
    output_target: &Path,
    total_duration_s: Option<f64>,
    dub_codec: DubCodec,
    bitrate_per_dub_kbps: &[Option<u32>],
    opus_complexity: u8,
    keep_master_subs: bool,
    master_sub_count: usize,
    master_subs_mks: Option<&Path>,
    donor_synced_subs: &[DonorSyncedSub],
    tq: ThreadQueueSupport,
) -> Vec<OsString> {
    build_remux_args_with_interleave(
        master_file,
        master_anchor_track,
        master_anchor_lang,
        synced,
        output_target,
        total_duration_s,
        dub_codec,
        bitrate_per_dub_kbps,
        opus_complexity,
        keep_master_subs,
        master_sub_count,
        master_subs_mks,
        donor_synced_subs,
        tq,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_remux_args_with_interleave(
    master_file: &Path,
    master_anchor_track: Option<u32>,
    master_anchor_lang: Option<&str>,
    synced: &[DubForRemux<'_>],
    output_target: &Path,
    total_duration_s: Option<f64>,
    dub_codec: DubCodec,
    bitrate_per_dub_kbps: &[Option<u32>],
    opus_complexity: u8,
    keep_master_subs: bool,
    master_sub_count: usize,
    master_subs_mks: Option<&Path>,
    donor_synced_subs: &[DonorSyncedSub],
    tq: ThreadQueueSupport,
    single_master_input: bool,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    let output_format = final_mux_container_format(output_target);
    let is_matroska = output_format.is_some_and(|fmt| fmt.eq_ignore_ascii_case("matroska"));
    let decoupled_master_subs = if keep_master_subs && master_sub_count > 0 {
        master_subs_mks
    } else {
        None
    };

    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if total_duration_s.is_some() {
        // Machine-readable progress stream on stdout. ffmpeg writes one block
        // every ~500ms by default; lines look like `out_time_us=3500000\nprogress=continue\n…`.
        push(&mut args, "-progress");
        push(&mut args, "pipe:1");
    }

    // Master input(s): single `-sn -i <master_file>` when probed well-interleaved
    // (`|pts_v - pts_a| <= 5 s`), else decoupled video (Input 0) + audio (Input 1).
    let master_audio_input_idx = push_master_video_and_audio_inputs(
        &mut args,
        master_file,
        master_anchor_track.is_some(),
        single_master_input,
        tq.input.then_some("4096"),
        tq.input.then_some("1024"),
    );
    let dub_first_input = 1 + usize::from(master_audio_input_idx == Some(1));

    // Synced dub inputs (clean temporary single-stream files in `$TMPDIR`):
    // fast probe + decoupled read queue.
    for d in synced {
        push(&mut args, "-probesize");
        push(&mut args, "256k");
        push(&mut args, "-analyzeduration");
        push(&mut args, "500000");
        if tq.input {
            push(&mut args, "-thread_queue_size");
            push(&mut args, "1024");
        }
        push(&mut args, "-i");
        args.push(d.synced.wav.as_os_str().to_os_string());
    }

    let mut next_input_idx = dub_first_input + synced.len();

    // Dedicated master subtitles input (`.mks` preferred, else decoupled
    // `-vn -an -dn -i <master_file>`), without probesize/analyzeduration caps.
    let master_subs_input_idx = push_master_subs_input(
        &mut args,
        master_file,
        keep_master_subs,
        master_sub_count,
        decoupled_master_subs,
        tq.input.then_some("1024"),
        &mut next_input_idx,
    );

    // Donor synced subtitles are appended AFTER all dub inputs (and after the
    // optional master subtitles input).
    let donor_subs_first_input = next_input_idx;
    for sub in donor_synced_subs {
        push(&mut args, "-i");
        args.push(sub.srt_path.as_os_str().to_os_string());
    }

    // Output stream layout: 0 = master video, then (optionally) master anchor, then
    // synced dubs in order, then subtitles (master pass-through + donor synced),
    // plus optional master attachments (TTF/OTF fonts in MKV), chapters, and metadata.
    push(&mut args, "-map");
    push(&mut args, "0:v");
    let master_anchor_present = master_anchor_track.is_some();
    if let (Some(audio_in), Some(t)) = (master_audio_input_idx, master_anchor_track) {
        push(&mut args, "-map");
        push(&mut args, &format!("{audio_in}:{t}"));
    }
    for (i, _) in synced.iter().enumerate() {
        push(&mut args, "-map");
        push(&mut args, &format!("{}:a", dub_first_input + i));
    }
    if let Some(subs_in) = master_subs_input_idx {
        push(&mut args, "-map");
        push(&mut args, &format!("{subs_in}:s"));
    }
    for i in 0..donor_synced_subs.len() {
        push(&mut args, "-map");
        push(&mut args, &format!("{}:0", donor_subs_first_input + i));
    }
    // Preserve master attachments (embedded TTF/OTF fonts in Matroska), metadata,
    // and chapters bit-exact.
    if is_matroska {
        push(&mut args, "-map");
        push(&mut args, "0:t?");
    }
    push(&mut args, "-map_metadata");
    push(&mut args, "0");
    push(&mut args, "-map_chapters");
    push(&mut args, "0");

    push(&mut args, "-c:v");
    push(&mut args, "copy");
    let mut audio_idx = 0usize;
    if master_anchor_present {
        push(&mut args, "-c:a:0");
        push(&mut args, "copy");
        audio_idx = 1;
    }
    let synced_first_idx = audio_idx;
    let codec_name = dub_codec.ffmpeg_name();
    for (i, (d, bitrate)) in synced.iter().zip(bitrate_per_dub_kbps.iter()).enumerate() {
        let n = synced_first_idx + i;
        if d.synced.pre_encoded {
            // Track was already encoded directly via PipeAudioEncoder during splice;
            // stream-copy into the final MKV without a second encode pass.
            push(&mut args, &format!("-c:a:{n}"));
            push(&mut args, "copy");
        } else {
            push(&mut args, &format!("-c:a:{n}"));
            push(&mut args, codec_name);
            if let Some(kbps) = bitrate {
                push(&mut args, &format!("-b:a:{n}"));
                push(&mut args, &format!("{kbps}k"));
            }
            if dub_codec == DubCodec::Opus {
                let complexity = opus_complexity.min(10).to_string();
                push(&mut args, &format!("-vbr:a:{n}"));
                push(&mut args, "on");
                push(&mut args, &format!("-compression_level:a:{n}"));
                push(&mut args, &complexity);
                push(&mut args, &format!("-frame_duration:a:{n}"));
                push(&mut args, "60");
                push(&mut args, &format!("-application:a:{n}"));
                push(&mut args, "audio");
            }
        }
    }

    // Subtitle codecs: master subs copy through unchanged; donor synced subs are
    // SRT text, also `copy` (we wrote them in canonical SubRip).
    let total_subs = master_sub_count + donor_synced_subs.len();
    for n in 0..total_subs {
        push(&mut args, &format!("-c:s:{n}"));
        push(&mut args, "copy");
    }
    if is_matroska {
        push(&mut args, "-c:t");
        push(&mut args, "copy");
    }

    // Master anchor metadata (refresh in case the container drops it during remux).
    if master_anchor_present {
        if let Some(lang) = master_anchor_lang {
            push(&mut args, "-metadata:s:a:0");
            push(&mut args, &format!("language={lang}"));
        }
        push(&mut args, "-disposition:a:0");
        push(&mut args, "default");
    }

    for (i, d) in synced.iter().enumerate() {
        let n = synced_first_idx + i;
        if let Some(lang) = &d.language {
            push(&mut args, &format!("-metadata:s:a:{n}"));
            push(&mut args, &format!("language={lang}"));
        }
        let title = d
            .title
            .clone()
            .unwrap_or_else(|| format!("dubsync (track #{})", d.synced.donor_index));
        push(&mut args, &format!("-metadata:s:a:{n}"));
        push(&mut args, &format!("title={title}"));
        // When master anchor is absent the first synced track inherits the default
        // disposition; otherwise dubs are non-default.
        let disposition = if !master_anchor_present && i == 0 {
            "default"
        } else {
            "0"
        };
        push(&mut args, &format!("-disposition:a:{n}"));
        push(&mut args, disposition);
    }

    // Donor synced subtitle metadata + disposition. Master subs (when kept)
    // occupy stream indices [0..master_sub_count); donor synced subs follow.
    for (i, sub) in donor_synced_subs.iter().enumerate() {
        let n = master_sub_count + i;
        if let Some(lang) = &sub.language {
            push(&mut args, &format!("-metadata:s:s:{n}"));
            push(&mut args, &format!("language={lang}"));
        }
        if let Some(title) = &sub.title {
            push(&mut args, &format!("-metadata:s:s:{n}"));
            push(&mut args, &format!("title={title}"));
        }
        // Preserve forced/default flags from the donor; default is rarely set
        // on forced-sub tracks but we honour it if it was.
        let mut flags: Vec<&str> = Vec::new();
        if sub.forced {
            flags.push("forced");
        }
        if sub.default {
            flags.push("default");
        }
        let disposition = if flags.is_empty() {
            "0".to_string()
        } else {
            flags.join("+")
        };
        push(&mut args, &format!("-disposition:s:{n}"));
        push(&mut args, &disposition);
    }

    // Because master video, master audio, and master subtitles each use an
    // independent `-i` demuxer pointer, a bounded 2 s interleave delta keeps
    // muxer RAM strictly O(1) while cleanly re-interleaving skewed masters.
    push(&mut args, "-max_interleave_delta");
    push(&mut args, &FUSED_MUX_MAX_INTERLEAVE_DELTA_US.to_string());

    // Decouple muxer output writes on FUSE when FFmpeg >= 7 supports output
    // `-thread_queue_size`.
    if tq.output {
        push(&mut args, "-thread_queue_size");
        push(&mut args, "4096");
    }

    push_final_mux_output_args(&mut args, output_target, output_format);
    args
}

/// Build the final MKV: master video + master anchor (copy) + every synced dub
/// (stream-copied when `pre_encoded`, otherwise encoded with `dub_codec`), plus
/// master subtitles/attachments/chapters/metadata bit-exact.
///
/// Writes directly to a hidden `.part.mkv` file in the SAME parent directory as
/// `output` and commits via O(1) `std::fs::rename` (never copying gigabytes from
/// `$TMPDIR` across Android FUSE). Any failure removes the partial file cleanly.
/// Both `stdout` and `stderr` are drained on dedicated threads to prevent pipe
/// deadlocks on large remuxes.
#[allow(clippy::too_many_arguments)]
pub fn remux(
    master_file: &Path,
    master_anchor_track: Option<u32>,
    master_anchor_lang: Option<&str>,
    synced: &[DubForRemux<'_>],
    output: &Path,
    total_duration_s: Option<f64>,
    progress: &(dyn Fn(f32) + Sync),
    dub_codec: DubCodec,
    bitrate_per_dub_kbps: &[Option<u32>],
    opus_complexity: u8,
    keep_master_subs: bool,
    master_subs_mks: Option<&Path>,
    donor_synced_subs: &[DonorSyncedSub],
) -> Result<()> {
    debug_assert_eq!(
        synced.len(),
        bitrate_per_dub_kbps.len(),
        "bitrate_per_dub_kbps must parallel synced"
    );

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Pre-flight: when keep_master_subs is on we need to know how many subs the
    // master has so we can emit the right number of `-c:s:N copy` directives.
    // `list_subtitle_streams` returns an empty Vec for files without subs, so
    // a `-map 0:s` against a sub-less master is a no-op (ffmpeg silently maps
    // zero streams).
    let master_sub_count = if keep_master_subs {
        crate::ffprobe::list_subtitle_streams(master_file)?.len()
    } else {
        0
    };
    let usable_mks =
        validate_runtime_master_subs_mks(keep_master_subs, master_sub_count, master_subs_mks);

    let single_master_input = master_anchor_track.is_some_and(|t| {
        probe_master_well_interleaved(master_file, t, total_duration_s)
    });
    let staging = StagingFileGuard::new(remux_staging_path(output));
    let tq = thread_queue_support();
    let args = build_remux_args_with_interleave(
        master_file,
        master_anchor_track,
        master_anchor_lang,
        synced,
        staging.path(),
        total_duration_s,
        dub_codec,
        bitrate_per_dub_kbps,
        opus_complexity,
        keep_master_subs,
        master_sub_count,
        usable_mks,
        donor_synced_subs,
        tq,
        single_master_input,
    );

    let mut cmd = crate::binpath::ffmpeg_command();
    cmd.args(&args);

    tracing::info!(?cmd, "remuxing");
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

    // Drain stderr on a dedicated thread throughout the remux so a verbose
    // muxer/demuxer warning stream can never fill the 64 KiB pipe buffer and
    // deadlock FFmpeg.
    let stderr_thread = child.stderr.take().and_then(|mut stderr| {
        std::thread::Builder::new()
            .name("dubsync-ffmpeg-remux-stderr".into())
            .spawn(move || {
                let mut buf = String::new();
                let _ = stderr.read_to_string(&mut buf);
                buf
            })
            .ok()
    });

    // Drain stdout on a worker thread. If `total_duration_s` is known we parse
    // ffmpeg's `-progress pipe:1` lines and forward fractions through an mpsc
    // channel; otherwise we just discard stdout so the OS pipe never stalls ffmpeg.
    let (progress_rx, progress_thread) = match (child.stdout.take(), total_duration_s) {
        (Some(stdout), Some(total)) => {
            let (tx, rx) = std::sync::mpsc::channel::<f32>();
            let handle = std::thread::Builder::new()
                .name("dubsync-ffmpeg-progress".into())
                .spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(std::result::Result::ok) {
                        if let Some(rest) = line.strip_prefix("out_time_us=") {
                            if let Ok(us) = rest.trim().parse::<u64>() {
                                let frac = (us as f64 / 1_000_000.0 / total).clamp(0.0, 1.0) as f32;
                                let _ = tx.send(frac);
                            }
                        } else if line.trim() == "progress=end" {
                            let _ = tx.send(1.0);
                        }
                    }
                })
                .ok();
            (Some(rx), handle)
        }
        (Some(mut stdout), None) => {
            let handle = std::thread::Builder::new()
                .name("dubsync-ffmpeg-stdout-sink".into())
                .spawn(move || {
                    let mut sink = [0u8; 4096];
                    while let Ok(n) = stdout.read(&mut sink) {
                        if n == 0 {
                            break;
                        }
                    }
                })
                .ok();
            (None, handle)
        }
        _ => (None, None),
    };

    // Foreground: forward fractions while the child runs. The closure stays on the
    // foreground thread so it doesn't need a `'static` bound — the worker only sends
    // f32s.
    if let Some(rx) = &progress_rx {
        loop {
            for frac in rx.try_iter() {
                progress(frac);
            }
            match child.try_wait()? {
                Some(_) => break,
                None => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
        for frac in rx.try_iter() {
            progress(frac);
        }
    }

    let status = child.wait()?;
    if let Some(handle) = progress_thread {
        let _ = handle.join();
    }
    let stderr_buf = stderr_thread
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: if stderr_buf.trim().is_empty() {
                format!("ffmpeg remux exited with status {status}")
            } else {
                stderr_buf
            },
        });
    }

    staging.commit(output)?;
    progress(1.0);
    Ok(())
}

/// Extract one dub track at native sample rate / channel layout as f32le PCM.
pub fn extract_dub(src: &Path, stream_index: u32, out: &Path) -> Result<()> {
    extract_dub_with_options(src, stream_index, out, None, DubPcmFormat::F32Le)
}

/// Extract one dub track with explicit `-threads` (before `-i`) and target PCM format.
pub fn extract_dub_with_options(
    src: &Path,
    stream_index: u32,
    out: &Path,
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
) -> Result<()> {
    extract_dub_with_filter(src, stream_index, out, threads, dub_pcm, None)
}

/// Extract one dub track with explicit `-threads` (before `-i`), target PCM format,
/// and optional `-af` filter (used by the on-demand `Segments > 1` fallback in `[6/7]`
/// reading from the fast local `.mka` cache).
pub fn extract_dub_with_filter(
    src: &Path,
    stream_index: u32,
    out: &Path,
    threads: Option<u32>,
    dub_pcm: DubPcmFormat,
    audio_filter: Option<&str>,
) -> Result<()> {
    let args =
        build_extract_dub_args_with_filter(src, stream_index, out, threads, dub_pcm, audio_filter);
    let status = crate::binpath::ffmpeg_command().args(&args).output()?;

    if !status.status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: String::from_utf8_lossy(&status.stderr).into_owned(),
        });
    }
    Ok(())
}

/// Extract one subtitle stream as SRT. ffmpeg's `-c:s srt` auto-converts
/// ASS / SSA / WebVTT / etc. to SubRip text during extraction so the parser
/// downstream only has to handle one format. Image-based codecs (PGS,
/// DVD-SUB, DVB-SUB) fail this conversion — the caller is expected to detect
/// and skip those upfront via [`crate::ffprobe::SubtitleStream::is_image_based`].
pub fn extract_subtitle(src: &Path, stream_index: u32, out_srt: &Path) -> Result<()> {
    let status = crate::binpath::ffmpeg_command()
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(src)
        .args([
            "-map",
            &format!("0:{stream_index}"),
            "-vn",
            "-an",
            "-dn",
            "-c:s",
            "srt",
        ])
        .arg(out_srt)
        .output()?;

    if !status.status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: String::from_utf8_lossy(&status.stderr).into_owned(),
        });
    }
    Ok(())
}

/// Maximum `|ratio - 1.0|` eligible for pure resampling (`asetrate`/`aresample`)
/// when `--keep-pitch` is not set. 5% covers both 23.976 <-> 24.000 (~0.1%) and
/// PAL/NTSC 23.976 <-> 25.000 (~4.27%).
pub const PURE_RESAMPLE_MAX_DELTA: f64 = 0.05;

/// Audio speed-adjustment strategy for FPS normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpsAdjustMethod {
    /// Pure resampling via `asetrate=<sr>*<factor>,aresample=<out_sr>`.
    /// Zero metallic artifacts and preserves multi-channel (5.1/7.1) phase.
    PureResample,
    /// Pitch-preserving time-stretch via FFmpeg `atempo`.
    KeepPitch,
}

/// Choose between pure resampling and pitch-preserving stretch.
///
/// Pure resampling is used iff `|ratio - 1.0| <= 0.05` and `keep_pitch == false`.
pub fn select_fps_adjust_method(ratio: f64, keep_pitch: bool) -> FpsAdjustMethod {
    if !keep_pitch && (ratio - 1.0).abs() <= PURE_RESAMPLE_MAX_DELTA {
        FpsAdjustMethod::PureResample
    } else {
        FpsAdjustMethod::KeepPitch
    }
}

/// Build an FFmpeg `atempo` filter chain for `tempo = 1.0 / ratio`.
///
/// Chaining factors within `[0.5, 2.0]` avoids FFmpeg's `atempo` lower bound
/// (`0.5`) and keeps quality consistent for large speed shifts.
pub fn build_atempo_chain(tempo: f64) -> String {
    let mut factors = Vec::new();
    let mut rem = tempo;
    while rem < 0.5 {
        factors.push(0.5);
        rem /= 0.5;
    }
    while rem > 2.0 {
        factors.push(2.0);
        rem /= 2.0;
    }
    factors.push(rem);
    factors
        .into_iter()
        .map(|f| format!("atempo={f:.10}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Build the FFmpeg `-af` filter string for FPS speed adjustment.
///
/// Convention: `ratio = donor_fps / master_fps = target_duration / input_duration`.
/// - `ratio > 1.0` slows down / lengthens the donor (e.g. PAL 25 → Film 23.976:
///   `ratio ≈ 1.0427`, `factor = 1/ratio ≈ 0.9590`, `asetrate < in_sr`).
/// - `ratio < 1.0` speeds up / shortens the donor (e.g. Film 23.976 → PAL 25:
///   `ratio ≈ 0.9590`, `factor = 1/ratio ≈ 1.0427`, `asetrate > in_sr`).
///
/// When `anchor_target_rate` is `Some(out_sr)`, prepends float-domain mono downmix
/// (`aformat=channel_layouts=mono:sample_fmts=fltp|flt`) before resampling/stretching
/// so multi-channel anchors never waste CPU on 6+ channels and integer PCM/FLAC
/// sources avoid libswresample's `-6/-10.7 dB` integer rematrix attenuation, and
/// outputs at `out_sr`. For
/// `PureResample` on low-rate anchor inputs (`in_sr < 48_000`), an internal
/// 48 kHz working rate is used before `asetrate` so FFmpeg's integer sample-rate
/// rounding matches 48 kHz dub tracks with <1 ppm relative drift.
pub fn build_fps_audio_filter(
    in_sr: u32,
    ratio: f64,
    method: FpsAdjustMethod,
    anchor_target_rate: Option<u32>,
) -> String {
    let factor = 1.0 / ratio;
    match (method, anchor_target_rate) {
        (FpsAdjustMethod::PureResample, None) => {
            format!("asetrate={in_sr}*{factor:.10},aresample={in_sr}")
        }
        (FpsAdjustMethod::PureResample, Some(out_sr)) => {
            if in_sr < 48_000 {
                format!(
                    "aformat=channel_layouts=mono:sample_fmts=fltp|flt,aresample=48000:filter_size={ANCHOR_RESAMPLE_FILTER_SIZE},asetrate=48000*{factor:.10},aresample={out_sr}:filter_size={ANCHOR_RESAMPLE_FILTER_SIZE}"
                )
            } else {
                format!(
                    "aformat=channel_layouts=mono:sample_fmts=fltp|flt,asetrate={in_sr}*{factor:.10},aresample={out_sr}:filter_size={ANCHOR_RESAMPLE_FILTER_SIZE}"
                )
            }
        }
        (FpsAdjustMethod::KeepPitch, None) => build_atempo_chain(factor),
        (FpsAdjustMethod::KeepPitch, Some(out_sr)) => {
            format!(
                "aformat=channel_layouts=mono:sample_fmts=fltp|flt,{},aresample={out_sr}:filter_size={ANCHOR_RESAMPLE_FILTER_SIZE}",
                build_atempo_chain(factor)
            )
        }
    }
}

/// Exact stretched-to-original time ratio (`stretched_s / donor_orig_s`) produced
/// by [`build_fps_audio_filter`] at `sample_rate`.
///
/// Follows the exact [`build_fps_audio_filter`] convention:
/// `ratio = donor_fps / master_fps = target_duration / input_duration`, `factor = 1 / ratio`.
/// - `23.976 -> 25.000` (Film → PAL): `ratio ≈ 0.95904 < 1.0`, so
///   `donor_orig_s = stretched_s / effective_ratio > stretched_s`.
/// - `25.000 -> 23.976` (PAL → Film): `ratio ≈ 1.04271 > 1.0`, so
///   `donor_orig_s = stretched_s / effective_ratio < stretched_s`.
///
/// For [`FpsAdjustMethod::PureResample`], mirrors FFmpeg `asetrate`'s nearest-integer
/// sample-rate rounding (`round(in_sr * factor)`) so long-episode scout seeks stay
/// aligned within ~0.05 ms even at `t = 30–120 min`.
pub fn effective_fps_stretch_ratio(
    sample_rate: u32,
    ratio: f64,
    method: FpsAdjustMethod,
) -> f64 {
    if !ratio.is_finite() || ratio <= 0.0 {
        return 1.0;
    }
    match method {
        FpsAdjustMethod::PureResample => {
            let sr = f64::from(sample_rate.max(1));
            let factor = 1.0 / ratio;
            let asetrate_hz = (sr * factor).round().max(1.0);
            sr / asetrate_hz
        }
        FpsAdjustMethod::KeepPitch => ratio,
    }
}

/// Apply an FPS speed adjustment to a WAV file in streaming fashion via FFmpeg
/// (`-threads 4`), writing f32le PCM WAV to `out_wav`.
///
/// - Preserves all original channels and native sample rate when
///   `anchor_target_rate` is `None` (dub tracks).
/// - Downmixes to mono and downsamples to `out_sr` in the same FFmpeg command
///   when `anchor_target_rate` is `Some(out_sr)` (anchor track).
/// - Uses pure resampling (`asetrate`/`aresample`) when `|ratio - 1.0| <= 0.05`
///   and `keep_pitch == false`; otherwise uses pitch-preserving `atempo`.
pub fn adjust_fps_wav(
    in_wav: &Path,
    out_wav: &Path,
    ratio: f64,
    keep_pitch: bool,
    anchor_target_rate: Option<u32>,
    progress: &(dyn Fn(f32) + Sync),
) -> Result<FpsAdjustMethod> {
    adjust_fps_wav_with_pcm(
        in_wav,
        out_wav,
        ratio,
        keep_pitch,
        anchor_target_rate,
        DubPcmFormat::F32Le,
        progress,
    )
}

/// Same as [`adjust_fps_wav`], allowing dub tracks (`anchor_target_rate == None`)
/// to be emitted in [`DubPcmFormat::S16Le`] when encoding to Opus.
pub fn adjust_fps_wav_with_pcm(
    in_wav: &Path,
    out_wav: &Path,
    ratio: f64,
    keep_pitch: bool,
    anchor_target_rate: Option<u32>,
    dub_pcm: DubPcmFormat,
    progress: &(dyn Fn(f32) + Sync),
) -> Result<FpsAdjustMethod> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!("invalid FPS adjustment ratio: {ratio}"),
        });
    }

    let info = crate::audio::wav::probe_frames(in_wav)?;
    if info.frames == 0 || info.sample_rate == 0 {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "empty or invalid WAV for FPS adjustment: {}",
                in_wav.display()
            ),
        });
    }

    let in_dur_s = info.frames as f64 / info.sample_rate as f64;
    let target_dur_s = in_dur_s * ratio;
    let method = select_fps_adjust_method(ratio, keep_pitch);
    let filter = build_fps_audio_filter(info.sample_rate, ratio, method, anchor_target_rate);

    let mut cmd = crate::binpath::ffmpeg_command();
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "4",
        "-progress",
        "pipe:1",
        "-i",
    ]);
    cmd.arg(in_wav);
    cmd.args(["-vn", "-sn", "-dn", "-af", &filter]);
    let out_pcm = if let Some(out_sr) = anchor_target_rate {
        cmd.args(["-ac", "1", "-ar", &out_sr.to_string()]);
        "pcm_f32le"
    } else {
        dub_pcm.ffmpeg_codec()
    };
    cmd.args(["-c:a", out_pcm, "-f", "wav"]);
    cmd.arg(out_wav);

    tracing::info!(
        ?method,
        ratio,
        in_sr = info.sample_rate,
        in_ch = info.channels,
        ?anchor_target_rate,
        filter = %filter,
        "adjusting WAV FPS via ffmpeg"
    );

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

    let (progress_rx, progress_thread) = match child.stdout.take() {
        Some(stdout) => {
            let (tx, rx) = std::sync::mpsc::channel::<f32>();
            let handle = std::thread::Builder::new()
                .name("dubsync-ffmpeg-fps-progress".into())
                .spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(std::result::Result::ok) {
                        if let Some(rest) = line.strip_prefix("out_time_us=") {
                            if let Ok(us) = rest.trim().parse::<u64>() {
                                let frac = (us as f64 / 1_000_000.0 / target_dur_s.max(1e-6))
                                    .clamp(0.0, 1.0) as f32;
                                let _ = tx.send(frac);
                            }
                        } else if line.trim() == "progress=end" {
                            let _ = tx.send(1.0);
                        }
                    }
                })
                .ok();
            (Some(rx), handle)
        }
        None => (None, None),
    };

    if let Some(rx) = &progress_rx {
        loop {
            for frac in rx.try_iter() {
                progress(frac);
            }
            match child.try_wait()? {
                Some(_) => break,
                None => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
        for frac in rx.try_iter() {
            progress(frac);
        }
    }

    let status = child.wait()?;
    if let Some(handle) = progress_thread {
        let _ = handle.join();
    }

    if !status.success() {
        let mut stderr_buf = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            use std::io::Read;
            let _ = stderr.read_to_string(&mut stderr_buf);
        }
        return Err(DubsyncError::FfmpegFailed { stderr: stderr_buf });
    }

    progress(1.0);
    Ok(method)
}

/// Batch size (`64 KiB`, multiple of 4) for LE PCM conversion and silence writes.
const PIPE_BATCH_BYTES: usize = 64 * 1024;
const PIPE_BATCH_F32_SAMPLES: usize = PIPE_BATCH_BYTES / 4;
const PIPE_BATCH_S16_SAMPLES: usize = PIPE_BATCH_BYTES / 2;

/// Returns true if `sample_rate` is natively supported by Opus without resampling.
#[inline]
pub fn opus_is_native_sample_rate(sample_rate: u32) -> bool {
    matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
}

/// Clean FFmpeg channel layout token for raw PCM pipe input to `libopus`.
/// Explicitly declaring `5.1` (rather than letting FFmpeg guess `5.1(side)`)
/// guarantees mapping family 1 compatibility with zero `libavfilter` overhead.
fn opus_input_channel_layout(channels: u16) -> Option<&'static str> {
    match channels {
        1 => Some("mono"),
        2 => Some("stereo"),
        3 => Some("3.0"),
        4 => Some("quad"),
        5 => Some("5.0"),
        6 => Some("5.1"),
        7 => Some("6.1"),
        8 => Some("7.1"),
        _ => None,
    }
}

/// Sample format streamed into FFmpeg `pipe:0` by [`PipeAudioEncoder`].
/// `Opus` uses `s16le` so FFmpeg hands `pcm_s16le` directly to `libopus` with
/// half the pipe bandwidth and zero float-conversion / filtergraph overhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipeSampleFormat {
    F32Le,
    S16Le,
}

impl PipeSampleFormat {
    fn for_codec(codec: DubCodec) -> Self {
        match codec {
            DubCodec::Opus => Self::S16Le,
            _ => Self::F32Le,
        }
    }

    fn ffmpeg_format(self) -> &'static str {
        match self {
            Self::F32Le => "f32le",
            Self::S16Le => "s16le",
        }
    }

    fn bytes_per_sample(self) -> u64 {
        match self {
            Self::F32Le => 4,
            Self::S16Le => 2,
        }
    }
}

#[inline]
fn f32_to_i16_le(sample: f32) -> [u8; 2] {
    let v = if sample.is_finite() {
        (sample.clamp(-1.0, 1.0) * 32_767.0_f32).round() as i16
    } else {
        0
    };
    v.to_le_bytes()
}

/// Build the FFmpeg argument list (everything before the output path) for
/// [`PipeAudioEncoder`]. Extracted so unit tests can verify exact zero-filter
/// Opus command arguments directly.
pub(crate) fn build_pipe_encoder_args(
    sample_rate: u32,
    channels: u16,
    codec: DubCodec,
    bitrate_kbps: Option<u32>,
    opus_complexity: u8,
    audio_filter: Option<&str>,
) -> Vec<String> {
    let sample_format = PipeSampleFormat::for_codec(codec);
    let mut args = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-f".to_string(),
        sample_format.ffmpeg_format().to_string(),
        "-ar".to_string(),
        sample_rate.to_string(),
    ];

    if codec == DubCodec::Opus {
        if let Some(layout) = opus_input_channel_layout(channels) {
            args.push("-ch_layout".to_string());
            args.push(layout.to_string());
        } else {
            args.push("-ac".to_string());
            args.push(channels.to_string());
        }
    } else {
        args.push("-ac".to_string());
        args.push(channels.to_string());
    }

    args.extend([
        "-i".to_string(),
        "pipe:0".to_string(),
        "-vn".to_string(),
        "-sn".to_string(),
        "-dn".to_string(),
    ]);

    if let Some(af) = audio_filter {
        if !af.is_empty() {
            args.push("-af".to_string());
            args.push(af.to_string());
        }
    }

    args.push("-c:a".to_string());
    args.push(codec.ffmpeg_name().to_string());

    if let Some(kbps) = bitrate_kbps {
        args.push("-b:a".to_string());
        args.push(format!("{kbps}k"));
    }

    if codec == DubCodec::Opus {
        let complexity = opus_complexity.min(10);
        let mapping_family = if channels <= 2 { "0" } else { "1" };
        args.extend([
            "-vbr".to_string(),
            "on".to_string(),
            "-compression_level".to_string(),
            complexity.to_string(),
            "-frame_duration".to_string(),
            "60".to_string(),
            "-application".to_string(),
            "audio".to_string(),
            "-mapping_family".to_string(),
            mapping_family.to_string(),
        ]);
        if !opus_is_native_sample_rate(sample_rate) {
            args.push("-ar".to_string());
            args.push("48000".to_string());
        }
    }

    args.push("-f".to_string());
    args.push(codec.temp_container_format().to_string());
    args
}

/// Build the FFmpeg argument list (everything before the output path) for a
/// parallel `[6-7/7]` `libopus` chunk worker (`-threads 1`, `-frame_duration 20`,
/// `-f opus`), preserving bitrate, `opus_complexity`, `vbr`, `application`,
/// `mapping_family`, and `-ch_layout` identically to the single-stream encoder.
pub(crate) fn build_opus_chunk_encoder_args(
    sample_rate: u32,
    channels: u16,
    bitrate_kbps: Option<u32>,
    opus_complexity: u8,
) -> Vec<String> {
    let mut args = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-threads".to_string(),
        "1".to_string(),
        "-f".to_string(),
        "s16le".to_string(),
        "-ar".to_string(),
        sample_rate.to_string(),
    ];

    if let Some(layout) = opus_input_channel_layout(channels) {
        args.push("-ch_layout".to_string());
        args.push(layout.to_string());
    } else {
        args.push("-ac".to_string());
        args.push(channels.to_string());
    }

    let complexity = opus_complexity.min(10);
    let mapping_family = if channels <= 2 { "0" } else { "1" };

    args.extend([
        "-i".to_string(),
        "pipe:0".to_string(),
        "-vn".to_string(),
        "-sn".to_string(),
        "-dn".to_string(),
        "-threads".to_string(),
        "1".to_string(),
        "-c:a".to_string(),
        "libopus".to_string(),
    ]);

    if let Some(kbps) = bitrate_kbps {
        args.push("-b:a".to_string());
        args.push(format!("{kbps}k"));
    }

    args.extend([
        "-vbr".to_string(),
        "on".to_string(),
        "-compression_level".to_string(),
        complexity.to_string(),
        "-frame_duration".to_string(),
        "20".to_string(),
        "-application".to_string(),
        "audio".to_string(),
        "-mapping_family".to_string(),
        mapping_family.to_string(),
        "-f".to_string(),
        "opus".to_string(),
    ]);
    args
}

/// Streaming FFmpeg audio encoder fed directly via `pipe:0` (`Stdio::piped()`),
/// eliminating giant temporary WAV/RF64 files on disk for AC3/E-AC3/AAC/FLAC/Opus outputs.
///
/// Drains `stderr` on a dedicated lightweight thread while PCM streams into `stdin`,
/// guaranteeing that the child process can never deadlock on a full pipe buffer on
/// Android/Linux and always surfaces the full FFmpeg diagnostic on failure.
pub struct PipeAudioEncoder {
    child: Option<Child>,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<std::thread::JoinHandle<String>>,
    channels: u64,
    sample_format: PipeSampleFormat,
    byte_buf: Vec<u8>,
}

impl PipeAudioEncoder {
    /// Spawn FFmpeg reading raw interleaved PCM (`s16le` for Opus, `f32le` for
    /// other codecs) from `pipe:0` at `sample_rate` Hz / `channels` channels and
    /// encoding into `out_path` (which should live inside the `$TMPDIR` workspace).
    ///
    /// Optional `audio_filter` injects `-af <filter>` (e.g. `atempo`/`asetrate`/
    /// `rubberband`) directly into the encoder command when requested. When `None`
    /// or empty, no `-af` flag is passed.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        sample_rate: u32,
        channels: u16,
        codec: DubCodec,
        bitrate_kbps: Option<u32>,
        opus_complexity: u8,
        audio_filter: Option<&str>,
        out_path: &Path,
    ) -> Result<Self> {
        let sample_format = PipeSampleFormat::for_codec(codec);
        let args = build_pipe_encoder_args(
            sample_rate,
            channels,
            codec,
            bitrate_kbps,
            opus_complexity,
            audio_filter,
        );

        let mut cmd = crate::binpath::ffmpeg_command();
        cmd.args(&args)
            .arg(out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        tracing::info!(
            codec = codec.ffmpeg_name(),
            pipe_fmt = sample_format.ffmpeg_format(),
            bitrate_kbps = ?bitrate_kbps,
            opus_complexity = if codec == DubCodec::Opus { Some(opus_complexity.min(10)) } else { None },
            sample_rate,
            channels,
            out = %out_path.display(),
            "spawning streaming pipe audio encoder"
        );

        let mut child = cmd.spawn()?;
        let child_stdin = child.stdin.take().ok_or_else(|| DubsyncError::FfmpegFailed {
            stderr: "failed to capture ffmpeg stdin pipe".into(),
        })?;
        try_enlarge_pipe_fd(&child_stdin);
        let stderr_thread = child.stderr.take().map(|mut stderr| {
            std::thread::Builder::new()
                .name("dubsync-ffmpeg-pipe-stderr".into())
                .spawn(move || {
                    let mut buf = String::new();
                    let _ = stderr.read_to_string(&mut buf);
                    buf
                })
                .expect("spawn ffmpeg stderr drain thread")
        });

        Ok(Self {
            child: Some(child),
            stdin: Some(BufWriter::with_capacity(PCM_PIPE_BUF_BYTES, child_stdin)),
            stderr_thread,
            channels: channels as u64,
            sample_format,
            byte_buf: vec![0u8; PIPE_BATCH_BYTES],
        })
    }

    /// Spawn a single-threaded (`-threads 1`) parallel `libopus` (`-frame_duration 20`,
    /// `-f opus`) chunk encoder fed via `s16le` `pipe:0` with a `256 KiB` `BufWriter`
    /// and best-effort `512 KiB` OS pipe buffer.
    pub fn spawn_opus_chunk(
        sample_rate: u32,
        channels: u16,
        bitrate_kbps: Option<u32>,
        opus_complexity: u8,
        out_path: &Path,
    ) -> Result<Self> {
        let args = build_opus_chunk_encoder_args(
            sample_rate,
            channels,
            bitrate_kbps,
            opus_complexity,
        );
        let mut cmd = crate::binpath::ffmpeg_command();
        cmd.args(&args)
            .arg(out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn()?;
        let child_stdin = child.stdin.take().ok_or_else(|| DubsyncError::FfmpegFailed {
            stderr: "failed to capture ffmpeg opus chunk stdin pipe".into(),
        })?;
        try_enlarge_pipe_fd(&child_stdin);
        let stderr_thread = child.stderr.take().map(|mut stderr| {
            std::thread::Builder::new()
                .name("dubsync-opus-chunk-stderr".into())
                .spawn(move || {
                    let mut buf = String::new();
                    let _ = stderr.read_to_string(&mut buf);
                    buf
                })
                .expect("spawn opus chunk stderr drain thread")
        });

        Ok(Self {
            child: Some(child),
            stdin: Some(BufWriter::with_capacity(PCM_PIPE_BUF_BYTES, child_stdin)),
            stderr_thread,
            channels: channels as u64,
            sample_format: PipeSampleFormat::S16Le,
            byte_buf: vec![0u8; PIPE_BATCH_BYTES],
        })
    }

    fn handle_write_error(&mut self, io_err: std::io::Error) -> DubsyncError {
        drop(self.stdin.take());
        let mut stderr_text = String::new();
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            if let Ok(s) = handle.join() {
                stderr_text = s;
            }
        }
        if !stderr_text.trim().is_empty() {
            DubsyncError::FfmpegFailed {
                stderr: stderr_text,
            }
        } else {
            io_err.into()
        }
    }

    fn write_all_checked(&mut self, bytes: &[u8]) -> Result<()> {
        let res = match self.stdin.as_mut() {
            Some(w) => w.write_all(bytes),
            None => {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: "pipe audio encoder stdin already closed".into(),
                });
            }
        };
        if let Err(io_err) = res {
            return Err(self.handle_write_error(io_err));
        }
        Ok(())
    }
}

impl PcmBlockSink for PipeAudioEncoder {
    fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        debug_assert_eq!(bytes.len() % 4, 0);
        match self.sample_format {
            PipeSampleFormat::F32Le => self.write_all_checked(bytes),
            PipeSampleFormat::S16Le => {
                for in_chunk in bytes.chunks(PIPE_BATCH_S16_SAMPLES * 4) {
                    let n_samples = in_chunk.len() / 4;
                    let out_bytes = n_samples * 2;
                    for (dst, src) in self.byte_buf[..out_bytes]
                        .chunks_exact_mut(2)
                        .zip(in_chunk.chunks_exact(4))
                    {
                        let s = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                        dst.copy_from_slice(&f32_to_i16_le(s));
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..out_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "pipe audio encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
                Ok(())
            }
        }
    }

    fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        debug_assert_eq!(bytes.len() % 2, 0);
        match self.sample_format {
            // Direct zero-conversion passthrough for `libopus` (`-f s16le`):
            // raw 256 KiB slices go straight from donor WAV to FFmpeg stdin.
            PipeSampleFormat::S16Le => self.write_all_checked(bytes),
            PipeSampleFormat::F32Le => {
                const INV_I16: f32 = 1.0 / 32_768.0;
                for in_chunk in bytes.chunks(PIPE_BATCH_F32_SAMPLES * 2) {
                    let n_samples = in_chunk.len() / 2;
                    let out_bytes = n_samples * 4;
                    for (dst, src) in self.byte_buf[..out_bytes]
                        .chunks_exact_mut(4)
                        .zip(in_chunk.chunks_exact(2))
                    {
                        let s = i16::from_le_bytes([src[0], src[1]]) as f32 * INV_I16;
                        dst.copy_from_slice(&s.to_le_bytes());
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..out_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "pipe audio encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
                Ok(())
            }
        }
    }

    fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
        match self.sample_format {
            PipeSampleFormat::F32Le => {
                for chunk in samples.chunks(PIPE_BATCH_F32_SAMPLES) {
                    let n_bytes = chunk.len() * 4;
                    for (dst, &s) in self.byte_buf[..n_bytes]
                        .chunks_exact_mut(4)
                        .zip(chunk.iter())
                    {
                        dst.copy_from_slice(&s.to_le_bytes());
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..n_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "pipe audio encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
            }
            PipeSampleFormat::S16Le => {
                for chunk in samples.chunks(PIPE_BATCH_S16_SAMPLES) {
                    let n_bytes = chunk.len() * 2;
                    for (dst, &s) in self.byte_buf[..n_bytes]
                        .chunks_exact_mut(2)
                        .zip(chunk.iter())
                    {
                        dst.copy_from_slice(&f32_to_i16_le(s));
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..n_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "pipe audio encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
            }
        }
        Ok(())
    }

    fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
        static ZEROS: [u8; PIPE_BATCH_BYTES] = [0u8; PIPE_BATCH_BYTES];
        let mut remaining_bytes = (frame_count as u64)
            .saturating_mul(self.channels)
            .saturating_mul(self.sample_format.bytes_per_sample());
        while remaining_bytes > 0 {
            let chunk = (ZEROS.len() as u64).min(remaining_bytes) as usize;
            self.write_all_checked(&ZEROS[..chunk])?;
            remaining_bytes -= chunk as u64;
        }
        Ok(())
    }

    fn finalize(mut self) -> Result<()> {
        let flush_res = if let Some(mut w) = self.stdin.take() {
            let r = w.flush();
            drop(w);
            r
        } else {
            Ok(())
        };

        let status = match self.child.take() {
            Some(mut child) => child.wait()?,
            None => {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: "pipe audio encoder child already waited".into(),
                });
            }
        };
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        if !status.success() {
            return Err(DubsyncError::FfmpegFailed {
                stderr: if stderr_text.trim().is_empty() {
                    format!("ffmpeg pipe encoder exited with status {status}")
                } else {
                    stderr_text
                },
            });
        }
        flush_res?;
        Ok(())
    }
}

impl Drop for PipeAudioEncoder {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Bounded `-thread_queue_size` used by the single-pass fused `[6-7/7]` muxer
/// so video packets from the master MKV never accumulate unboundedly in RAM
/// while `libopus` / audio encoding runs in lockstep.
pub const FUSED_MUX_THREAD_QUEUE_SIZE: u32 = 64;

/// Bounded `-max_interleave_delta` (2 s in microseconds) for the single-pass
/// fused `[6-7/7]` muxer to prevent video packet buffering spikes in RAM.
pub const FUSED_MUX_MAX_INTERLEAVE_DELTA_US: u64 = 2_000_000;

/// Configuration for the single-pass fused `[6-7/7]` splice + encode + MKV muxer.
#[derive(Debug, Clone)]
pub struct FusedMuxConfig {
    pub master_file: PathBuf,
    pub master_anchor_track: Option<u32>,
    pub master_anchor_lang: Option<String>,
    pub donor_index: u32,
    pub dub_language: Option<String>,
    pub dub_title: Option<String>,
    pub output_file: PathBuf,
    pub dub_codec: DubCodec,
    pub bitrate_kbps: Option<u32>,
    pub opus_complexity: u8,
    pub audio_filter: Option<String>,
    pub keep_master_subs: bool,
    /// Pre-probed master subtitle stream count (avoids redundant `ffprobe` call
    /// inside `remux_fused_preencoded_dub` / `PipeFusedMuxEncoder::spawn`).
    pub master_sub_count: Option<usize>,
    /// Pre-probed master interleaving verdict (`Some(true)` -> single `-sn -i master`
    /// pass; `Some(false)` -> decoupled 2-input master; `None` -> auto-probe at spawn).
    pub master_well_interleaved: Option<bool>,
    /// Optional decoupled Matroska subtitle cache (`master_subs.mks`) extracted
    /// in `[2/7]` with zero extra master I/O. When present, Input 0 passes `-sn`
    /// and master subtitles are mapped from this dedicated input so sparse
    /// subtitle gaps never skew video/Opus interleaving.
    pub master_subs_mks: Option<PathBuf>,
    pub donor_synced_subs: Vec<DonorSyncedSub>,
}

/// Build the FFmpeg argument vector for single-pass fused `[6-7/7]` encoding +
/// final MKV remux. Preserves the exact stream mapping, codecs, titles,
/// languages, dispositions, chapters, metadata, and attachments of
/// [`build_remux_args`] while keeping muxer RAM strictly bounded.
pub(crate) fn build_fused_mux_args(
    cfg: &FusedMuxConfig,
    sample_rate: u32,
    channels: u16,
    master_sub_count: usize,
    output_target: &Path,
    tq: ThreadQueueSupport,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    let output_format = final_mux_container_format(output_target);
    let is_matroska = output_format.is_some_and(|fmt| fmt.eq_ignore_ascii_case("matroska"));
    let sample_format = PipeSampleFormat::for_codec(cfg.dub_codec);
    let tq_str = FUSED_MUX_THREAD_QUEUE_SIZE.to_string();
    let tq_opt = tq.input.then_some(tq_str.as_str());
    let decoupled_master_subs = if cfg.keep_master_subs && master_sub_count > 0 {
        cfg.master_subs_mks.as_deref()
    } else {
        None
    };

    for a in ["-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }

    // Master input(s): single `-sn -i <master_file>` when probed well-interleaved
    // (`|pts_v - pts_a| <= 5 s`), else decoupled video (Input 0) + audio (Input 1).
    let master_audio_input_idx = push_master_video_and_audio_inputs(
        &mut args,
        &cfg.master_file,
        cfg.master_anchor_track.is_some(),
        cfg.master_well_interleaved == Some(true),
        tq_opt,
        tq_opt,
    );
    let dub_input_idx = 1 + usize::from(master_audio_input_idx == Some(1));

    // Synchronized raw interleaved PCM arriving via pipe:0.
    if let Some(q) = tq_opt {
        push(&mut args, "-thread_queue_size");
        push(&mut args, q);
    }
    push(&mut args, "-f");
    push(&mut args, sample_format.ffmpeg_format());
    push(&mut args, "-ar");
    push(&mut args, &sample_rate.to_string());
    if cfg.dub_codec == DubCodec::Opus {
        if let Some(layout) = opus_input_channel_layout(channels) {
            push(&mut args, "-ch_layout");
            push(&mut args, layout);
        } else {
            push(&mut args, "-ac");
            push(&mut args, &channels.to_string());
        }
    } else {
        push(&mut args, "-ac");
        push(&mut args, &channels.to_string());
    }
    push(&mut args, "-i");
    push(&mut args, "pipe:0");

    let mut next_input_idx = dub_input_idx + 1;

    // Dedicated master subtitles input (`.mks` preferred, else decoupled
    // `-vn -an -dn -i <master_file>`), without probesize/analyzeduration caps.
    let master_subs_input_idx = push_master_subs_input(
        &mut args,
        &cfg.master_file,
        cfg.keep_master_subs,
        master_sub_count,
        decoupled_master_subs,
        tq_opt,
        &mut next_input_idx,
    );

    // Shifted donor subtitles (SRT).
    let donor_subs_first_input = next_input_idx;
    for sub in &cfg.donor_synced_subs {
        push(&mut args, "-i");
        args.push(sub.srt_path.as_os_str().to_os_string());
    }

    // Stream layout: master video, optional master anchor, synced dub,
    // master subtitles, donor synced subtitles, attachments (MKV), metadata, chapters.
    push(&mut args, "-map");
    push(&mut args, "0:v");
    let master_anchor_present = cfg.master_anchor_track.is_some();
    if let (Some(audio_in), Some(t)) = (master_audio_input_idx, cfg.master_anchor_track) {
        push(&mut args, "-map");
        push(&mut args, &format!("{audio_in}:{t}"));
    }
    push(&mut args, "-map");
    push(&mut args, &format!("{dub_input_idx}:a"));
    if let Some(subs_in) = master_subs_input_idx {
        push(&mut args, "-map");
        push(&mut args, &format!("{subs_in}:s"));
    }
    for i in 0..cfg.donor_synced_subs.len() {
        push(&mut args, "-map");
        push(&mut args, &format!("{}:0", donor_subs_first_input + i));
    }
    if is_matroska {
        push(&mut args, "-map");
        push(&mut args, "0:t?");
    }
    push(&mut args, "-map_metadata");
    push(&mut args, "0");
    push(&mut args, "-map_chapters");
    push(&mut args, "0");

    // Codecs.
    push(&mut args, "-c:v");
    push(&mut args, "copy");
    let synced_idx = if master_anchor_present {
        push(&mut args, "-c:a:0");
        push(&mut args, "copy");
        1usize
    } else {
        0usize
    };

    if let Some(af) = cfg.audio_filter.as_deref() {
        if !af.is_empty() {
            push(&mut args, &format!("-filter:a:{synced_idx}"));
            push(&mut args, af);
        }
    }

    push(&mut args, &format!("-c:a:{synced_idx}"));
    push(&mut args, cfg.dub_codec.ffmpeg_name());
    if let Some(kbps) = cfg.bitrate_kbps {
        push(&mut args, &format!("-b:a:{synced_idx}"));
        push(&mut args, &format!("{kbps}k"));
    }
    if cfg.dub_codec == DubCodec::Opus {
        let complexity = cfg.opus_complexity.min(10).to_string();
        let mapping_family = if channels <= 2 { "0" } else { "1" };
        push(&mut args, &format!("-vbr:a:{synced_idx}"));
        push(&mut args, "on");
        push(&mut args, &format!("-compression_level:a:{synced_idx}"));
        push(&mut args, &complexity);
        push(&mut args, &format!("-frame_duration:a:{synced_idx}"));
        push(&mut args, "60");
        push(&mut args, &format!("-application:a:{synced_idx}"));
        push(&mut args, "audio");
        push(&mut args, &format!("-mapping_family:a:{synced_idx}"));
        push(&mut args, mapping_family);
        if !opus_is_native_sample_rate(sample_rate) {
            push(&mut args, &format!("-ar:a:{synced_idx}"));
            push(&mut args, "48000");
        }
    }

    let total_subs = master_sub_count + cfg.donor_synced_subs.len();
    for n in 0..total_subs {
        push(&mut args, &format!("-c:s:{n}"));
        push(&mut args, "copy");
    }
    if is_matroska {
        push(&mut args, "-c:t");
        push(&mut args, "copy");
    }

    // Metadata & dispositions (bit-exact parity with build_remux_args).
    if master_anchor_present {
        if let Some(lang) = cfg.master_anchor_lang.as_deref() {
            push(&mut args, "-metadata:s:a:0");
            push(&mut args, &format!("language={lang}"));
        }
        push(&mut args, "-disposition:a:0");
        push(&mut args, "default");
    }

    if let Some(lang) = cfg.dub_language.as_deref() {
        push(&mut args, &format!("-metadata:s:a:{synced_idx}"));
        push(&mut args, &format!("language={lang}"));
    }
    let title = cfg
        .dub_title
        .clone()
        .unwrap_or_else(|| format!("dubsync (track #{})", cfg.donor_index));
    push(&mut args, &format!("-metadata:s:a:{synced_idx}"));
    push(&mut args, &format!("title={title}"));
    let dub_disposition = if !master_anchor_present {
        "default"
    } else {
        "0"
    };
    push(&mut args, &format!("-disposition:a:{synced_idx}"));
    push(&mut args, dub_disposition);

    for (i, sub) in cfg.donor_synced_subs.iter().enumerate() {
        let n = master_sub_count + i;
        if let Some(lang) = &sub.language {
            push(&mut args, &format!("-metadata:s:s:{n}"));
            push(&mut args, &format!("language={lang}"));
        }
        if let Some(title) = &sub.title {
            push(&mut args, &format!("-metadata:s:s:{n}"));
            push(&mut args, &format!("title={title}"));
        }
        let mut flags: Vec<&str> = Vec::new();
        if sub.forced {
            flags.push("forced");
        }
        if sub.default {
            flags.push("default");
        }
        let disposition = if flags.is_empty() {
            "0".to_string()
        } else {
            flags.join("+")
        };
        push(&mut args, &format!("-disposition:s:{n}"));
        push(&mut args, &disposition);
    }

    // Strict muxer RAM controls: bound interleave queue and output thread queue.
    push(&mut args, "-max_interleave_delta");
    push(&mut args, &FUSED_MUX_MAX_INTERLEAVE_DELTA_US.to_string());
    if tq.output {
        push(&mut args, "-thread_queue_size");
        push(&mut args, &tq_str);
    }

    push_final_mux_output_args(&mut args, output_target, output_format);
    args
}

/// Single-pass fused `[6-7/7]` FFmpeg encoder + MKV muxer implementing
/// [`PcmBlockSink`]. Streams synchronized raw PCM via `pipe:0` while copying
/// master video, original audio, subtitles, chapters, and attachments straight
/// into a `.part.mkv` staging file committed atomically on exit 0.
pub struct PipeFusedMuxEncoder {
    child: Option<Child>,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<std::thread::JoinHandle<String>>,
    staging: Option<StagingFileGuard>,
    output_file: PathBuf,
    channels: u64,
    sample_format: PipeSampleFormat,
    byte_buf: Vec<u8>,
}

impl PipeFusedMuxEncoder {
    /// Spawn a single-pass fused FFmpeg process encoding `pipe:0` PCM directly
    /// into the final MKV alongside the stream-copied master streams.
    pub fn spawn(cfg: &FusedMuxConfig, sample_rate: u32, channels: u16) -> Result<Self> {
        if let Some(parent) = cfg.output_file.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let master_sub_count = if cfg.keep_master_subs {
            match cfg.master_sub_count {
                Some(n) => n,
                None => crate::ffprobe::list_subtitle_streams(&cfg.master_file)?.len(),
            }
        } else {
            0
        };
        let mut effective_cfg = cfg.clone();
        if effective_cfg.master_well_interleaved.is_none() {
            effective_cfg.master_well_interleaved = Some(
                cfg.master_anchor_track
                    .is_some_and(|t| probe_master_well_interleaved(&cfg.master_file, t, None)),
            );
        }
        effective_cfg.master_subs_mks = validate_runtime_master_subs_mks(
            cfg.keep_master_subs,
            master_sub_count,
            cfg.master_subs_mks.as_deref(),
        )
        .map(Path::to_path_buf);
        let staging = StagingFileGuard::new(remux_staging_path(&cfg.output_file));
        let tq = thread_queue_support();
        let sample_format = PipeSampleFormat::for_codec(cfg.dub_codec);
        let args = build_fused_mux_args(
            &effective_cfg,
            sample_rate,
            channels,
            master_sub_count,
            staging.path(),
            tq,
        );

        let mut cmd = crate::binpath::ffmpeg_command();
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        tracing::info!(
            codec = cfg.dub_codec.ffmpeg_name(),
            pipe_fmt = sample_format.ffmpeg_format(),
            bitrate_kbps = ?cfg.bitrate_kbps,
            opus_complexity = if cfg.dub_codec == DubCodec::Opus { Some(cfg.opus_complexity.min(10)) } else { None },
            sample_rate,
            channels,
            out = %cfg.output_file.display(),
            "spawning single-pass fused [6-7/7] encoder + MKV muxer"
        );

        let mut child = cmd.spawn()?;
        let child_stdin = child.stdin.take().ok_or_else(|| DubsyncError::FfmpegFailed {
            stderr: "failed to capture ffmpeg fused-mux stdin pipe".into(),
        })?;
        try_enlarge_pipe_fd(&child_stdin);
        let stderr_thread = child.stderr.take().map(|mut stderr| {
            std::thread::Builder::new()
                .name("dubsync-ffmpeg-fused-stderr".into())
                .spawn(move || {
                    let mut buf = String::new();
                    let _ = stderr.read_to_string(&mut buf);
                    buf
                })
                .expect("spawn ffmpeg fused-mux stderr drain thread")
        });

        Ok(Self {
            child: Some(child),
            stdin: Some(BufWriter::with_capacity(PCM_PIPE_BUF_BYTES, child_stdin)),
            stderr_thread,
            staging: Some(staging),
            output_file: cfg.output_file.clone(),
            channels: channels as u64,
            sample_format,
            byte_buf: vec![0u8; PIPE_BATCH_BYTES],
        })
    }

    fn handle_write_error(&mut self, io_err: std::io::Error) -> DubsyncError {
        drop(self.stdin.take());
        let mut stderr_text = String::new();
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            if let Ok(s) = handle.join() {
                stderr_text = s;
            }
        }
        // Remove partial staging file immediately now that child has exited.
        drop(self.staging.take());
        if !stderr_text.trim().is_empty() {
            DubsyncError::FfmpegFailed {
                stderr: stderr_text,
            }
        } else {
            io_err.into()
        }
    }

    fn write_all_checked(&mut self, bytes: &[u8]) -> Result<()> {
        let res = match self.stdin.as_mut() {
            Some(w) => w.write_all(bytes),
            None => {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: "fused mux encoder stdin already closed".into(),
                });
            }
        };
        if let Err(io_err) = res {
            return Err(self.handle_write_error(io_err));
        }
        Ok(())
    }
}

impl PcmBlockSink for PipeFusedMuxEncoder {
    fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        debug_assert_eq!(bytes.len() % 4, 0);
        match self.sample_format {
            PipeSampleFormat::F32Le => self.write_all_checked(bytes),
            PipeSampleFormat::S16Le => {
                for in_chunk in bytes.chunks(PIPE_BATCH_S16_SAMPLES * 4) {
                    let n_samples = in_chunk.len() / 4;
                    let out_bytes = n_samples * 2;
                    for (dst, src) in self.byte_buf[..out_bytes]
                        .chunks_exact_mut(2)
                        .zip(in_chunk.chunks_exact(4))
                    {
                        let s = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                        dst.copy_from_slice(&f32_to_i16_le(s));
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..out_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "fused mux encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
                Ok(())
            }
        }
    }

    fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        debug_assert_eq!(bytes.len() % 2, 0);
        match self.sample_format {
            PipeSampleFormat::S16Le => self.write_all_checked(bytes),
            PipeSampleFormat::F32Le => {
                const INV_I16: f32 = 1.0 / 32_768.0;
                for in_chunk in bytes.chunks(PIPE_BATCH_F32_SAMPLES * 2) {
                    let n_samples = in_chunk.len() / 2;
                    let out_bytes = n_samples * 4;
                    for (dst, src) in self.byte_buf[..out_bytes]
                        .chunks_exact_mut(4)
                        .zip(in_chunk.chunks_exact(2))
                    {
                        let s = i16::from_le_bytes([src[0], src[1]]) as f32 * INV_I16;
                        dst.copy_from_slice(&s.to_le_bytes());
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..out_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "fused mux encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
                Ok(())
            }
        }
    }

    fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
        match self.sample_format {
            PipeSampleFormat::F32Le => {
                for chunk in samples.chunks(PIPE_BATCH_F32_SAMPLES) {
                    let n_bytes = chunk.len() * 4;
                    for (dst, &s) in self.byte_buf[..n_bytes]
                        .chunks_exact_mut(4)
                        .zip(chunk.iter())
                    {
                        dst.copy_from_slice(&s.to_le_bytes());
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..n_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "fused mux encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
            }
            PipeSampleFormat::S16Le => {
                for chunk in samples.chunks(PIPE_BATCH_S16_SAMPLES) {
                    let n_bytes = chunk.len() * 2;
                    for (dst, &s) in self.byte_buf[..n_bytes]
                        .chunks_exact_mut(2)
                        .zip(chunk.iter())
                    {
                        dst.copy_from_slice(&f32_to_i16_le(s));
                    }
                    let res = match self.stdin.as_mut() {
                        Some(w) => w.write_all(&self.byte_buf[..n_bytes]),
                        None => {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: "fused mux encoder stdin already closed".into(),
                            });
                        }
                    };
                    if let Err(io_err) = res {
                        return Err(self.handle_write_error(io_err));
                    }
                }
            }
        }
        Ok(())
    }

    fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
        static ZEROS: [u8; PIPE_BATCH_BYTES] = [0u8; PIPE_BATCH_BYTES];
        let mut remaining_bytes = (frame_count as u64)
            .saturating_mul(self.channels)
            .saturating_mul(self.sample_format.bytes_per_sample());
        while remaining_bytes > 0 {
            let chunk = (ZEROS.len() as u64).min(remaining_bytes) as usize;
            self.write_all_checked(&ZEROS[..chunk])?;
            remaining_bytes -= chunk as u64;
        }
        Ok(())
    }

    fn finalize(mut self) -> Result<()> {
        let flush_res = if let Some(mut w) = self.stdin.take() {
            let r = w.flush();
            drop(w);
            r
        } else {
            Ok(())
        };

        let status = match self.child.take() {
            Some(mut child) => child.wait()?,
            None => {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: "fused mux encoder child already waited".into(),
                });
            }
        };
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        if !status.success() {
            drop(self.staging.take());
            return Err(DubsyncError::FfmpegFailed {
                stderr: if stderr_text.trim().is_empty() {
                    format!("ffmpeg fused mux exited with status {status}")
                } else {
                    stderr_text
                },
            });
        }
        if let Err(e) = flush_res {
            drop(self.staging.take());
            return Err(e.into());
        }
        if let Some(staging) = self.staging.take() {
            staging.commit(&self.output_file)?;
        }
        Ok(())
    }
}

impl Drop for PipeFusedMuxEncoder {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
        // Remove partial `.part.mkv` AFTER FFmpeg has exited.
        drop(self.staging.take());
    }
}

/// Build the FFmpeg argument vector for final `[6-7/7]` Matroska remux combining
/// master streams (`-c copy`) with a pre-encoded/stitched dub audio file (`-c:a copy`),
/// keeping all Matroska fast-seek flags, `-max_interleave_delta 2000000`, metadata,
/// dispositions, and `-progress pipe:1`.
pub(crate) fn build_fused_preencoded_remux_args(
    cfg: &FusedMuxConfig,
    stitched_dub_path: &Path,
    total_duration_s: Option<f64>,
    master_sub_count: usize,
    output_target: &Path,
    tq: ThreadQueueSupport,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    let output_format = final_mux_container_format(output_target);
    let is_matroska = output_format.is_some_and(|fmt| fmt.eq_ignore_ascii_case("matroska"));
    let decoupled_master_subs = if cfg.keep_master_subs && master_sub_count > 0 {
        cfg.master_subs_mks.as_deref()
    } else {
        None
    };

    for a in ["-nostdin", "-hide_banner", "-loglevel", "error", "-y"] {
        push(&mut args, a);
    }
    if total_duration_s.is_some() {
        push(&mut args, "-progress");
        push(&mut args, "pipe:1");
    }

    // Master input(s): single `-sn -i <master_file>` when probed well-interleaved
    // (`|pts_v - pts_a| <= 5 s`), else decoupled video (Input 0) + audio (Input 1).
    let master_audio_input_idx = push_master_video_and_audio_inputs(
        &mut args,
        &cfg.master_file,
        cfg.master_anchor_track.is_some(),
        cfg.master_well_interleaved == Some(true),
        tq.input.then_some("4096"),
        tq.input.then_some("1024"),
    );
    let dub_input_idx = 1 + usize::from(master_audio_input_idx == Some(1));

    push(&mut args, "-probesize");
    push(&mut args, "256k");
    push(&mut args, "-analyzeduration");
    push(&mut args, "500000");
    if tq.input {
        push(&mut args, "-thread_queue_size");
        push(&mut args, "1024");
    }
    push(&mut args, "-i");
    args.push(stitched_dub_path.as_os_str().to_os_string());

    let mut next_input_idx = dub_input_idx + 1;

    // Dedicated master subtitles input (`.mks` preferred, else decoupled
    // `-vn -an -dn -i <master_file>`), without probesize/analyzeduration caps.
    let master_subs_input_idx = push_master_subs_input(
        &mut args,
        &cfg.master_file,
        cfg.keep_master_subs,
        master_sub_count,
        decoupled_master_subs,
        tq.input.then_some("1024"),
        &mut next_input_idx,
    );

    let donor_subs_first_input = next_input_idx;
    for sub in &cfg.donor_synced_subs {
        push(&mut args, "-i");
        args.push(sub.srt_path.as_os_str().to_os_string());
    }

    push(&mut args, "-map");
    push(&mut args, "0:v");
    let master_anchor_present = cfg.master_anchor_track.is_some();
    if let (Some(audio_in), Some(t)) = (master_audio_input_idx, cfg.master_anchor_track) {
        push(&mut args, "-map");
        push(&mut args, &format!("{audio_in}:{t}"));
    }
    push(&mut args, "-map");
    push(&mut args, &format!("{dub_input_idx}:a"));
    if let Some(subs_in) = master_subs_input_idx {
        push(&mut args, "-map");
        push(&mut args, &format!("{subs_in}:s"));
    }
    for i in 0..cfg.donor_synced_subs.len() {
        push(&mut args, "-map");
        push(&mut args, &format!("{}:0", donor_subs_first_input + i));
    }
    if is_matroska {
        push(&mut args, "-map");
        push(&mut args, "0:t?");
    }
    push(&mut args, "-map_metadata");
    push(&mut args, "0");
    push(&mut args, "-map_chapters");
    push(&mut args, "0");

    push(&mut args, "-c:v");
    push(&mut args, "copy");
    let synced_idx = if master_anchor_present {
        push(&mut args, "-c:a:0");
        push(&mut args, "copy");
        1usize
    } else {
        0usize
    };
    push(&mut args, &format!("-c:a:{synced_idx}"));
    push(&mut args, "copy");

    let total_subs = master_sub_count + cfg.donor_synced_subs.len();
    for n in 0..total_subs {
        push(&mut args, &format!("-c:s:{n}"));
        push(&mut args, "copy");
    }
    if is_matroska {
        push(&mut args, "-c:t");
        push(&mut args, "copy");
    }

    if master_anchor_present {
        if let Some(lang) = cfg.master_anchor_lang.as_deref() {
            push(&mut args, "-metadata:s:a:0");
            push(&mut args, &format!("language={lang}"));
        }
        push(&mut args, "-disposition:a:0");
        push(&mut args, "default");
    }

    if let Some(lang) = cfg.dub_language.as_deref() {
        push(&mut args, &format!("-metadata:s:a:{synced_idx}"));
        push(&mut args, &format!("language={lang}"));
    }
    let title = cfg
        .dub_title
        .clone()
        .unwrap_or_else(|| format!("dubsync (track #{})", cfg.donor_index));
    push(&mut args, &format!("-metadata:s:a:{synced_idx}"));
    push(&mut args, &format!("title={title}"));
    let dub_disposition = if !master_anchor_present {
        "default"
    } else {
        "0"
    };
    push(&mut args, &format!("-disposition:a:{synced_idx}"));
    push(&mut args, dub_disposition);

    for (i, sub) in cfg.donor_synced_subs.iter().enumerate() {
        let n = master_sub_count + i;
        if let Some(lang) = &sub.language {
            push(&mut args, &format!("-metadata:s:s:{n}"));
            push(&mut args, &format!("language={lang}"));
        }
        if let Some(title) = &sub.title {
            push(&mut args, &format!("-metadata:s:s:{n}"));
            push(&mut args, &format!("title={title}"));
        }
        let mut flags: Vec<&str> = Vec::new();
        if sub.forced {
            flags.push("forced");
        }
        if sub.default {
            flags.push("default");
        }
        let disposition = if flags.is_empty() {
            "0".to_string()
        } else {
            flags.join("+")
        };
        push(&mut args, &format!("-disposition:s:{n}"));
        push(&mut args, &disposition);
    }

    push(&mut args, "-max_interleave_delta");
    push(&mut args, &FUSED_MUX_MAX_INTERLEAVE_DELTA_US.to_string());
    if tq.output {
        push(&mut args, "-thread_queue_size");
        push(&mut args, "4096");
    }

    push_final_mux_output_args(&mut args, output_target, output_format);
    args
}

/// Final Matroska stream-copy remux for the parallel block-wise Opus `[6-7/7]`
/// path: copies master streams + `stitched_dub_path` (`-c:a copy`) into an atomic
/// `.part.mkv` staging file while forwarding `-progress pipe:1` fractions `[0..1]`.
pub fn remux_fused_preencoded_dub(
    cfg: &FusedMuxConfig,
    stitched_dub_path: &Path,
    total_duration_s: Option<f64>,
    progress: &(dyn Fn(f32) + Sync),
) -> Result<()> {
    if let Some(parent) = cfg.output_file.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let master_sub_count = if cfg.keep_master_subs {
        match cfg.master_sub_count {
            Some(n) => n,
            None => crate::ffprobe::list_subtitle_streams(&cfg.master_file)?.len(),
        }
    } else {
        0
    };
    let mut effective_cfg = cfg.clone();
    if effective_cfg.master_well_interleaved.is_none() {
        effective_cfg.master_well_interleaved = Some(cfg.master_anchor_track.is_some_and(|t| {
            probe_master_well_interleaved(&cfg.master_file, t, total_duration_s)
        }));
    }
    effective_cfg.master_subs_mks = validate_runtime_master_subs_mks(
        cfg.keep_master_subs,
        master_sub_count,
        cfg.master_subs_mks.as_deref(),
    )
    .map(Path::to_path_buf);

    let staging = StagingFileGuard::new(remux_staging_path(&cfg.output_file));
    let tq = thread_queue_support();
    let args = build_fused_preencoded_remux_args(
        &effective_cfg,
        stitched_dub_path,
        total_duration_s,
        master_sub_count,
        staging.path(),
        tq,
    );

    let mut cmd = crate::binpath::ffmpeg_command();
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    tracing::info!(
        stitched = %stitched_dub_path.display(),
        out = %cfg.output_file.display(),
        "remuxing stitched Opus into final MKV (-c copy)"
    );
    let mut child = cmd.spawn()?;

    let stderr_thread = child.stderr.take().and_then(|mut stderr| {
        std::thread::Builder::new()
            .name("dubsync-opus-remux-stderr".into())
            .spawn(move || {
                let mut buf = String::new();
                let _ = stderr.read_to_string(&mut buf);
                buf
            })
            .ok()
    });

    let (progress_rx, progress_thread) = match (child.stdout.take(), total_duration_s) {
        (Some(stdout), Some(total)) if total > 0.0 => {
            let (tx, rx) = std::sync::mpsc::channel::<f32>();
            let handle = std::thread::Builder::new()
                .name("dubsync-opus-remux-progress".into())
                .spawn(move || {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().map_while(std::result::Result::ok) {
                        if let Some(rest) = line.strip_prefix("out_time_us=") {
                            if let Ok(us) = rest.trim().parse::<u64>() {
                                let frac = (us as f64 / 1_000_000.0 / total).clamp(0.0, 1.0) as f32;
                                let _ = tx.send(frac);
                            }
                        } else if line.trim() == "progress=end" {
                            let _ = tx.send(1.0);
                        }
                    }
                })
                .ok();
            (Some(rx), handle)
        }
        (Some(mut stdout), _) => {
            let handle = std::thread::Builder::new()
                .name("dubsync-opus-remux-stdout".into())
                .spawn(move || {
                    let mut sink = [0u8; 4096];
                    while let Ok(n) = stdout.read(&mut sink) {
                        if n == 0 {
                            break;
                        }
                    }
                })
                .ok();
            (None, handle)
        }
        _ => (None, None),
    };

    if let Some(rx) = &progress_rx {
        loop {
            for frac in rx.try_iter() {
                progress(frac);
            }
            match child.try_wait()? {
                Some(_) => break,
                None => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
        for frac in rx.try_iter() {
            progress(frac);
        }
    }

    let status = child.wait()?;
    if let Some(handle) = progress_thread {
        let _ = handle.join();
    }
    let stderr_buf = stderr_thread
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: if stderr_buf.trim().is_empty() {
                format!("ffmpeg parallel-opus remux exited with status {status}")
            } else {
                stderr_buf
            },
        });
    }

    staging.commit(&cfg.output_file)?;
    progress(1.0);
    Ok(())
}

/// Chunk size (256 KiB) used when streaming initial Master recap `s16le` audio
/// directly from FFmpeg `pipe:1` into the output `PcmBlockSink`.
pub const MASTER_RECAP_PIPE_BUF_BYTES: usize = PCM_PIPE_BUF_BYTES;

/// Build the FFmpeg argument vector to stream an exact `[start_s, start_s + duration_s]`
/// window of `master_anchor_track` as interleaved `s16le` matching the target dub's
/// sample rate and channel count, with clipping-safe channel rematrixing (`rematrix_maxval=1.0`).
/// Balanced ITU-R BS.775 dialogue-preserving downmix filter used when
/// streaming a surround Master (`>= 6` channels, e.g. 5.1 / 5.1(side) / 7.1)
/// into a stereo (`2.0`) dubbed track. Preserves Center dialogue at exact ITU
/// `0.707` weight into both L and R while attenuating surrounds (`0.35`) and
/// dropping LFE rumble, with zero lookahead latency.
pub(crate) const MASTER_51_TO_20_DOWNMIX_FILTER: &str =
    "pan=stereo|FL=0.707*FL+0.707*FC+0.35*BL+0.35*SL|FR=0.707*FR+0.707*FC+0.35*BR+0.35*SR";

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_master_recap_pipe_args_with_layout(
    master_file: &Path,
    master_anchor_track: u32,
    start_s: f64,
    duration_s: f64,
    sample_rate: u32,
    channels: u16,
    threads: Option<u32>,
    master_channels: Option<u32>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::with_capacity(28);
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    if start_s > 10.0 {
        // Hybrid fast+accurate seek for mid-episode scenes and post-EOF tails:
        // seeks instantly near keyframe (`start_s - 5.0 s`), then decodes 5.0 s
        // of warm-up with output-side `-ss` for sample-exact alignment.
        let fast_ss = (start_s - 5.0).max(0.0);
        let fine_ss = start_s - fast_ss;
        push(&mut args, "-ss");
        push(&mut args, &format!("{fast_ss:.6}"));
        push(&mut args, "-i");
        args.push(master_file.as_os_str().to_os_string());
        push(&mut args, "-map");
        push(&mut args, &format!("0:{master_anchor_track}"));
        for a in ["-vn", "-sn", "-dn"] {
            push(&mut args, a);
        }
        push(&mut args, "-ss");
        push(&mut args, &format!("{fine_ss:.6}"));
    } else {
        push(&mut args, "-i");
        args.push(master_file.as_os_str().to_os_string());
        push(&mut args, "-map");
        push(&mut args, &format!("0:{master_anchor_track}"));
        for a in ["-vn", "-sn", "-dn"] {
            push(&mut args, a);
        }
        if start_s > 1e-6 {
            // Output-side accurate seek for short opening cold-opens (<= 10 s):
            // guarantees sample-accurate alignment without MKV keyframe snapping.
            push(&mut args, "-ss");
            push(&mut args, &format!("{start_s:.6}"));
        }
    }
    // Slight +50 ms pad ensures codec packet boundaries never truncate the last
    // few frames; the Rust streaming consumer caps output to the exact frame count.
    let padded_dur_s = (duration_s + 0.05).max(0.05);
    push(&mut args, "-t");
    push(&mut args, &format!("{padded_dur_s:.6}"));
    let af = if channels == 2 && master_channels.is_some_and(|mc| mc >= 6) {
        MASTER_51_TO_20_DOWNMIX_FILTER
    } else {
        "aresample=rematrix_maxval=1.0"
    };
    push(&mut args, "-af");
    push(&mut args, af);
    push(&mut args, "-ac");
    push(&mut args, &channels.to_string());
    push(&mut args, "-ar");
    push(&mut args, &sample_rate.to_string());
    push(&mut args, "-f");
    push(&mut args, "s16le");
    push(&mut args, "pipe:1");
    args
}

/// Build the FFmpeg argument vector for lightweight audio-only M&E inter-track
/// probing (`probe_dub_to_anchor_offset`). Places `-vn -sn -dn` strictly BEFORE
/// `-ss` and `-i` so the demuxer seeks directly on audio packets without chasing
/// video keyframes, while preserving hybrid fast+accurate seek precision.
pub(crate) fn build_dub_anchor_probe_pipe_args(
    donor_file: &Path,
    stream_index: u32,
    start_s: f64,
    duration_s: f64,
    sample_rate: u32,
    threads: Option<u32>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::with_capacity(28);
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    for a in ["-vn", "-sn", "-dn"] {
        push(&mut args, a);
    }
    if start_s > 10.0 {
        let fast_ss = (start_s - 5.0).max(0.0);
        let fine_ss = start_s - fast_ss;
        push(&mut args, "-ss");
        push(&mut args, &format!("{fast_ss:.6}"));
        push(&mut args, "-i");
        args.push(donor_file.as_os_str().to_os_string());
        push(&mut args, "-map");
        push(&mut args, &format!("0:{stream_index}"));
        for a in ["-vn", "-sn", "-dn"] {
            push(&mut args, a);
        }
        push(&mut args, "-ss");
        push(&mut args, &format!("{fine_ss:.6}"));
    } else {
        push(&mut args, "-i");
        args.push(donor_file.as_os_str().to_os_string());
        push(&mut args, "-map");
        push(&mut args, &format!("0:{stream_index}"));
        for a in ["-vn", "-sn", "-dn"] {
            push(&mut args, a);
        }
        if start_s > 1e-6 {
            push(&mut args, "-ss");
            push(&mut args, &format!("{start_s:.6}"));
        }
    }
    let padded_dur_s = (duration_s + 0.05).max(0.05);
    push(&mut args, "-t");
    push(&mut args, &format!("{padded_dur_s:.6}"));
    push(&mut args, "-af");
    push(&mut args, "aresample=rematrix_maxval=1.0");
    push(&mut args, "-ac");
    push(&mut args, "1");
    push(&mut args, "-ar");
    push(&mut args, &sample_rate.to_string());
    push(&mut args, "-f");
    push(&mut args, "s16le");
    push(&mut args, "pipe:1");
    args
}

/// On-demand streaming `s16le` pipe reader for patching an exclusive initial Master
/// recap directly into the dub output sink with `O(1)` RAM (`64 KiB` chunk buffer).
pub struct MasterRecapPipe {
    child: Option<Child>,
    stdout: Option<BufReader<ChildStdout>>,
    stderr_thread: Option<std::thread::JoinHandle<String>>,
    channels: usize,
    frame_bytes: usize,
}

impl MasterRecapPipe {
    pub fn spawn(
        master_file: &Path,
        master_anchor_track: u32,
        start_s: f64,
        duration_s: f64,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Self> {
        Self::spawn_with_threads(
            master_file,
            master_anchor_track,
            start_s,
            duration_s,
            sample_rate,
            channels,
            Some(2),
        )
    }

    pub fn spawn_with_threads(
        master_file: &Path,
        master_anchor_track: u32,
        start_s: f64,
        duration_s: f64,
        sample_rate: u32,
        channels: u16,
        threads: Option<u32>,
    ) -> Result<Self> {
        Self::spawn_with_options(
            master_file,
            master_anchor_track,
            start_s,
            duration_s,
            sample_rate,
            channels,
            threads,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_options(
        master_file: &Path,
        master_anchor_track: u32,
        start_s: f64,
        duration_s: f64,
        sample_rate: u32,
        channels: u16,
        threads: Option<u32>,
        master_channels: Option<u32>,
    ) -> Result<Self> {
        let ch = channels as usize;
        let frame_bytes = ch.saturating_mul(2);
        if frame_bytes == 0 || sample_rate == 0 {
            return Err(DubsyncError::FfmpegFailed {
                stderr: "invalid audio format for master recap pipe".into(),
            });
        }
        let args = build_master_recap_pipe_args_with_layout(
            master_file,
            master_anchor_track,
            start_s,
            duration_s,
            sample_rate,
            channels,
            threads,
            master_channels,
        );
        let mut child = crate::binpath::ffmpeg_command()
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DubsyncError::FfmpegFailed {
                stderr: "failed to capture ffmpeg stdout for master recap pipe".into(),
            })?;
        try_enlarge_pipe_fd(&stdout);
        let stderr = child.stderr.take();
        let stderr_thread = std::thread::spawn(move || -> String {
            let mut buf = String::new();
            if let Some(mut err) = stderr {
                let _ = err.read_to_string(&mut buf);
            }
            buf
        });

        Ok(Self {
            child: Some(child),
            stdout: Some(BufReader::with_capacity(MASTER_RECAP_PIPE_BUF_BYTES, stdout)),
            stderr_thread: Some(stderr_thread),
            channels: ch,
            frame_bytes,
        })
    }

    /// Spawn a mono `s16le` pipe dedicated to inter-track M&E probing
    /// (`probe_dub_to_anchor_offset`), placing `-vn -sn -dn` before `-ss`/`-i`.
    pub fn spawn_audio_only_probe(
        donor_file: &Path,
        stream_index: u32,
        start_s: f64,
        duration_s: f64,
        sample_rate: u32,
        threads: Option<u32>,
    ) -> Result<Self> {
        let frame_bytes = 2usize;
        if sample_rate == 0 {
            return Err(DubsyncError::FfmpegFailed {
                stderr: "invalid audio format for audio-only probe pipe".into(),
            });
        }
        let args = build_dub_anchor_probe_pipe_args(
            donor_file,
            stream_index,
            start_s,
            duration_s,
            sample_rate,
            threads,
        );
        let mut child = crate::binpath::ffmpeg_command()
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DubsyncError::FfmpegFailed {
                stderr: "failed to capture ffmpeg stdout for audio-only probe pipe".into(),
            })?;
        try_enlarge_pipe_fd(&stdout);
        let stderr = child.stderr.take();
        let stderr_thread = std::thread::spawn(move || -> String {
            let mut buf = String::new();
            if let Some(mut err) = stderr {
                let _ = err.read_to_string(&mut buf);
            }
            buf
        });

        Ok(Self {
            child: Some(child),
            stdout: Some(BufReader::with_capacity(MASTER_RECAP_PIPE_BUF_BYTES, stdout)),
            stderr_thread: Some(stderr_thread),
            channels: 1,
            frame_bytes,
        })
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Read up to `max_frames` complete interleaved `s16le` frames into `buf`.
    /// Returns the number of complete frames read (`0` on EOF).
    pub fn read_frames_s16le(&mut self, buf: &mut [u8], max_frames: usize) -> std::io::Result<usize> {
        let Some(stdout) = self.stdout.as_mut() else {
            return Ok(0);
        };
        let cap_frames = buf.len() / self.frame_bytes;
        let want_frames = max_frames.min(cap_frames);
        if want_frames == 0 {
            return Ok(0);
        }
        let want_bytes = want_frames * self.frame_bytes;
        let mut filled = 0usize;
        while filled < want_bytes {
            match stdout.read(&mut buf[filled..want_bytes]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(filled / self.frame_bytes)
    }

    /// Read up to `frames` complete interleaved frames converted to `f32` in `[-1, 1]`.
    /// Used for the short `~30 ms` complementary Hann crossfade junctions.
    pub fn read_frames_f32(
        &mut self,
        out: &mut Vec<f32>,
        frames: usize,
        scratch: &mut [u8],
    ) -> std::io::Result<usize> {
        const INV_I16: f32 = 1.0 / 32_768.0;
        out.clear();
        out.reserve(frames * self.channels);
        let mut total_frames = 0usize;
        while total_frames < frames {
            let need = frames - total_frames;
            let got = self.read_frames_s16le(scratch, need)?;
            if got == 0 {
                break;
            }
            let n_bytes = got * self.frame_bytes;
            for c in scratch[..n_bytes].chunks_exact(2) {
                let s = i16::from_le_bytes([c[0], c[1]]) as f32 * INV_I16;
                out.push(s);
            }
            total_frames += got;
        }
        Ok(total_frames)
    }

    /// Close the pipe cleanly and reap the FFmpeg child process.
    pub fn close(mut self) -> String {
        drop(self.stdout.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default()
    }
}

impl Drop for MasterRecapPipe {
    fn drop(&mut self) {
        drop(self.stdout.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Fixed chunk size (`256 KiB`) used by [`DonorDubPipe`] when streaming raw donor
/// dub PCM directly from FFmpeg `pipe:1` into `[6/7]` with `O(1)` RAM.
pub const DONOR_DUB_PIPE_BUF_BYTES: usize = PCM_PIPE_BUF_BYTES;

/// Descriptor retained by [`DonorDubPipe`] so [`WindowedDonorPipe`] can close
/// and re-open FFmpeg directly on `$TMPDIR/donor_dub_<track>.mka` with `-ss`
/// pre-roll + exact sample discard whenever a segment jump moves backward or
/// jumps far forward (`> 30 s`), eliminating any `.wav` fallback on disk.
#[derive(Debug, Clone)]
pub struct DonorPipeSpec {
    pub source_path: PathBuf,
    pub stream_index: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub pcm_format: DubPcmFormat,
    pub audio_filter: Option<String>,
    pub threads: Option<u32>,
}

/// Build the FFmpeg argument vector for sequential direct-pipe decoding of one
/// donor dub track starting strictly from `t = 0` with optional FPS filter
/// matching the disk `RawS16Le`/`RawF32Le` extraction path bit-for-bit.
#[cfg(test)]
pub(crate) fn build_donor_dub_pipe_args(
    src: &Path,
    stream_index: u32,
    dub_pcm: DubPcmFormat,
    audio_filter: Option<&str>,
    threads: Option<u32>,
) -> Vec<OsString> {
    build_donor_dub_pipe_args_with_seek(src, stream_index, dub_pcm, audio_filter, threads, None)
}

/// Same as [`build_donor_dub_pipe_args`], optionally passing an exact millisecond
/// input `-ss` seek before `-i` for direct `.mka` re-seek (`max(0, target_s - 0.5s)`
/// pre-roll + exact Rust sample discard).
#[cfg(test)]
pub(crate) fn build_donor_dub_pipe_args_with_seek(
    src: &Path,
    stream_index: u32,
    dub_pcm: DubPcmFormat,
    audio_filter: Option<&str>,
    threads: Option<u32>,
    seek_ms: Option<u64>,
) -> Vec<OsString> {
    // Hybrid fast+accurate seek: seek 1.0 s earlier before `-i` (avoiding Matroska
    // cluster-boundary overshoots on EAC3/AC3) and trim the remaining `fine_ms`
    // accurately on the output side before handing off to Rust's warmup discard.
    let (fast_ms, fine_s) = match seek_ms.filter(|&m| m > 0) {
        Some(ms) if ms > 1000 => (Some(ms - 1000), Some(1.0_f64)),
        Some(ms) => (None, Some(ms as f64 / 1000.0)),
        None => (None, None),
    };
    build_donor_dub_pipe_args_with_hybrid_seek(
        src,
        stream_index,
        dub_pcm,
        audio_filter,
        threads,
        fast_ms,
        fine_s,
    )
}

/// Build FFmpeg donor pipe args with separate pre-`-i` input seek (`fast_input_seek_ms`,
/// on the original container timeline) and post-`-i` output seek (`fine_output_seek_s`,
/// on the post-filter output timeline). Keeping the two timelines distinct ensures
/// FPS-filtered scout seeks (`asetrate`/`aresample` or `atempo`) never conflate
/// original-container seconds with stretched-output seconds.
pub(crate) fn build_donor_dub_pipe_args_with_hybrid_seek(
    src: &Path,
    stream_index: u32,
    dub_pcm: DubPcmFormat,
    audio_filter: Option<&str>,
    threads: Option<u32>,
    fast_input_seek_ms: Option<u64>,
    fine_output_seek_s: Option<f64>,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::with_capacity(28);
    let push = |args: &mut Vec<OsString>, s: &str| args.push(OsString::from(s));
    for a in ["-nostdin", "-hide_banner", "-loglevel", "error"] {
        push(&mut args, a);
    }
    if let Some(n) = threads {
        push(&mut args, "-threads");
        push(&mut args, &n.to_string());
    }
    for a in ["-vn", "-sn", "-dn"] {
        push(&mut args, a);
    }
    if let Some(ms) = fast_input_seek_ms.filter(|&m| m > 0) {
        push(&mut args, "-ss");
        push(&mut args, &format!("{:.3}", ms as f64 / 1000.0));
    }
    push(&mut args, "-i");
    args.push(src.as_os_str().to_os_string());
    for a in ["-map", &format!("0:{stream_index}"), "-vn", "-sn", "-dn"] {
        push(&mut args, a);
    }
    if let Some(sec) = fine_output_seek_s.filter(|&s| s.is_finite() && s > 0.0) {
        push(&mut args, "-ss");
        push(&mut args, &format!("{sec:.6}"));
    }
    if let Some(af) = audio_filter {
        if !af.is_empty() {
            push(&mut args, "-af");
            push(&mut args, af);
        }
    }
    for a in [
        "-acodec",
        dub_pcm.ffmpeg_codec(),
        "-f",
        dub_pcm.raw_pipe_format(),
        "pipe:1",
    ] {
        push(&mut args, a);
    }
    args
}

/// Sequential local-pipe PCM reader for `[6/7]` Fast-Path (`Segments == 1`) and
/// [`WindowedDonorPipe`] multi-segment re-seekable streaming.
/// Streams raw interleaved PCM (`pcm_s16le` for Opus, `pcm_f32le` for other codecs)
/// from `$TMPDIR/donor_dub_<track>.mka` in fixed `64 KiB` chunks with `O(1)` RAM
/// (`<= 128 KiB` total pipe buffers) and a tiny release-after-read onset lookahead
/// buffer (~4–12 KiB) for conditional `-48 dBFS` fade-in detection.
pub struct DonorDubPipe {
    child: Option<Child>,
    stdout: Option<BufReader<ChildStdout>>,
    stderr_thread: Option<std::thread::JoinHandle<String>>,
    spec: DonorPipeSpec,
    sample_rate: u32,
    channels: usize,
    pcm_format: DubPcmFormat,
    frame_bytes: usize,
    lookahead: Vec<u8>,
    lookahead_pos: usize,
    reached_eof: bool,
    failed_error: Option<String>,
}

impl DonorDubPipe {
    pub fn spawn(
        src: &Path,
        stream_index: u32,
        sample_rate: u32,
        channels: u16,
        pcm_format: DubPcmFormat,
        audio_filter: Option<&str>,
        threads: Option<u32>,
    ) -> Result<Self> {
        Self::spawn_with_seek(
            src,
            stream_index,
            sample_rate,
            channels,
            pcm_format,
            audio_filter,
            threads,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_seek(
        src: &Path,
        stream_index: u32,
        sample_rate: u32,
        channels: u16,
        pcm_format: DubPcmFormat,
        audio_filter: Option<&str>,
        threads: Option<u32>,
        seek_ms: Option<u64>,
    ) -> Result<Self> {
        let (fast_ms, fine_s) = match seek_ms.filter(|&m| m > 0) {
            Some(ms) if ms > 1000 => (Some(ms - 1000), Some(1.0_f64)),
            Some(ms) => (None, Some(ms as f64 / 1000.0)),
            None => (None, None),
        };
        Self::spawn_with_hybrid_seek(
            src,
            stream_index,
            sample_rate,
            channels,
            pcm_format,
            audio_filter,
            threads,
            fast_ms,
            fine_s,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_with_hybrid_seek(
        src: &Path,
        stream_index: u32,
        sample_rate: u32,
        channels: u16,
        pcm_format: DubPcmFormat,
        audio_filter: Option<&str>,
        threads: Option<u32>,
        fast_input_seek_ms: Option<u64>,
        fine_output_seek_s: Option<f64>,
    ) -> Result<Self> {
        let ch = channels as usize;
        let frame_bytes = ch.saturating_mul(pcm_format.bytes_per_sample());
        if frame_bytes == 0 || sample_rate == 0 {
            return Err(DubsyncError::FfmpegFailed {
                stderr: "invalid audio format for donor dub pipe".into(),
            });
        }
        if let Err(e) = std::fs::metadata(src) {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!("Error opening input file {}: {e}", src.display()),
            });
        }
        let args = build_donor_dub_pipe_args_with_hybrid_seek(
            src,
            stream_index,
            pcm_format,
            audio_filter,
            threads,
            fast_input_seek_ms,
            fine_output_seek_s,
        );
        if fast_input_seek_ms.is_none() && fine_output_seek_s.is_none() {
            tracing::info!(
                src = %src.display(),
                stream = stream_index,
                sample_rate,
                channels,
                pcm = pcm_format.ffmpeg_codec(),
                filter = ?audio_filter,
                threads = ?threads,
                "spawning local donor dub pipe (parallel decode -> encode)"
            );
        }
        let mut child = crate::binpath::ffmpeg_command()
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| DubsyncError::FfmpegFailed {
                stderr: "failed to capture ffmpeg stdout for donor dub pipe".into(),
            })?;
        try_enlarge_pipe_fd(&stdout);
        let stderr = child.stderr.take();
        let stderr_thread = std::thread::Builder::new()
            .name("dubsync-donor-pipe-stderr".into())
            .spawn(move || -> String {
                let mut buf = String::new();
                if let Some(mut err) = stderr {
                    let _ = err.read_to_string(&mut buf);
                }
                buf
            })
            .ok();

        Ok(Self {
            child: Some(child),
            stdout: Some(BufReader::with_capacity(DONOR_DUB_PIPE_BUF_BYTES, stdout)),
            stderr_thread,
            spec: DonorPipeSpec {
                source_path: src.to_path_buf(),
                stream_index,
                sample_rate,
                channels,
                pcm_format,
                audio_filter: audio_filter.map(str::to_owned),
                threads,
            },
            sample_rate,
            channels: ch,
            pcm_format,
            frame_bytes,
            lookahead: Vec::new(),
            lookahead_pos: 0,
            reached_eof: false,
            failed_error: None,
        })
    }

    pub fn spec(&self) -> &DonorPipeSpec {
        &self.spec
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn pcm_format(&self) -> DubPcmFormat {
        self.pcm_format
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    pub fn hit_eof(&self) -> bool {
        self.reached_eof
    }

    /// Raw bytes currently buffered in the onset lookahead window (exact multiple of `frame_bytes`).
    pub fn lookahead_bytes(&self) -> &[u8] {
        &self.lookahead[self.lookahead_pos..]
    }

    fn reap_and_check_eof(&mut self) -> Result<()> {
        drop(self.stdout.take());
        if let Some(ref stderr) = self.failed_error {
            return Err(DubsyncError::FfmpegFailed {
                stderr: stderr.clone(),
            });
        }
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        let status = child.wait()?;
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            let msg = if stderr_text.trim().is_empty() {
                format!("ffmpeg donor dub pipe exited with status {status}")
            } else {
                stderr_text
            };
            self.failed_error = Some(msg.clone());
            return Err(DubsyncError::FfmpegFailed { stderr: msg });
        }
        Ok(())
    }

    fn read_exact_or_eof(&mut self, dst: &mut [u8]) -> Result<usize> {
        if let Some(ref stderr) = self.failed_error {
            return Err(DubsyncError::FfmpegFailed {
                stderr: stderr.clone(),
            });
        }
        if self.stdout.is_none() {
            self.reached_eof = true;
            return Ok(0);
        }
        let mut filled = 0usize;
        while filled < dst.len() {
            let read_res = match self.stdout.as_mut() {
                Some(stdout) => stdout.read(&mut dst[filled..]),
                None => Ok(0),
            };
            match read_res {
                Ok(0) => {
                    self.reached_eof = true;
                    self.reap_and_check_eof()?;
                    break;
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(filled)
    }

    /// Preload up to `probe_frames` complete frames into the internal lookahead buffer
    /// without advancing the logical read cursor. Subsequent calls to `read_frames_raw`,
    /// `read_frames_f32`, or `skip_frames` consume these bytes first and then free
    /// the small lookahead allocation.
    pub fn peek_onset_frames(&mut self, probe_frames: usize) -> Result<usize> {
        let want_bytes = probe_frames.saturating_mul(self.frame_bytes);
        if want_bytes == 0 {
            return Ok(0);
        }
        let avail_bytes = self.lookahead.len().saturating_sub(self.lookahead_pos);
        if avail_bytes >= want_bytes {
            return Ok(probe_frames);
        }
        if self.lookahead_pos > 0 {
            self.lookahead.drain(..self.lookahead_pos);
            self.lookahead_pos = 0;
        }
        let old_len = self.lookahead.len();
        let need_bytes = want_bytes - old_len;
        let mut tmp = vec![0u8; need_bytes];
        let filled = self.read_exact_or_eof(&mut tmp)?;
        self.lookahead.extend_from_slice(&tmp[..filled]);
        let complete_frames = self.lookahead.len() / self.frame_bytes;
        self.lookahead.truncate(complete_frames * self.frame_bytes);
        Ok(complete_frames)
    }

    /// Read up to `max_frames` complete interleaved raw PCM frames into `buf`.
    /// Always returns complete frames (`bytes = frames * frame_bytes`), or `0` on EOF.
    pub fn read_frames_raw(&mut self, buf: &mut [u8], max_frames: usize) -> Result<usize> {
        let cap_frames = buf.len() / self.frame_bytes;
        let want_frames = max_frames.min(cap_frames);
        if want_frames == 0 {
            return Ok(0);
        }
        let want_bytes = want_frames * self.frame_bytes;
        let mut filled = 0usize;

        // 1. Drain any buffered onset lookahead bytes first.
        let avail = self.lookahead.len().saturating_sub(self.lookahead_pos);
        if avail > 0 {
            let take = avail.min(want_bytes);
            buf[..take]
                .copy_from_slice(&self.lookahead[self.lookahead_pos..self.lookahead_pos + take]);
            self.lookahead_pos += take;
            filled += take;
            if self.lookahead_pos >= self.lookahead.len() {
                self.lookahead = Vec::new();
                self.lookahead_pos = 0;
            }
        }

        // 2. Top up the remaining bytes directly from the FFmpeg stdout pipe.
        if filled < want_bytes && !self.reached_eof {
            filled += self.read_exact_or_eof(&mut buf[filled..want_bytes])?;
        } else if let Some(ref stderr) = self.failed_error {
            return Err(DubsyncError::FfmpegFailed {
                stderr: stderr.clone(),
            });
        }

        Ok(filled / self.frame_bytes)
    }

    /// Discard up to `frames_to_skip` complete frames sequentially from the pipe
    /// using `scratch` (`64 KiB`). Returns the exact number of frames skipped.
    pub fn skip_frames(
        &mut self,
        frames_to_skip: u64,
        scratch: &mut [u8],
    ) -> Result<u64> {
        let mut skipped = 0u64;
        while skipped < frames_to_skip {
            let rem = (frames_to_skip - skipped).min(usize::MAX as u64) as usize;
            let got = self.read_frames_raw(scratch, rem)?;
            if got == 0 {
                break;
            }
            skipped += got as u64;
        }
        Ok(skipped)
    }

    /// Read up to `frames` complete interleaved frames decoded into `f32` (`[-1, 1]`),
    /// using the exact same `S16_TO_F32_SCALE` / `f32::from_le_bytes` conversion as
    /// [`crate::audio::wav::WavStreamReader`].
    pub fn read_frames_f32(
        &mut self,
        out: &mut Vec<f32>,
        frames: usize,
        scratch: &mut [u8],
    ) -> Result<usize> {
        out.clear();
        out.reserve(frames.saturating_mul(self.channels));
        let mut total_frames = 0usize;
        while total_frames < frames {
            let need = frames - total_frames;
            let got = self.read_frames_raw(scratch, need)?;
            if got == 0 {
                break;
            }
            let n_bytes = got * self.frame_bytes;
            match self.pcm_format {
                DubPcmFormat::S16Le => {
                    for c in scratch[..n_bytes].chunks_exact(2) {
                        let s = i16::from_le_bytes([c[0], c[1]]) as f32 * S16_TO_F32_SCALE;
                        out.push(s);
                    }
                }
                DubPcmFormat::F32Le => {
                    for c in scratch[..n_bytes].chunks_exact(4) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
            total_frames += got;
        }
        Ok(total_frames)
    }

    /// Close the pipe cleanly and reap the FFmpeg child process.
    ///
    /// When `allow_early_stop` is `true` (e.g., master ended before the end of the
    /// donor track), terminates FFmpeg gracefully without treating `SIGPIPE` as an
    /// error. When `allow_early_stop` is `false` (pipe hit EOF), verifies exit code 0.
    pub fn close(mut self, allow_early_stop: bool) -> Result<()> {
        drop(self.stdout.take());
        self.lookahead = Vec::new();
        self.lookahead_pos = 0;

        if let Some(stderr) = self.failed_error.take() {
            return Err(DubsyncError::FfmpegFailed { stderr });
        }
        if allow_early_stop {
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            if let Some(handle) = self.stderr_thread.take() {
                let _ = handle.join();
            }
            return Ok(());
        }

        let status = match self.child.take() {
            Some(mut child) => child.wait()?,
            None => return Ok(()),
        };
        let stderr_text = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(DubsyncError::FfmpegFailed {
                stderr: if stderr_text.trim().is_empty() {
                    format!("ffmpeg donor dub pipe exited with status {status}")
                } else {
                    stderr_text
                },
            });
        }
        Ok(())
    }
}

impl Drop for DonorDubPipe {
    fn drop(&mut self) {
        drop(self.stdout.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Legacy safety ceiling (`16 MiB`) kept as upper clamp for explicit callers.
pub const MAX_DONOR_WINDOW_BYTES: usize = 16 * 1024 * 1024;

/// Compact baseline ring buffer ceiling (`1.5 MiB`) used as floor for
/// [`reseek_donor_window_cap_bytes`] and compact single-purpose readers.
pub const RESEEK_DONOR_WINDOW_BYTES: usize = 1_536 * 1024;

/// Hard RAM ceiling (`8 MiB`) for dynamically sized multi-segment
/// [`WindowedDonorPipe`] ring buffers (`main_pipe` + optional `512 KiB` scout
/// stay strictly `<= 8 MiB` total in RAM on `menos-ram`).
pub const MAX_RESEEK_DONOR_WINDOW_BYTES: usize = 8 * 1024 * 1024;

/// Target buffered duration (`13.0 s`) for [`reseek_donor_window_cap_bytes`],
/// scaling the `main_pipe` ring ceiling proportionally to decoded frame size:
/// - 2.0 `s16le` @ 48 kHz (`192 KB/s`): `~2.38 MiB` (`13.0 s`)
/// - 5.1 `s16le` @ 48 kHz (`576 KB/s`): `~7.14 MiB` (`13.0 s`)
/// - 5.1 `f32le` @ 48 kHz (`1152 KB/s`): capped at `8.00 MiB` (`7.28 s`, or `7.50 MiB` / `6.83 s` with scout)
pub const DONOR_RESEEK_WINDOW_TARGET_S: f64 = 13.0;

/// Compute the format-proportional ring buffer ceiling in bytes for a
/// re-seekable multi-segment `main_pipe`, clamped to
/// `[RESEEK_DONOR_WINDOW_BYTES, MAX_RESEEK_DONOR_WINDOW_BYTES]`.
pub fn reseek_donor_window_cap_bytes(
    sample_rate: u32,
    channels: u16,
    pcm_format: DubPcmFormat,
) -> usize {
    let frame_bytes = (channels as usize).max(1) * pcm_format.bytes_per_sample();
    let sr = f64::from(sample_rate.max(1));
    let target_bytes = (DONOR_RESEEK_WINDOW_TARGET_S * sr * frame_bytes as f64).ceil() as usize;
    target_bytes.clamp(RESEEK_DONOR_WINDOW_BYTES, MAX_RESEEK_DONOR_WINDOW_BYTES)
}

/// Hard RAM ceiling (`16 MiB`) for the circular post-filter PCM ring buffer on
/// rendering `main_pipe` when an FPS audio filter (`PureResample`/`KeepPitch`)
/// is active (where a ring miss requires rewinding FFmpeg to `t = 0`).
pub const MAX_FILTERED_DONOR_RING_BYTES: usize = MAX_DONOR_WINDOW_BYTES;

/// Target rolling lookback duration (`20.0 s`) retained in `main_pipe`'s
/// circular PCM ring buffer when an FPS audio filter is active, scaled
/// proportionally to decoded frame size and hard-capped at
/// [`MAX_FILTERED_DONOR_RING_BYTES`] (`16 MiB`):
/// - 2.0 `s16le` @ 48 kHz (`192 KB/s`): `~3.66 MiB` (`20.0 s`)
/// - 5.1 `s16le` @ 48 kHz (`576 KB/s`): `~10.99 MiB` (`20.0 s`)
/// - 7.1 `s16le` @ 48 kHz (`768 KB/s`): `~14.65 MiB` (`20.0 s`)
/// - 2.0 `f32le` @ 48 kHz (`384 KB/s`): `~7.32 MiB` (`20.0 s`)
/// - 5.1 `f32le` @ 48 kHz (`1152 KB/s`): capped at `16.00 MiB` (`14.56 s`)
/// - 7.1 `f32le` @ 48 kHz (`1536 KB/s`): capped at `16.00 MiB` (`10.92 s`)
pub const FILTERED_DONOR_RING_TARGET_S: f64 = 20.0;

/// Compute the format-proportional circular PCM ring buffer size in bytes for a
/// filtered (`PureResample`/`KeepPitch`) rendering `main_pipe`, clamped to
/// `[RESEEK_DONOR_WINDOW_BYTES, MAX_FILTERED_DONOR_RING_BYTES]`.
pub fn filtered_donor_ring_cap_bytes(
    sample_rate: u32,
    channels: u16,
    pcm_format: DubPcmFormat,
) -> usize {
    let frame_bytes = (channels as usize).max(1) * pcm_format.bytes_per_sample();
    let sr = f64::from(sample_rate.max(1));
    let target_bytes = (FILTERED_DONOR_RING_TARGET_S * sr * frame_bytes as f64).ceil() as usize;
    target_bytes.clamp(RESEEK_DONOR_WINDOW_BYTES, MAX_FILTERED_DONOR_RING_BYTES)
}

/// Minimum ring buffer allocation (`256 KiB`) for [`WindowedDonorPipe`].
pub const MIN_DONOR_WINDOW_BYTES: usize = 256 * 1024;

/// Pre-roll duration (`0.5 s`) decoded before `target_frame` on direct `.mka`
/// re-seek so Opus / EAC3 / AC3 / AAC decoder state settles cleanly before
/// discarding exact samples up to `target_frame`.
pub const DONOR_RESEEK_PREROLL_S: f64 = 0.5;

/// Forward jump threshold (`30.0 s`) above which rendering [`WindowedDonorPipe`]
/// closes and re-opens FFmpeg directly at `max(0, target_s - 0.5 s)` instead of
/// decoding and discarding intermediate frames (only when `audio_filter.is_none()`).
pub const DONOR_RESEEK_FORWARD_JUMP_S: f64 = 30.0;

/// Pre-roll duration (`3.0 s` on the original donor timeline) decoded before
/// the target position during analysis-only scout FPS fast-seek so EAC3/AC3/AAC/Opus
/// codec priming AND `aresample`/`atempo` filter state settle completely before
/// boundary RMS/VAD analysis begins.
pub const SCOUT_FPS_SEEK_PREROLL_ORIG_S: f64 = 3.0;

/// Forward jump threshold (`8.0 s` on the output timeline) above which an
/// analysis-only scout [`WindowedDonorPipe`] performs a direct `-ss` re-seek
/// instead of sequentially decoding and discarding intermediate frames. Shorter
/// forward advances stay on the already-open FFmpeg pipe.
pub const SCOUT_FORWARD_RESEEK_JUMP_S: f64 = 8.0;

/// Analysis-only FPS fast-seek configuration enabled exclusively for
/// `LazyScoutPipe` (NEVER for rendering `main_pipe`, which stays 100%
/// conservative and sample-exact).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoutFpsSeekSpec {
    /// Exact stretched-to-original time ratio (`stretched_s / donor_orig_s`)
    /// produced by [`build_fps_audio_filter`].
    pub effective_ratio: f64,
}

impl ScoutFpsSeekSpec {
    /// Build a [`ScoutFpsSeekSpec`] from the pipeline's `fps_stretch_ratio`
    /// (`donor_fps / master_fps = target_duration / input_duration`) and
    /// `keep_pitch` flag, matching [`build_fps_audio_filter`] identically.
    pub fn from_fps_ratio(sample_rate: u32, ratio: f64, keep_pitch: bool) -> Self {
        let method = select_fps_adjust_method(ratio, keep_pitch);
        Self {
            effective_ratio: effective_fps_stretch_ratio(sample_rate, ratio, method),
        }
    }
}

/// Concrete seek plan for a single FFmpeg `DonorDubPipe` spawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DonorSeekPlan {
    /// Input `-ss` before `-i` in milliseconds on the ORIGINAL donor container timeline.
    pub fast_input_seek_ms: Option<u64>,
    /// Output `-ss` after `-i` in seconds on the POST-FILTER output timeline.
    pub fine_output_seek_s: Option<f64>,
    /// Logical output frame corresponding to FFmpeg's frame 0 (before `pts_offset` correction).
    pub seek_out_frame: u64,
    /// Output frames to discard in Rust (before `pts_offset` correction) to land on `target_frame`.
    pub base_discard_frames: u64,
    /// Stretched-to-original scale applied to `probe_stream_pts_sample_offset`.
    pub pts_offset_scale: f64,
}

impl DonorSeekPlan {
    pub(crate) fn uses_seek(&self) -> bool {
        self.fast_input_seek_ms.is_some() || self.fine_output_seek_s.is_some()
    }
}

/// Compute the millisecond-aligned seek timestamp (`seek_ms`, `seek_frame`,
/// `discard_frames`) for sample-exact re-seek to `target_frame` with `0.5 s`
/// decoder pre-roll. Snapping `seek_ms` to an exact integer-frame millisecond
/// multiple eliminates Matroska 1 ms timestamp-scale drift across EAC3/AC3/AAC/Opus.
pub(crate) fn compute_reseek_plan(
    target_frame: u64,
    sample_rate: u32,
    has_audio_filter: bool,
) -> (Option<u64>, u64, u64) {
    let sr = u64::from(sample_rate.max(1));
    let preroll_frames = (DONOR_RESEEK_PREROLL_S * sr as f64).round() as u64;
    if has_audio_filter || target_frame <= preroll_frames {
        return (None, 0, target_frame);
    }
    let raw_seek_frame = target_frame - preroll_frames;
    let unit_ms: u64 = if sr % 1000 == 0 {
        1
    } else if sr % 100 == 0 {
        10
    } else if sr % 10 == 0 {
        100
    } else {
        1000
    };
    let seek_units = (raw_seek_frame.saturating_mul(1000)) / (sr.saturating_mul(unit_ms));
    let seek_ms = seek_units.saturating_mul(unit_ms);
    let seek_frame = (seek_ms.saturating_mul(sr)) / 1000;
    let discard_frames = target_frame.saturating_sub(seek_frame);
    let seek_ms_opt = (seek_ms > 0).then_some(seek_ms);
    (seek_ms_opt, seek_frame, discard_frames)
}

/// Compute an analysis-only hybrid fast-seek plan for `LazyScoutPipe` when an FPS
/// audio filter (`asetrate`/`aresample` or `atempo`) is active.
///
/// Maps `target_stretched_s = target_frame / sample_rate` back to the original
/// donor container timeline via `donor_orig_s = target_stretched_s / effective_ratio`,
/// seeks `SCOUT_FPS_SEEK_PREROLL_ORIG_S` (`3.0 s`) + `1.0 s` hybrid cluster margin
/// earlier before `-i`, trims `1.0 * effective_ratio` seconds on the post-filter
/// output side, and discards the remaining `~3.0 s * effective_ratio` frames in Rust
/// so decoder priming and filter state settle completely.
pub(crate) fn compute_scout_fps_seek_plan(
    target_frame: u64,
    sample_rate: u32,
    effective_ratio: f64,
) -> DonorSeekPlan {
    let sr = f64::from(sample_rate.max(1));
    if !effective_ratio.is_finite() || effective_ratio <= 0.0 {
        return DonorSeekPlan {
            fast_input_seek_ms: None,
            fine_output_seek_s: None,
            seek_out_frame: 0,
            base_discard_frames: target_frame,
            pts_offset_scale: 1.0,
        };
    }
    let target_stretched_s = target_frame as f64 / sr;
    let target_orig_s = target_stretched_s / effective_ratio;
    if target_orig_s <= SCOUT_FPS_SEEK_PREROLL_ORIG_S + 1.0 {
        return DonorSeekPlan {
            fast_input_seek_ms: None,
            fine_output_seek_s: None,
            seek_out_frame: 0,
            base_discard_frames: target_frame,
            pts_offset_scale: effective_ratio,
        };
    }
    let raw_seek_orig_s = target_orig_s - SCOUT_FPS_SEEK_PREROLL_ORIG_S;
    let seek_orig_ms = (raw_seek_orig_s * 1000.0).floor() as u64;
    if seek_orig_ms <= 1000 {
        return DonorSeekPlan {
            fast_input_seek_ms: None,
            fine_output_seek_s: None,
            seek_out_frame: 0,
            base_discard_frames: target_frame,
            pts_offset_scale: effective_ratio,
        };
    }
    let fast_input_seek_ms = seek_orig_ms - 1000;
    let fine_output_seek_s = 1.0 * effective_ratio;
    let actual_seek_orig_s = seek_orig_ms as f64 / 1000.0;
    let seek_out_frame = (actual_seek_orig_s * effective_ratio * sr).round() as u64;
    let base_discard_frames = target_frame.saturating_sub(seek_out_frame);
    DonorSeekPlan {
        fast_input_seek_ms: Some(fast_input_seek_ms),
        fine_output_seek_s: Some(fine_output_seek_s),
        seek_out_frame,
        base_discard_frames,
        pts_offset_scale: effective_ratio,
    }
}

pub(crate) fn compute_donor_seek_plan(
    target_frame: u64,
    sample_rate: u32,
    has_audio_filter: bool,
    scout_fps_seek: Option<ScoutFpsSeekSpec>,
) -> DonorSeekPlan {
    if has_audio_filter {
        if let Some(fps) = scout_fps_seek {
            return compute_scout_fps_seek_plan(target_frame, sample_rate, fps.effective_ratio);
        }
    }
    let (seek_ms_opt, seek_frame, base_discard_frames) =
        compute_reseek_plan(target_frame, sample_rate, has_audio_filter);
    let (fast_input_seek_ms, fine_output_seek_s) = match seek_ms_opt.filter(|&m| m > 0) {
        Some(ms) if ms > 1000 => (Some(ms - 1000), Some(1.0_f64)),
        Some(ms) => (None, Some(ms as f64 / 1000.0)),
        None => (None, None),
    };
    DonorSeekPlan {
        fast_input_seek_ms,
        fine_output_seek_s,
        seek_out_frame: seek_frame,
        base_discard_frames,
        pts_offset_scale: 1.0,
    }
}

/// Frame-aligned re-seekable sliding-window ring buffer over [`DonorDubPipe`].
///
/// Streams `$TMPDIR/donor_dub_<track>.mka` sequentially with a compact ring
/// buffer (`<= 8 MiB` in multi-segment streaming) and automatically closes +
/// re-opens FFmpeg directly on the `.mka` with `-ss` pre-roll + exact Rust
/// sample discard whenever a segment jump moves backward past the ring or
/// jumps far forward, completely eliminating `.wav` disk fallbacks.
pub struct WindowedDonorPipe {
    pipe: DonorDubPipe,
    ring: Vec<u8>,
    cap_frames: usize,
    head_slot: usize,
    len_frames: usize,
    buf_start_frame: u64,
    pipe_pos_frame: u64,
    min_retain_frame: u64,
    scratch: Vec<u8>,
    eof_total_frames: Option<u64>,
    reseek_count: usize,
    /// Logical end frame of the most recent read (`read_pos`), used to detect
    /// backward reads served directly out of the circular PCM ring buffer.
    last_read_pos_frame: u64,
    /// Number of backward reads satisfied from retained ring history without
    /// respawning FFmpeg.
    ring_buffer_hits: usize,
    /// Total frames served out of the ring buffer on backward hits.
    ring_buffer_hit_frames: u64,
    /// Largest backward jump (in frames) served directly from the ring buffer.
    max_backward_hit_frames: u64,
    /// Number of `reseek_to` calls that fell back to decoding from `t = 0`.
    rewinds_to_zero: usize,
    /// Cumulative wall-clock seconds spent inside `reseek_to`.
    reseek_elapsed_s: f64,
    /// Cumulative wall-clock seconds spent inside `rewinds_to_zero`.
    rewind_to_zero_elapsed_s: f64,
    /// Cached per-file sample offset between container PTS timeline (used by
    /// FFmpeg `-ss`) and sequential decoded frame 0 (which may skip codec
    /// priming samples whose duration isn't an integer Matroska millisecond,
    /// e.g. EAC3/AC3 256-sample priming = 5.333 ms vs -5 ms PTS = +16 samples).
    reseek_pts_offset_frames: Option<i64>,
    /// `true` ONLY for analysis-only `LazyScoutPipe` instances; `false` for all
    /// rendering `main_pipe` and parallel-worker instances.
    is_scout: bool,
    /// Analysis-only FPS fast-seek spec (ONLY `Some` when `is_scout == true` and
    /// an FPS filter is active). ALWAYS `None` for rendering `main_pipe`.
    scout_fps_seek: Option<ScoutFpsSeekSpec>,
    /// Last pre-`-i` input `-ss` timestamp in milliseconds executed on this pipe
    /// (for logging and unit-test verification).
    last_input_seek_ms: Option<u64>,
}

/// Probe the first decoded audio frames of `src` (only invoked lazily on the
/// first `.mka` re-seek or once before spawning parallel Opus workers) to measure
/// the exact sample delta between container PTS (`-ss`) and sequential frame 0,
/// giving 0-sample-lag accuracy across EAC3 / AC3 / AAC / Opus / FLAC / PCM containers.
pub(crate) fn probe_stream_pts_sample_offset(
    src: &Path,
    stream_index: u32,
    sample_rate: u32,
) -> i64 {
    if sample_rate == 0 {
        return 0;
    }
    let out = match crate::binpath::ffprobe_command()
        .args([
            "-v",
            "error",
            "-select_streams",
            &stream_index.to_string(),
            "-read_intervals",
            "%+#6",
            "-show_frames",
            "-show_entries",
            "frame=pts_time,nb_samples",
            "-of",
            "csv=p=0",
        ])
        .arg(src)
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return 0,
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut frames: Vec<(f64, u64)> = Vec::new();
    for line in text.lines() {
        let mut parts = line.trim().split(',');
        let Some(p0) = parts.next() else { continue };
        let Some(p1) = parts.next() else { continue };
        let p0 = p0.trim();
        let p1 = p1.trim();
        if let (Ok(n), Ok(pts)) = (p0.parse::<u64>(), p1.parse::<f64>()) {
            if !p0.contains('.') && pts.is_finite() && n > 0 {
                frames.push((pts, n));
            }
        } else if let (Ok(pts), Ok(n)) = (p0.parse::<f64>(), p1.parse::<u64>()) {
            if !p1.contains('.') && pts.is_finite() && n > 0 {
                frames.push((pts, n));
            }
        }
    }
    if frames.len() < 2 {
        return 0;
    }

    // Use the median per-frame delta across frames `1..` so non-integer-ms codecs
    // (e.g. FLAC 85.333 ms, AAC 21.333 ms) don't inherit a single frame's 1 ms rounding.
    let mut deltas: Vec<i64> = Vec::with_capacity(frames.len() - 1);
    let mut cum_samples: u64 = frames[0].1;
    for &(pts, nb) in &frames[1..] {
        let d = (pts * f64::from(sample_rate)).round() as i64 - cum_samples as i64;
        deltas.push(d);
        cum_samples = cum_samples.saturating_add(nb);
    }
    deltas.sort_unstable();
    let mut delta = deltas[deltas.len() / 2];

    // Special case for negative-origin priming (e.g. Matroska Opus where packet 0
    // has `pts_time = -0.007 s` = `-336` samples and `initial_padding = 312`, so
    // `pkt0_pts + initial_padding = -24 < 0`): FFmpeg's `-ss` clock shifts by
    // `-first_frame_origin` (`+24` additional samples, total `+48`).
    if let (Some(pkt0_pts), Some(init_pad)) = (
        probe_first_packet_pts_s(src, stream_index),
        probe_stream_initial_padding(src, stream_index),
    ) {
        let origin_samples = (pkt0_pts * f64::from(sample_rate)).round() as i64 + init_pad as i64;
        if origin_samples < 0 && origin_samples.abs() <= i64::from(sample_rate) / 20 {
            delta -= origin_samples;
        }
    }

    let max_reasonable = i64::from(sample_rate) / 4;
    if delta.abs() <= max_reasonable {
        delta
    } else {
        0
    }
}

/// Probe the container PTS origin (seconds) of decoded sequential frame 0 for
/// `stream_index` in `src`, using the stream's **native** sample rate and
/// without the `±250 ms` re-seek cap so explicit container delays (e.g.
/// `start_time = +0.600 s` or `+2.000 s`) are preserved accurately.
///
/// Used by `probe_dub_to_anchor_offset` to keep `-ss`-based inter-track probing
/// strictly coherent with the sequential frame-0 index used by
/// `extract_donor_single_pass_pipe_copy_mka` and `WindowedDonorPipe`.
pub(crate) fn probe_stream_pts_origin_s(src: &Path, stream_index: u32) -> f64 {
    let out = match crate::binpath::ffprobe_command()
        .args([
            "-v",
            "error",
            "-select_streams",
            &stream_index.to_string(),
            "-read_intervals",
            "%+#6",
            "-show_streams",
            "-show_frames",
            "-show_entries",
            "stream=sample_rate,initial_padding:frame=pts_time,nb_samples",
            "-of",
            "compact",
        ])
        .arg(src)
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return 0.0,
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut frames: Vec<(f64, u64)> = Vec::new();
    let mut native_sr: Option<u32> = None;
    let mut init_pad: Option<u64> = None;

    for line in text.lines() {
        let mut fields = line.trim().split('|');
        let Some(kind) = fields.next() else { continue };
        match kind {
            "frame" => {
                let mut pts: Option<f64> = None;
                let mut nb: Option<u64> = None;
                for kv in fields {
                    if let Some(v) = kv.strip_prefix("pts_time=") {
                        pts = v.trim().parse::<f64>().ok().filter(|x| x.is_finite());
                    } else if let Some(v) = kv.strip_prefix("nb_samples=") {
                        nb = v.trim().parse::<u64>().ok().filter(|&n| n > 0);
                    }
                }
                if let (Some(p), Some(n)) = (pts, nb) {
                    frames.push((p, n));
                }
            }
            "stream" => {
                for kv in fields {
                    if let Some(v) = kv.strip_prefix("sample_rate=") {
                        native_sr = v.trim().parse::<u32>().ok().filter(|&r| r > 0);
                    } else if let Some(v) = kv.strip_prefix("initial_padding=") {
                        init_pad = v.trim().parse::<u64>().ok();
                    }
                }
            }
            _ => {}
        }
    }

    let Some(sr) = native_sr else {
        return 0.0;
    };
    let sr_f = f64::from(sr);
    let mut delta_s = if frames.len() >= 2 {
        let mut deltas: Vec<f64> = Vec::with_capacity(frames.len() - 1);
        let mut cum_samples: u64 = frames[0].1;
        for &(pts, nb) in &frames[1..] {
            deltas.push(pts - (cum_samples as f64 / sr_f));
            cum_samples = cum_samples.saturating_add(nb);
        }
        deltas.sort_by(|a, b| a.total_cmp(b));
        deltas[deltas.len() / 2]
    } else if let Some(&(pts0, _)) = frames.first() {
        pts0
    } else {
        return 0.0;
    };

    // Match FFmpeg's negative-origin priming shift (e.g. Matroska Opus with
    // `pkt0_pts = -0.007 s` and `initial_padding = 312`).
    if let Some(pad) = init_pad.filter(|&p| p > 0) {
        if let Some(pkt0_pts) = probe_first_packet_pts_s(src, stream_index) {
            let origin_s = pkt0_pts + (pad as f64 / sr_f);
            if origin_s < 0.0 && origin_s.abs() <= 0.050 {
                delta_s -= origin_s;
            }
        }
    }

    // Generous sanity bound (±60 s) preserves all explicit container delays
    // (including > 250 ms) while guarding against corrupt/uninitialized PTS.
    if delta_s.is_finite() && delta_s.abs() <= 60.0 {
        delta_s
    } else {
        0.0
    }
}

fn probe_first_packet_pts_s(src: &Path, stream_index: u32) -> Option<f64> {
    let out = crate::binpath::ffprobe_command()
        .args([
            "-v",
            "error",
            "-select_streams",
            &stream_index.to_string(),
            "-read_intervals",
            "%+#1",
            "-show_packets",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
        ])
        .arg(src)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first_field = text.lines().next()?.split(',').next()?.trim();
    first_field.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn probe_stream_initial_padding(src: &Path, stream_index: u32) -> Option<u64> {
    let out = crate::binpath::ffprobe_command()
        .args([
            "-v",
            "error",
            "-select_streams",
            &stream_index.to_string(),
            "-show_streams",
            "-show_entries",
            "stream=initial_padding",
            "-of",
            "csv=p=0",
        ])
        .arg(src)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first_field = text.lines().next()?.split(',').next()?.trim();
    first_field.parse::<u64>().ok()
}

impl WindowedDonorPipe {
    /// Spawn a [`WindowedDonorPipe`] positioned directly at `start_frame` using
    /// a single FFmpeg decoder invocation (no throwaway `t=0` spawn), reusing a
    /// pre-probed `pts_offset_frames` across parallel workers.
    pub fn spawn_at_frame(
        spec: &DonorPipeSpec,
        window_bytes: usize,
        start_frame: u64,
        cached_pts_offset: Option<i64>,
    ) -> Result<Self> {
        if start_frame == 0 {
            let pipe = DonorDubPipe::spawn(
                &spec.source_path,
                spec.stream_index,
                spec.sample_rate,
                spec.channels,
                spec.pcm_format,
                spec.audio_filter.as_deref(),
                spec.threads,
            )?;
            let mut win = Self::new(pipe, window_bytes);
            win.reseek_pts_offset_frames = cached_pts_offset;
            return Ok(win);
        }

        let (seek_ms_opt, seek_frame, base_discard_frames) = compute_reseek_plan(
            start_frame,
            spec.sample_rate,
            spec.audio_filter.is_some(),
        );
        let pts_offset = if seek_ms_opt.is_some() {
            cached_pts_offset.unwrap_or_else(|| {
                probe_stream_pts_sample_offset(
                    &spec.source_path,
                    spec.stream_index,
                    spec.sample_rate,
                )
            })
        } else {
            0
        };
        let effective_seek_seq_frame = (seek_frame as i64 - pts_offset).max(0) as u64;
        let discard_frames = if seek_ms_opt.is_some() {
            (base_discard_frames as i64 + pts_offset).max(0) as u64
        } else {
            base_discard_frames
        };

        let pipe = DonorDubPipe::spawn_with_seek(
            &spec.source_path,
            spec.stream_index,
            spec.sample_rate,
            spec.channels,
            spec.pcm_format,
            spec.audio_filter.as_deref(),
            spec.threads,
            seek_ms_opt,
        )?;
        let mut win = Self::new(pipe, window_bytes);
        win.reseek_pts_offset_frames = Some(pts_offset);
        win.last_input_seek_ms = seek_ms_opt.filter(|&m| m > 1000).map(|m| m - 1000);

        let skipped = if discard_frames > 0 {
            win.pipe.skip_frames(discard_frames, &mut win.scratch)?
        } else {
            0
        };
        let landed_frame = effective_seek_seq_frame.saturating_add(skipped);
        win.head_slot = 0;
        win.len_frames = 0;
        win.pipe_pos_frame = landed_frame;
        win.buf_start_frame = landed_frame;
        win.min_retain_frame = landed_frame;
        win.last_read_pos_frame = landed_frame;
        win.eof_total_frames = if skipped < discard_frames || win.pipe.hit_eof() {
            Some(landed_frame)
        } else {
            None
        };
        Ok(win)
    }

    /// Spawn an analysis-only scout [`WindowedDonorPipe`] positioned directly at
    /// `start_frame` using a single FFmpeg invocation (never a throwaway `t = 0`
    /// decode). When `scout_fps_seek` is `Some` and `spec.audio_filter.is_some()`,
    /// performs an FPS-aware hybrid `-ss` seek (`donor_orig_s - 3.0 s` pre-roll)
    /// so boundary analysis at e.g. `t = 30 min` finishes in milliseconds without
    /// ever altering the conservative, sample-exact rendering `main_pipe`.
    pub fn spawn_scout_at_frame(
        spec: &DonorPipeSpec,
        window_bytes: usize,
        start_frame: u64,
        cached_pts_offset: Option<i64>,
        scout_fps_seek: Option<ScoutFpsSeekSpec>,
    ) -> Result<Self> {
        let effective_fps_seek = if spec.audio_filter.is_some() {
            scout_fps_seek
        } else {
            None
        };
        let plan = compute_donor_seek_plan(
            start_frame,
            spec.sample_rate,
            spec.audio_filter.is_some(),
            effective_fps_seek,
        );
        let pts_offset_orig = if plan.uses_seek() {
            cached_pts_offset.unwrap_or_else(|| {
                probe_stream_pts_sample_offset(
                    &spec.source_path,
                    spec.stream_index,
                    spec.sample_rate,
                )
            })
        } else {
            0
        };
        let pts_offset_out = if plan.uses_seek() {
            (pts_offset_orig as f64 * plan.pts_offset_scale).round() as i64
        } else {
            0
        };
        let effective_seek_seq_frame = (plan.seek_out_frame as i64 - pts_offset_out).max(0) as u64;
        let discard_frames = if plan.uses_seek() {
            (plan.base_discard_frames as i64 + pts_offset_out).max(0) as u64
        } else {
            plan.base_discard_frames
        };

        let pipe = DonorDubPipe::spawn_with_hybrid_seek(
            &spec.source_path,
            spec.stream_index,
            spec.sample_rate,
            spec.channels,
            spec.pcm_format,
            spec.audio_filter.as_deref(),
            spec.threads,
            plan.fast_input_seek_ms,
            plan.fine_output_seek_s,
        )?;
        let mut win = Self::new(pipe, window_bytes);
        win.is_scout = true;
        win.scout_fps_seek = effective_fps_seek;
        win.reseek_pts_offset_frames = if plan.uses_seek() {
            Some(pts_offset_orig)
        } else {
            cached_pts_offset
        };
        win.last_input_seek_ms = plan.fast_input_seek_ms;

        let skipped = if discard_frames > 0 {
            win.pipe.skip_frames(discard_frames, &mut win.scratch)?
        } else {
            0
        };
        let landed_frame = effective_seek_seq_frame.saturating_add(skipped);
        win.head_slot = 0;
        win.len_frames = 0;
        win.pipe_pos_frame = landed_frame;
        win.buf_start_frame = landed_frame;
        win.min_retain_frame = landed_frame;
        win.last_read_pos_frame = landed_frame;
        win.eof_total_frames = if skipped < discard_frames || win.pipe.hit_eof() {
            Some(landed_frame)
        } else {
            None
        };
        if plan.uses_seek() {
            tracing::info!(
                src = %spec.source_path.display(),
                start_frame,
                fast_input_seek_ms = ?plan.fast_input_seek_ms,
                fine_output_seek_s = ?plan.fine_output_seek_s,
                pts_offset_orig,
                discard_frames,
                fps_scout = effective_fps_seek.is_some(),
                "spawned analysis-only scout pipe directly via fast-seek"
            );
        }
        Ok(win)
    }

    /// Wrap a newly spawned [`DonorDubPipe`] (positioned at frame `0`) in a
    /// frame-aligned sliding ring buffer of `window_bytes` (clamped to
    /// `[MIN_DONOR_WINDOW_BYTES, MAX_DONOR_WINDOW_BYTES]`).
    pub fn new(pipe: DonorDubPipe, window_bytes: usize) -> Self {
        let clamped_bytes = window_bytes.clamp(MIN_DONOR_WINDOW_BYTES, MAX_DONOR_WINDOW_BYTES);
        let frame_bytes = pipe.frame_bytes().max(1);
        let cap_frames = (clamped_bytes / frame_bytes).max(1);
        let ring_bytes = cap_frames * frame_bytes;
        Self {
            pipe,
            ring: vec![0u8; ring_bytes],
            cap_frames,
            head_slot: 0,
            len_frames: 0,
            buf_start_frame: 0,
            pipe_pos_frame: 0,
            min_retain_frame: 0,
            scratch: vec![0u8; DONOR_DUB_PIPE_BUF_BYTES],
            eof_total_frames: None,
            reseek_count: 0,
            last_read_pos_frame: 0,
            ring_buffer_hits: 0,
            ring_buffer_hit_frames: 0,
            max_backward_hit_frames: 0,
            rewinds_to_zero: 0,
            reseek_elapsed_s: 0.0,
            rewind_to_zero_elapsed_s: 0.0,
            reseek_pts_offset_frames: None,
            is_scout: false,
            scout_fps_seek: None,
            last_input_seek_ms: None,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.pipe.sample_rate()
    }

    pub fn channels(&self) -> usize {
        self.pipe.channels()
    }

    pub fn pcm_format(&self) -> DubPcmFormat {
        self.pipe.pcm_format()
    }

    pub fn frame_bytes(&self) -> usize {
        self.pipe.frame_bytes()
    }

    pub fn capacity_frames(&self) -> usize {
        self.cap_frames
    }

    pub fn capacity_bytes(&self) -> usize {
        self.cap_frames * self.pipe.frame_bytes()
    }

    pub fn buffered_start_frame(&self) -> u64 {
        self.buf_start_frame
    }

    pub fn buffered_end_frame(&self) -> u64 {
        self.pipe_pos_frame
    }

    pub fn min_retain_frame(&self) -> u64 {
        self.min_retain_frame
    }

    pub fn eof_total_frames(&self) -> Option<u64> {
        self.eof_total_frames
    }

    pub fn hit_eof(&self) -> bool {
        self.eof_total_frames.is_some() || self.pipe.hit_eof()
    }

    pub fn reseek_count(&self) -> usize {
        self.reseek_count
    }

    pub fn ring_buffer_hits(&self) -> usize {
        self.ring_buffer_hits
    }

    pub fn ring_buffer_hit_frames(&self) -> u64 {
        self.ring_buffer_hit_frames
    }

    pub fn max_backward_hit_frames(&self) -> u64 {
        self.max_backward_hit_frames
    }

    pub fn rewinds_to_zero(&self) -> usize {
        self.rewinds_to_zero
    }

    pub fn reseek_elapsed_s(&self) -> f64 {
        self.reseek_elapsed_s
    }

    pub fn rewind_to_zero_elapsed_s(&self) -> f64 {
        self.rewind_to_zero_elapsed_s
    }

    /// Log structured ring-buffer observability counters (`-v`) for this pipe.
    pub fn log_ring_stats(&self, track_id: u32, role: &str) {
        let sr = f64::from(self.sample_rate().max(1));
        tracing::info!(
            track = track_id,
            role,
            ring_mib = format!("{:.2}", self.capacity_bytes() as f64 / (1024.0 * 1024.0)),
            ring_capacity_s = format!("{:.2}", self.cap_frames as f64 / sr),
            ring_buffer_hits = self.ring_buffer_hits,
            ring_hit_s = format!("{:.3}", self.ring_buffer_hit_frames as f64 / sr),
            max_backward_hit_s = format!("{:.3}", self.max_backward_hit_frames as f64 / sr),
            reseek_count = self.reseek_count,
            rewinds_to_zero = self.rewinds_to_zero,
            reseek_elapsed_s = format!("{:.3}", self.reseek_elapsed_s),
            rewind_to_zero_elapsed_s = format!("{:.3}", self.rewind_to_zero_elapsed_s),
            "donor pipe ring buffer stats"
        );
    }

    pub fn cached_pts_offset_frames(&self) -> Option<i64> {
        self.reseek_pts_offset_frames
    }

    pub fn last_input_seek_ms(&self) -> Option<u64> {
        self.last_input_seek_ms
    }

    pub(crate) fn should_forward_reseek(&self, target_frame: u64) -> bool {
        let thresh_s = if self.is_scout {
            if self.pipe.spec().audio_filter.is_some() && self.scout_fps_seek.is_none() {
                return false;
            }
            SCOUT_FORWARD_RESEEK_JUMP_S
        } else {
            if self.pipe.spec().audio_filter.is_some() {
                return false;
            }
            DONOR_RESEEK_FORWARD_JUMP_S
        };
        let thresh = (thresh_s * f64::from(self.sample_rate())).round() as u64;
        target_frame > self.pipe_pos_frame.saturating_add(thresh)
    }

    /// Close the current FFmpeg pipe and re-open directly on the `.mka` cache
    /// with `-ss` pre-roll + exact sample discard up to `target_frame`.
    /// For rendering `main_pipe` (`scout_fps_seek == None`), preserves 100%
    /// conservative sample-exact behavior (never fast-seeks when an FPS audio
    /// filter is active). For analysis-only `LazyScoutPipe` (`scout_fps_seek == Some`),
    /// uses FPS-aware hybrid fast-seek so backward/forward jumps never rewind to `t = 0`.
    pub fn reseek_to(&mut self, target_frame: u64) -> Result<()> {
        let t_reseek = std::time::Instant::now();
        let spec = self.pipe.spec().clone();
        let plan = compute_donor_seek_plan(
            target_frame,
            spec.sample_rate,
            spec.audio_filter.is_some(),
            self.scout_fps_seek,
        );
        let pts_offset_orig = if plan.uses_seek() {
            *self.reseek_pts_offset_frames.get_or_insert_with(|| {
                probe_stream_pts_sample_offset(&spec.source_path, spec.stream_index, spec.sample_rate)
            })
        } else {
            0
        };
        let pts_offset_out = if plan.uses_seek() {
            (pts_offset_orig as f64 * plan.pts_offset_scale).round() as i64
        } else {
            0
        };
        let effective_seek_seq_frame = (plan.seek_out_frame as i64 - pts_offset_out).max(0) as u64;
        let discard_frames = if plan.uses_seek() {
            (plan.base_discard_frames as i64 + pts_offset_out).max(0) as u64
        } else {
            plan.base_discard_frames
        };
        let new_pipe = DonorDubPipe::spawn_with_hybrid_seek(
            &spec.source_path,
            spec.stream_index,
            spec.sample_rate,
            spec.channels,
            spec.pcm_format,
            spec.audio_filter.as_deref(),
            spec.threads,
            plan.fast_input_seek_ms,
            plan.fine_output_seek_s,
        )?;
        let old_pipe = std::mem::replace(&mut self.pipe, new_pipe);
        let _ = old_pipe.close(true);

        let skipped = if discard_frames > 0 {
            self.pipe.skip_frames(discard_frames, &mut self.scratch)?
        } else {
            0
        };
        let landed_frame = effective_seek_seq_frame.saturating_add(skipped);
        self.head_slot = 0;
        self.len_frames = 0;
        self.pipe_pos_frame = landed_frame;
        self.buf_start_frame = landed_frame;
        self.min_retain_frame = landed_frame;
        self.last_read_pos_frame = landed_frame;
        self.eof_total_frames = if skipped < discard_frames || self.pipe.hit_eof() {
            Some(landed_frame)
        } else {
            None
        };
        self.last_input_seek_ms = plan.fast_input_seek_ms;
        self.reseek_count += 1;
        let elapsed_s = t_reseek.elapsed().as_secs_f64();
        self.reseek_elapsed_s += elapsed_s;
        let is_rewind_to_zero = !plan.uses_seek() && discard_frames > 0;
        if is_rewind_to_zero {
            self.rewinds_to_zero += 1;
            self.rewind_to_zero_elapsed_s += elapsed_s;
        }
        tracing::info!(
            src = %spec.source_path.display(),
            target_frame,
            fast_input_seek_ms = ?plan.fast_input_seek_ms,
            fine_output_seek_s = ?plan.fine_output_seek_s,
            pts_offset_orig,
            discard_frames,
            is_scout = self.is_scout,
            rewind_to_zero = is_rewind_to_zero,
            elapsed_s = format!("{elapsed_s:.3}"),
            ring_buffer_hits = self.ring_buffer_hits,
            rewinds_to_zero = self.rewinds_to_zero,
            reseek_count = self.reseek_count,
            "re-seeked donor pipe directly on .mka without .wav fallback"
        );
        Ok(())
    }

    /// Advance the monotonic retention floor to `frame` without eagerly evicting
    /// already-buffered PCM history from the fixed-size circular ring buffer.
    ///
    /// Keeping already-allocated ring history warm until overwritten by newer
    /// frames uses zero extra RAM and allows short backward reads (`target < read_pos`)
    /// to hit the ring buffer directly instead of respawning FFmpeg / rewinding to `t = 0`.
    pub fn set_min_retain_frame(&mut self, frame: u64) {
        if frame > self.min_retain_frame {
            self.min_retain_frame = frame;
        }
    }

    /// Alias for [`Self::set_min_retain_frame`].
    pub fn discard_before(&mut self, frame: u64) {
        self.set_min_retain_frame(frame);
    }

    fn evict_front_frames(&mut self, drop_n: usize) {
        let actual = drop_n.min(self.len_frames);
        if actual > 0 {
            self.head_slot = (self.head_slot + actual) % self.cap_frames;
            self.len_frames -= actual;
            self.buf_start_frame += actual as u64;
        }
        if self.len_frames == 0 {
            self.head_slot = 0;
            self.buf_start_frame = self.pipe_pos_frame;
        }
        if self.buf_start_frame > self.min_retain_frame {
            self.min_retain_frame = self.buf_start_frame;
        }
    }

    fn fill_ring_until(&mut self, end_frame: u64) -> Result<()> {
        let frame_bytes = self.pipe.frame_bytes();
        while self.pipe_pos_frame < end_frame && self.eof_total_frames.is_none() {
            let rem = (end_frame - self.pipe_pos_frame) as usize;
            let tail_slot = (self.head_slot + self.len_frames) % self.cap_frames;
            let contig_free = (self.cap_frames - self.len_frames).min(self.cap_frames - tail_slot);
            let want = rem.min(contig_free);
            if want == 0 {
                self.evict_front_frames(rem.min(self.len_frames).max(1));
                continue;
            }
            let byte_lo = tail_slot * frame_bytes;
            let byte_hi = byte_lo + want * frame_bytes;
            let got = self
                .pipe
                .read_frames_raw(&mut self.ring[byte_lo..byte_hi], want)?;
            if got == 0 {
                self.eof_total_frames = Some(self.pipe_pos_frame);
                break;
            }
            self.len_frames += got;
            self.pipe_pos_frame += got as u64;
            if got < want && self.pipe.hit_eof() {
                self.eof_total_frames = Some(self.pipe_pos_frame);
                break;
            }
        }
        Ok(())
    }

    /// Advance `pipe_pos_frame` forward to `target_frame` (or EOF) while keeping
    /// the trailing `<= cap_frames` decoded frames in `self.ring`, preserving
    /// continuous rolling history with zero extra FFmpeg decoding.
    fn advance_pipe_preserving_ring(&mut self, target_frame: u64) -> Result<()> {
        if self.eof_total_frames.is_some() || target_frame <= self.pipe_pos_frame {
            return Ok(());
        }
        let to_advance = target_frame - self.pipe_pos_frame;
        if to_advance > self.cap_frames as u64 {
            let fast_skip = to_advance - self.cap_frames as u64;
            let skipped = self.pipe.skip_frames(fast_skip, &mut self.scratch)?;
            self.pipe_pos_frame += skipped;
            self.head_slot = 0;
            self.len_frames = 0;
            self.buf_start_frame = self.pipe_pos_frame;
            if self.buf_start_frame > self.min_retain_frame {
                self.min_retain_frame = self.buf_start_frame;
            }
            if skipped < fast_skip || self.pipe.hit_eof() {
                self.eof_total_frames = Some(self.pipe_pos_frame);
                return Ok(());
            }
        } else {
            let free = (self.cap_frames - self.len_frames) as u64;
            if to_advance > free {
                self.evict_front_frames((to_advance - free) as usize);
            }
        }
        self.fill_ring_until(target_frame)
    }

    fn record_ring_hit_if_backward(&mut self, start_frame: u64, req_end: u64) {
        if start_frame < self.min_retain_frame {
            self.min_retain_frame = start_frame;
        }
        if start_frame < self.last_read_pos_frame && start_frame < self.pipe_pos_frame {
            let back_frames = self.last_read_pos_frame.saturating_sub(start_frame);
            let from_ring = req_end.min(self.pipe_pos_frame).saturating_sub(start_frame);
            self.ring_buffer_hits += 1;
            self.ring_buffer_hit_frames = self.ring_buffer_hit_frames.saturating_add(from_ring);
            if back_frames > self.max_backward_hit_frames {
                self.max_backward_hit_frames = back_frames;
            }
            let sr = f64::from(self.sample_rate().max(1));
            if !self.is_scout && back_frames >= u64::from(self.sample_rate()) / 20 {
                tracing::info!(
                    target_frame = start_frame,
                    prev_read_frame = self.last_read_pos_frame,
                    write_pos_frame = self.pipe_pos_frame,
                    backward_s = format!("{:.3}", back_frames as f64 / sr),
                    ring_hit_s = format!("{:.3}", from_ring as f64 / sr),
                    ring_buffer_hits = self.ring_buffer_hits,
                    "served backward donor read directly from circular PCM ring buffer (0 ffmpeg rewind)"
                );
            } else {
                tracing::debug!(
                    target_frame = start_frame,
                    prev_read_frame = self.last_read_pos_frame,
                    write_pos_frame = self.pipe_pos_frame,
                    backward_s = format!("{:.3}", back_frames as f64 / sr),
                    ring_hit_s = format!("{:.3}", from_ring as f64 / sr),
                    is_scout = self.is_scout,
                    ring_buffer_hits = self.ring_buffer_hits,
                    "ring buffer backward hit"
                );
            }
        }
    }

    /// Ensure all donor frames up to `end_frame` (or until EOF) are loaded in the
    /// ring buffer. If the ring fills up, evicts only the oldest frames from the
    /// front (future backward reads within `[buf_start_frame .. pipe_pos_frame)`
    /// hit the ring directly; older reads transparently re-seek). If a forward skip
    /// exceeds the forward-reseek threshold, jumps immediately via direct `-ss`.
    pub fn ensure_buffered_until(&mut self, end_frame: u64) -> Result<()> {
        if self.eof_total_frames.is_some() || end_frame <= self.pipe_pos_frame {
            return Ok(());
        }

        // Direct `-ss` re-seek when skipping far forward (`> 30 s` non-filtered or `> 8 s` scout).
        if self.min_retain_frame > self.pipe_pos_frame {
            let skip_target = self.min_retain_frame.min(end_frame);
            if self.should_forward_reseek(skip_target) {
                self.reseek_to(skip_target)?;
                if self.pipe_pos_frame >= end_frame || self.eof_total_frames.is_some() {
                    return Ok(());
                }
            }
        }

        let need = end_frame - self.pipe_pos_frame;
        if need > self.cap_frames as u64 {
            let keep_start = end_frame - self.cap_frames as u64;
            if self.should_forward_reseek(keep_start) {
                self.reseek_to(keep_start)?;
                if self.pipe_pos_frame >= end_frame || self.eof_total_frames.is_some() {
                    return Ok(());
                }
            }
        }

        self.advance_pipe_preserving_ring(end_frame)
    }

    /// Return the 1 or 2 contiguous raw byte slices in `self.ring` covering the
    /// already-buffered frame range `[start_frame .. start_frame + frame_count)`.
    fn ring_slices(&self, start_frame: u64, frame_count: usize) -> (&[u8], &[u8]) {
        if frame_count == 0 {
            return (&[], &[]);
        }
        let frame_bytes = self.pipe.frame_bytes();
        let rel = (start_frame - self.buf_start_frame) as usize;
        let first_slot = (self.head_slot + rel) % self.cap_frames;
        let first_frames = frame_count.min(self.cap_frames - first_slot);
        let second_frames = frame_count - first_frames;
        let s1 = &self.ring[first_slot * frame_bytes..(first_slot + first_frames) * frame_bytes];
        let s2 = if second_frames > 0 {
            &self.ring[..second_frames * frame_bytes]
        } else {
            &[]
        };
        (s1, s2)
    }

    /// Convert raw interleaved PCM bytes (`s16le` or `f32le`) into `dst`, using the
    /// exact bit-identical scaling (`S16_TO_F32_SCALE`) as `WavStreamReader`.
    #[inline]
    fn decode_raw_bytes_into_f32(pcm_format: DubPcmFormat, raw: &[u8], dst: &mut [f32]) {
        match pcm_format {
            DubPcmFormat::S16Le => {
                for (slot, b) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                    *slot = i16::from_le_bytes([b[0], b[1]]) as f32 * S16_TO_F32_SCALE;
                }
            }
            DubPcmFormat::F32Le => {
                for (slot, b) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                    *slot = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
    }

    /// Read `frame_count` interleaved frames starting at `start_frame` into `dst`
    /// (`dst.len() == frame_count * channels`), zero-filling frames `< 0` or past EOF —
    /// automatically re-seeking on `.mka` whenever `start_frame` is behind the ring
    /// buffer or far ahead (`> 30 s`), and chunking reads larger than `cap_frames`.
    pub fn read_frames_into(
        &mut self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        let channels = self.channels();
        let total_samples = frame_count * channels;
        if dst.len() != total_samples {
            dst.resize(total_samples, 0.0_f32);
        }
        if frame_count == 0 {
            return Ok(());
        }

        let req_start = start_frame;
        let req_end = start_frame.saturating_add(frame_count as i64);
        if req_end <= 0 {
            dst.fill(0.0_f32);
            return Ok(());
        }

        let avail_req_start = req_start.max(0) as u64;
        let avail_req_end = req_end as u64;

        if let Some(eof) = self.eof_total_frames {
            if avail_req_start >= eof {
                dst.fill(0.0_f32);
                return Ok(());
            }
        }

        if avail_req_start < self.buf_start_frame || self.should_forward_reseek(avail_req_start) {
            self.reseek_to(avail_req_start)?;
        } else {
            self.record_ring_hit_if_backward(avail_req_start, avail_req_end);
        }

        let dst_frame_offset = (avail_req_start as i64 - req_start) as usize;
        let lead_samples = dst_frame_offset * channels;
        if lead_samples > 0 {
            dst[..lead_samples].fill(0.0_f32);
        }

        let pcm_format = self.pcm_format();
        let frame_bytes = self.frame_bytes();
        let mut cur = avail_req_start;
        let mut out_frame = dst_frame_offset;
        while cur < avail_req_end {
            let chunk = ((avail_req_end - cur) as usize).min(self.cap_frames);
            let chunk_end = cur + chunk as u64;
            self.ensure_buffered_until(chunk_end)?;
            let avail_end = chunk_end.min(self.pipe_pos_frame);
            if avail_end <= cur {
                break;
            }
            let got = (avail_end - cur) as usize;
            let (s1, s2) = self.ring_slices(cur, got);
            let first_samples = (s1.len() / frame_bytes) * channels;
            let out_lo = out_frame * channels;
            let out_hi = (out_frame + got) * channels;
            let target = &mut dst[out_lo..out_hi];
            Self::decode_raw_bytes_into_f32(pcm_format, s1, &mut target[..first_samples]);
            if !s2.is_empty() {
                Self::decode_raw_bytes_into_f32(pcm_format, s2, &mut target[first_samples..]);
            }
            cur += got as u64;
            out_frame += got;
            if self.eof_total_frames.is_some() && cur >= self.pipe_pos_frame {
                break;
            }
        }

        self.last_read_pos_frame = cur;
        let body_end_samples = out_frame * channels;
        if body_end_samples < total_samples {
            dst[body_end_samples..].fill(0.0_f32);
        }
        Ok(())
    }

    /// Snapshot up to `frame_count` raw in-bounds PCM bytes starting at `start_frame`
    /// into `dst` (returning the actual number of frames copied, `< frame_count` only
    /// on EOF). Re-seeks directly on `.mka` if `start_frame` is behind the ring or
    /// far ahead (`> 30 s`).
    pub fn read_raw_frames_into(
        &mut self,
        start_frame: u64,
        frame_count: usize,
        dst: &mut Vec<u8>,
    ) -> Result<usize> {
        dst.clear();
        if frame_count == 0 {
            return Ok(0);
        }
        if let Some(eof) = self.eof_total_frames {
            if start_frame >= eof {
                return Ok(0);
            }
        }
        let req_end = start_frame.saturating_add(frame_count as u64);
        if start_frame < self.buf_start_frame || self.should_forward_reseek(start_frame) {
            self.reseek_to(start_frame)?;
        } else {
            self.record_ring_hit_if_backward(start_frame, req_end);
        }
        dst.reserve(frame_count.saturating_mul(self.frame_bytes()));
        let mut cur = start_frame;
        let mut copied = 0usize;
        while cur < req_end {
            let chunk = ((req_end - cur) as usize).min(self.cap_frames);
            let chunk_end = cur + chunk as u64;
            self.ensure_buffered_until(chunk_end)?;
            let avail_end = chunk_end.min(self.pipe_pos_frame);
            if avail_end <= cur {
                break;
            }
            let got = (avail_end - cur) as usize;
            let (s1, s2) = self.ring_slices(cur, got);
            dst.extend_from_slice(s1);
            dst.extend_from_slice(s2);
            cur += got as u64;
            copied += got;
            if self.eof_total_frames.is_some() && cur >= self.pipe_pos_frame {
                break;
            }
        }
        self.last_read_pos_frame = cur;
        Ok(copied)
    }

    /// Stream up to `frame_count` raw interleaved PCM frames starting at `start_frame`
    /// directly into `writer` (`write_raw_s16le_bytes` / `write_raw_le_f32_bytes`),
    /// always preserving the trailing `<= cap_frames` frames in the circular ring
    /// buffer so subsequent backward reads inside the ring window hit RAM directly
    /// with zero FFmpeg respawn.
    pub fn copy_raw_frames_to<S: PcmBlockSink>(
        &mut self,
        start_frame: u64,
        frame_count: usize,
        retain_from_frame: u64,
        writer: &mut S,
    ) -> Result<usize> {
        if frame_count == 0 {
            return Ok(0);
        }
        if let Some(eof) = self.eof_total_frames {
            if start_frame >= eof {
                return Ok(0);
            }
        }
        let target_end = start_frame.saturating_add(frame_count as u64);
        if start_frame < self.buf_start_frame || self.should_forward_reseek(start_frame) {
            self.reseek_to(start_frame)?;
        } else {
            self.record_ring_hit_if_backward(start_frame, target_end);
        }

        let pcm_format = self.pcm_format();
        let frame_bytes = self.frame_bytes();
        let write_raw = |writer: &mut S, bytes: &[u8]| -> Result<()> {
            if bytes.is_empty() {
                return Ok(());
            }
            match pcm_format {
                DubPcmFormat::S16Le => writer.write_raw_s16le_bytes(bytes),
                DubPcmFormat::F32Le => writer.write_raw_le_f32_bytes(bytes),
            }
        };

        let mut written = 0usize;
        let mut cur = start_frame;
        let effective_retain = retain_from_frame.max(self.min_retain_frame);

        // 1. Emit any prefix already sitting in `self.ring` (up to `write_pos`).
        if cur < self.pipe_pos_frame {
            let from_ring = (target_end.min(self.pipe_pos_frame) - cur) as usize;
            let (s1, s2) = self.ring_slices(cur, from_ring);
            write_raw(writer, s1)?;
            write_raw(writer, s2)?;
            cur += from_ring as u64;
            written += from_ring;
        }

        if cur >= target_end || self.eof_total_frames.is_some() {
            self.last_read_pos_frame = cur;
            let floor = cur.min(effective_retain);
            if floor > self.min_retain_frame {
                self.min_retain_frame = floor;
            }
            return Ok(written);
        }

        // 2. If `cur > self.pipe_pos_frame`, re-seek (> 30 s non-filtered / > 8 s scout)
        //    or advance forward while keeping the trailing `<= cap_frames` in `self.ring`.
        if cur > self.pipe_pos_frame {
            if effective_retain >= cur && self.should_forward_reseek(cur) {
                self.reseek_to(cur)?;
                if self.eof_total_frames.is_some() {
                    self.last_read_pos_frame = self.pipe_pos_frame;
                    return Ok(written);
                }
            } else {
                self.advance_pipe_preserving_ring(cur)?;
                if self.pipe_pos_frame < cur || self.eof_total_frames.is_some() {
                    self.last_read_pos_frame = self.pipe_pos_frame.min(cur);
                    return Ok(written);
                }
            }
        }

        debug_assert_eq!(cur, self.pipe_pos_frame);

        // 3. Stream directly through `self.ring` in <= 256 KiB chunks (zero extra copy
        //    vs scratch passthrough) so the trailing `cap_frames` of post-filter PCM
        //    ALWAYS remain hot in RAM for instant backward lookback.
        let chunk_frames = (DONOR_DUB_PIPE_BUF_BYTES / frame_bytes)
            .max(1)
            .min(self.cap_frames);
        while cur < target_end && self.eof_total_frames.is_none() {
            let step = ((target_end - cur) as usize).min(chunk_frames);
            let step_end = cur + step as u64;
            self.advance_pipe_preserving_ring(step_end)?;
            let avail_end = step_end.min(self.pipe_pos_frame);
            if avail_end <= cur {
                break;
            }
            let got = (avail_end - cur) as usize;
            let (s1, s2) = self.ring_slices(cur, got);
            write_raw(writer, s1)?;
            write_raw(writer, s2)?;
            cur += got as u64;
            written += got;
        }

        self.last_read_pos_frame = cur;
        let floor = cur.min(effective_retain);
        if floor > self.min_retain_frame {
            self.min_retain_frame = floor;
        }
        Ok(written)
    }

    /// Close the underlying [`DonorDubPipe`] cleanly and reap FFmpeg.
    pub fn close(self, allow_early_stop: bool) -> Result<()> {
        let eof = self.eof_total_frames.is_some() || self.pipe.hit_eof();
        self.pipe.close(allow_early_stop && !eof)
    }
}

impl PcmFrameSource for WindowedDonorPipe {
    fn sample_rate(&self) -> u32 {
        WindowedDonorPipe::sample_rate(self)
    }

    fn channels(&self) -> usize {
        WindowedDonorPipe::channels(self)
    }

    fn known_total_frames(&self) -> Option<u64> {
        self.eof_total_frames
    }

    fn read_frames_into(
        &mut self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        WindowedDonorPipe::read_frames_into(self, start_frame, frame_count, dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav;
    use hound::{SampleFormat, WavSpec};
    use tempfile::tempdir;

    fn has_ffmpeg() -> bool {
        crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn write_sine_wav(path: &Path, sr: u32, channels: u16, duration_s: f64) {
        let frames = (duration_s * sr as f64).round() as usize;
        let chans = channels as usize;
        let mut samples = Vec::with_capacity(frames * chans);
        for f in 0..frames {
            let t = f as f64 / sr as f64;
            let v = (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.4;
            for _ in 0..chans {
                samples.push(v);
            }
        }
        let spec = WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        wav::write_interleaved_f32(path, &samples, &spec).expect("write test wav");
    }

    #[test]
    fn select_method_uses_pure_resample_up_to_5_pct_unless_keep_pitch() {
        // 23.976 <-> 24.000 (~0.1%)
        assert_eq!(
            select_fps_adjust_method(1.001001, false),
            FpsAdjustMethod::PureResample
        );
        assert_eq!(
            select_fps_adjust_method(0.999001, false),
            FpsAdjustMethod::PureResample
        );
        // 23.976 <-> 25.000 (~4.27% / ~4.10%)
        assert_eq!(
            select_fps_adjust_method(25.0 / (24_000.0 / 1001.0), false),
            FpsAdjustMethod::PureResample
        );
        assert_eq!(
            select_fps_adjust_method((24_000.0 / 1001.0) / 25.0, false),
            FpsAdjustMethod::PureResample
        );
        // keep_pitch overrides pure resample even within 5%
        assert_eq!(
            select_fps_adjust_method(25.0 / (24_000.0 / 1001.0), true),
            FpsAdjustMethod::KeepPitch
        );
        // Beyond 5% always uses pitch-preserving method
        assert_eq!(
            select_fps_adjust_method(1.06, false),
            FpsAdjustMethod::KeepPitch
        );
        assert_eq!(
            select_fps_adjust_method(0.94, false),
            FpsAdjustMethod::KeepPitch
        );
    }

    #[test]
    fn filter_builder_uses_inverse_ratio_for_asetrate_and_atempo() {
        // ratio = 25/24 > 1.0 (lengthen donor): factor = 24/25 = 0.96 < 1.0.
        let ratio = 25.0 / 24.0;
        let pure = build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::PureResample, None);
        assert_eq!(pure, "asetrate=48000*0.9600000000,aresample=48000");

        let keep = build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::KeepPitch, None);
        assert_eq!(keep, "atempo=0.9600000000");

        // Anchor with 6ch 48kHz input downmixes to mono in float domain and resamples to 16kHz
        // in one command using fast filter_size=32 (while 48kHz dub filter above keeps default quality).
        let anchor_48 =
            build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::PureResample, Some(16_000));
        assert_eq!(
            anchor_48,
            "aformat=channel_layouts=mono:sample_fmts=fltp|flt,asetrate=48000*0.9600000000,aresample=16000:filter_size=32"
        );
        let anchor_kp =
            build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::KeepPitch, Some(16_000));
        assert_eq!(
            anchor_kp,
            "aformat=channel_layouts=mono:sample_fmts=fltp|flt,atempo=0.9600000000,aresample=16000:filter_size=32"
        );
    }

    #[test]
    fn anchor_fps_filter_uses_filter_size_32_while_dub_48k_preserves_default_quality() {
        let ratio = 25.0 / (24_000.0 / 1001.0);

        // 1. Dub filters (anchor_target_rate = None) at 48 kHz must NEVER use filter_size=32.
        let dub_pure = build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::PureResample, None);
        assert!(dub_pure.contains("asetrate=48000*"));
        assert!(dub_pure.ends_with(",aresample=48000"));
        assert!(
            !dub_pure.contains("filter_size"),
            "48 kHz dub filter must keep default libswresample quality: {dub_pure}"
        );

        let dub_keep = build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::KeepPitch, None);
        assert!(dub_keep.starts_with("atempo="));
        assert!(!dub_keep.contains("filter_size"));

        // 2. Anchor filters (anchor_target_rate = Some(16_000)) must include :filter_size=32.
        let anchor_pure_48 =
            build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::PureResample, Some(16_000));
        assert!(
            anchor_pure_48.ends_with(",aresample=16000:filter_size=32"),
            "48k anchor PureResample filter must end with aresample=16000:filter_size=32, got: {anchor_pure_48}"
        );
        let combined_pure = build_anchor_resample_af(16_000, Some(&anchor_pure_48));
        assert!(combined_pure.contains("aresample=16000:filter_size=32"));
        assert_eq!(combined_pure.matches("aresample=").count(), 1);

        let anchor_pure_44k =
            build_fps_audio_filter(44_100, ratio, FpsAdjustMethod::PureResample, Some(16_000));
        assert!(anchor_pure_44k.contains("aresample=48000:filter_size=32"));
        assert!(anchor_pure_44k.ends_with(",aresample=16000:filter_size=32"));

        let anchor_keep =
            build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::KeepPitch, Some(16_000));
        assert!(anchor_keep.contains("atempo="));
        assert!(
            anchor_keep.ends_with(",aresample=16000:filter_size=32"),
            "anchor KeepPitch filter must end with aresample=16000:filter_size=32, got: {anchor_keep}"
        );
        let combined_keep = build_anchor_resample_af(16_000, Some(&anchor_keep));
        assert!(combined_keep.contains("aresample=16000:filter_size=32"));
        assert_eq!(combined_keep.matches("aresample=").count(), 1);
    }

    #[test]
    fn asetrate_direction_lengthens_for_ratio_gt_1_and_shortens_for_ratio_lt_1() {
        if !has_ffmpeg() {
            eprintln!("skipping ffmpeg direction test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let in_wav = dir.path().join("in_51.wav");
        let in_dur = 2.0_f64;
        // 6-channel (5.1) 48 kHz WAV to verify all original channels are preserved.
        write_sine_wav(&in_wav, 48_000, 6, in_dur);

        // Case 1: PAL donor (25 fps) -> Film master (23.976 fps): ratio ≈ 1.0427083 > 1.0.
        // Donor audio MUST become LONGER (target ≈ 2.0854 s), never shorter!
        let pal_to_film = 25.0 / (24_000.0 / 1001.0);
        let out_long = dir.path().join("out_long.wav");
        let method = adjust_fps_wav(&in_wav, &out_long, pal_to_film, false, None, &|_| {})
            .expect("pure resample PAL->film");
        assert_eq!(method, FpsAdjustMethod::PureResample);
        let info_long = wav::probe_frames(&out_long).expect("probe out_long");
        assert_eq!(info_long.channels, 6, "5.1 channels must be preserved");
        assert_eq!(info_long.sample_rate, 48_000, "sample rate must stay 48kHz");
        let dur_long = info_long.frames as f64 / info_long.sample_rate as f64;
        let expected_long = in_dur * pal_to_film;
        assert!(
            dur_long > in_dur && (dur_long - expected_long).abs() < 0.01,
            "ratio > 1.0 must LENGTHEN donor: got {dur_long:.4}s, expected {expected_long:.4}s"
        );

        // Case 2: Film donor (23.976 fps) -> PAL master (25 fps): ratio ≈ 0.959041 < 1.0.
        // Donor audio MUST become SHORTER (target ≈ 1.9181 s), never longer!
        let film_to_pal = (24_000.0 / 1001.0) / 25.0;
        let out_short = dir.path().join("out_short.wav");
        let method = adjust_fps_wav(&in_wav, &out_short, film_to_pal, false, None, &|_| {})
            .expect("pure resample film->PAL");
        assert_eq!(method, FpsAdjustMethod::PureResample);
        let info_short = wav::probe_frames(&out_short).expect("probe out_short");
        assert_eq!(info_short.channels, 6);
        assert_eq!(info_short.sample_rate, 48_000);
        let dur_short = info_short.frames as f64 / info_short.sample_rate as f64;
        let expected_short = in_dur * film_to_pal;
        assert!(
            dur_short < in_dur && (dur_short - expected_short).abs() < 0.01,
            "ratio < 1.0 must SHORTEN donor: got {dur_short:.4}s, expected {expected_short:.4}s"
        );

        // Case 3: keep_pitch = true uses atempo and applies the exact same direction.
        let out_kp = dir.path().join("out_keep_pitch.wav");
        let method_kp = adjust_fps_wav(&in_wav, &out_kp, pal_to_film, true, None, &|_| {})
            .expect("keep_pitch PAL->film");
        assert_eq!(method_kp, FpsAdjustMethod::KeepPitch);
        let info_kp = wav::probe_frames(&out_kp).expect("probe out_kp");
        assert_eq!(info_kp.channels, 6);
        assert_eq!(info_kp.sample_rate, 48_000);
        let dur_kp = info_kp.frames as f64 / info_kp.sample_rate as f64;
        assert!(
            (dur_kp - expected_long).abs() < 0.02,
            "keep_pitch must match direction: got {dur_kp:.4}s, expected {expected_long:.4}s"
        );

        // Case 4: anchor downmix + downsample in the same FFmpeg command.
        let out_anchor = dir.path().join("out_anchor.wav");
        let method_anc = adjust_fps_wav(
            &in_wav,
            &out_anchor,
            pal_to_film,
            false,
            Some(16_000),
            &|_| {},
        )
        .expect("anchor resample + mono + downsample");
        assert_eq!(method_anc, FpsAdjustMethod::PureResample);
        let info_anc = wav::probe_frames(&out_anchor).expect("probe out_anchor");
        assert_eq!(info_anc.channels, 1, "anchor must be downmixed to mono");
        assert_eq!(
            info_anc.sample_rate, 16_000,
            "anchor must be downsampled to anchor_rate"
        );
        let dur_anc = info_anc.frames as f64 / info_anc.sample_rate as f64;
        assert!(
            (dur_anc - expected_long).abs() < 0.01,
            "anchor duration mismatch: got {dur_anc:.4}s, expected {expected_long:.4}s"
        );
    }

    #[test]
    fn single_pass_donor_extraction_matches_separate_extractions_bit_exact() {
        if !has_ffmpeg() {
            eprintln!("skipping single-pass extraction test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let wav_a = dir.path().join("src_a.wav");
        let wav_b = dir.path().join("src_b.wav");
        let donor_mkv = dir.path().join("donor.mkv");
        write_sine_wav(&wav_a, 48_000, 2, 1.0);
        write_sine_wav(&wav_b, 48_000, 6, 1.0);

        // Mux two audio streams into an MKV container (stream 0 = stereo, stream 1 = 5.1).
        let mux = crate::binpath::ffmpeg_command()
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&wav_a)
            .arg("-i")
            .arg(&wav_b)
            .args(["-map", "0:a", "-map", "1:a", "-c:a", "flac"])
            .arg(&donor_mkv)
            .output()
            .expect("mux test mkv");
        assert!(
            mux.status.success(),
            "failed to mux test mkv: {}",
            String::from_utf8_lossy(&mux.stderr)
        );

        // Single-pass extraction: anchor = stream 0 (16 kHz mono), dubs = stream 0 + stream 1.
        // Including stream 0 as both anchor AND dub also exercises --include-donor-anchor.
        let sp_anchor = dir.path().join("sp_anchor.wav");
        let sp_dub0 = dir.path().join("sp_dub0.wav");
        let sp_dub1 = dir.path().join("sp_dub1.wav");
        extract_donor_tracks_single_pass(
            &donor_mkv,
            0,
            16_000,
            &sp_anchor,
            &[
                DonorDubOutput {
                    stream_index: 0,
                    out_path: &sp_dub0,
                },
                DonorDubOutput {
                    stream_index: 1,
                    out_path: &sp_dub1,
                },
            ],
        )
        .expect("single-pass extraction");

        // Reference separate extractions.
        let sep_anchor = dir.path().join("sep_anchor.wav");
        let sep_dub0 = dir.path().join("sep_dub0.wav");
        let sep_dub1 = dir.path().join("sep_dub1.wav");
        extract_anchor(&donor_mkv, 0, 16_000, &sep_anchor).expect("sep anchor");
        extract_dub(&donor_mkv, 0, &sep_dub0).expect("sep dub0");
        extract_dub(&donor_mkv, 1, &sep_dub1).expect("sep dub1");

        assert_eq!(
            std::fs::read(&sp_anchor).unwrap(),
            std::fs::read(&sep_anchor).unwrap(),
            "single-pass anchor WAV must match separate extract_anchor bit-exact"
        );
        assert_eq!(
            std::fs::read(&sp_dub0).unwrap(),
            std::fs::read(&sep_dub0).unwrap(),
            "single-pass dub 0 WAV must match separate extract_dub bit-exact"
        );
        assert_eq!(
            std::fs::read(&sp_dub1).unwrap(),
            std::fs::read(&sep_dub1).unwrap(),
            "single-pass dub 1 WAV must match separate extract_dub bit-exact"
        );
    }

    #[test]
    fn opus_pipe_encoder_args_zero_filter_layout_and_sample_rate() {
        // Stereo 48 kHz: s16le, mapping_family 0, zero -af, no output -ar resample.
        let args_48 = build_pipe_encoder_args(48_000, 2, DubCodec::Opus, Some(128), 0, None);
        assert!(!args_48.iter().any(|a| a == "-af"));
        assert_eq!(args_48.iter().filter(|a| *a == "-ar").count(), 1);
        assert!(args_48.windows(2).any(|w| w == ["-f", "s16le"]));
        assert!(args_48.windows(2).any(|w| w == ["-ch_layout", "stereo"]));
        assert!(args_48.windows(2).any(|w| w == ["-c:a", "libopus"]));
        assert!(args_48.windows(2).any(|w| w == ["-b:a", "128k"]));
        assert!(args_48.windows(2).any(|w| w == ["-vbr", "on"]));
        assert!(args_48.windows(2).any(|w| w == ["-compression_level", "0"]));
        assert!(args_48.windows(2).any(|w| w == ["-frame_duration", "60"]));
        assert!(args_48.windows(2).any(|w| w == ["-application", "audio"]));
        assert!(args_48.windows(2).any(|w| w == ["-mapping_family", "0"]));
        assert!(args_48.windows(2).any(|w| w == ["-f", "matroska"]));

        // Stereo 44.1 kHz: non-native rate adds output -ar 48000, still zero -af.
        let args_44 = build_pipe_encoder_args(44_100, 2, DubCodec::Opus, Some(128), 0, None);
        assert!(!args_44.iter().any(|a| a == "-af"));
        assert!(args_44.windows(2).any(|w| w == ["-ar", "44100"]));
        assert!(args_44.windows(2).any(|w| w == ["-ar", "48000"]));

        // 5.1 48 kHz: explicit 5.1 layout, mapping_family 1, zero -af, single -ar.
        let args_51 = build_pipe_encoder_args(48_000, 6, DubCodec::Opus, Some(256), 0, None);
        assert!(!args_51.iter().any(|a| a == "-af"));
        assert_eq!(args_51.iter().filter(|a| *a == "-ar").count(), 1);
        assert!(args_51.windows(2).any(|w| w == ["-ch_layout", "5.1"]));
        assert!(args_51.windows(2).any(|w| w == ["-b:a", "256k"]));
        assert!(args_51.windows(2).any(|w| w == ["-compression_level", "0"]));
        assert!(args_51.windows(2).any(|w| w == ["-frame_duration", "60"]));
        assert!(args_51.windows(2).any(|w| w == ["-mapping_family", "1"]));

        // Active filter passes through when requested.
        let args_af =
            build_pipe_encoder_args(48_000, 6, DubCodec::Opus, Some(256), 5, Some("atempo=1.04"));
        assert!(args_af.windows(2).any(|w| w == ["-af", "atempo=1.04"]));
        assert!(args_af.windows(2).any(|w| w == ["-compression_level", "5"]));
    }

    #[test]
    fn pipe_audio_encoder_opus_encodes_stereo_48k_44k_and_51_48k_mka() {
        if !has_ffmpeg() {
            eprintln!("skipping Opus PipeAudioEncoder test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let cases: &[(&str, u16, u32, u32)] = &[
            ("stereo_48k", 2, 48_000, 128),
            ("stereo_44k", 2, 44_100, 128),
            ("surround_51_48k", 6, 48_000, 256),
        ];

        for &(label, channels, sr, bitrate_kbps) in cases {
            let out_mka = dir.path().join(format!("{label}.mka"));
            let mut enc = PipeAudioEncoder::spawn(
                sr,
                channels,
                DubCodec::Opus,
                Some(bitrate_kbps),
                0,
                None,
                &out_mka,
            )
            .unwrap_or_else(|e| panic!("spawn Opus PipeAudioEncoder ({label}): {e}"));

            // Stream 1.5 s split across all three PcmBlockSink entry points:
            // 0.5 s raw LE f32 bytes + 0.5 s f32 samples + 0.5 s silence frames.
            let part_frames = (sr as f64 * 0.5).round() as usize;
            let chans = channels as usize;

            let mut raw_bytes = Vec::with_capacity(part_frames * chans * 4);
            for f in 0..part_frames {
                let t = f as f64 / sr as f64;
                let v = (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.35;
                for _ in 0..chans {
                    raw_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            enc.write_raw_le_f32_bytes(&raw_bytes)
                .unwrap_or_else(|e| panic!("write_raw_le_f32_bytes ({label}): {e}"));

            let mut samples = Vec::with_capacity(part_frames * chans);
            for f in 0..part_frames {
                let t = (f + part_frames) as f64 / sr as f64;
                let v = (2.0 * std::f64::consts::PI * 660.0 * t).sin() as f32 * 0.35;
                for _ in 0..chans {
                    samples.push(v);
                }
            }
            enc.write_samples(&samples)
                .unwrap_or_else(|e| panic!("write_samples ({label}): {e}"));

            enc.write_silence_frames(part_frames)
                .unwrap_or_else(|e| panic!("write_silence_frames ({label}): {e}"));
            enc.finalize()
                .unwrap_or_else(|e| panic!("finalize Opus encoder ({label}): {e}"));

            assert!(
                out_mka.exists() && std::fs::metadata(&out_mka).unwrap().len() > 0,
                "expected non-empty .mka output for {label}"
            );

            // Verify Matroska audio stream metadata via ffprobe.
            let streams = crate::ffprobe::list_audio_streams(&out_mka)
                .unwrap_or_else(|e| panic!("ffprobe {label}.mka: {e}"));
            assert_eq!(streams.len(), 1, "{label}: expected 1 audio stream");
            assert_eq!(streams[0].codec_name, "opus", "{label}: codec must be opus");
            assert_eq!(
                streams[0].channels, channels as u32,
                "{label}: channel count mismatch"
            );

            // Decode back to WAV to verify bitstream validity and exact duration.
            let decoded_wav = dir.path().join(format!("{label}_decoded.wav"));
            let dec = crate::binpath::ffmpeg_command()
                .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
                .arg(&out_mka)
                .args(["-c:a", "pcm_f32le", "-f", "wav"])
                .arg(&decoded_wav)
                .output()
                .expect("decode opus mka");
            assert!(
                dec.status.success(),
                "decode {label}.mka failed: {}",
                String::from_utf8_lossy(&dec.stderr)
            );
            let info = wav::probe_frames(&decoded_wav).expect("probe decoded wav");
            assert_eq!(info.channels, channels, "{label}: decoded channels mismatch");
            assert_eq!(
                info.sample_rate, 48_000,
                "{label}: Opus output must decode at 48000 Hz"
            );
            let dur_s = info.frames as f64 / info.sample_rate as f64;
            let expected_s = (part_frames * 3) as f64 / sr as f64;
            assert!(
                (dur_s - expected_s).abs() < 0.05,
                "{label}: decoded duration {dur_s:.4}s diverged from expected {expected_s:.4}s"
            );
        }
    }

    #[test]
    fn remux_args_fuse_queues_probe_and_bit_exact_copy() {
        let master = Path::new("/storage/emulated/0/Movies/master.mkv");
        let synced_dub = SyncedDub {
            donor_index: 2,
            wav: PathBuf::from("/tmp/dubsync-xyz/synced_dub_2.mka"),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let dubs = [DubForRemux {
            synced: &synced_dub,
            language: Some("por".to_string()),
            title: Some("Portuguese".to_string()),
        }];
        let out_part = Path::new("/storage/emulated/0/Movies/.out.mkv.123.part.mkv");

        // Case 1: FFmpeg 7/8 style (both input & output -thread_queue_size).
        let args_both: Vec<String> = build_remux_args(
            master,
            Some(1),
            Some("eng"),
            &dubs,
            out_part,
            Some(120.0),
            DubCodec::Opus,
            &[Some(256)],
            0,
            true,
            1,
            None,
            &[],
            ThreadQueueSupport {
                input: true,
                output: true,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        let master_i = args_both
            .iter()
            .position(|a| a == master.to_str().unwrap())
            .expect("master video input present");
        // Master video input (Input 0) must have -thread_queue_size 4096 -an -sn right before -i,
        // and NO -probesize/-analyzeduration before it.
        assert_eq!(
            &args_both[master_i - 5..=master_i],
            [
                "-thread_queue_size",
                "4096",
                "-an",
                "-sn",
                "-i",
                master.to_str().unwrap()
            ]
        );
        assert!(
            !args_both[..master_i]
                .iter()
                .any(|a| a == "-probesize" || a == "-analyzeduration"),
            "must NOT restrict probesize/analyzeduration on master_file"
        );

        // Master audio input (Input 1) must be decoupled right after video input with -vn -sn -dn.
        let master_audio_i = args_both[master_i + 1..]
            .iter()
            .position(|a| a == master.to_str().unwrap())
            .map(|rel| master_i + 1 + rel)
            .expect("decoupled master audio input present");
        assert_eq!(
            &args_both[master_audio_i - 6..=master_audio_i],
            [
                "-thread_queue_size",
                "1024",
                "-vn",
                "-sn",
                "-dn",
                "-i",
                master.to_str().unwrap()
            ]
        );

        let dub_i = args_both
            .iter()
            .position(|a| a == synced_dub.wav.to_str().unwrap())
            .expect("synced dub input present");
        assert_eq!(
            &args_both[dub_i - 7..=dub_i],
            [
                "-probesize",
                "256k",
                "-analyzeduration",
                "500000",
                "-thread_queue_size",
                "1024",
                "-i",
                synced_dub.wav.to_str().unwrap()
            ]
        );

        // Bit-exact copy for video (0:v), decoupled master audio (1:1), pre-encoded dub (2:a),
        // decoupled fallback master subs (3:s), attachments, chapters, metadata.
        assert!(args_both.windows(2).any(|w| w == ["-map", "0:v"]));
        assert!(args_both.windows(2).any(|w| w == ["-map", "1:1"]));
        assert!(args_both.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(args_both.windows(2).any(|w| w == ["-map", "3:s"]));
        assert!(args_both.windows(2).any(|w| w == ["-map", "0:t?"]));
        assert!(args_both.windows(2).any(|w| w == ["-map_metadata", "0"]));
        assert!(args_both.windows(2).any(|w| w == ["-map_chapters", "0"]));
        assert!(args_both.windows(2).any(|w| w == ["-c:v", "copy"]));
        assert!(args_both.windows(2).any(|w| w == ["-c:a:0", "copy"]));
        assert!(args_both.windows(2).any(|w| w == ["-c:a:1", "copy"]));
        assert!(args_both.windows(2).any(|w| w == ["-c:s:0", "copy"]));
        assert!(args_both.windows(2).any(|w| w == ["-c:t", "copy"]));

        // Output queue + bounded 2s interleave delta + timestamp/Matroska fast-seek flags
        // + matroska muxer directly before staging output path.
        let tail = &args_both[args_both.len() - 21..];
        assert_eq!(
            tail,
            [
                "-max_interleave_delta",
                "2000000",
                "-thread_queue_size",
                "4096",
                "-avoid_negative_ts",
                "auto",
                "-cues_to_front",
                "1",
                "-reserve_index_space",
                "1000k",
                "-cluster_size_limit",
                "2M",
                "-cluster_time_limit",
                "3000",
                "-write_crc32",
                "0",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
                out_part.to_str().unwrap()
            ]
        );

        // Case 2: FFmpeg 9+ style (output-only -thread_queue_size).
        let args_out_only: Vec<String> = build_remux_args(
            master,
            Some(1),
            Some("eng"),
            &dubs,
            out_part,
            None,
            DubCodec::Opus,
            &[Some(256)],
            0,
            false,
            0,
            None,
            &[],
            ThreadQueueSupport {
                input: false,
                output: true,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            args_out_only
                .iter()
                .filter(|a| *a == "-thread_queue_size")
                .count(),
            1
        );
        assert!(args_out_only
            .windows(2)
            .any(|w| w == ["-probesize", "256k"]));
        assert!(args_out_only
            .windows(2)
            .any(|w| w == ["-analyzeduration", "500000"]));
        assert_eq!(
            &args_out_only[args_out_only.len() - 19..],
            [
                "-thread_queue_size",
                "4096",
                "-avoid_negative_ts",
                "auto",
                "-cues_to_front",
                "1",
                "-reserve_index_space",
                "1000k",
                "-cluster_size_limit",
                "2M",
                "-cluster_time_limit",
                "3000",
                "-write_crc32",
                "0",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
                out_part.to_str().unwrap()
            ]
        );
    }

    #[test]
    fn remux_writes_in_same_parent_dir_commits_atomically_and_cleans_partial_on_error() {
        let final_out = Path::new("/storage/emulated/0/Movies/episode.synced.mkv");
        let staging = remux_staging_path(final_out);
        assert_eq!(staging.parent(), final_out.parent());
        let name = staging.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with('.'));
        assert!(name.ends_with(".part.mkv"));

        if !has_ffmpeg() {
            eprintln!("skipping real remux test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let master_mkv = dir.path().join("master.mkv");
        let dub_mka = dir.path().join("synced_dub_1.mka");
        let out_dir = dir.path().join("out_target");
        std::fs::create_dir_all(&out_dir).unwrap();
        let output_mkv = out_dir.join("final.mkv");

        // Build tiny synthetic master (video + 1 FLAC audio) and pre-encoded Opus dub (.mka).
        let mk_master = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=24:duration=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.5",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "flac",
            ])
            .arg(&master_mkv)
            .output()
            .expect("create synthetic master");
        assert!(
            mk_master.status.success(),
            "master build failed: {}",
            String::from_utf8_lossy(&mk_master.stderr)
        );

        let mut enc = PipeAudioEncoder::spawn(
            48_000,
            2,
            DubCodec::Opus,
            Some(128),
            0,
            None,
            &dub_mka,
        )
        .expect("spawn opus pipe encoder");
        enc.write_silence_frames(24_000).expect("write silence");
        enc.finalize().expect("finalize opus");

        let synced_dub = SyncedDub {
            donor_index: 1,
            wav: dub_mka,
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let for_remux = [DubForRemux {
            synced: &synced_dub,
            language: Some("por".to_string()),
            title: Some("Dub PT".to_string()),
        }];

        remux(
            &master_mkv,
            Some(1),
            Some("eng"),
            &for_remux,
            &output_mkv,
            Some(0.5),
            &|_| {},
            DubCodec::Opus,
            &[Some(128)],
            0,
            true,
            None,
            &[],
        )
        .expect("real remux must succeed");

        assert!(output_mkv.exists(), "final MKV must exist after O(1) rename");
        assert!(
            !remux_staging_path(&output_mkv).exists(),
            "staging .part.mkv must not remain after commit"
        );
        let streams = crate::ffprobe::list_audio_streams(&output_mkv).expect("probe remuxed mkv");
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0].codec_name, "flac");
        assert_eq!(streams[1].codec_name, "opus");

        // Error case: bogus dub input must fail and remove any partial .part.mkv.
        let bad_dub = SyncedDub {
            donor_index: 1,
            wav: dir.path().join("does_not_exist.mka"),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let bad_remux = [DubForRemux {
            synced: &bad_dub,
            language: None,
            title: None,
        }];
        let fail_out = out_dir.join("should_not_exist.mkv");
        let res = remux(
            &master_mkv,
            Some(1),
            Some("eng"),
            &bad_remux,
            &fail_out,
            None,
            &|_| {},
            DubCodec::Opus,
            &[Some(128)],
            0,
            false,
            None,
            &[],
        );
        assert!(res.is_err(), "remux with missing input must fail");
        assert!(!fail_out.exists(), "failed remux must not create final output");
        assert!(
            !remux_staging_path(&fail_out).exists(),
            "failed remux must clean up partial .part.mkv"
        );
    }

    #[test]
    fn extraction_args_pass_threads_2_before_input_and_select_s16le_for_opus() {
        let src = Path::new("/tmp/donor.mkv");
        let anchor_out = Path::new("/tmp/donor_anchor.wav");
        let dub_out = Path::new("/tmp/donor_dub_1.wav");

        let to_strings = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        // 1. Anchor extraction: -threads 2 strictly before -i, pcm_f32le output.
        let anc_args = to_strings(build_extract_anchor_args(src, 0, 16_000, anchor_out, Some(2)));
        let anc_i = anc_args.iter().position(|a| a == "-i").expect("-i present");
        let anc_t = anc_args
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(anc_t + 1 < anc_i, "anchor -threads 2 must precede -i");
        assert!(anc_args.windows(2).any(|w| w == ["-c:a", "pcm_f32le"]));

        // 2. Single-pass donor extraction for Opus: -threads 2 before -i, anchor pcm_f32le, dub pcm_s16le.
        let dub_pcm_opus = DubPcmFormat::for_codec(DubCodec::Opus);
        assert_eq!(dub_pcm_opus, DubPcmFormat::S16Le);
        let sp_args = to_strings(build_extract_donor_single_pass_args(
            src,
            0,
            16_000,
            anchor_out,
            &[DonorDubOutput {
                stream_index: 1,
                out_path: dub_out,
            }],
            Some(2),
            dub_pcm_opus,
        ));
        let sp_i = sp_args.iter().position(|a| a == "-i").expect("-i present");
        let sp_t = sp_args
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(sp_t + 1 < sp_i, "single-pass -threads 2 must precede -i");
        assert!(sp_args.windows(2).any(|w| w == ["-c:a", "pcm_f32le"]));
        assert!(sp_args.windows(2).any(|w| w == ["-c:a", "pcm_s16le"]));

        // 3. Standalone dub extraction ([2/7]): -threads 2 before -i, pcm_s16le for Opus, pcm_f32le for FLAC.
        let dub_opus = to_strings(build_extract_dub_args(
            src,
            1,
            dub_out,
            Some(2),
            DubPcmFormat::for_codec(DubCodec::Opus),
        ));
        let d_i = dub_opus.iter().position(|a| a == "-i").expect("-i present");
        let d_t = dub_opus
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(d_t + 1 < d_i, "dub -threads 2 must precede -i");
        assert!(dub_opus.windows(2).any(|w| w == ["-c:a", "pcm_s16le"]));

        let dub_flac = to_strings(build_extract_dub_args(
            src,
            1,
            dub_out,
            Some(2),
            DubPcmFormat::for_codec(DubCodec::Flac),
        ));
        assert!(dub_flac.windows(2).any(|w| w == ["-c:a", "pcm_f32le"]));

        // 4. Pipe s16le anchor extraction args: -threads 2 before -i, s16le pipe:1.
        let pipe_args = to_strings(build_extract_anchor_s16le_pipe_args(
            src,
            0,
            16_000,
            Some(2),
            None,
            None,
        ));
        let p_i = pipe_args.iter().position(|a| a == "-i").expect("-i present");
        let p_t = pipe_args
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(p_t + 1 < p_i, "pipe anchor -threads 2 must precede -i");
        assert!(pipe_args.windows(2).any(|w| w == ["-ac", "1"]));
        assert!(pipe_args.windows(2).any(|w| w == ["-ar", "16000"]));
        assert!(pipe_args.windows(2).any(|w| w == ["-f", "s16le"]));
        assert!(pipe_args.windows(2).any(|w| w == ["-acodec", "pcm_s16le"]));
        assert_eq!(pipe_args.last().map(String::as_str), Some("pipe:1"));

        // 5. Single-pass donor pipe extraction args: output 0 is s16le pipe:1, output 1 is dub WAV.
        let sp_pipe_args = to_strings(build_extract_donor_single_pass_pipe_args(
            src,
            2,
            16_000,
            &[DonorDubOutput {
                stream_index: 1,
                out_path: dub_out,
            }],
            Some(2),
            dub_pcm_opus,
            None,
            None,
        ));
        let spp_i = sp_pipe_args
            .iter()
            .position(|a| a == "-i")
            .expect("-i present");
        let spp_t = sp_pipe_args
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(spp_t + 1 < spp_i, "single-pass pipe -threads 2 must precede -i");
        assert!(sp_pipe_args.windows(2).any(|w| w == ["-f", "s16le"]));
        assert!(sp_pipe_args.windows(2).any(|w| w == ["-acodec", "pcm_s16le"]));
        assert!(sp_pipe_args.iter().any(|a| a == "pipe:1"));
        assert!(sp_pipe_args.windows(2).any(|w| w == ["-f", "wav"]));
        assert_eq!(
            sp_pipe_args.last().map(String::as_str),
            Some(dub_out.to_string_lossy().as_ref())
        );
    }

    /// Sample-for-sample bit-exact equivalence between `s16le` pipe decoding
    /// (including odd-byte fragmented pipe reads and real FFmpeg `pipe:1`
    /// streaming) and WAV `i16` reading (`hound` / `audio::wav::read_mono_f32`).
    #[test]
    fn s16le_pipe_decode_matches_i16_wav_sample_for_sample() {
        /// Reader wrapper that delivers odd-sized chunks to stress carry-byte handling.
        struct FragmentedReader<'a> {
            data: &'a [u8],
            pos: usize,
            step: usize,
        }
        impl Read for FragmentedReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let take = self.step.min(buf.len()).min(self.data.len() - self.pos);
                buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                // Cycle through odd/even chunk sizes (1, 3, 7, 13, 255, 4097, ...)
                self.step = ((self.step * 5) % 4099).max(1);
                Ok(take)
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("anchor_s16le.wav");

        // Cover full i16 range boundaries (-32768, -1, 0, 1, 32767) plus > 64 KiB of waveform.
        let sample_rate = 16_000u32;
        let total_samples = 40_000usize; // 80 KB raw s16le (> 1 full 64 KiB chunk)
        let mut pcm_i16: Vec<i16> = Vec::with_capacity(total_samples);
        pcm_i16.extend_from_slice(&[i16::MIN, -32767, -16384, -1, 0, 1, 16384, 32766, i16::MAX]);
        while pcm_i16.len() < total_samples {
            let i = pcm_i16.len();
            let t = i as f32 / sample_rate as f32;
            let v = (0.7 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 1317.0 * t).cos())
                * 32_767.0;
            pcm_i16.push(v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16);
        }

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::create(&wav_path, spec).expect("create i16 wav");
            for &s in &pcm_i16 {
                writer.write_sample(s).expect("write i16 sample");
            }
            writer.finalize().expect("finalize i16 wav");
        }

        // Reference via existing WAV/hound reader (`read_mono_f32`).
        let (wav_samples, wav_sr) =
            crate::audio::wav::read_mono_f32(&wav_path).expect("read_mono_f32 i16 wav");
        assert_eq!(wav_sr, sample_rate);
        assert_eq!(wav_samples.len(), total_samples);

        // 1. In-process `decode_s16le_stream` with fragmented odd-sized reads & exact preallocation.
        let raw_bytes: Vec<u8> = pcm_i16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let frag = FragmentedReader {
            data: &raw_bytes,
            pos: 0,
            step: 3,
        };
        let decoded = decode_s16le_stream(frag, total_samples).expect("decode_s16le_stream");
        assert_eq!(decoded.len(), wav_samples.len());
        assert_eq!(
            decoded.capacity(),
            total_samples,
            "pre-allocated capacity must avoid doubling reallocation"
        );
        for (idx, (&got, &expected)) in decoded.iter().zip(wav_samples.iter()).enumerate() {
            assert_eq!(got, pcm_i16[idx], "sample {idx} raw i16 mismatch");
            assert_eq!(
                i16_to_f32(got).to_bits(),
                expected.to_bits(),
                "sample {idx} bit mismatch: pipe={} vs wav={expected}",
                i16_to_f32(got)
            );
        }

        // 2. End-to-end FFmpeg `pipe:1` `s16le` extraction from the same WAV input (if ffmpeg is available).
        if crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            let piped = extract_anchor_s16le_pipe_with_threads(
                &wav_path,
                0,
                sample_rate,
                Some(2),
                Some(total_samples as f64 / sample_rate as f64),
                None,
            )
            .expect("ffmpeg s16le pipe extraction");
            assert_eq!(piped.len(), wav_samples.len());
            for (idx, (&got, &expected)) in piped.iter().zip(wav_samples.iter()).enumerate() {
                assert_eq!(got, pcm_i16[idx], "ffmpeg pipe sample {idx} raw i16 mismatch");
                assert_eq!(
                    i16_to_f32(got).to_bits(),
                    expected.to_bits(),
                    "ffmpeg pipe sample {idx} bit mismatch: got={} vs wav={expected}",
                    i16_to_f32(got)
                );
            }

            // Missing input must fail cleanly with captured stderr (no pipe deadlock).
            let missing = dir.path().join("does_not_exist.mkv");
            let err =
                extract_anchor_s16le_pipe_with_threads(&missing, 0, sample_rate, Some(2), None, None);
            assert!(err.is_err(), "missing input must return Err cleanly");
        }
    }

    #[test]
    fn single_pass_mka_copy_args_and_donor_dub_pipe_args() {
        let src = Path::new("/storage/emulated/0/donor.mkv");
        let mka = Path::new("/tmp/donor_dub_1.mka");
        let to_strings = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        // 1. Single-pass anchor pipe + compressed .mka `-c:a copy` cache args.
        let copy_args = to_strings(build_extract_donor_single_pass_pipe_copy_mka_args(
            src,
            2,
            16_000,
            &[DonorDubOutput {
                stream_index: 1,
                out_path: mka,
            }],
            Some(2),
            None,
            None,
        ));
        let i_pos = copy_args.iter().position(|a| a == "-i").expect("-i present");
        let t_pos = copy_args
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(t_pos + 1 < i_pos, "-threads must precede -i");
        assert!(copy_args.windows(2).any(|w| w == ["-f", "s16le"]));
        assert!(copy_args.windows(2).any(|w| w == ["-acodec", "pcm_s16le"]));
        assert!(copy_args.iter().any(|a| a == "pipe:1"));
        assert!(copy_args.windows(2).any(|w| w == ["-c:a", "copy"]));
        assert!(copy_args.windows(2).any(|w| w == ["-f", "matroska"]));
        assert_eq!(
            copy_args.last().map(String::as_str),
            Some(mka.to_string_lossy().as_ref())
        );

        // 2. DonorDubPipe args: NEVER passes `-ss`, `-threads` before `-i`, `pcm_s16le`/`s16le` for Opus.
        let pipe_s16 = to_strings(build_donor_dub_pipe_args(
            mka,
            0,
            DubPcmFormat::S16Le,
            None,
            Some(2),
        ));
        assert!(
            !pipe_s16.iter().any(|a| a == "-ss"),
            "DonorDubPipe must NEVER use container -ss"
        );
        assert!(!pipe_s16.iter().any(|a| a == "-af"));
        let pi = pipe_s16.iter().position(|a| a == "-i").expect("-i present");
        let pt = pipe_s16
            .windows(2)
            .position(|w| w == ["-threads", "2"])
            .expect("-threads 2 present");
        assert!(pt + 1 < pi, "-threads must precede -i");
        assert!(pipe_s16.windows(2).any(|w| w == ["-map", "0:0"]));
        assert!(pipe_s16.windows(2).any(|w| w == ["-acodec", "pcm_s16le"]));
        assert!(pipe_s16.windows(2).any(|w| w == ["-f", "s16le"]));
        assert_eq!(pipe_s16.last().map(String::as_str), Some("pipe:1"));

        // 3. DonorDubPipe with FPS filter and F32Le: injects `-af`, still never `-ss`.
        let af = build_fps_audio_filter(48_000, 25.0 / 24.0, FpsAdjustMethod::PureResample, None);
        let pipe_fps = to_strings(build_donor_dub_pipe_args(
            mka,
            0,
            DubPcmFormat::F32Le,
            Some(&af),
            Some(2),
        ));
        assert!(!pipe_fps.iter().any(|a| a == "-ss"));
        assert!(pipe_fps.windows(2).any(|w| w == ["-af", af.as_str()]));
        assert!(pipe_fps.windows(2).any(|w| w == ["-acodec", "pcm_f32le"]));
        assert!(pipe_fps.windows(2).any(|w| w == ["-f", "f32le"]));
    }

    /// Real FFmpeg test proving that single-pass `-c:a copy` into `.mka` followed
    /// by `DonorDubPipe` decoding produces 0-sample offset and bit-exact PCM from
    /// sample 0 to EOF compared to direct extraction from the multi-stream MKV
    /// across EAC3, AC3, AAC, and Opus (preserving CodecDelay / DiscardPadding).
    #[test]
    fn single_pass_mka_copy_preserves_sample_zero_alignment_across_codecs() {
        if !has_ffmpeg() {
            eprintln!("skipping .mka copy parity test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 6u16; // 5.1

        // Fractional duration exercises Opus CodecDelay + DiscardPadding end-to-end.
        let codecs: &[(&str, &[&str])] = &[
            ("eac3", &["-c:a:1", "eac3", "-b:a:1", "384k"]),
            ("ac3", &["-c:a:1", "ac3", "-b:a:1", "384k"]),
            ("aac", &["-c:a:1", "aac", "-b:a:1", "256k"]),
            (
                "opus",
                &[
                    "-c:a:1",
                    "libopus",
                    "-b:a:1",
                    "256k",
                    "-frame_duration:a:1",
                    "60",
                    "-mapping_family:a:1",
                    "1",
                ],
            ),
        ];

        for &(label, enc_flags) in codecs {
            let donor_mkv = dir.path().join(format!("donor_{label}.mkv"));
            let mut mk_args: Vec<&str> = vec![
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=24:duration=1.123",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.123",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:sample_rate=48000:duration=1.123",
                "-filter_complex",
                "[2:a]pan=5.1|FL=c0|FR=0.8*c0|FC=0.6*c0|LFE=0.2*c0|BL=0.5*c0|BR=0.4*c0[a51]",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "[a51]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a:0",
                "ac3",
                "-b:a:0",
                "192k",
            ];
            mk_args.extend_from_slice(enc_flags);

            let mux = crate::binpath::ffmpeg_command()
                .args(&mk_args)
                .arg(&donor_mkv)
                .output()
                .unwrap_or_else(|e| panic!("mux {label} mkv: {e}"));
            assert!(
                mux.status.success(),
                "mux {label} mkv failed: {}",
                String::from_utf8_lossy(&mux.stderr)
            );

            // Single-pass: stream 1 -> anchor pipe (16k mono), stream 2 -> .mka (-c:a copy).
            let cached_mka = dir.path().join(format!("donor_dub_{label}.mka"));
            let sp_anchor = extract_donor_single_pass_pipe_copy_mka(
                &donor_mkv,
                1,
                16_000,
                &[DonorDubOutput {
                    stream_index: 2,
                    out_path: &cached_mka,
                }],
                Some(2),
                Some(1.123),
                Some("ac3"),
                None,
            )
            .unwrap_or_else(|e| panic!("single-pass .mka copy ({label}): {e}"));

            // Reference standalone anchor pipe.
            let ref_anchor = extract_anchor_s16le_pipe_with_threads(
                &donor_mkv,
                1,
                16_000,
                Some(2),
                Some(1.123),
                Some("ac3"),
            )
            .expect("ref anchor");
            assert_eq!(
                sp_anchor.len(),
                ref_anchor.len(),
                "{label}: single-pass anchor length mismatch"
            );
            for (i, (&a, &b)) in sp_anchor.iter().zip(ref_anchor.iter()).enumerate() {
                assert_eq!(a, b, "{label}: anchor sample {i} mismatch");
            }

            // Reference direct extraction from MKV to `pcm_s16le` WAV.
            let direct_wav = dir.path().join(format!("direct_{label}.wav"));
            extract_dub_with_options(&donor_mkv, 2, &direct_wav, Some(2), DubPcmFormat::S16Le)
                .unwrap_or_else(|e| panic!("direct extract ({label}): {e}"));
            let mut wav_reader =
                crate::audio::wav::WavStreamReader::open(&direct_wav).expect("open direct wav");
            let expected_frames = wav_reader.frames();
            let mut direct_samples = Vec::new();
            wav_reader
                .read_frames_into(0, expected_frames, &mut direct_samples)
                .expect("read direct wav");

            // Local-pipe decode from `.mka` cache via `DonorDubPipe`.
            let mut pipe = DonorDubPipe::spawn(
                &cached_mka,
                0,
                sr,
                channels,
                DubPcmFormat::S16Le,
                None,
                Some(2),
            )
            .unwrap_or_else(|e| panic!("spawn DonorDubPipe ({label}): {e}"));
            let mut pipe_samples = Vec::with_capacity(direct_samples.len());
            let mut chunk_f32 = Vec::new();
            let mut scratch = vec![0u8; DONOR_DUB_PIPE_BUF_BYTES];
            loop {
                let got = pipe
                    .read_frames_f32(&mut chunk_f32, 4096, &mut scratch)
                    .expect("read pipe f32");
                if got == 0 {
                    break;
                }
                pipe_samples.extend_from_slice(&chunk_f32);
            }
            pipe.close(false)
                .unwrap_or_else(|e| panic!("close DonorDubPipe ({label}): {e}"));

            assert_eq!(
                pipe_samples.len(),
                direct_samples.len(),
                "{label}: .mka -> DonorDubPipe sample count {} != direct MKV decode {} (preroll/delay drift!)",
                pipe_samples.len(),
                direct_samples.len()
            );
            let mut max_abs_diff = 0.0_f32;
            for (i, (&got, &exp)) in pipe_samples.iter().zip(direct_samples.iter()).enumerate() {
                let d = (got - exp).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "{label}: sample {i} mismatch (.mka pipe={got} vs direct={exp})"
                );
            }
            assert_eq!(max_abs_diff, 0.0, "{label}: max_abs_diff must be 0");
        }
    }

    #[test]
    fn windowed_donor_pipe_ring_wraparound_skip_and_budget_guard() {
        if !has_ffmpeg() {
            eprintln!("skipping WindowedDonorPipe test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let wav_path = dir.path().join("src.wav");
        write_sine_wav(&wav_path, sr, channels, 3.0);

        // Reference via WavStreamReader (F32Le).
        let mut ref_reader =
            crate::audio::wav::WavStreamReader::open(&wav_path).expect("open ref wav");
        let total_frames = ref_reader.frames();

        // Spawn WindowedDonorPipe with minimum 256 KiB ring (~0.68 s of stereo f32le)
        // so reading across 3.0 s forces multiple ring wrap-arounds.
        let raw_pipe = DonorDubPipe::spawn(
            &wav_path,
            0,
            sr,
            channels,
            DubPcmFormat::F32Le,
            None,
            Some(2),
        )
        .expect("spawn DonorDubPipe");
        let mut win = WindowedDonorPipe::new(raw_pipe, MIN_DONOR_WINDOW_BYTES);
        let cap = win.capacity_frames();
        assert!(cap < total_frames, "ring must be smaller than file to test wraparound");

        // 1. Negative start frame zero-padding + in-bounds frames match bit-exact.
        let mut got = Vec::new();
        let mut exp = Vec::new();
        win.read_frames_into(-100, 500, &mut got).expect("neg start read");
        ref_reader
            .read_frames_into(-100, 500, &mut exp)
            .expect("ref neg start read");
        assert_eq!(got.len(), exp.len());
        for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "neg read mismatch at {i}");
        }

        // 2. Advancing past window capacity automatically evicts old frames instead of
        //    failing with DonorWindowExceeded (future backward reads re-seek directly).
        win.ensure_buffered_until((cap + 100) as u64)
            .expect("ring must auto-evict instead of returning DonorWindowExceeded");
        assert!(win.buffered_start_frame() > 0);

        // 3. Re-reading frame 0 after eviction triggers direct re-seek and matches bit-exact.
        let prev_reseeks = win.reseek_count();
        win.read_frames_into(0, 500, &mut got)
            .expect("backward read must re-seek cleanly");
        ref_reader
            .read_frames_into(0, 500, &mut exp)
            .expect("ref read at 0");
        assert!(
            win.reseek_count() > prev_reseeks,
            "evicted backward read must increment reseek_count"
        );
        assert_eq!(got.len(), exp.len());
        for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "reseek read mismatch at {i}");
        }

        // 4. Advance min_retain_frame across multiple wrap-arounds + fast-skip + EOF padding.
        let mut cursor = 0usize;
        let step = cap / 3;
        while cursor < total_frames {
            let count = (step).min(total_frames - cursor + 64);
            win.set_min_retain_frame(cursor as u64);
            win.read_frames_into(cursor as i64, count, &mut got)
                .expect("window read");
            ref_reader
                .read_frames_into(cursor as i64, count, &mut exp)
                .expect("ref read");
            assert_eq!(got.len(), exp.len());
            for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "wrap read mismatch at cursor={cursor} sample={i}"
                );
            }
            // Jump forward occasionally to exercise fast-skip path.
            cursor += step + 1234;
        }
        assert!(win.hit_eof());
        assert_eq!(win.eof_total_frames(), Some(total_frames as u64));

        // 5. Reading frame 0 after EOF also succeeds cleanly via direct re-seek (0 .wav fallback).
        let before_eof_reseek = win.reseek_count();
        win.read_frames_into(0, 256, &mut got)
            .expect("post-EOF backward read must re-seek cleanly");
        ref_reader
            .read_frames_into(0, 256, &mut exp)
            .expect("ref post-EOF read");
        assert!(win.reseek_count() > before_eof_reseek);
        assert_eq!(got.len(), exp.len());
        for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "post-EOF reseek mismatch at {i}");
        }

        win.close(true).expect("close windowed pipe");
    }

    /// Part 3: verify sample-exact direct `.mka` re-seek on both a large forward
    /// jump (`> 30 s`) and a backward jump using `< 2 MiB` ring buffer and zero `.wav` files.
    #[test]
    fn windowed_donor_pipe_sample_exact_reseek_on_real_mka_backward_and_large_forward() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let dur_s = 38.0_f32;
        let wav_path = dir.path().join("src_38s.wav");
        // Chirp + distinct frequencies so any lag > 1 sample is immediately visible.
        let total_frames = (dur_s * sr as f32) as usize;
        let mut samples = Vec::with_capacity(total_frames * channels as usize);
        for f in 0..total_frames {
            let t = f as f64 / sr as f64;
            let phase = 2.0 * std::f64::consts::PI * (220.0 * t + 12.0 * t * t);
            let s0 = (phase.sin() * 0.45) as f32;
            let s1 = ((phase * 1.13).cos() * 0.40) as f32;
            samples.push(s0);
            samples.push(s1);
        }
        let spec = hound::WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        crate::audio::wav::write_interleaved_f32(&wav_path, &samples, &spec).expect("write wav");

        let mka_path = dir.path().join("donor_38s.mka");
        let st = crate::binpath::ffmpeg_command()
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&wav_path)
            .args(["-c:a", "eac3", "-b:a", "192k", "-f", "matroska"])
            .arg(&mka_path)
            .status()
            .expect("encode eac3 mka");
        assert!(st.success());

        // Reference sequential decode from frame 0 via DonorDubPipe.
        let mut ref_pipe = DonorDubPipe::spawn(
            &mka_path,
            0,
            sr,
            channels,
            DubPcmFormat::S16Le,
            None,
            Some(2),
        )
        .expect("spawn ref pipe");
        let mut ref_all = Vec::new();
        let mut scratch = vec![0u8; 64 * 1024];
        loop {
            let mut chunk = Vec::new();
            let got = ref_pipe
                .read_frames_f32(&mut chunk, 48_000, &mut scratch)
                .expect("read ref");
            if got == 0 {
                break;
            }
            ref_all.extend_from_slice(&chunk);
        }
        ref_pipe.close(false).expect("close ref");

        let raw_pipe = DonorDubPipe::spawn(
            &mka_path,
            0,
            sr,
            channels,
            DubPcmFormat::S16Le,
            None,
            Some(2),
        )
        .expect("spawn windowed pipe");
        let mut win = WindowedDonorPipe::new(raw_pipe, RESEEK_DONOR_WINDOW_BYTES);
        assert!(
            win.capacity_bytes() < 2 * 1024 * 1024,
            "ring buffer must stay strictly < 2 MiB"
        );

        let ch = channels as usize;
        let check_slice = |win: &mut WindowedDonorPipe, frame: usize, len: usize, label: &str| {
            let mut got = Vec::new();
            win.read_frames_into(frame as i64, len, &mut got)
                .expect("windowed read");
            let ref_slice = &ref_all[frame * ch..(frame + len) * ch];
            assert_eq!(got.len(), ref_slice.len());
            // Verify 0-sample lag: lag 0 MAE must be tiny and strictly smaller than ±1 sample lag!
            let mae_at = |lag: isize| -> f64 {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for f_i in 4..(len - 4) {
                    let g_i = (f_i as isize + lag) as usize;
                    for c in 0..ch {
                        sum += (got[f_i * ch + c] - ref_slice[g_i * ch + c]).abs() as f64;
                        cnt += 1;
                    }
                }
                sum / cnt.max(1) as f64
            };
            let mae0 = mae_at(0);
            let mae_m1 = mae_at(-1);
            let mae_p1 = mae_at(1);
            assert!(
                mae0 < 0.01 && mae0 < mae_m1 * 0.25 && mae0 < mae_p1 * 0.25,
                "{label}: expected 0-sample lag parity (mae0={mae0:.6}, mae-1={mae_m1:.6}, mae+1={mae_p1:.6})"
            );
        };

        // 1. Large forward jump (> 30 s) triggers direct `.mka` re-seek.
        let fwd_frame = (34.321 * sr as f64).round() as usize;
        check_slice(&mut win, fwd_frame, 2048, "forward >30s jump");
        assert_eq!(win.reseek_count(), 1, "forward >30s jump must trigger 1 re-seek");

        // 2. Backward jump triggers a second direct `.mka` re-seek with 0-sample lag.
        let back_frame = (5.173 * sr as f64).round() as usize;
        check_slice(&mut win, back_frame, 2048, "backward jump");
        assert_eq!(win.reseek_count(), 2, "backward jump must trigger 2nd re-seek");

        win.close(true).expect("close win");
    }

    /// Part 4: verify `build_fused_mux_args` emits RAM-bounded queue flags,
    /// preserves exact stream layout/metadata/dispositions, avoids redundant Opus
    /// resampling at 48 kHz, and `PipeFusedMuxEncoder` removes partial `.part.mkv` on failure.
    #[test]
    fn build_fused_mux_args_ram_limits_opus_parity_and_partial_cleanup_on_error() {
        let cfg_51 = FusedMuxConfig {
            master_file: PathBuf::from("/tmp/master.mkv"),
            master_anchor_track: Some(1),
            master_anchor_lang: Some("eng".into()),
            donor_index: 1,
            dub_language: Some("por".into()),
            dub_title: Some("Portuguese 5.1".into()),
            output_file: PathBuf::from("/tmp/out.mkv"),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(256),
            opus_complexity: 0,
            audio_filter: None,
            keep_master_subs: true,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: None,
            donor_synced_subs: vec![DonorSyncedSub {
                srt_path: PathBuf::from("/tmp/sub.srt"),
                language: Some("por".into()),
                title: Some("Forced".into()),
                forced: true,
                default: false,
            }],
        };
        let args_48k: Vec<String> = build_fused_mux_args(
            &cfg_51,
            48_000,
            6,
            2,
            Path::new("/tmp/.out.part.mkv"),
            ThreadQueueSupport {
                input: true,
                output: true,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        assert!(args_48k.windows(2).any(|w| w == ["-f", "s16le"]));
        assert!(args_48k.windows(2).any(|w| w == ["-ch_layout", "5.1"]));
        assert!(args_48k.windows(2).any(|w| w == ["-i", "pipe:0"]));
        assert!(args_48k.windows(2).any(|w| w == ["-c:a:1", "libopus"]));
        assert!(args_48k.windows(2).any(|w| w == ["-frame_duration:a:1", "60"]));
        assert!(args_48k.windows(2).any(|w| w == ["-mapping_family:a:1", "1"]));
        assert!(args_48k.windows(2).any(|w| w == ["-thread_queue_size", "64"]));
        assert!(args_48k.windows(2).any(|w| w == ["-max_interleave_delta", "2000000"]));
        assert!(args_48k.windows(2).any(|w| w == ["-metadata:s:a:1", "language=por"]));
        assert!(args_48k.windows(2).any(|w| w == ["-disposition:a:0", "default"]));
        assert!(args_48k.windows(2).any(|w| w == ["-disposition:a:1", "0"]));
        assert!(args_48k.windows(2).any(|w| w == ["-disposition:s:2", "forced"]));
        assert!(
            !args_48k.iter().any(|a| a == "-ar:a:1"),
            "48 kHz native Opus must NOT emit redundant output -ar:a:1"
        );
        assert_eq!(
            &args_48k[args_48k.len() - 21..],
            [
                "-max_interleave_delta",
                "2000000",
                "-thread_queue_size",
                "64",
                "-avoid_negative_ts",
                "auto",
                "-cues_to_front",
                "1",
                "-reserve_index_space",
                "1000k",
                "-cluster_size_limit",
                "2M",
                "-cluster_time_limit",
                "3000",
                "-write_crc32",
                "0",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
                "/tmp/.out.part.mkv",
            ]
        );

        let args_44k: Vec<String> = build_fused_mux_args(
            &cfg_51,
            44_100,
            2,
            0,
            Path::new("/tmp/.out.part.mkv"),
            ThreadQueueSupport {
                input: false,
                output: true,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert!(args_44k.windows(2).any(|w| w == ["-ar:a:1", "48000"]));
        assert!(args_44k.windows(2).any(|w| w == ["-mapping_family:a:1", "0"]));

        // Partial output cleanup check on failure (non-existent master file).
        if has_ffmpeg() {
            let dir = tempdir().expect("tempdir");
            let out_mkv = dir.path().join("should_not_exist.mkv");
            let part_mkv = remux_staging_path(&out_mkv);
            let bad_cfg = FusedMuxConfig {
                master_file: dir.path().join("missing_master.mkv"),
                master_anchor_track: None,
                master_anchor_lang: None,
                donor_index: 1,
                dub_language: Some("por".into()),
                dub_title: None,
                output_file: out_mkv.clone(),
                dub_codec: DubCodec::Opus,
                bitrate_kbps: Some(128),
                opus_complexity: 0,
                audio_filter: None,
                keep_master_subs: false,
                master_sub_count: None,
                master_well_interleaved: None,
                master_subs_mks: None,
                donor_synced_subs: Vec::new(),
            };
            let enc = PipeFusedMuxEncoder::spawn(&bad_cfg, 48_000, 2).expect("spawn");
            let res = enc.finalize();
            assert!(res.is_err(), "missing master must return error on finalize");
            assert!(!out_mkv.exists(), "failed fused mux must not create final MKV");
            assert!(!part_mkv.exists(), "failed fused mux must delete partial .part.mkv");
        }
    }

    #[test]
    fn final_mux_matroska_fast_seek_flags_and_non_mkv_isolation() {
        let mkv_flags = [
            "-cues_to_front",
            "-reserve_index_space",
            "-cluster_size_limit",
            "-cluster_time_limit",
            "-write_crc32",
            "-default_mode",
        ];
        let expected_mkv_tail_flags = [
            "-avoid_negative_ts",
            "auto",
            "-cues_to_front",
            "1",
            "-reserve_index_space",
            "1000k",
            "-cluster_size_limit",
            "2M",
            "-cluster_time_limit",
            "3000",
            "-write_crc32",
            "0",
            "-default_mode",
            "passthrough",
            "-f",
            "matroska",
        ];

        let master = Path::new("/tmp/master.mkv");
        let synced_dub = SyncedDub {
            donor_index: 1,
            wav: PathBuf::from("/tmp/synced_dub_1.mka"),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let dubs = [DubForRemux {
            synced: &synced_dub,
            language: Some("por".to_string()),
            title: Some("Portuguese".to_string()),
        }];
        let tq = ThreadQueueSupport {
            input: true,
            output: false,
        };

        // 1. Classic [7/7] remux targeting .mkv gets all Matroska fast-seek flags right before -f matroska <out>.
        let classic_mkv: Vec<String> = build_remux_args(
            master,
            Some(1),
            Some("eng"),
            &dubs,
            Path::new("/tmp/final.mkv"),
            None,
            DubCodec::Opus,
            &[Some(192)],
            0,
            false,
            0,
            None,
            &[],
            tq,
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        let classic_tail = &classic_mkv[classic_mkv.len() - 17..];
        assert_eq!(&classic_tail[..16], expected_mkv_tail_flags);
        assert_eq!(classic_tail[16], "/tmp/final.mkv");

        // 2. Classic [7/7] remux targeting non-MKV (.mp4) keeps -avoid_negative_ts make_zero
        //    and omits Matroska-only muxer flags.
        let classic_mp4: Vec<String> = build_remux_args(
            master,
            Some(1),
            Some("eng"),
            &dubs,
            Path::new("/tmp/final.mp4"),
            None,
            DubCodec::Aac,
            &[Some(192)],
            0,
            false,
            0,
            None,
            &[],
            tq,
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            &classic_mp4[classic_mp4.len() - 3..],
            ["-avoid_negative_ts", "make_zero", "/tmp/final.mp4"]
        );
        for flag in mkv_flags {
            assert!(
                !classic_mp4.iter().any(|a| a == flag),
                "non-MKV classic remux must NOT emit Matroska-only flag {flag}"
            );
        }
        assert!(
            !classic_mp4.windows(2).any(|w| w == ["-f", "matroska"]),
            "non-MKV classic remux must NOT force -f matroska"
        );

        // 3. Fused [6-7/7] mux targeting .mkv vs non-MKV (.mp4).
        let cfg = FusedMuxConfig {
            master_file: master.to_path_buf(),
            master_anchor_track: Some(1),
            master_anchor_lang: Some("eng".into()),
            donor_index: 1,
            dub_language: Some("por".into()),
            dub_title: Some("Portuguese".into()),
            output_file: PathBuf::from("/tmp/final.mkv"),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(192),
            opus_complexity: 0,
            audio_filter: None,
            keep_master_subs: false,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: None,
            donor_synced_subs: Vec::new(),
        };

        let fused_mkv: Vec<String> = build_fused_mux_args(
            &cfg,
            48_000,
            2,
            0,
            Path::new("/tmp/final.mkv"),
            tq,
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        let fused_tail = &fused_mkv[fused_mkv.len() - 17..];
        assert_eq!(&fused_tail[..16], expected_mkv_tail_flags);
        assert_eq!(fused_tail[16], "/tmp/final.mkv");

        let fused_mp4: Vec<String> = build_fused_mux_args(
            &cfg,
            48_000,
            2,
            0,
            Path::new("/tmp/final.mp4"),
            tq,
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(
            &fused_mp4[fused_mp4.len() - 3..],
            ["-avoid_negative_ts", "make_zero", "/tmp/final.mp4"]
        );
        for flag in mkv_flags {
            assert!(
                !fused_mp4.iter().any(|a| a == flag),
                "non-MKV fused mux must NOT emit Matroska-only flag {flag}"
            );
        }
        assert!(
            !fused_mp4.windows(2).any(|w| w == ["-f", "matroska"]),
            "non-MKV fused mux must NOT force -f matroska"
        );

        // 4. Intermediate audio pipes and temporary `.mka` extractions must remain untouched.
        let pipe_enc_args = build_pipe_encoder_args(48_000, 2, DubCodec::Opus, Some(192), 0, None);
        let mka_copy_args: Vec<String> = build_extract_donor_single_pass_pipe_copy_mka_args(
            Path::new("/tmp/donor.mkv"),
            1,
            16_000,
            &[DonorDubOutput {
                stream_index: 2,
                out_path: Path::new("/tmp/donor_dub_2.mka"),
            }],
            Some(2),
            Some("eac3"),
            None,
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        let anchor_pipe_args: Vec<String> = build_extract_anchor_s16le_pipe_args(
            master,
            1,
            16_000,
            Some(2),
            None,
            Some("eac3"),
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        for (label, args) in [
            ("pipe_encoder", &pipe_enc_args),
            ("mka_copy", &mka_copy_args),
            ("anchor_pipe", &anchor_pipe_args),
        ] {
            for flag in [
                "-avoid_negative_ts",
                "-cues_to_front",
                "-reserve_index_space",
                "-cluster_size_limit",
                "-cluster_time_limit",
                "-write_crc32",
            ] {
                assert!(
                    !args.iter().any(|a| a == flag),
                    "intermediate pipeline `{label}` must NOT emit final muxer flag {flag}"
                );
            }
        }
    }

    #[test]
    fn anchor_extraction_conditional_downmix_and_fast_resample_args() {
        let src = Path::new("/tmp/movie.mkv");
        let mka = Path::new("/tmp/donor_dub_2.mka");
        let wav = Path::new("/tmp/donor_dub_2.wav");
        let to_strings = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        // 1. ac3 / eac3 (case-insensitive) emit -downmix:<stream_idx> mono strictly before -i,
        //    plus aresample=<rate>:filter_size=32 with zero duplicate aresample.
        for codec in ["ac3", "eac3", "AC3", "EAC3", " EAc3 "] {
            assert!(supports_native_mono_downmix(Some(codec)));

            let master_args = to_strings(build_extract_anchor_s16le_pipe_args(
                src,
                3,
                16_000,
                Some(2),
                None,
                Some(codec),
            ));
            let i_pos = master_args.iter().position(|a| a == "-i").expect("-i");
            let dm_pos = master_args
                .windows(2)
                .position(|w| w == ["-downmix:3", "mono"])
                .unwrap_or_else(|| panic!("expected -downmix:3 mono for {codec}"));
            assert!(dm_pos + 1 < i_pos, "-downmix:3 mono must precede -i");
            let af_pos = master_args.iter().position(|a| a == "-af").expect("-af");
            let af = &master_args[af_pos + 1];
            assert!(
                af.contains("aresample=16000:filter_size=32"),
                "master -af must use aresample=16000:filter_size=32, got: {af}"
            );
            assert_eq!(
                af.matches("aresample=").count(),
                1,
                "master -af must not duplicate aresample: {af}"
            );
            assert!(master_args.windows(2).any(|w| w == ["-ac", "1"]));
            assert!(master_args.windows(2).any(|w| w == ["-ar", "16000"]));
            assert!(master_args.windows(2).any(|w| w == ["-f", "s16le"]));
            assert!(master_args.windows(2).any(|w| w == ["-acodec", "pcm_s16le"]));

            let donor_mka_args = to_strings(build_extract_donor_single_pass_pipe_copy_mka_args(
                src,
                1,
                16_000,
                &[DonorDubOutput {
                    stream_index: 2,
                    out_path: mka,
                }],
                Some(2),
                Some(codec),
                None,
            ));
            let di_pos = donor_mka_args.iter().position(|a| a == "-i").expect("-i");
            let ddm_pos = donor_mka_args
                .windows(2)
                .position(|w| w == ["-downmix:1", "mono"])
                .unwrap_or_else(|| panic!("expected -downmix:1 mono for donor {codec}"));
            assert!(ddm_pos + 1 < di_pos, "donor -downmix:1 mono must precede -i");
            let daf_pos = donor_mka_args.iter().position(|a| a == "-af").expect("-af");
            let daf = &donor_mka_args[daf_pos + 1];
            assert!(
                daf.contains("aresample=16000:filter_size=32"),
                "donor -af must use aresample=16000:filter_size=32, got: {daf}"
            );
            assert_eq!(daf.matches("aresample=").count(), 1);
            assert!(donor_mka_args.windows(2).any(|w| w == ["-c:a", "copy"]));
        }

        // 2. Non-AC3/EAC3 codecs (and None) must NEVER emit -downmix, while still using filter_size=32.
        for codec in [
            None,
            Some("aac"),
            Some("opus"),
            Some("dts"),
            Some("flac"),
            Some("truehd"),
            Some("pcm_s16le"),
        ] {
            assert!(!supports_native_mono_downmix(codec));
            let m_args = to_strings(build_extract_anchor_s16le_pipe_args(
                src,
                1,
                16_000,
                Some(2),
                None,
                codec,
            ));
            assert!(
                !m_args.iter().any(|a| a.starts_with("-downmix")),
                "codec {codec:?} must NEVER receive -downmix"
            );
            let af_pos = m_args.iter().position(|a| a == "-af").expect("-af");
            assert!(m_args[af_pos + 1].contains("aresample=16000:filter_size=32"));
            assert_eq!(m_args[af_pos + 1].matches("aresample=").count(), 1);

            let d_args = to_strings(build_extract_donor_single_pass_pipe_copy_mka_args(
                src,
                1,
                16_000,
                &[DonorDubOutput {
                    stream_index: 2,
                    out_path: mka,
                }],
                Some(2),
                codec,
                None,
            ));
            assert!(
                !d_args.iter().any(|a| a.starts_with("-downmix")),
                "donor codec {codec:?} must NEVER receive -downmix"
            );
        }

        // 3. Single-pass donor extraction when dub == anchor (e.g. --anchor-only-validation or
        //    --include-donor-anchor) must skip -downmix so the copied/decoded dub preserves all channels.
        let same_stream_mka = to_strings(build_extract_donor_single_pass_pipe_copy_mka_args(
            src,
            1,
            16_000,
            &[DonorDubOutput {
                stream_index: 1,
                out_path: mka,
            }],
            Some(2),
            Some("eac3"),
            None,
        ));
        assert!(
            !same_stream_mka.iter().any(|a| a.starts_with("-downmix")),
            "same-stream anchor+dub .mka copy must NOT emit -downmix"
        );
        let same_stream_wav = to_strings(build_extract_donor_single_pass_pipe_args(
            src,
            1,
            16_000,
            &[DonorDubOutput {
                stream_index: 1,
                out_path: wav,
            }],
            Some(2),
            DubPcmFormat::S16Le,
            Some("eac3"),
            None,
        ));
        assert!(
            !same_stream_wav.iter().any(|a| a.starts_with("-downmix")),
            "same-stream anchor+dub WAV extract must NOT emit -downmix"
        );

        // 4. FPS filter already containing `aresample=16000:filter_size=32` must NOT append a duplicate `aresample=`.
        let fps_af = build_fps_audio_filter(
            48_000,
            25.0 / 24.0,
            FpsAdjustMethod::PureResample,
            Some(16_000),
        );
        let fps_args = to_strings(build_extract_anchor_s16le_pipe_args(
            src,
            1,
            16_000,
            Some(4),
            Some(&fps_af),
            Some("eac3"),
        ));
        let fps_af_pos = fps_args.iter().position(|a| a == "-af").expect("-af");
        assert!(
            fps_args[fps_af_pos + 1].contains("aresample=16000:filter_size=32"),
            "FPS anchor filter must keep filter_size=32: {}",
            fps_args[fps_af_pos + 1]
        );
        assert_eq!(
            fps_args[fps_af_pos + 1].matches("aresample=").count(),
            1,
            "FPS anchor filter must not duplicate aresample: {}",
            fps_args[fps_af_pos + 1]
        );
    }

    #[test]
    fn single_pass_mka_copy_with_fps_filter_applies_only_to_anchor_pipe_and_keeps_copy_on_mka() {
        let src = Path::new("/tmp/donor_pal.mkv");
        let mka1 = Path::new("/tmp/donor_dub_2.mka");
        let mka2 = Path::new("/tmp/donor_dub_3.mka");
        let wav1 = Path::new("/tmp/donor_dub_2.wav");
        let to_strings = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        let ratio = 25.0 / (24_000.0 / 1001.0);
        let pure_af = build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::PureResample, Some(16_000));
        let args = to_strings(build_extract_donor_single_pass_pipe_copy_mka_args(
            src,
            1,
            16_000,
            &[
                DonorDubOutput {
                    stream_index: 2,
                    out_path: mka1,
                },
                DonorDubOutput {
                    stream_index: 3,
                    out_path: mka2,
                },
            ],
            Some(2),
            Some("eac3"),
            Some(&pure_af),
        ));

        let pipe_pos = args.iter().position(|a| a == "pipe:1").expect("pipe:1 present");
        let anchor_out = &args[..=pipe_pos];
        let dub_outs = &args[pipe_pos + 1..];

        // Anchor Output 0 receives the fused FPS filter with :filter_size=32 and no duplicate aresample.
        let af_pos = anchor_out.iter().position(|a| a == "-af").expect("anchor -af present");
        let af_val = &anchor_out[af_pos + 1];
        assert!(af_val.contains("asetrate=48000*"), "expected asetrate in anchor -af: {af_val}");
        assert!(
            af_val.contains("aresample=16000:filter_size=32"),
            "expected filter_size=32 in anchor -af: {af_val}"
        );
        assert_eq!(af_val.matches("aresample=").count(), 1);
        assert!(anchor_out.windows(2).any(|w| w == ["-downmix:1", "mono"]));

        // Outputs 1..=2 (.mka caches) must NEVER receive -af and must strictly keep `-c:a copy`.
        assert!(
            !dub_outs.iter().any(|a| a == "-af"),
            ".mka dub outputs must never have -af: {dub_outs:?}"
        );
        assert!(
            !dub_outs.iter().any(|a| a.contains("aresample") || a.contains("asetrate")),
            ".mka dub outputs must never have audio filter expressions: {dub_outs:?}"
        );
        assert_eq!(
            dub_outs.windows(2).filter(|w| *w == ["-c:a", "copy"]).count(),
            2,
            "every .mka dub output must remain -c:a copy: {dub_outs:?}"
        );
        assert_eq!(
            dub_outs.windows(2).filter(|w| *w == ["-f", "matroska"]).count(),
            2
        );

        // KeepPitch FPS filter also applies strictly to Output 0.
        let kp_af = build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::KeepPitch, Some(16_000));
        let kp_args = to_strings(build_extract_donor_single_pass_pipe_copy_mka_args(
            src,
            1,
            16_000,
            &[DonorDubOutput {
                stream_index: 2,
                out_path: mka1,
            }],
            Some(2),
            Some("aac"),
            Some(&kp_af),
        ));
        let kp_pipe = kp_args.iter().position(|a| a == "pipe:1").expect("pipe:1");
        let kp_anchor = &kp_args[..=kp_pipe];
        let kp_dub = &kp_args[kp_pipe + 1..];
        let kp_af_pos = kp_anchor.iter().position(|a| a == "-af").expect("-af");
        assert!(kp_anchor[kp_af_pos + 1].contains("atempo="));
        assert!(kp_anchor[kp_af_pos + 1].contains("aresample=16000:filter_size=32"));
        assert!(!kp_dub.iter().any(|a| a == "-af"));
        assert!(kp_dub.windows(2).any(|w| w == ["-c:a", "copy"]));

        // Single-pass WAV fallback applies FPS filter ONLY to Output 0 (`pipe:1`), never to Output 1 (.wav).
        let wav_args = to_strings(build_extract_donor_single_pass_pipe_args(
            src,
            1,
            16_000,
            &[DonorDubOutput {
                stream_index: 2,
                out_path: wav1,
            }],
            Some(2),
            DubPcmFormat::S16Le,
            Some("eac3"),
            Some(&pure_af),
        ));
        let w_pipe = wav_args.iter().position(|a| a == "pipe:1").expect("pipe:1");
        let w_anchor = &wav_args[..=w_pipe];
        let w_dub = &wav_args[w_pipe + 1..];
        let w_af_pos = w_anchor.iter().position(|a| a == "-af").expect("-af");
        assert!(w_anchor[w_af_pos + 1].contains("aresample=16000:filter_size=32"));
        assert!(!w_dub.iter().any(|a| a == "-af"));
    }

    /// Real FFmpeg/FFprobe test verifying that single-pass donor extraction on an
    /// MKV with TWO 5.1 `eac3` streams uses `-downmix:1 mono` for the anchor
    /// while preserving `channels == 6` (`5.1`) and bit-exact PCM in the
    /// `-c:a copy` `donor_dub_2.mka` cache.
    #[test]
    fn single_pass_eac3_downmix_preserves_5_1_mka_channels_and_audio() {
        if !has_ffmpeg() {
            eprintln!("skipping eac3 5.1 downmix test: ffmpeg not in PATH");
            return;
        }
        let dir = tempdir().expect("tempdir");
        let donor_mkv = dir.path().join("donor_2x_eac3_51.mkv");

        let mux = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=24:d=1.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.5,aformat=channel_layouts=5.1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:sample_rate=48000:duration=1.5,aformat=channel_layouts=5.1",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:a",
                "-c:v",
                "mpeg4",
                "-c:a:0",
                "eac3",
                "-b:a:0",
                "384k",
                "-c:a:1",
                "eac3",
                "-b:a:1",
                "384k",
            ])
            .arg(&donor_mkv)
            .output()
            .expect("mux 2x eac3 5.1 mkv");
        assert!(
            mux.status.success(),
            "mux 2x eac3 5.1 mkv failed: {}",
            String::from_utf8_lossy(&mux.stderr)
        );

        let cached_mka = dir.path().join("donor_dub_2.mka");
        let anchor_samples = extract_donor_single_pass_pipe_copy_mka(
            &donor_mkv,
            1,
            16_000,
            &[DonorDubOutput {
                stream_index: 2,
                out_path: &cached_mka,
            }],
            Some(2),
            Some(1.5),
            Some("eac3"),
            None,
        )
        .expect("single-pass eac3 downmix + .mka copy");

        assert!(
            anchor_samples.len() >= 23_000 && anchor_samples.len() <= 25_000,
            "unexpected 16 kHz anchor length: {}",
            anchor_samples.len()
        );

        // Verify via ffprobe that donor_dub_2.mka kept codec_name=eac3 and channels=6.
        let mka_streams =
            crate::ffprobe::list_audio_streams(&cached_mka).expect("ffprobe donor_dub_2.mka");
        assert_eq!(mka_streams.len(), 1);
        assert_eq!(mka_streams[0].codec_name, "eac3");
        assert_eq!(
            mka_streams[0].channels, 6,
            "single-pass -downmix:1 mono must NOT alter channels=6 of copied donor_dub_2.mka"
        );

        // Verify full 6-channel PCM decoded from donor_dub_2.mka matches direct extraction bit-exact.
        let direct_wav = dir.path().join("direct_dub_2.wav");
        extract_dub_with_options(&donor_mkv, 2, &direct_wav, Some(2), DubPcmFormat::S16Le)
            .expect("direct extract dub 2");
        let mut wav_reader =
            crate::audio::wav::WavStreamReader::open(&direct_wav).expect("open direct wav");
        assert_eq!(wav_reader.channels(), 6);
        let expected_frames = wav_reader.frames();
        let mut direct_samples = Vec::new();
        wav_reader
            .read_frames_into(0, expected_frames, &mut direct_samples)
            .expect("read direct wav");

        let mut pipe = DonorDubPipe::spawn(
            &cached_mka,
            0,
            48_000,
            6,
            DubPcmFormat::S16Le,
            None,
            Some(2),
        )
        .expect("spawn DonorDubPipe on donor_dub_2.mka");
        let mut pipe_samples = Vec::with_capacity(direct_samples.len());
        let mut chunk = Vec::new();
        let mut scratch = vec![0u8; DONOR_DUB_PIPE_BUF_BYTES];
        loop {
            let n = pipe
                .read_frames_f32(&mut chunk, 4096, &mut scratch)
                .expect("read DonorDubPipe");
            if n == 0 {
                break;
            }
            pipe_samples.extend_from_slice(&chunk);
        }
        pipe.close(false).expect("close DonorDubPipe");
        assert_eq!(pipe_samples.len(), direct_samples.len());
        for (i, (&got, &want)) in pipe_samples.iter().zip(direct_samples.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "5.1 eac3 .mka sample {i} diverged from direct decode"
            );
        }
    }

    #[test]
    fn parallel_opus_chunk_encoder_remux_args_and_256k_pipe_buffers() {
        assert_eq!(PCM_PIPE_BUF_BYTES, 256 * 1024);
        assert_eq!(ANCHOR_PIPE_CHUNK_BYTES, 256 * 1024);
        assert_eq!(DONOR_DUB_PIPE_BUF_BYTES, 256 * 1024);
        assert_eq!(MASTER_RECAP_PIPE_BUF_BYTES, 256 * 1024);

        let args_20 = build_opus_chunk_encoder_args(48_000, 2, Some(128), 0);
        assert!(args_20.windows(2).any(|w| w == ["-threads", "1"]));
        assert!(args_20.windows(2).any(|w| w == ["-frame_duration", "20"]));
        assert!(args_20.windows(2).any(|w| w == ["-mapping_family", "0"]));
        assert!(args_20.windows(2).any(|w| w == ["-ch_layout", "stereo"]));
        assert!(args_20.windows(2).any(|w| w == ["-f", "opus"]));

        let args_51 = build_opus_chunk_encoder_args(48_000, 6, Some(256), 5);
        assert!(args_51.windows(2).any(|w| w == ["-mapping_family", "1"]));
        assert!(args_51.windows(2).any(|w| w == ["-ch_layout", "5.1"]));
        assert!(args_51.windows(2).any(|w| w == ["-compression_level", "5"]));
        assert!(args_51.windows(2).any(|w| w == ["-b:a", "256k"]));

        let fused_cfg = FusedMuxConfig {
            master_file: PathBuf::from("/tmp/master.mkv"),
            master_anchor_track: Some(1),
            master_anchor_lang: Some("eng".into()),
            donor_index: 2,
            dub_language: Some("por".into()),
            dub_title: Some("PT-BR 5.1".into()),
            output_file: PathBuf::from("/tmp/out.mkv"),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(256),
            opus_complexity: 0,
            audio_filter: None,
            keep_master_subs: true,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: None,
            donor_synced_subs: Vec::new(),
        };
        let remux_args: Vec<String> = build_fused_preencoded_remux_args(
            &fused_cfg,
            Path::new("/tmp/dub_stitched_2.opus"),
            Some(300.0),
            1,
            Path::new("/tmp/.out.part.mkv"),
            ThreadQueueSupport {
                input: true,
                output: true,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        for pair in [
            ["-progress", "pipe:1"],
            ["-c:v", "copy"],
            ["-c:a:0", "copy"],
            ["-c:a:1", "copy"],
            ["-write_crc32", "0"],
            ["-default_mode", "passthrough"],
            ["-cues_to_front", "1"],
            ["-reserve_index_space", "1000k"],
            ["-cluster_size_limit", "2M"],
            ["-cluster_time_limit", "3000"],
            ["-avoid_negative_ts", "auto"],
            ["-max_interleave_delta", "2000000"],
        ] {
            assert!(
                remux_args.windows(2).any(|w| w == pair),
                "missing expected remux flag pair {pair:?} in {remux_args:?}"
            );
        }
    }

    #[test]
    fn hybrid_seek_is_sample_exact_at_cluster_boundaries_for_eac3_and_opus() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let wav_path = dir.path().join("chirp12.wav");
        let total_frames = (12 * sr) as usize;
        let mut samples = Vec::with_capacity(total_frames * 2);
        for f in 0..total_frames {
            let t = f as f64 / sr as f64;
            let ph = 2.0 * std::f64::consts::PI * (180.0 * t + 25.0 * t * t);
            samples.push((ph.sin() * 0.45) as f32);
            samples.push(((ph * 1.19).cos() * 0.40) as f32);
        }
        let spec = hound::WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        crate::audio::wav::write_interleaved_f32(&wav_path, &samples, &spec).unwrap();

        for (name, enc_args) in [
            ("eac3", vec!["-c:a", "eac3", "-b:a", "192k"]),
            ("opus", vec!["-c:a", "libopus", "-b:a", "128k"]),
        ] {
            let mka = dir.path().join(format!("{name}_12s.mka"));
            let st = crate::binpath::ffmpeg_command()
                .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
                .arg(&wav_path)
                .args(&enc_args)
                .args(["-f", "matroska"])
                .arg(&mka)
                .status()
                .unwrap();
            assert!(st.success());

            let mut ref_pipe = DonorDubPipe::spawn(
                &mka,
                0,
                sr,
                channels,
                DubPcmFormat::S16Le,
                None,
                Some(1),
            )
            .unwrap();
            let mut ref_all = Vec::new();
            let mut scratch = vec![0u8; DONOR_DUB_PIPE_BUF_BYTES];
            loop {
                let mut chunk = Vec::new();
                let n = ref_pipe.read_frames_f32(&mut chunk, 48_000, &mut scratch).unwrap();
                if n == 0 {
                    break;
                }
                ref_all.extend_from_slice(&chunk);
            }
            ref_pipe.close(false).unwrap();

            let pts_off = probe_stream_pts_sample_offset(&mka, 0, sr);
            let pipe_spec = DonorPipeSpec {
                source_path: mka.clone(),
                stream_index: 0,
                sample_rate: sr,
                channels,
                pcm_format: DubPcmFormat::S16Le,
                audio_filter: None,
                threads: Some(1),
            };
            // Check 5.500s (seek_ms = 5000ms right on Matroska cluster boundary!) and 8.000s.
            for &target_frame in &[5_500u64 * 48, 8_000u64 * 48] {
                let mut win = WindowedDonorPipe::spawn_at_frame(
                    &pipe_spec,
                    MIN_DONOR_WINDOW_BYTES,
                    target_frame,
                    Some(pts_off),
                )
                .unwrap();
                let mut got = Vec::new();
                win.read_frames_into(target_frame as i64, 2048, &mut got)
                    .unwrap();
                win.close(true).unwrap();
                let ref_slice = &ref_all
                    [(target_frame as usize) * 2..(target_frame as usize + 2048) * 2];
                let mae_at = |lag: isize| -> f64 {
                    let mut sum = 0.0_f64;
                    let mut cnt = 0usize;
                    for f_i in 4..(2048 - 4) {
                        let g_i = (f_i as isize + lag) as usize;
                        for c in 0..2 {
                            sum += (got[f_i * 2 + c] - ref_slice[g_i * 2 + c]).abs() as f64;
                            cnt += 1;
                        }
                    }
                    sum / cnt.max(1) as f64
                };
                let mae0 = mae_at(0);
                let mae_m1 = mae_at(-1);
                let mae_p1 = mae_at(1);
                assert!(
                    mae0 < 0.01 && mae0 < mae_m1 * 0.25 && mae0 < mae_p1 * 0.25,
                    "{name} @ frame {target_frame}: expected 0-sample lag (pts_off={pts_off}, mae0={mae0:.6}, mae-1={mae_m1:.6}, mae+1={mae_p1:.6})"
                );
            }
        }
    }

    #[test]
    fn scout_fps_seek_plan_converts_stretched_to_orig_both_directions_at_30_min() {
        let sr = 48_000u32;
        let target_s = 1_800.0_f64; // 30 minutes on the stretched timeline
        let target_frame = (target_s * f64::from(sr)).round() as u64;

        // 1. Format-proportional main_pipe window ceiling:
        //    - 5.1 s16le @ 48 kHz (576 KB/s): 13.0 s = 7,488,000 B (~7.14 MiB) <= 8 MiB
        //    - 2.0 s16le @ 48 kHz (192 KB/s): 13.0 s = 2,496,000 B (~2.38 MiB)
        //    - 5.1 f32le @ 48 kHz (1152 KB/s): capped at 8.0 MiB
        //    - 1.0 s16le @ 48 kHz (96 KB/s): floored at 1.5 MiB
        let cap_51_s16 = reseek_donor_window_cap_bytes(sr, 6, DubPcmFormat::S16Le);
        assert_eq!(cap_51_s16, 7_488_000);
        assert!(cap_51_s16 <= MAX_RESEEK_DONOR_WINDOW_BYTES);
        assert_eq!(
            reseek_donor_window_cap_bytes(sr, 2, DubPcmFormat::S16Le),
            2_496_000
        );
        assert_eq!(
            reseek_donor_window_cap_bytes(sr, 6, DubPcmFormat::F32Le),
            MAX_RESEEK_DONOR_WINDOW_BYTES
        );
        assert_eq!(
            reseek_donor_window_cap_bytes(sr, 1, DubPcmFormat::S16Le),
            RESEEK_DONOR_WINDOW_BYTES
        );

        // 2. Film 23.976 -> PAL 25.000: ratio = (24000/1001)/25 ≈ 0.95904 < 1.0
        //    Donor is sped up / shortened, so t_stretched = 1800s maps to a LATER
        //    original container timestamp: donor_orig_s = 1800 / ratio ≈ 1876.875 s!
        let ratio_film_to_pal = (24_000.0 / 1_001.0) / 25.0;
        for &keep_pitch in &[false, true] {
            let spec = ScoutFpsSeekSpec::from_fps_ratio(sr, ratio_film_to_pal, keep_pitch);
            let plan = compute_donor_seek_plan(target_frame, sr, true, Some(spec));
            let fast_ms = plan
                .fast_input_seek_ms
                .expect("23.976->25 scout seek at 30 min must emit non-zero input -ss");
            let expected_orig_s = target_s / spec.effective_ratio;
            assert!(
                (expected_orig_s - 1_876.875).abs() < 0.05,
                "23.976->25 donor_orig_s must be ~1876.875s (never inverted), got {expected_orig_s:.3}s"
            );
            let expected_fast_s = expected_orig_s - SCOUT_FPS_SEEK_PREROLL_ORIG_S - 1.0;
            let got_fast_s = fast_ms as f64 / 1000.0;
            assert!(
                (got_fast_s - expected_fast_s).abs() < 0.01,
                "23.976->25 (keep_pitch={keep_pitch}): expected input -ss ~{expected_fast_s:.3}s, got {got_fast_s:.3}s"
            );
            let fine_s = plan.fine_output_seek_s.expect("fine output -ss");
            assert!((fine_s - spec.effective_ratio).abs() < 1e-6);
            // Discard must be ~3.0 s * effective_ratio (NOT 30 min = 86.4M frames!).
            let discard_s = plan.base_discard_frames as f64 / f64::from(sr);
            assert!(
                (discard_s - SCOUT_FPS_SEEK_PREROLL_ORIG_S * spec.effective_ratio).abs() < 0.02,
                "23.976->25 discard_s should match ~2.88s preroll, got {discard_s:.3}s"
            );

            // Verify generated FFmpeg argv places input -ss BEFORE -i and output -ss AFTER -i.
            let af = build_fps_audio_filter(
                sr,
                ratio_film_to_pal,
                select_fps_adjust_method(ratio_film_to_pal, keep_pitch),
                None,
            );
            let args: Vec<String> = build_donor_dub_pipe_args_with_hybrid_seek(
                Path::new("/tmp/donor.mka"),
                0,
                DubPcmFormat::S16Le,
                Some(&af),
                Some(2),
                plan.fast_input_seek_ms,
                plan.fine_output_seek_s,
            )
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
            let i_pos = args.iter().position(|a| a == "-i").expect("-i arg");
            let ss_positions: Vec<usize> = args
                .iter()
                .enumerate()
                .filter_map(|(idx, a)| (a == "-ss").then_some(idx))
                .collect();
            assert_eq!(ss_positions.len(), 2, "expected input + output -ss: {args:?}");
            assert!(ss_positions[0] < i_pos && ss_positions[1] > i_pos);
            let in_ss: f64 = args[ss_positions[0] + 1].parse().expect("parse in_ss");
            assert!(
                (in_ss - expected_fast_s).abs() < 0.01,
                "argv input -ss must be ~{expected_fast_s:.3}s, got {in_ss:.3}s"
            );
        }

        // 3. PAL 25.000 -> Film 23.976: ratio = 25/(24000/1001) ≈ 1.04271 > 1.0
        //    Donor is slowed down / lengthened, so t_stretched = 1800s maps to an
        //    EARLIER original container timestamp: donor_orig_s = 1800 / ratio ≈ 1726.275 s!
        let ratio_pal_to_film = 25.0 / (24_000.0 / 1_001.0);
        for &keep_pitch in &[false, true] {
            let spec = ScoutFpsSeekSpec::from_fps_ratio(sr, ratio_pal_to_film, keep_pitch);
            let plan = compute_donor_seek_plan(target_frame, sr, true, Some(spec));
            let fast_ms = plan
                .fast_input_seek_ms
                .expect("25->23.976 scout seek at 30 min must emit non-zero input -ss");
            let expected_orig_s = target_s / spec.effective_ratio;
            assert!(
                (expected_orig_s - 1_726.275).abs() < 0.05,
                "25->23.976 donor_orig_s must be ~1726.275s (never inverted), got {expected_orig_s:.3}s"
            );
            let expected_fast_s = expected_orig_s - SCOUT_FPS_SEEK_PREROLL_ORIG_S - 1.0;
            let got_fast_s = fast_ms as f64 / 1000.0;
            assert!(
                (got_fast_s - expected_fast_s).abs() < 0.01,
                "25->23.976 (keep_pitch={keep_pitch}): expected input -ss ~{expected_fast_s:.3}s, got {got_fast_s:.3}s"
            );
            let fine_s = plan.fine_output_seek_s.expect("fine output -ss");
            assert!((fine_s - spec.effective_ratio).abs() < 1e-6);
            let discard_s = plan.base_discard_frames as f64 / f64::from(sr);
            assert!(
                (discard_s - SCOUT_FPS_SEEK_PREROLL_ORIG_S * spec.effective_ratio).abs() < 0.02,
                "25->23.976 discard_s should match ~3.13s preroll, got {discard_s:.3}s"
            );
        }

        // 4. Conservative main_pipe invariant: when `scout_fps_seek == None` and
        //    `has_audio_filter == true`, MUST remain strictly t = 0 (sample-exact).
        let main_plan = compute_donor_seek_plan(target_frame, sr, true, None);
        assert_eq!(main_plan.fast_input_seek_ms, None);
        assert_eq!(main_plan.fine_output_seek_s, None);
        assert_eq!(main_plan.seek_out_frame, 0);
        assert_eq!(main_plan.base_discard_frames, target_frame);
    }

    #[test]
    fn scout_fps_fast_seek_alignment_short_vs_long_advance_and_retroactive_reseek() {
        if !has_ffmpeg() {
            eprintln!("skipping scout_fps_fast_seek test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let mka = dir.path().join("scout_fps_ac3.mka");
        // 30s AC3 in Matroska with sharp tone markers at original t = 10s, 14s, 26s.
        let st = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=if(between(t\\,10.0\\,10.05)+between(t\\,14.0\\,14.05)+between(t\\,26.0\\,26.05)\\,0.8*sin(2*PI*1000*t)\\,0):s=48000:d=30:c=stereo",
                "-c:a",
                "ac3",
                "-b:a",
                "192k",
                "-f",
                "matroska",
            ])
            .arg(&mka)
            .status()
            .expect("encode ac3 mka");
        assert!(st.success());

        let ratio = 25.0 / (24_000.0 / 1_001.0); // PAL 25 -> Film 23.976
        let af = build_fps_audio_filter(sr, ratio, FpsAdjustMethod::PureResample, None);
        let fps_spec = ScoutFpsSeekSpec::from_fps_ratio(sr, ratio, false);

        // Full sequential reference from t = 0.
        let mut ref_pipe = DonorDubPipe::spawn(
            &mka,
            0,
            sr,
            channels,
            DubPcmFormat::S16Le,
            Some(&af),
            Some(1),
        )
        .expect("spawn ref");
        let mut ref_all = Vec::new();
        let mut scratch = vec![0u8; DONOR_DUB_PIPE_BUF_BYTES];
        loop {
            let mut chunk = Vec::new();
            let got = ref_pipe
                .read_frames_f32(&mut chunk, 48_000, &mut scratch)
                .expect("read ref");
            if got == 0 {
                break;
            }
            ref_all.extend_from_slice(&chunk);
        }
        ref_pipe.close(false).expect("close ref");

        let find_marker_near = |samples: &[f32], start_frame: usize, window_frames: usize| -> usize {
            let ch = channels as usize;
            let lo = start_frame.min(samples.len() / ch);
            let hi = (start_frame + window_frames).min(samples.len() / ch);
            (lo..hi)
                .find(|&f| samples[f * ch].abs() > 0.1)
                .expect("expected tone marker in window")
        };

        let ref_m10 = find_marker_near(&ref_all, (10.0 * sr as f64) as usize, sr as usize);
        let ref_m14 = find_marker_near(&ref_all, (14.2 * sr as f64) as usize, sr as usize);
        let ref_m26 = find_marker_near(&ref_all, (26.7 * sr as f64) as usize, sr as usize);

        let pipe_spec = DonorPipeSpec {
            source_path: mka.clone(),
            stream_index: 0,
            sample_rate: sr,
            channels,
            pcm_format: DubPcmFormat::S16Le,
            audio_filter: Some(af),
            threads: Some(1),
        };

        // 1. Initial open directly near marker at ~10.43s (never t = 0!).
        let start10 = ref_m10.saturating_sub(sr as usize / 5) as u64;
        let mut scout = WindowedDonorPipe::spawn_scout_at_frame(
            &pipe_spec,
            512 * 1024,
            start10,
            None,
            Some(fps_spec),
        )
        .expect("spawn scout");
        assert!(
            scout.last_input_seek_ms().unwrap_or(0) > 4_000,
            "initial FPS scout open must use non-zero input -ss, got {:?}",
            scout.last_input_seek_ms()
        );
        assert_eq!(scout.reseek_count(), 0);
        let mut buf = Vec::new();
        scout
            .read_frames_into(start10 as i64, sr as usize / 2, &mut buf)
            .expect("read marker 10");
        let got_m10 = start10 as usize + find_marker_near(&buf, 0, sr as usize / 2);
        let err10_ms = (got_m10 as isize - ref_m10 as isize).abs() as f64 / sr as f64 * 1000.0;
        assert!(
            err10_ms < 2.0,
            "marker @10s fast-seek alignment must be < 2 ms, got {err10_ms:.3} ms"
        );

        // 2. Short forward advance (~4.1s <= SCOUT_FORWARD_RESEEK_JUMP_S = 8.0s):
        //    must reuse open FFmpeg pipe (reseek_count stays 0!).
        let start14 = ref_m14.saturating_sub(sr as usize / 5) as u64;
        assert!(
            !scout.should_forward_reseek(start14),
            "short ~4s advance must NOT trigger forward reseek"
        );
        scout
            .read_frames_into(start14 as i64, sr as usize / 2, &mut buf)
            .expect("read marker 14");
        assert_eq!(
            scout.reseek_count(),
            0,
            "short forward advance must not kill/respawn FFmpeg"
        );
        let got_m14 = start14 as usize + find_marker_near(&buf, 0, sr as usize / 2);
        let err14_ms = (got_m14 as isize - ref_m14 as isize).abs() as f64 / sr as f64 * 1000.0;
        assert!(
            err14_ms < 2.0,
            "marker @14s alignment after short advance must be < 2 ms, got {err14_ms:.3} ms"
        );

        // 3. Large forward jump (~12.2s > SCOUT_FORWARD_RESEEK_JUMP_S = 8.0s):
        //    must trigger direct -ss fast-seek (reseek_count == 1, input -ss near ~22s!).
        let start26 = ref_m26.saturating_sub(sr as usize / 5) as u64;
        assert!(
            scout.should_forward_reseek(start26),
            "large >8s jump must trigger forward fast-seek"
        );
        scout
            .read_frames_into(start26 as i64, sr as usize / 2, &mut buf)
            .expect("read marker 26");
        assert_eq!(scout.reseek_count(), 1);
        assert!(
            scout.last_input_seek_ms().unwrap_or(0) > 20_000,
            "large forward jump must seek directly near ~22s, got {:?}",
            scout.last_input_seek_ms()
        );
        let got_m26 = start26 as usize + find_marker_near(&buf, 0, sr as usize / 2);
        let err26_ms = (got_m26 as isize - ref_m26 as isize).abs() as f64 / sr as f64 * 1000.0;
        assert!(
            err26_ms < 2.0,
            "marker @26s alignment after forward fast-seek must be < 2 ms, got {err26_ms:.3} ms"
        );

        // 4. Retroactive backward reseek back to marker @14s:
        //    must NOT rewind to t = 0; must seek directly near ~10s and align < 2 ms!
        scout.reseek_to(start14).expect("retroactive reseek");
        assert_eq!(scout.reseek_count(), 2);
        assert!(
            scout.last_input_seek_ms().unwrap_or(0) > 8_000,
            "retroactive FPS scout reseek must seek directly (NEVER t = 0), got {:?}",
            scout.last_input_seek_ms()
        );
        scout
            .read_frames_into(start14 as i64, sr as usize / 2, &mut buf)
            .expect("read marker 14 after backward reseek");
        let got_m14_back = start14 as usize + find_marker_near(&buf, 0, sr as usize / 2);
        let err14_back_ms =
            (got_m14_back as isize - ref_m14 as isize).abs() as f64 / sr as f64 * 1000.0;
        assert!(
            err14_back_ms < 2.0,
            "marker @14s alignment after retroactive fast-seek must be < 2 ms, got {err14_back_ms:.3} ms"
        );
        scout.close(true).expect("close scout");
    }

    #[test]
    fn dub_anchor_probe_pipe_places_vn_sn_dn_before_ss_and_i() {
        let path = Path::new("/tmp/donor.mkv");
        let args_hybrid: Vec<String> = build_dub_anchor_probe_pipe_args(path, 1, 120.0, 10.0, 8_000, Some(1))
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let pos_vn = args_hybrid.iter().position(|a| a == "-vn").expect("-vn");
        let pos_sn = args_hybrid.iter().position(|a| a == "-sn").expect("-sn");
        let pos_dn = args_hybrid.iter().position(|a| a == "-dn").expect("-dn");
        let pos_ss = args_hybrid.iter().position(|a| a == "-ss").expect("-ss");
        let pos_i = args_hybrid.iter().position(|a| a == "-i").expect("-i");
        assert!(pos_vn < pos_ss && pos_sn < pos_ss && pos_dn < pos_ss, "args={args_hybrid:?}");
        assert!(pos_ss < pos_i, "args={args_hybrid:?}");

        let args_early: Vec<String> = build_dub_anchor_probe_pipe_args(path, 2, 4.0, 10.0, 8_000, Some(1))
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let pos_vn_e = args_early.iter().position(|a| a == "-vn").expect("-vn");
        let pos_i_e = args_early.iter().position(|a| a == "-i").expect("-i");
        assert!(pos_vn_e < pos_i_e, "args={args_early:?}");
    }

    #[test]
    fn probe_stream_pts_origin_s_preserves_explicit_container_delay_over_250ms() {
        if crate::binpath::ffmpeg_command().arg("-version").output().is_err()
            || crate::binpath::ffprobe_command().arg("-version").output().is_err()
        {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("tone.wav");
        let mkv = dir.path().join("delayed_600ms.mkv");
        let st1 = crate::binpath::ffmpeg_command()
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=2.0",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&wav)
            .status()
            .expect("ffmpeg wav");
        assert!(st1.success());

        let st2 = crate::binpath::ffmpeg_command()
            .args(["-y", "-v", "error", "-i"])
            .arg(&wav)
            .args(["-itsoffset", "0.600", "-i"])
            .arg(&wav)
            .args(["-map", "0:a", "-map", "1:a", "-c:a", "flac"])
            .arg(&mkv)
            .status()
            .expect("ffmpeg mkv");
        assert!(st2.success());

        let origin_s0 = probe_stream_pts_origin_s(&mkv, 0);
        let origin_s1 = probe_stream_pts_origin_s(&mkv, 1);
        assert!(
            origin_s0.abs() < 0.005,
            "expected stream 0 origin ~0.000s, got {origin_s0:.6}s"
        );
        assert!(
            (origin_s1 - 0.600).abs() < 0.005,
            "expected stream 1 origin ~+0.600s (>250ms cap), got {origin_s1:.6}s"
        );
    }

    #[test]
    fn decoupled_master_subs_mks_args_for_all_three_builders_and_fallback() {
        let master = Path::new("/storage/emulated/0/Movies/master.mkv");
        let mks = Path::new("/tmp/dubsync-ws/master_subs.mks");
        let dub1 = SyncedDub {
            donor_index: 1,
            wav: PathBuf::from("/tmp/dubsync-ws/dub1.mka"),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let dub2 = SyncedDub {
            donor_index: 2,
            wav: PathBuf::from("/tmp/dubsync-ws/dub2.mka"),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let dubs = [
            DubForRemux {
                synced: &dub1,
                language: Some("por".into()),
                title: Some("PT-BR".into()),
            },
            DubForRemux {
                synced: &dub2,
                language: Some("spa".into()),
                title: Some("ES".into()),
            },
        ];
        let donor_subs = vec![
            DonorSyncedSub {
                srt_path: PathBuf::from("/tmp/dubsync-ws/donor_sub_0.srt"),
                language: Some("por".into()),
                title: Some("Forced PT".into()),
                forced: true,
                default: false,
            },
            DonorSyncedSub {
                srt_path: PathBuf::from("/tmp/dubsync-ws/donor_sub_1.srt"),
                language: Some("eng".into()),
                title: Some("SDH".into()),
                forced: false,
                default: true,
            },
        ];
        let tq = ThreadQueueSupport {
            input: true,
            output: true,
        };
        let to_strings = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        // 0. [2/7] single-pass anchor + master_subs.mks extraction args:
        let ext_args_clear = to_strings(build_extract_anchor_s16le_pipe_with_subs_args(
            master,
            2,
            8_000,
            Some(2),
            None,
            Some("ac3"),
            Some(MasterSubsMksOutput {
                out_path: mks,
                clear_default_flag: true,
            }),
        ));
        let ext_i = ext_args_clear.iter().position(|a| a == "-i").expect("-i");
        assert!(
            !ext_args_clear[..ext_i].iter().any(|a| a == "-sn"),
            "input flags must NOT strip subtitles when caching master_subs.mks: {ext_args_clear:?}"
        );
        assert!(ext_args_clear[..ext_i].iter().any(|a| a == "-vn"));
        assert!(ext_args_clear[..ext_i].iter().any(|a| a == "-dn"));
        assert_eq!(
            &ext_args_clear[ext_args_clear.len() - 14..],
            [
                "-map",
                "0:s",
                "-vn",
                "-an",
                "-dn",
                "-c:s",
                "copy",
                "-disposition:s",
                "-default",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
                mks.to_str().unwrap(),
            ]
        );
        // When a master subtitle IS default=1, omit `-disposition:s -default` and keep `-default_mode passthrough`.
        let ext_args_keep = to_strings(build_extract_anchor_s16le_pipe_with_subs_args(
            master,
            2,
            8_000,
            Some(2),
            None,
            Some("ac3"),
            Some(MasterSubsMksOutput {
                out_path: mks,
                clear_default_flag: false,
            }),
        ));
        assert!(
            !ext_args_keep.iter().any(|a| a == "-disposition:s"),
            "must NOT clear default flag when a master sub is explicitly default=1: {ext_args_keep:?}"
        );
        assert_eq!(
            &ext_args_keep[ext_args_keep.len() - 12..],
            [
                "-map",
                "0:s",
                "-vn",
                "-an",
                "-dn",
                "-c:s",
                "copy",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
                mks.to_str().unwrap(),
            ]
        );

        // Helper: verify `mks` input has NO -probesize/-analyzeduration directly before it (PGS/VobSub safety).
        let assert_mks_input_unrestricted = |args: &[String], label: &str| {
            let mks_pos = args
                .iter()
                .position(|a| a == mks.to_str().unwrap())
                .unwrap_or_else(|| panic!("{label}: missing master_subs.mks input"));
            assert_eq!(args[mks_pos - 1], "-i", "{label}: -i must precede mks");
            // Walk back to the previous `-i` (or start) and ensure no probesize/analyzeduration belongs to mks.
            let prev_input = args[..mks_pos - 1]
                .iter()
                .rposition(|a| a == "-i")
                .map(|p| p + 2)
                .unwrap_or(0);
            let mks_opts = &args[prev_input..mks_pos - 1];
            assert!(
                !mks_opts
                    .iter()
                    .any(|a| a == "-probesize" || a == "-analyzeduration"),
                "{label}: master_subs.mks must NOT restrict probesize/analyzeduration (PGS/VobSub): {mks_opts:?}"
            );
        };

        // 1. `build_remux_args` with 2 dubs + decoupled master_subs.mks + 2 donor subs.
        let remux_mks = to_strings(build_remux_args(
            master,
            Some(2),
            Some("chi"),
            &dubs,
            Path::new("/tmp/.out.part.mkv"),
            Some(300.0),
            DubCodec::Opus,
            &[Some(128), Some(128)],
            5,
            true,
            5,
            Some(mks),
            &donor_subs,
            tq,
        ));
        let master_pos = remux_mks
            .iter()
            .position(|a| a == master.to_str().unwrap())
            .expect("master pos");
        assert_eq!(
            &remux_mks[master_pos - 3..=master_pos],
            ["-an", "-sn", "-i", master.to_str().unwrap()]
        );
        assert_mks_input_unrestricted(&remux_mks, "build_remux_args");
        // Inputs: 0=master(v), 1=master(a), 2=dub1, 3=dub2, 4=master_subs.mks, 5=donor_sub_0, 6=donor_sub_1.
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "0:v"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "3:a"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "4:s"]));
        assert!(!remux_mks.windows(2).any(|w| w == ["-map", "0:s"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "5:0"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "6:0"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-map", "0:t?"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-c:s:0", "copy"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-c:s:6", "copy"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-disposition:s:5", "forced"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-disposition:s:6", "default"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-max_interleave_delta", "2000000"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-avoid_negative_ts", "auto"]));
        assert!(remux_mks.windows(2).any(|w| w == ["-reserve_index_space", "1000k"]));

        // 1b. `build_remux_args` fallback without `.mks`: decoupled `-vn -an -dn -i master` at input 4,
        // donor subs at 5 & 6, bounded delta=2000000 (never 0).
        let remux_fb = to_strings(build_remux_args(
            master,
            Some(2),
            Some("chi"),
            &dubs,
            Path::new("/tmp/.out.part.mkv"),
            Some(300.0),
            DubCodec::Opus,
            &[Some(128), Some(128)],
            5,
            true,
            5,
            None,
            &donor_subs,
            tq,
        ));
        assert!(remux_fb.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(remux_fb.windows(2).any(|w| w == ["-map", "4:s"]));
        assert!(!remux_fb.windows(2).any(|w| w == ["-map", "0:s"]));
        assert!(remux_fb.windows(2).any(|w| w == ["-map", "5:0"]));
        assert!(remux_fb.windows(2).any(|w| w == ["-map", "6:0"]));
        assert!(remux_fb.windows(2).any(|w| w == ["-max_interleave_delta", "2000000"]));

        // 2. `build_fused_mux_args` with decoupled master_subs.mks + 2 donor subs.
        let fused_cfg = FusedMuxConfig {
            master_file: master.to_path_buf(),
            master_anchor_track: Some(2),
            master_anchor_lang: Some("chi".into()),
            donor_index: 0,
            dub_language: Some("por".into()),
            dub_title: Some("PT-BR".into()),
            output_file: PathBuf::from("/tmp/out.mkv"),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(128),
            opus_complexity: 5,
            audio_filter: None,
            keep_master_subs: true,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: Some(mks.to_path_buf()),
            donor_synced_subs: donor_subs.clone(),
        };
        let fused_args = to_strings(build_fused_mux_args(
            &fused_cfg,
            48_000,
            2,
            5,
            Path::new("/tmp/.out.part.mkv"),
            tq,
        ));
        let f_master_pos = fused_args
            .iter()
            .position(|a| a == master.to_str().unwrap())
            .expect("fused master pos");
        assert_eq!(
            &fused_args[f_master_pos - 3..=f_master_pos],
            ["-an", "-sn", "-i", master.to_str().unwrap()]
        );
        assert_mks_input_unrestricted(&fused_args, "build_fused_mux_args");
        // Inputs: 0=master(v), 1=master(a), 2=pipe:0, 3=master_subs.mks, 4=donor_sub_0, 5=donor_sub_1.
        assert!(fused_args.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(fused_args.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(fused_args.windows(2).any(|w| w == ["-map", "3:s"]));
        assert!(!fused_args.windows(2).any(|w| w == ["-map", "0:s"]));
        assert!(fused_args.windows(2).any(|w| w == ["-map", "4:0"]));
        assert!(fused_args.windows(2).any(|w| w == ["-map", "5:0"]));
        assert!(fused_args.windows(2).any(|w| w == ["-disposition:s:5", "forced"]));
        assert!(fused_args.windows(2).any(|w| w == ["-disposition:s:6", "default"]));

        // 2b. `build_fused_mux_args` fallback without `.mks`.
        let fused_cfg_fb = FusedMuxConfig {
            master_subs_mks: None,
            ..fused_cfg.clone()
        };
        let fused_fb = to_strings(build_fused_mux_args(
            &fused_cfg_fb,
            48_000,
            2,
            5,
            Path::new("/tmp/.out.part.mkv"),
            tq,
        ));
        assert!(fused_fb.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(fused_fb.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(fused_fb.windows(2).any(|w| w == ["-map", "3:s"]));
        assert!(!fused_fb.windows(2).any(|w| w == ["-map", "0:s"]));
        assert!(fused_fb.windows(2).any(|w| w == ["-map", "4:0"]));
        assert!(fused_fb.windows(2).any(|w| w == ["-map", "5:0"]));

        // 3. `build_fused_preencoded_remux_args` with decoupled master_subs.mks + 2 donor subs.
        let pre_args = to_strings(build_fused_preencoded_remux_args(
            &fused_cfg,
            Path::new("/tmp/dubsync-ws/dub_stitched_0.opus"),
            Some(300.0),
            5,
            Path::new("/tmp/.out.part.mkv"),
            tq,
        ));
        let p_master_pos = pre_args
            .iter()
            .position(|a| a == master.to_str().unwrap())
            .expect("preencoded master pos");
        assert_eq!(
            &pre_args[p_master_pos - 3..=p_master_pos],
            ["-an", "-sn", "-i", master.to_str().unwrap()]
        );
        assert_mks_input_unrestricted(&pre_args, "build_fused_preencoded_remux_args");
        assert!(pre_args.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(pre_args.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(pre_args.windows(2).any(|w| w == ["-map", "3:s"]));
        assert!(!pre_args.windows(2).any(|w| w == ["-map", "0:s"]));
        assert!(pre_args.windows(2).any(|w| w == ["-map", "4:0"]));
        assert!(pre_args.windows(2).any(|w| w == ["-map", "5:0"]));
        assert!(pre_args.windows(2).any(|w| w == ["-disposition:s:5", "forced"]));
        assert!(pre_args.windows(2).any(|w| w == ["-disposition:s:6", "default"]));
        assert!(pre_args.windows(2).any(|w| w == ["-avoid_negative_ts", "auto"]));
        assert!(pre_args.windows(2).any(|w| w == ["-reserve_index_space", "1000k"]));

        // 3b. `build_fused_preencoded_remux_args` fallback without `.mks`.
        let pre_fb = to_strings(build_fused_preencoded_remux_args(
            &fused_cfg_fb,
            Path::new("/tmp/dubsync-ws/dub_stitched_0.opus"),
            Some(300.0),
            5,
            Path::new("/tmp/.out.part.mkv"),
            tq,
        ));
        assert!(pre_fb.windows(2).any(|w| w == ["-map", "1:2"]));
        assert!(pre_fb.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(pre_fb.windows(2).any(|w| w == ["-map", "3:s"]));
        assert!(!pre_fb.windows(2).any(|w| w == ["-map", "0:s"]));
        assert!(pre_fb.windows(2).any(|w| w == ["-map", "4:0"]));
        assert!(pre_fb.windows(2).any(|w| w == ["-map", "5:0"]));
    }

    /// Minimal EBML VINT readers used by the Matroska interleaving E2E regression test.
    fn ebml_read_id(buf: &[u8], pos: &mut usize) -> Option<u32> {
        let first = *buf.get(*pos)?;
        let mut mask = 0x80u8;
        let mut len = 1usize;
        while len <= 4 && (first & mask) == 0 {
            mask >>= 1;
            len += 1;
        }
        if len > 4 || *pos + len > buf.len() {
            return None;
        }
        let mut val = 0u32;
        for i in 0..len {
            val = (val << 8) | u32::from(buf[*pos + i]);
        }
        *pos += len;
        Some(val)
    }

    fn ebml_read_vint(buf: &[u8], pos: &mut usize) -> Option<u64> {
        let first = *buf.get(*pos)?;
        let mut mask = 0x80u8;
        let mut len = 1usize;
        while len <= 8 && (first & mask) == 0 {
            mask >>= 1;
            len += 1;
        }
        if len > 8 || *pos + len > buf.len() {
            return None;
        }
        let mut val = u64::from(first & (mask - 1));
        for i in 1..len {
            val = (val << 8) | u64::from(buf[*pos + i]);
        }
        *pos += len;
        Some(val)
    }

    fn ebml_parse_uint(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
    }

    /// End-to-end regression test reproducing the sparse forced-subtitle gap bug
    /// (> 20 s without any subtitle packet) and proving that extracting
    /// `master_subs.mks` in `[2/7]` and decoupling it at `[6-7/7]` remux keeps
    /// Clusters strictly monotonic (`neg_jumps == 0`), `only_opus_clusters == 0`,
    /// `max_skew < 0.5 s`, `Cues` at front, `start_time == 0.000`, and subtitles intact.
    #[test]
    fn sparse_subtitle_gap_e2e_ebml_interleaving_validation() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let srt_path = dir.path().join("sparse_forced.srt");
        // First subtitle event only appears at t = 24.0 s (> 20 s gap!).
        std::fs::write(
            &srt_path,
            "1\n00:00:24,000 --> 00:00:25,500\nLate forced line #1\n\n2\n00:00:28,000 --> 00:00:29,000\nLate forced line #2\n",
        )
        .expect("write sparse srt");

        let master_mkv = dir.path().join("master_sparse.mkv");
        let st_master = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=30:size=160x90:rate=24",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=30",
                "-i",
            ])
            .arg(&srt_path)
            .args([
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-bf",
                "2",
                "-g",
                "48",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "ac3",
                "-b:a",
                "192k",
                "-ac",
                "2",
                "-c:s",
                "srt",
                "-disposition:s:0",
                "forced",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
            ])
            .arg(&master_mkv)
            .status()
            .expect("generate synthetic master mkv");
        assert!(st_master.success(), "synthetic master mkv generation failed");

        let dub_opus = dir.path().join("dub_stitched.opus");
        let st_opus = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:sample_rate=48000:duration=30",
                "-ac",
                "2",
                "-c:a",
                "libopus",
                "-b:a",
                "96k",
                "-frame_duration",
                "60",
                "-f",
                "opus",
            ])
            .arg(&dub_opus)
            .status()
            .expect("generate synthetic dub opus");
        assert!(st_opus.success(), "synthetic dub opus generation failed");

        // [2/7] Single-pass master anchor + decoupled `master_subs.mks` extraction.
        let src_subs = crate::ffprobe::list_subtitle_streams(&master_mkv).expect("list master subs");
        assert_eq!(src_subs.len(), 1);
        assert!(!src_subs[0].is_default(), "synthetic master sub must start with default=0");
        assert!(src_subs[0].is_forced(), "synthetic master sub must start with forced=1");
        let mks_path = dir.path().join("master_subs.mks");
        let (anchor_samples, extracted_mks) = extract_anchor_s16le_pipe_with_master_subs(
            &master_mkv,
            1,
            8_000,
            Some(2),
            Some(30.0),
            Some("ac3"),
            Some(MasterSubsMksOutput {
                out_path: &mks_path,
                clear_default_flag: !src_subs.iter().any(crate::ffprobe::SubtitleStream::is_default),
            }),
        )
        .expect("single-pass master anchor + master_subs.mks extraction");
        assert!(
            anchor_samples.len() > 200_000,
            "expected ~240k anchor samples, got {}",
            anchor_samples.len()
        );
        let extracted_mks = extracted_mks.expect("master_subs.mks must be produced");
        assert!(
            std::fs::metadata(&extracted_mks).unwrap().len() > 0,
            "master_subs.mks must be non-empty"
        );

        // [6-7/7] Final remux via `remux_fused_preencoded_dub` using decoupled `master_subs.mks`.
        let out_mkv = dir.path().join("final_synced.mkv");
        let fused_cfg = FusedMuxConfig {
            master_file: master_mkv.clone(),
            master_anchor_track: Some(1),
            master_anchor_lang: Some("eng".into()),
            donor_index: 0,
            dub_language: Some("por".into()),
            dub_title: Some("Dub PT".into()),
            output_file: out_mkv.clone(),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(96),
            opus_complexity: 0,
            audio_filter: None,
            keep_master_subs: true,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: Some(extracted_mks),
            donor_synced_subs: Vec::new(),
        };
        remux_fused_preencoded_dub(&fused_cfg, &dub_opus, Some(30.0), &|_| {})
            .expect("remux_fused_preencoded_dub with decoupled master_subs.mks");

        // Parse EBML structure of `out_mkv` and verify Cues, Clusters, and interleaving.
        let data = std::fs::read(&out_mkv).expect("read out_mkv");
        let mut pos = 0usize;
        let mut seg_start = None;
        let mut seg_end = data.len();
        while pos < data.len() {
            let eid = ebml_read_id(&data, &mut pos).expect("top id");
            let sz = ebml_read_vint(&data, &mut pos).expect("top size") as usize;
            if eid == 0x1853_8067 {
                seg_start = Some(pos);
                seg_end = (pos + sz).min(data.len());
                break;
            }
            pos += sz;
        }
        let mut pos = seg_start.expect("Segment element must exist");
        let mut cues_pos: Option<usize> = None;
        let mut prev_cluster_ts: Option<u64> = None;
        let mut neg_jumps = 0usize;
        let mut only_opus_clusters = 0usize;
        let mut v_and_opus_clusters = 0usize;
        let mut v_no_opus_clusters = 0usize;
        let mut last_v_ts: Option<i64> = None;
        let mut last_op_ts: Option<i64> = None;
        let mut max_skew_ms: i64 = 0;

        while pos < seg_end {
            let elem_pos = pos;
            let Some(eid) = ebml_read_id(&data, &mut pos) else {
                break;
            };
            let Some(sz) = ebml_read_vint(&data, &mut pos) else {
                break;
            };
            let sz = sz as usize;
            let dstart = pos;
            let dend = (dstart + sz).min(seg_end);
            if eid == 0x1C53_BB6B {
                cues_pos = Some(elem_pos);
            } else if eid == 0x1F43_B675 {
                let mut cp = dstart;
                let mut cts = 0u64;
                let mut has_v = false;
                let mut has_op = false;
                let mut tv: Option<i64> = None;
                let mut top: Option<i64> = None;
                while cp < dend {
                    let Some(ceid) = ebml_read_id(&data, &mut cp) else {
                        break;
                    };
                    let Some(csz) = ebml_read_vint(&data, &mut cp) else {
                        break;
                    };
                    let csz = csz as usize;
                    let cend = (cp + csz).min(dend);
                    if ceid == 0xE7 {
                        cts = ebml_parse_uint(&data[cp..cend]);
                    } else if ceid == 0xA3 && cp + 4 <= cend {
                        let mut bp = cp;
                        if let Some(track_num) = ebml_read_vint(&data, &mut bp) {
                            if bp + 2 <= cend {
                                let rel_t = i16::from_be_bytes([data[bp], data[bp + 1]]) as i64;
                                let abs_t = cts as i64 + rel_t;
                                if track_num == 1 {
                                    has_v = true;
                                    tv = Some(tv.map_or(abs_t, |m| m.max(abs_t)));
                                } else if track_num == 3 {
                                    has_op = true;
                                    top = Some(top.map_or(abs_t, |m| m.max(abs_t)));
                                }
                            }
                        }
                    }
                    cp = cend;
                }
                if let Some(prev) = prev_cluster_ts {
                    if cts < prev {
                        neg_jumps += 1;
                    }
                }
                prev_cluster_ts = Some(cts);
                if has_v && has_op {
                    v_and_opus_clusters += 1;
                } else if has_v {
                    v_no_opus_clusters += 1;
                } else if has_op {
                    only_opus_clusters += 1;
                }
                if let Some(v) = tv {
                    last_v_ts = Some(v);
                }
                if let Some(o) = top {
                    last_op_ts = Some(o);
                }
                if let (Some(v), Some(o)) = (last_v_ts, last_op_ts) {
                    max_skew_ms = max_skew_ms.max((v - o).abs());
                }
            }
            pos = dend;
        }

        let max_skew_s = max_skew_ms as f64 / 1000.0;
        assert!(
            cues_pos.is_some_and(|p| p < 1_048_576),
            "Cues must be written at front of MKV, got {cues_pos:?}"
        );
        assert_eq!(neg_jumps, 0, "Cluster timestamps must be strictly monotonic");
        assert_eq!(
            only_opus_clusters, 0,
            "must NOT emit isolated Opus-only clusters"
        );
        assert_eq!(
            v_no_opus_clusters, 0,
            "every video cluster must be interleaved with Opus audio"
        );
        assert!(
            v_and_opus_clusters >= 5,
            "expected multiple interleaved clusters, got {v_and_opus_clusters}"
        );
        assert!(
            max_skew_s < 0.5,
            "max physical video-vs-Opus skew must be < 0.5 s, got {max_skew_s:.3} s"
        );

        // Verify start_time == 0.000000 and sparse subtitle track preserved intact.
        let probe_out = crate::binpath::ffprobe_command()
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=start_time",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
            ])
            .arg(&out_mkv)
            .output()
            .expect("ffprobe format start_time");
        assert!(probe_out.status.success());
        let start_time_s: f64 = String::from_utf8_lossy(&probe_out.stdout)
            .trim()
            .parse()
            .expect("parse start_time");
        assert!(
            start_time_s.abs() < 0.005,
            "Matroska output with -avoid_negative_ts auto must keep start_time ~0.000s, got {start_time_s:.6}s"
        );

        let subs = crate::ffprobe::list_subtitle_streams(&out_mkv).expect("list out subs");
        assert_eq!(subs.len(), 1, "sparse master subtitle track must be preserved");
        assert!(
            !subs[0].is_default(),
            "master subtitle with default=0 must NOT be promoted to default=1 in output MKV"
        );
        assert!(
            subs[0].is_forced(),
            "master subtitle forced=1 disposition must be preserved through decoupled .mks"
        );
        let sub_pkts_out = crate::binpath::ffprobe_command()
            .args([
                "-v",
                "error",
                "-select_streams",
                "s:0",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
            ])
            .arg(&out_mkv)
            .output()
            .expect("ffprobe sub packets");
        assert!(sub_pkts_out.status.success());
        let sub_lines: Vec<&str> = std::str::from_utf8(&sub_pkts_out.stdout)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .collect();
        assert_eq!(
            sub_lines.len(),
            2,
            "both late sparse subtitle packets must survive remux: {sub_lines:?}"
        );
    }

    fn ebml_encode_id(id: u32, out: &mut Vec<u8>) {
        if id <= 0xFF {
            out.push(id as u8);
        } else if id <= 0xFFFF {
            out.extend_from_slice(&(id as u16).to_be_bytes());
        } else if id <= 0xFF_FFFF {
            out.push(((id >> 16) & 0xFF) as u8);
            out.push(((id >> 8) & 0xFF) as u8);
            out.push((id & 0xFF) as u8);
        } else {
            out.extend_from_slice(&id.to_be_bytes());
        }
    }

    fn ebml_encode_vint_size(sz: u64, out: &mut Vec<u8>) {
        // 8-byte VINT size handles any element cleanly without special-casing unknown size.
        let v = (1u64 << 56) | (sz & ((1u64 << 56) - 1));
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn ebml_encode_elem(id: u32, payload: &[u8], out: &mut Vec<u8>) {
        ebml_encode_id(id, out);
        ebml_encode_vint_size(payload.len() as u64, out);
        out.extend_from_slice(payload);
    }

    /// Minimal EBML audit summary for MKV regression tests.
    struct EbmlMkvAudit {
        segment_unknown_size: bool,
        cues_pos: Option<usize>,
        first_cluster_pos: Option<usize>,
        cluster_count: usize,
        neg_jumps: usize,
    }

    fn audit_ebml_mkv(path: &Path) -> EbmlMkvAudit {
        let data = std::fs::read(path).expect("read mkv for EBML audit");
        let mut pos = 0usize;
        let mut seg_start = None;
        let mut seg_end = data.len();
        let mut segment_unknown_size = false;
        while pos < data.len() {
            let eid = ebml_read_id(&data, &mut pos).expect("top id");
            let size_pos = pos;
            let first = data[size_pos];
            let mut mask = 0x80u8;
            let mut len = 1usize;
            while len <= 8 && (first & mask) == 0 {
                mask >>= 1;
                len += 1;
            }
            let sz = ebml_read_vint(&data, &mut pos).expect("top size");
            let all_ones = (1u64 << (7 * len)) - 1;
            if eid == 0x1853_8067 {
                segment_unknown_size = sz == all_ones;
                seg_start = Some(pos);
                seg_end = if segment_unknown_size {
                    data.len()
                } else {
                    (pos + sz as usize).min(data.len())
                };
                break;
            }
            pos += sz as usize;
        }
        let mut pos = seg_start.expect("Segment element must exist");
        let mut cues_pos = None;
        let mut first_cluster_pos = None;
        let mut cluster_count = 0usize;
        let mut prev_cluster_ts: Option<u64> = None;
        let mut neg_jumps = 0usize;

        while pos < seg_end {
            let elem_pos = pos;
            let Some(eid) = ebml_read_id(&data, &mut pos) else {
                break;
            };
            let Some(sz) = ebml_read_vint(&data, &mut pos) else {
                break;
            };
            let dstart = pos;
            let dend = (dstart + sz as usize).min(seg_end);
            if eid == 0x1C53_BB6B {
                cues_pos = Some(elem_pos);
            } else if eid == 0x1F43_B675 {
                if first_cluster_pos.is_none() {
                    first_cluster_pos = Some(elem_pos);
                }
                cluster_count += 1;
                let mut cp = dstart;
                let mut cts = 0u64;
                while cp < dend {
                    let Some(ceid) = ebml_read_id(&data, &mut cp) else {
                        break;
                    };
                    let Some(csz) = ebml_read_vint(&data, &mut cp) else {
                        break;
                    };
                    let cend = (cp + csz as usize).min(dend);
                    if ceid == 0xE7 {
                        cts = ebml_parse_uint(&data[cp..cend]);
                        break;
                    }
                    cp = cend;
                }
                if let Some(prev) = prev_cluster_ts {
                    if cts < prev {
                        neg_jumps += 1;
                    }
                }
                prev_cluster_ts = Some(cts);
            }
            pos = dend;
        }

        EbmlMkvAudit {
            segment_unknown_size,
            cues_pos,
            first_cluster_pos,
            cluster_count,
            neg_jumps,
        }
    }

    /// Verify all three final remux builders (`build_remux_args`, `build_fused_mux_args`,
    /// `build_fused_preencoded_remux_args`) decouple master video and master original audio
    /// into separate `-i` inputs when original audio is kept, avoid duplicating `-i master`
    /// when no original master audio is kept (video-only / `--solo-dub`), preserve attachments/
    /// chapters/metadata/dispositions on MKV, and stay fully compatible with MP4.
    #[test]
    fn remux_builders_decouple_master_audio_and_skip_duplicate_input_for_video_only() {
        let master = Path::new("/tmp/master_badly_interleaved.mkv");
        let mks = Path::new("/tmp/ws/master_subs.mks");
        let dub_path = PathBuf::from("/tmp/ws/dub_stitched_1.opus");
        let synced_dub = SyncedDub {
            donor_index: 1,
            wav: dub_path.clone(),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let dubs = [DubForRemux {
            synced: &synced_dub,
            language: Some("por".into()),
            title: Some("PT-BR".into()),
        }];
        let tq = ThreadQueueSupport {
            input: false,
            output: true,
        };
        let to_strings = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };
        let count_master_inputs = |args: &[String]| -> usize {
            args.windows(2)
                .filter(|w| w[0] == "-i" && w[1] == master.to_str().unwrap())
                .count()
        };

        // Case 1: Master video + original audio + decoupled .mks subs + attachments (MKV).
        let cfg_with_audio = FusedMuxConfig {
            master_file: master.to_path_buf(),
            master_anchor_track: Some(1),
            master_anchor_lang: Some("eng".into()),
            donor_index: 1,
            dub_language: Some("por".into()),
            dub_title: Some("PT-BR".into()),
            output_file: PathBuf::from("/tmp/out.mkv"),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(192),
            opus_complexity: 5,
            audio_filter: None,
            keep_master_subs: true,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: Some(mks.to_path_buf()),
            donor_synced_subs: Vec::new(),
        };

        let remux_with_audio = to_strings(build_remux_args(
            master,
            Some(1),
            Some("eng"),
            &dubs,
            Path::new("/tmp/out.mkv"),
            Some(120.0),
            DubCodec::Opus,
            &[Some(192)],
            5,
            true,
            2,
            Some(mks),
            &[],
            tq,
        ));
        let fused_with_audio = to_strings(build_fused_mux_args(
            &cfg_with_audio,
            48_000,
            6,
            2,
            Path::new("/tmp/out.mkv"),
            tq,
        ));
        let pre_with_audio = to_strings(build_fused_preencoded_remux_args(
            &cfg_with_audio,
            &dub_path,
            Some(120.0),
            2,
            Path::new("/tmp/out.mkv"),
            tq,
        ));

        for (label, args) in [
            ("build_remux_args", &remux_with_audio),
            ("build_fused_mux_args", &fused_with_audio),
            ("build_fused_preencoded_remux_args", &pre_with_audio),
        ] {
            assert_eq!(
                count_master_inputs(args),
                2,
                "{label}: must open master_file twice (video + audio) when original audio is kept: {args:?}"
            );
            assert!(args.windows(4).any(|w| {
                w == ["-an", "-sn", "-i", master.to_str().unwrap()]
            }), "{label}: Input 0 must be video-only (-an -sn -i master)");
            assert!(args.windows(5).any(|w| {
                w == ["-vn", "-sn", "-dn", "-i", master.to_str().unwrap()]
            }), "{label}: Input 1 must be audio-only (-vn -sn -dn -i master)");
            assert!(args.windows(2).any(|w| w == ["-map", "0:v"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "1:1"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "2:a"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "3:s"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "0:t?"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-c:t", "copy"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map_metadata", "0"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map_chapters", "0"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-metadata:s:a:0", "language=eng"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-disposition:a:0", "default"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-metadata:s:a:1", "language=por"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-metadata:s:a:1", "title=PT-BR"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-disposition:a:1", "0"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-max_interleave_delta", "2000000"]), "{label}");
            assert!(!args.windows(2).any(|w| w == ["-max_interleave_delta", "0"]), "{label}");
        }

        // Case 1b: MP4 output with decoupled video + audio must omit MKV-only `-map 0:t?` / `-c:t copy`.
        let mp4_args = to_strings(build_fused_preencoded_remux_args(
            &FusedMuxConfig {
                keep_master_subs: false,
                master_subs_mks: None,
                ..cfg_with_audio.clone()
            },
            &dub_path,
            Some(120.0),
            0,
            Path::new("/tmp/out.mp4"),
            tq,
        ));
        assert_eq!(count_master_inputs(&mp4_args), 2);
        assert!(mp4_args.windows(2).any(|w| w == ["-map", "0:v"]));
        assert!(mp4_args.windows(2).any(|w| w == ["-map", "1:1"]));
        assert!(mp4_args.windows(2).any(|w| w == ["-map", "2:a"]));
        assert!(!mp4_args.windows(2).any(|w| w == ["-map", "0:t?"]));
        assert!(!mp4_args.windows(2).any(|w| w == ["-c:t", "copy"]));
        assert!(mp4_args.windows(2).any(|w| w == ["-avoid_negative_ts", "make_zero"]));

        // Case 1c: Well-interleaved master (`master_well_interleaved == Some(true)`)
        // opens `master_file` ONCE (`-sn -i master`), mapping both `0:v` and `0:1`
        // while keeping `master_subs.mks` strictly decoupled as Input 2.
        let cfg_single = FusedMuxConfig {
            master_well_interleaved: Some(true),
            ..cfg_with_audio.clone()
        };
        let remux_single = to_strings(build_remux_args_with_interleave(
            master,
            Some(1),
            Some("eng"),
            &dubs,
            Path::new("/tmp/out.mkv"),
            Some(120.0),
            DubCodec::Opus,
            &[Some(192)],
            5,
            true,
            2,
            Some(mks),
            &[],
            tq,
            true,
        ));
        let fused_single = to_strings(build_fused_mux_args(
            &cfg_single,
            48_000,
            6,
            2,
            Path::new("/tmp/out.mkv"),
            tq,
        ));
        let pre_single = to_strings(build_fused_preencoded_remux_args(
            &cfg_single,
            &dub_path,
            Some(120.0),
            2,
            Path::new("/tmp/out.mkv"),
            tq,
        ));
        for (label, args) in [
            ("remux_single", &remux_single),
            ("fused_single", &fused_single),
            ("pre_single", &pre_single),
        ] {
            assert_eq!(
                count_master_inputs(args),
                1,
                "{label}: well-interleaved master must open master_file only once: {args:?}"
            );
            assert!(
                args.windows(3)
                    .any(|w| w == ["-sn", "-i", master.to_str().unwrap()]),
                "{label}: Input 0 must be `-sn -i master` (keeping subs decoupled): {args:?}"
            );
            assert!(args.windows(2).any(|w| w == ["-map", "0:v"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "0:1"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "1:a"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "2:s"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "0:t?"]), "{label}");
        }

        // Case 2: Master video-only (no original master audio kept, e.g. `--solo-dub`).
        // Must NOT duplicate `-i master_file`, and dub shifts cleanly to input 1 and output a:0 (default).
        let cfg_video_only = FusedMuxConfig {
            master_anchor_track: None,
            master_anchor_lang: None,
            ..cfg_with_audio.clone()
        };
        let remux_vonly = to_strings(build_remux_args(
            master,
            None,
            None,
            &dubs,
            Path::new("/tmp/out.mkv"),
            Some(120.0),
            DubCodec::Opus,
            &[Some(192)],
            5,
            true,
            2,
            Some(mks),
            &[],
            tq,
        ));
        let fused_vonly = to_strings(build_fused_mux_args(
            &cfg_video_only,
            48_000,
            6,
            2,
            Path::new("/tmp/out.mkv"),
            tq,
        ));
        let pre_vonly = to_strings(build_fused_preencoded_remux_args(
            &cfg_video_only,
            &dub_path,
            Some(120.0),
            2,
            Path::new("/tmp/out.mkv"),
            tq,
        ));

        for (label, args) in [
            ("build_remux_args(video_only)", &remux_vonly),
            ("build_fused_mux_args(video_only)", &fused_vonly),
            ("build_fused_preencoded_remux_args(video_only)", &pre_vonly),
        ] {
            assert_eq!(
                count_master_inputs(args),
                1,
                "{label}: must NOT duplicate -i master_file when no original audio is copied: {args:?}"
            );
            assert!(args.windows(2).any(|w| w == ["-map", "0:v"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "1:a"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "2:s"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map", "0:t?"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map_metadata", "0"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-map_chapters", "0"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-metadata:s:a:0", "language=por"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-metadata:s:a:0", "title=PT-BR"]), "{label}");
            assert!(args.windows(2).any(|w| w == ["-disposition:a:0", "default"]), "{label}");
            assert!(!args.iter().any(|a| a == "-disposition:a:1"), "{label}");
        }
    }

    /// Synthetic E2E regression test constructing a genuinely misinterleaved MKV
    /// (video and audio Clusters written ~19 s out of temporal order on disk,
    /// mirroring broken releases like NOXXUS) and proving that decoupled master
    /// `-i` inputs re-interleave it cleanly with 0 negative Cluster jumps,
    /// `Cues` at front, known `Segment` size, and all streams intact — using
    /// bounded `-max_interleave_delta 2000000` (never `0`).
    #[test]
    fn misinterleaved_master_e2e_ebml_reinterleaving_validation() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let srt_path = dir.path().join("sub.srt");
        std::fs::write(
            &srt_path,
            "1\n00:00:03,000 --> 00:00:05,000\nLine one\n\n2\n00:00:25,000 --> 00:00:27,000\nLine two\n",
        )
        .expect("write srt");

        // 1. Build a clean 30s MKV with 1s Clusters, H.264 video + AC-3 audio + SRT sub.
        let clean_mkv = dir.path().join("clean_master.mkv");
        let st_clean = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=30:size=160x90:rate=24",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=30",
                "-i",
            ])
            .arg(&srt_path)
            .args([
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-g",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "ac3",
                "-b:a",
                "192k",
                "-ac",
                "2",
                "-c:s",
                "srt",
                "-metadata:s:a:0",
                "language=eng",
                "-disposition:a:0",
                "default",
                "-disposition:s:0",
                "forced",
                "-cluster_time_limit",
                "1000",
                "-write_crc32",
                "0",
                "-default_mode",
                "passthrough",
                "-f",
                "matroska",
            ])
            .arg(&clean_mkv)
            .status()
            .expect("generate clean master mkv");
        assert!(st_clean.success(), "clean master generation failed");

        // 2. Rewrite `clean_mkv` into `misinterleaved_master.mkv` where video Clusters
        //    and audio Clusters are separated and written ~19 s out of order on disk:
        //    [Video 0..20s], [Audio 0..20s], [Video 20..30s], [Audio 20..30s], [Subs].
        let raw = std::fs::read(&clean_mkv).expect("read clean_mkv");
        let mut pos = 0usize;
        let mut ebml_header_bytes = Vec::new();
        let mut seg_start = 0usize;
        let mut seg_end = raw.len();
        while pos < raw.len() {
            let elem_start = pos;
            let eid = ebml_read_id(&raw, &mut pos).expect("top id");
            let sz = ebml_read_vint(&raw, &mut pos).expect("top size") as usize;
            if eid == 0x1A45_DFA3 {
                ebml_header_bytes.extend_from_slice(&raw[elem_start..pos + sz]);
            } else if eid == 0x1853_8067 {
                seg_start = pos;
                seg_end = (pos + sz).min(raw.len());
                break;
            }
            pos += sz;
        }

        let mut header_children = Vec::new();
        let mut video_clusters: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut audio_clusters: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut sub_clusters: Vec<(u64, Vec<u8>)> = Vec::new();

        let mut sp = seg_start;
        while sp < seg_end {
            let elem_start = sp;
            let Some(eid) = ebml_read_id(&raw, &mut sp) else {
                break;
            };
            let Some(sz) = ebml_read_vint(&raw, &mut sp) else {
                break;
            };
            let dstart = sp;
            let dend = (dstart + sz as usize).min(seg_end);
            if eid == 0x1549_A966 || eid == 0x1654_AE6B {
                // Keep Info (0x1549A966) and Tracks (0x1654AE6B); omit stale SeekHead/Cues.
                header_children.extend_from_slice(&raw[elem_start..dend]);
            } else if eid == 0x1F43_B675 {
                let mut cp = dstart;
                let mut ts_elem = Vec::new();
                let mut cts = 0u64;
                let mut v_blocks = Vec::new();
                let mut a_blocks = Vec::new();
                let mut s_blocks = Vec::new();
                while cp < dend {
                    let bstart = cp;
                    let Some(ceid) = ebml_read_id(&raw, &mut cp) else {
                        break;
                    };
                    let Some(csz) = ebml_read_vint(&raw, &mut cp) else {
                        break;
                    };
                    let cend = (cp + csz as usize).min(dend);
                    if ceid == 0xE7 {
                        cts = ebml_parse_uint(&raw[cp..cend]);
                        ts_elem.extend_from_slice(&raw[bstart..cend]);
                    } else if ceid == 0xA3 {
                        let mut bp = cp;
                        if let Some(tnum) = ebml_read_vint(&raw, &mut bp) {
                            match tnum {
                                1 => v_blocks.extend_from_slice(&raw[bstart..cend]),
                                2 => a_blocks.extend_from_slice(&raw[bstart..cend]),
                                _ => s_blocks.extend_from_slice(&raw[bstart..cend]),
                            }
                        }
                    } else if ceid == 0xA0 {
                        // BlockGroup (typically subtitles with BlockDuration).
                        let mut gp = cp;
                        let mut tnum_found = 3u64;
                        while gp < cend {
                            let Some(geid) = ebml_read_id(&raw, &mut gp) else {
                                break;
                            };
                            let Some(gsz) = ebml_read_vint(&raw, &mut gp) else {
                                break;
                            };
                            let gend = (gp + gsz as usize).min(cend);
                            if geid == 0xA1 {
                                let mut bp = gp;
                                if let Some(t) = ebml_read_vint(&raw, &mut bp) {
                                    tnum_found = t;
                                }
                                break;
                            }
                            gp = gend;
                        }
                        match tnum_found {
                            1 => v_blocks.extend_from_slice(&raw[bstart..cend]),
                            2 => a_blocks.extend_from_slice(&raw[bstart..cend]),
                            _ => s_blocks.extend_from_slice(&raw[bstart..cend]),
                        }
                    }
                    cp = cend;
                }
                if !v_blocks.is_empty() {
                    let mut p = ts_elem.clone();
                    p.extend_from_slice(&v_blocks);
                    video_clusters.push((cts, p));
                }
                if !a_blocks.is_empty() {
                    let mut p = ts_elem.clone();
                    p.extend_from_slice(&a_blocks);
                    audio_clusters.push((cts, p));
                }
                if !s_blocks.is_empty() {
                    let mut p = ts_elem;
                    p.extend_from_slice(&s_blocks);
                    sub_clusters.push((cts, p));
                }
            }
            sp = dend;
        }

        let mut seg_payload = header_children;
        for (_, p) in video_clusters.iter().filter(|(t, _)| *t < 20_000) {
            ebml_encode_elem(0x1F43_B675, p, &mut seg_payload);
        }
        for (_, p) in audio_clusters.iter().filter(|(t, _)| *t < 20_000) {
            ebml_encode_elem(0x1F43_B675, p, &mut seg_payload);
        }
        for (_, p) in video_clusters.iter().filter(|(t, _)| *t >= 20_000) {
            ebml_encode_elem(0x1F43_B675, p, &mut seg_payload);
        }
        for (_, p) in audio_clusters.iter().filter(|(t, _)| *t >= 20_000) {
            ebml_encode_elem(0x1F43_B675, p, &mut seg_payload);
        }
        for (_, p) in &sub_clusters {
            ebml_encode_elem(0x1F43_B675, p, &mut seg_payload);
        }

        let mut misinterleaved = ebml_header_bytes;
        ebml_encode_elem(0x1853_8067, &seg_payload, &mut misinterleaved);
        let bad_master = dir.path().join("misinterleaved_master.mkv");
        std::fs::write(&bad_master, &misinterleaved).expect("write misinterleaved_master.mkv");

        let bad_audit = audit_ebml_mkv(&bad_master);
        assert!(
            bad_audit.neg_jumps >= 2,
            "synthetic misinterleaved master must contain >= 2 negative Cluster jumps, got {}",
            bad_audit.neg_jumps
        );

        // 3. Create synthetic synced Opus dub track (30s) and extract master_subs.mks.
        let dub_opus = dir.path().join("dub_stitched.opus");
        let st_opus = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:sample_rate=48000:duration=30",
                "-ac",
                "2",
                "-c:a",
                "libopus",
                "-b:a",
                "96k",
                "-frame_duration",
                "60",
                "-f",
                "opus",
            ])
            .arg(&dub_opus)
            .status()
            .expect("generate dub opus");
        assert!(st_opus.success());

        let mks_path = dir.path().join("master_subs.mks");
        let (_, extracted_mks) = extract_anchor_s16le_pipe_with_master_subs(
            &bad_master,
            1,
            8_000,
            Some(2),
            Some(30.0),
            Some("ac3"),
            Some(MasterSubsMksOutput {
                out_path: &mks_path,
                clear_default_flag: true,
            }),
        )
        .expect("extract anchor + mks from misinterleaved master");
        let extracted_mks = extracted_mks.expect("mks must be created");

        // 4a. Remux via `remux_fused_preencoded_dub` (with `.mks`).
        let out_fused = dir.path().join("reinterleaved_fused.mkv");
        let fused_cfg = FusedMuxConfig {
            master_file: bad_master.clone(),
            master_anchor_track: Some(1),
            master_anchor_lang: Some("eng".into()),
            donor_index: 1,
            dub_language: Some("por".into()),
            dub_title: Some("PT-BR".into()),
            output_file: out_fused.clone(),
            dub_codec: DubCodec::Opus,
            bitrate_kbps: Some(96),
            opus_complexity: 0,
            audio_filter: None,
            keep_master_subs: true,
            master_sub_count: None,
            master_well_interleaved: None,
            master_subs_mks: Some(extracted_mks),
            donor_synced_subs: Vec::new(),
        };
        remux_fused_preencoded_dub(&fused_cfg, &dub_opus, Some(30.0), &|_| {})
            .expect("remux_fused_preencoded_dub must re-interleave misinterleaved master");

        // 4b. Remux via classic `remux` WITHOUT `.mks` (exercises decoupled fallback subtitle input).
        let out_classic = dir.path().join("reinterleaved_classic.mkv");
        let synced_dub = SyncedDub {
            donor_index: 1,
            wav: dub_opus.clone(),
            pre_encoded: true,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s: 0.0,
            master_filled_intervals: Vec::new(),
        };
        let dubs = [DubForRemux {
            synced: &synced_dub,
            language: Some("por".into()),
            title: Some("PT-BR".into()),
        }];
        remux(
            &bad_master,
            Some(1),
            Some("eng"),
            &dubs,
            &out_classic,
            Some(30.0),
            &|_| {},
            DubCodec::Opus,
            &[Some(96)],
            0,
            true,
            None,
            &[],
        )
        .expect("classic remux without .mks must also re-interleave misinterleaved master");

        for (label, path) in [("fused_preencoded", &out_fused), ("classic_fallback", &out_classic)] {
            let audit = audit_ebml_mkv(path);
            assert_eq!(
                audit.neg_jumps, 0,
                "{label}: output MKV must have 0 negative Cluster jumps (monotonic timestamps)"
            );
            assert!(
                !audit.segment_unknown_size,
                "{label}: output MKV Segment must have known size"
            );
            assert!(
                audit.cues_pos.is_some_and(|c| audit
                    .first_cluster_pos
                    .is_some_and(|fc| c < fc && c < 1_048_576)),
                "{label}: Cues must appear at front before first Cluster (cues={:?}, first_cluster={:?})",
                audit.cues_pos,
                audit.first_cluster_pos
            );
            assert!(
                audit.cluster_count >= 5,
                "{label}: expected multiple clusters, got {}",
                audit.cluster_count
            );

            let audios = crate::ffprobe::list_audio_streams(path).expect("list out audio");
            assert_eq!(audios.len(), 2, "{label}: must preserve master audio + synced dub");
            assert_eq!(audios[0].codec_name, "ac3", "{label}");
            assert_eq!(audios[0].language(), Some("eng"), "{label}");
            assert_eq!(audios[1].codec_name, "opus", "{label}");
            assert_eq!(audios[1].language(), Some("por"), "{label}");
            let subs = crate::ffprobe::list_subtitle_streams(path).expect("list out subs");
            assert_eq!(subs.len(), 1, "{label}: must preserve master subtitle track");
            assert!(subs[0].is_forced(), "{label}: subtitle forced flag preserved");
            assert!(!subs[0].is_default(), "{label}: subtitle default=0 preserved");
        }
    }

    struct CaptureRawSink {
        raw: Vec<u8>,
    }

    impl CaptureRawSink {
        fn new() -> Self {
            Self { raw: Vec::new() }
        }
    }

    impl PcmBlockSink for CaptureRawSink {
        fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
            for &s in samples {
                self.raw.extend_from_slice(&s.to_le_bytes());
            }
            Ok(())
        }

        fn write_raw_s16le_bytes(&mut self, raw: &[u8]) -> Result<()> {
            self.raw.extend_from_slice(raw);
            Ok(())
        }

        fn write_raw_le_f32_bytes(&mut self, raw: &[u8]) -> Result<()> {
            self.raw.extend_from_slice(raw);
            Ok(())
        }

        fn write_silence_frames(&mut self, _frames: usize) -> Result<()> {
            Ok(())
        }

        fn finalize(self) -> Result<()> {
            Ok(())
        }
    }

    fn write_chirp_wav(path: &Path, sr: u32, channels: u16, dur_s: f64) {
        let total_frames = (dur_s * f64::from(sr)).round() as usize;
        let ch = channels as usize;
        let mut samples = Vec::with_capacity(total_frames * ch);
        for f in 0..total_frames {
            let t = f as f64 / f64::from(sr);
            for c in 0..ch {
                let base_hz = 170.0 + 73.0 * c as f64;
                let sweep = 11.0 + 3.5 * c as f64;
                let phase = 2.0 * std::f64::consts::PI * (base_hz * t + sweep * t * t);
                let amp = 0.25 + 0.06 * (c as f64);
                samples.push((phase.sin() * amp) as f32);
            }
        }
        let spec = WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        wav::write_interleaved_f32(path, &samples, &spec).expect("write chirp wav");
    }

    fn decode_full_filtered_raw(
        path: &Path,
        sr: u32,
        channels: u16,
        pcm_format: DubPcmFormat,
        af: Option<&str>,
    ) -> Vec<u8> {
        let mut pipe =
            DonorDubPipe::spawn(path, 0, sr, channels, pcm_format, af, Some(2)).expect("spawn ref");
        let frame_bytes = (channels as usize) * pcm_format.bytes_per_sample();
        let mut out = Vec::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let max_f = buf.len() / frame_bytes;
            let got = pipe.read_frames_raw(&mut buf, max_f).expect("read ref raw");
            if got == 0 {
                break;
            }
            out.extend_from_slice(&buf[..got * frame_bytes]);
        }
        pipe.close(false).expect("close ref");
        out
    }

    /// Verify short (`-0.3 s`) and medium (`-7.0 s`) negative jumps with `PureResample`
    /// are served 100% by the circular PCM ring buffer with ZERO FFmpeg rewinds and
    /// bit-for-bit identical output (`max_abs_diff == 0`) against the `t = 0` rewind path.
    #[test]
    fn windowed_donor_pipe_pure_resample_short_and_7s_jumps_bit_exact_vs_rewind_to_zero() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let wav_path = dir.path().join("chirp_15s.wav");
        write_chirp_wav(&wav_path, sr, channels, 15.0);

        let ratio = (24_000.0 / 1_001.0) / 24.0;
        let af = build_fps_audio_filter(sr, ratio, FpsAdjustMethod::PureResample, None);
        let pcm = DubPcmFormat::S16Le;
        let fb = (channels as usize) * pcm.bytes_per_sample();

        let ref_raw = decode_full_filtered_raw(&wav_path, sr, channels, pcm, Some(&af));

        let ring_cap = filtered_donor_ring_cap_bytes(sr, channels, pcm);
        let mut ring_pipe = WindowedDonorPipe::new(
            DonorDubPipe::spawn(&wav_path, 0, sr, channels, pcm, Some(&af), Some(2))
                .expect("spawn ring pipe"),
            ring_cap,
        );
        // Tiny 256 KiB (~1.36 s) pipe forces a real rewind-to-t=0 on the -7.0 s jump!
        let mut rewind_pipe = WindowedDonorPipe::new(
            DonorDubPipe::spawn(&wav_path, 0, sr, channels, pcm, Some(&af), Some(2))
                .expect("spawn rewind pipe"),
            MIN_DONOR_WINDOW_BYTES,
        );

        let f_12s = (12.0 * f64::from(sr)) as u64;
        let mut sink_ring = CaptureRawSink::new();
        let mut sink_rewind = CaptureRawSink::new();

        // Stream 0..12s via raw passthrough (`copy_raw_frames_to` with retain at end):
        // previously this bypassed `self.ring`, causing 100% miss on ANY backward jump!
        let n1 = ring_pipe
            .copy_raw_frames_to(0, f_12s as usize, f_12s, &mut sink_ring)
            .expect("ring stream 0..12s");
        let n2 = rewind_pipe
            .copy_raw_frames_to(0, f_12s as usize, f_12s, &mut sink_rewind)
            .expect("rewind stream 0..12s");
        assert_eq!(n1, f_12s as usize);
        assert_eq!(n2, f_12s as usize);
        assert_eq!(sink_ring.raw, &ref_raw[..f_12s as usize * fb]);

        // 1. Short negative jump `-0.3 s` (11.7s..12.5s, crossing write_pos=12.0s!).
        let start_m03 = f_12s - (0.3 * f64::from(sr)) as u64;
        let len_m03 = (0.8 * f64::from(sr)) as usize;
        sink_ring.raw.clear();
        ring_pipe
            .copy_raw_frames_to(start_m03, len_m03, start_m03 + len_m03 as u64, &mut sink_ring)
            .expect("ring -0.3s jump");
        assert_eq!(ring_pipe.ring_buffer_hits(), 1);
        assert_eq!(ring_pipe.reseek_count(), 0);
        assert_eq!(ring_pipe.rewinds_to_zero(), 0);
        let exp_m03 = &ref_raw[start_m03 as usize * fb..(start_m03 as usize + len_m03) * fb];
        assert_eq!(
            sink_ring.raw, exp_m03,
            "-0.3s ring hit must be bit-for-bit identical to continuous PureResample stream"
        );

        // 2. `-7.0 s` negative jump (from 12.5s back to 5.5s, reading 8.0s through 13.5s,
        //    spanning both retained ring history [5.5s..12.5s) AND fresh pipe [12.5s..13.5s)!).
        let start_m7 = (5.5 * f64::from(sr)) as u64;
        let len_m7 = (8.0 * f64::from(sr)) as usize;
        sink_ring.raw.clear();
        sink_rewind.raw.clear();
        ring_pipe
            .copy_raw_frames_to(start_m7, len_m7, start_m7 + len_m7 as u64, &mut sink_ring)
            .expect("ring -7.0s jump");
        rewind_pipe
            .copy_raw_frames_to(start_m7, len_m7, start_m7 + len_m7 as u64, &mut sink_rewind)
            .expect("rewind -7.0s jump");

        assert_eq!(
            ring_pipe.ring_buffer_hits(),
            2,
            "-7.0s jump must hit ring buffer"
        );
        assert_eq!(
            ring_pipe.reseek_count(),
            0,
            "-7.0s jump must trigger 0 FFmpeg respawns"
        );
        assert_eq!(ring_pipe.rewinds_to_zero(), 0);
        assert_eq!(
            rewind_pipe.rewinds_to_zero(),
            1,
            "tiny-ring control pipe must have executed 1 real rewind to t=0"
        );

        // Bit-exact comparison: raw bytes AND decoded f32 max_abs_diff == 0.0!
        assert_eq!(sink_ring.raw.len(), sink_rewind.raw.len());
        assert_eq!(
            sink_ring.raw, sink_rewind.raw,
            "ring buffer -7.0s output must match rewind-to-t=0 output bit-for-bit"
        );
        let max_abs_diff = sink_ring
            .raw
            .chunks_exact(2)
            .zip(sink_rewind.raw.chunks_exact(2))
            .map(|(a, b)| {
                let fa = i16::from_le_bytes([a[0], a[1]]) as f32 * S16_TO_F32_SCALE;
                let fb = i16::from_le_bytes([b[0], b[1]]) as f32 * S16_TO_F32_SCALE;
                (fa - fb).abs()
            })
            .fold(0.0_f32, f32::max);
        assert_eq!(max_abs_diff, 0.0, "max_abs_diff must be strictly 0.0");

        ring_pipe.close(true).expect("close ring pipe");
        rewind_pipe.close(true).expect("close rewind pipe");
    }

    /// Verify multiple consecutive short backward jumps inside the same ring window
    /// do not corrupt retained history, leave `write_pos` untouched until surpassed,
    /// and seamlessly resume pulling fresh frames from FFmpeg once past `write_pos`.
    #[test]
    fn windowed_donor_pipe_multiple_consecutive_rewinds_and_resume_past_write_pos() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let wav_path = dir.path().join("chirp_9s.wav");
        write_chirp_wav(&wav_path, sr, channels, 9.0);

        let ratio = (24_000.0 / 1_001.0) / 24.0;
        let af = build_fps_audio_filter(sr, ratio, FpsAdjustMethod::PureResample, None);
        let pcm = DubPcmFormat::S16Le;
        let fb = (channels as usize) * pcm.bytes_per_sample();

        let ref_raw = decode_full_filtered_raw(&wav_path, sr, channels, pcm, Some(&af));
        let mut pipe = WindowedDonorPipe::new(
            DonorDubPipe::spawn(&wav_path, 0, sr, channels, pcm, Some(&af), Some(2))
                .expect("spawn pipe"),
            filtered_donor_ring_cap_bytes(sr, channels, pcm),
        );

        // Advance to write_pos = 6.0 s.
        let f_6s = (6.0 * f64::from(sr)) as u64;
        let mut sink = CaptureRawSink::new();
        pipe.copy_raw_frames_to(0, f_6s as usize, f_6s, &mut sink)
            .expect("initial 0..6s");
        assert_eq!(pipe.buffered_end_frame(), f_6s);

        let mut f32_buf = Vec::new();
        let assert_f32_exact = |got: &[f32], start: u64, count: usize, label: &str| {
            let exp_bytes = &ref_raw[start as usize * fb..(start as usize + count) * fb];
            assert_eq!(got.len(), count * channels as usize);
            let mut max_diff = 0.0_f32;
            for (i, (&g, b)) in got.iter().zip(exp_bytes.chunks_exact(2)).enumerate() {
                let e = i16::from_le_bytes([b[0], b[1]]) as f32 * S16_TO_F32_SCALE;
                assert_eq!(g.to_bits(), e.to_bits(), "{label}: bit mismatch at sample {i}");
                max_diff = max_diff.max((g - e).abs());
            }
            assert_eq!(max_diff, 0.0);
        };

        // 3 consecutive backward reads strictly within [0..6.0s): write_pos must stay at 6.0s!
        let jumps: &[(f64, f64, &str)] = &[
            (5.2, 0.4, "back #1 (5.2..5.6s)"),
            (4.0, 0.8, "back #2 (4.0..4.8s)"),
            (4.3, 0.7, "back #3 (4.3..5.0s)"),
        ];
        for (idx, &(s_sec, len_sec, label)) in jumps.iter().enumerate() {
            let sf = (s_sec * f64::from(sr)) as u64;
            let nf = (len_sec * f64::from(sr)) as usize;
            pipe.read_frames_into(sf as i64, nf, &mut f32_buf)
                .expect(label);
            assert_f32_exact(&f32_buf, sf, nf, label);
            assert_eq!(
                pipe.buffered_end_frame(),
                f_6s,
                "{label}: write_pos must not advance during in-ring backward read"
            );
            assert_eq!(pipe.ring_buffer_hits(), idx + 1);
            assert_eq!(pipe.reseek_count(), 0);
        }

        // 4th backward jump (3.5s..7.2s) crosses write_pos=6.0s and pulls fresh 6.0s..7.2s!
        let sf4 = (3.5 * f64::from(sr)) as u64;
        let nf4 = (3.7 * f64::from(sr)) as usize;
        sink.raw.clear();
        let got4 = pipe
            .copy_raw_frames_to(sf4, nf4, sf4 + nf4 as u64, &mut sink)
            .expect("back #4 crossing write_pos");
        assert_eq!(got4, nf4);
        assert_eq!(pipe.ring_buffer_hits(), 4);
        assert_eq!(pipe.reseek_count(), 0);
        assert_eq!(pipe.rewinds_to_zero(), 0);
        assert_eq!(pipe.buffered_end_frame(), sf4 + nf4 as u64);
        assert_eq!(
            sink.raw,
            &ref_raw[sf4 as usize * fb..(sf4 as usize + nf4) * fb],
            "crossing write_pos after 4 consecutive rewinds must be bit-exact"
        );

        pipe.close(true).expect("close pipe");
    }

    /// Verify circular buffer wrap-around across > 15 full buffer cycles on 5.1 (6ch)
    /// audio in BOTH `S16Le` and `F32Le` preserves exact channel alignment and bit-exact
    /// samples when reading backward across the physical ring wrap boundary.
    #[test]
    fn windowed_donor_pipe_wraparound_preserves_multichannel_alignment() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 6u16;
        let wav_path = dir.path().join("chirp_51_8s.wav");
        write_chirp_wav(&wav_path, sr, channels, 8.0);

        for &pcm in &[DubPcmFormat::S16Le, DubPcmFormat::F32Le] {
            let fb = (channels as usize) * pcm.bytes_per_sample();
            let ref_raw = decode_full_filtered_raw(&wav_path, sr, channels, pcm, None);

            // 256 KiB ring on 5.1 @ 48 kHz = ~0.45 s (s16le) or ~0.23 s (f32le),
            // so streaming 7.5 s forces ~16–32 full circular wrap-arounds!
            let mut pipe = WindowedDonorPipe::new(
                DonorDubPipe::spawn(&wav_path, 0, sr, channels, pcm, None, Some(2))
                    .expect("spawn 5.1 pipe"),
                MIN_DONOR_WINDOW_BYTES,
            );
            let cap = pipe.capacity_frames();
            assert_eq!(pipe.capacity_bytes(), cap * fb);
            assert!(pipe.capacity_bytes() <= MIN_DONOR_WINDOW_BYTES);

            let mut sink = CaptureRawSink::new();
            let total_stream = (7.5 * f64::from(sr)) as usize;
            assert!(
                total_stream / cap >= 15,
                "must wrap around >= 15 times (stream={total_stream}, cap={cap})"
            );

            // Stream in non-aligned steps while forcing wrap-arounds, then read backward
            // right across the ring's wrap seam.
            let mut pos = 0u64;
            let step = (cap * 3) / 2 + 137;
            while (pos as usize) < total_stream {
                let take = step.min(total_stream - pos as usize);
                sink.raw.clear();
                let got = pipe
                    .copy_raw_frames_to(pos, take, pos + take as u64, &mut sink)
                    .expect("stream 5.1 chunk");
                assert_eq!(got, take);
                assert_eq!(
                    sink.raw,
                    &ref_raw[pos as usize * fb..(pos as usize + take) * fb],
                    "5.1 {pcm:?} forward stream mismatch at pos={pos}"
                );
                pos += take as u64;

                // Backward read inside the last ~75% of the ring (guaranteed to span
                // the physical wrap-around boundary on most iterations).
                if pos > cap as u64 {
                    let back_len = (cap * 3) / 4;
                    let back_start = pos - back_len as u64;
                    sink.raw.clear();
                    let bgot = pipe
                        .copy_raw_frames_to(back_start, back_len, pos, &mut sink)
                        .expect("5.1 backward wrap read");
                    assert_eq!(bgot, back_len);
                    assert_eq!(
                        sink.raw,
                        &ref_raw[back_start as usize * fb..(back_start as usize + back_len) * fb],
                        "5.1 {pcm:?} wraparound channel alignment mismatch at back_start={back_start}"
                    );
                }
            }
            assert_eq!(pipe.reseek_count(), 0);
            assert!(pipe.ring_buffer_hits() >= 5);
            pipe.close(true).expect("close 5.1 pipe");
        }
    }

    /// Verify a backward jump exceeding the ring buffer ceiling cleanly falls back to
    /// `t = 0` rewind under `PureResample` without panic, RAM growth, or sample drift.
    #[test]
    fn windowed_donor_pipe_jump_exceeding_ring_falls_back_cleanly_without_ram_leak() {
        if !has_ffmpeg() {
            return;
        }
        let dir = tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let wav_path = dir.path().join("chirp_6s.wav");
        write_chirp_wav(&wav_path, sr, channels, 6.0);

        let ratio = (24_000.0 / 1_001.0) / 24.0;
        let af = build_fps_audio_filter(sr, ratio, FpsAdjustMethod::PureResample, None);
        let pcm = DubPcmFormat::S16Le;
        let fb = (channels as usize) * pcm.bytes_per_sample();
        let ref_raw = decode_full_filtered_raw(&wav_path, sr, channels, pcm, Some(&af));

        let mut pipe = WindowedDonorPipe::new(
            DonorDubPipe::spawn(&wav_path, 0, sr, channels, pcm, Some(&af), Some(2))
                .expect("spawn pipe"),
            MIN_DONOR_WINDOW_BYTES,
        );
        let initial_cap_bytes = pipe.capacity_bytes();
        assert!(initial_cap_bytes <= MIN_DONOR_WINDOW_BYTES);

        // Advance to 5.0 s (ring only retains ~[3.64s .. 5.0s)).
        let f_5s = (5.0 * f64::from(sr)) as u64;
        let mut sink = CaptureRawSink::new();
        pipe.copy_raw_frames_to(0, f_5s as usize, f_5s, &mut sink)
            .expect("stream 0..5s");
        assert!(pipe.buffered_start_frame() > (3.0 * f64::from(sr)) as u64);

        // Jump backward to 0.5 s (well outside ring ceiling) -> clean fallback to t=0!
        let f_05s = (0.5 * f64::from(sr)) as u64;
        let len_2s = (2.0 * f64::from(sr)) as usize;
        sink.raw.clear();
        let got = pipe
            .copy_raw_frames_to(f_05s, len_2s, f_05s + len_2s as u64, &mut sink)
            .expect("fallback rewind to 0.5s");
        assert_eq!(got, len_2s);
        assert_eq!(pipe.reseek_count(), 1);
        assert_eq!(pipe.rewinds_to_zero(), 1);
        assert_eq!(pipe.ring_buffer_hits(), 0);
        assert_eq!(
            pipe.capacity_bytes(),
            initial_cap_bytes,
            "ring buffer allocation must never grow across fallback rewinds"
        );
        assert_eq!(
            sink.raw,
            &ref_raw[f_05s as usize * fb..(f_05s as usize + len_2s) * fb],
            "fallback rewind output must remain bit-exact"
        );

        pipe.close(true).expect("close pipe");
    }

    /// Verify strict memory ceiling enforcement for `filtered_donor_ring_cap_bytes`
    /// across 2.0, 5.1, and 7.1 in both `S16Le` and `F32Le`.
    #[test]
    fn filtered_donor_ring_cap_respects_strict_memory_ceiling_2_0_vs_5_1_vs_7_1() {
        let sr = 48_000u32;
        let cap_20_s16 = filtered_donor_ring_cap_bytes(sr, 2, DubPcmFormat::S16Le);
        let cap_51_s16 = filtered_donor_ring_cap_bytes(sr, 6, DubPcmFormat::S16Le);
        let cap_71_s16 = filtered_donor_ring_cap_bytes(sr, 8, DubPcmFormat::S16Le);
        let cap_20_f32 = filtered_donor_ring_cap_bytes(sr, 2, DubPcmFormat::F32Le);
        let cap_51_f32 = filtered_donor_ring_cap_bytes(sr, 6, DubPcmFormat::F32Le);
        let cap_71_f32 = filtered_donor_ring_cap_bytes(sr, 8, DubPcmFormat::F32Le);

        // Exact expected budgets (20.0 s target, hard-capped at 16 MiB).
        assert_eq!(cap_20_s16, 3_840_000); // ~3.66 MiB (20.0 s)
        assert_eq!(cap_51_s16, 11_520_000); // ~10.99 MiB (20.0 s)
        assert_eq!(cap_71_s16, 15_360_000); // ~14.65 MiB (20.0 s)
        assert_eq!(cap_20_f32, 7_680_000); // ~7.32 MiB (20.0 s)
        assert_eq!(cap_51_f32, MAX_FILTERED_DONOR_RING_BYTES); // 16.00 MiB (14.56 s)
        assert_eq!(cap_71_f32, MAX_FILTERED_DONOR_RING_BYTES); // 16.00 MiB (10.92 s)

        assert!(cap_20_s16 < cap_51_s16 && cap_51_s16 < cap_71_s16);
        for cap in [
            cap_20_s16, cap_51_s16, cap_71_s16, cap_20_f32, cap_51_f32, cap_71_f32,
        ] {
            assert!(cap >= RESEEK_DONOR_WINDOW_BYTES);
            assert!(cap <= MAX_FILTERED_DONOR_RING_BYTES);
        }
    }

    #[test]
    fn donor_dub_pipe_fails_fast_on_missing_or_corrupt_input() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Missing `.mka` must fail immediately at spawn instead of yielding silent EOF.
        let missing = dir.path().join("does_not_exist.mka");
        let spawn_err = DonorDubPipe::spawn(
            &missing,
            0,
            48_000,
            2,
            DubPcmFormat::F32Le,
            None,
            Some(1),
        )
        .err()
        .expect("missing .mka must error at spawn");
        assert!(
            matches!(spawn_err, DubsyncError::FfmpegFailed { .. }),
            "expected FfmpegFailed on missing file, got {spawn_err:?}"
        );

        // 2. Corrupt/invalid file that makes FFmpeg exit non-zero must fail immediately on
        //    first read rather than returning 0 frames (silent EOF).
        if !has_ffmpeg() {
            return;
        }
        let corrupt = dir.path().join("corrupt.mka");
        std::fs::write(&corrupt, b"not a valid matroska container").expect("write corrupt");
        let mut pipe = DonorDubPipe::spawn(
            &corrupt,
            0,
            48_000,
            2,
            DubPcmFormat::F32Le,
            None,
            Some(1),
        )
        .expect("spawn on existing corrupt file");
        let mut buf = vec![0u8; 4096];
        let read_err = pipe
            .read_frames_raw(&mut buf, 128)
            .expect_err("corrupt .mka must fail immediately on read instead of silent EOF");
        assert!(
            matches!(read_err, DubsyncError::FfmpegFailed { .. }),
            "expected FfmpegFailed on corrupt .mka read, got {read_err:?}"
        );
        // Subsequent close must also preserve the latched error.
        assert!(
            pipe.close(false).is_err(),
            "close(false) after failed EOF must remain Err"
        );
    }
}
