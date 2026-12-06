use crate::audio::wav::PcmBlockSink;
use crate::cli::DubCodec;
use crate::error::{DubsyncError, Result};
use crate::sync::SyncedDub;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};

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
    let mut cmd = crate::binpath::ffmpeg_command();
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]);
    if let Some(n) = threads {
        cmd.args(["-threads", &n.to_string()]);
    }
    cmd.args(["-vn", "-sn", "-dn", "-i"])
        .arg(src)
        .args([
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
        ])
        .arg(out);

    let status = cmd.output()?;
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
    extract_donor_tracks_single_pass_with_threads(
        src,
        anchor_stream_index,
        anchor_rate,
        anchor_out,
        dub_outputs,
        None,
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
    if dub_outputs.is_empty() {
        return extract_anchor_with_threads(src, anchor_stream_index, anchor_rate, anchor_out, threads);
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

    let mut cmd = crate::binpath::ffmpeg_command();
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]);
    if let Some(n) = threads {
        cmd.args(["-threads", &n.to_string()]);
    }
    cmd.args(["-vn", "-sn", "-dn", "-i"]).arg(src);

    // Output 0: mono f32le anchor WAV at `anchor_rate`.
    cmd.args([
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
    ])
    .arg(anchor_out);

    // Outputs 1..=N: native sample rate & channel layout dub WAVs.
    for dub in dub_outputs {
        cmd.args([
            "-map",
            &format!("0:{}", dub.stream_index),
            "-vn",
            "-sn",
            "-dn",
            "-c:a",
            "pcm_f32le",
            "-f",
            "wav",
        ])
        .arg(dub.out_path);
    }

    tracing::info!(
        anchor = anchor_stream_index,
        dubs = dub_outputs.len(),
        "extracting donor anchor + dub(s) in single ffmpeg pass"
    );
    let status = cmd.output()?;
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

/// Build the final MKV: master video + master anchor (copy) + every synced dub
/// re-encoded with `dub_codec`.
///
/// `total_duration_s` enables progress reporting via ffmpeg's `-progress pipe:1`
/// machine-readable stats (parsed `out_time_us` / `total_duration_s`). Pass `None`
/// to skip progress (caller can't or doesn't care to compute total duration).
/// `progress` is called with `fraction` in `[0.0, 1.0]` ~10x per second while ffmpeg
/// is running.
///
/// `bitrate_per_dub_kbps` parallels `synced` (one entry per dub track). `Some(N)`
/// emits `-b:a:n Nk`; `None` lets the codec encoder pick its default. FLAC ignores
/// the bitrate flag entirely. Caller (`lib::remux_final`) is responsible for
/// resolving "user override → per-codec/per-channel default → None for lossless".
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
    keep_master_subs: bool,
    donor_synced_subs: &[DonorSyncedSub],
) -> Result<()> {
    debug_assert_eq!(
        synced.len(),
        bitrate_per_dub_kbps.len(),
        "bitrate_per_dub_kbps must parallel synced"
    );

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

    let mut cmd = crate::binpath::ffmpeg_command();
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y"]);
    if total_duration_s.is_some() {
        // Machine-readable progress stream on stdout. ffmpeg writes one block
        // every ~500ms by default; lines look like `out_time_us=3500000\nprogress=continue\n…`.
        cmd.args(["-progress", "pipe:1"]);
    }
    cmd.arg("-i").arg(master_file);
    for d in synced {
        cmd.arg("-i").arg(&d.synced.wav);
    }
    // Donor synced subtitles are appended AFTER all dub WAV inputs; their input
    // index is `1 + synced.len() + i` for the i-th donor sub.
    for sub in donor_synced_subs {
        cmd.arg("-i").arg(&sub.srt_path);
    }
    let donor_subs_first_input = 1 + synced.len();

    // Output stream layout: 0 = master video, then (optionally) master anchor, then
    // synced dubs in order. When master_anchor_track is None the synced dubs slide
    // up by one slot — used by --include-donor-anchor for diagnostic A/B against the
    // master video. Subtitles (master pass-through + donor synced) come last.
    cmd.args(["-map", "0:v"]);
    let master_anchor_present = master_anchor_track.is_some();
    if let Some(t) = master_anchor_track {
        cmd.args(["-map", &format!("0:{t}")]);
    }
    for (i, _) in synced.iter().enumerate() {
        cmd.args(["-map", &format!("{}:a", i + 1)]);
    }
    if keep_master_subs && master_sub_count > 0 {
        cmd.args(["-map", "0:s"]);
    }
    for i in 0..donor_synced_subs.len() {
        cmd.args(["-map", &format!("{}:0", donor_subs_first_input + i)]);
    }

    cmd.args(["-c:v", "copy"]);
    let mut audio_idx = 0usize;
    if master_anchor_present {
        cmd.args(["-c:a:0", "copy"]);
        audio_idx = 1;
    }
    let synced_first_idx = audio_idx;
    let codec_name = dub_codec.ffmpeg_name();
    for (i, (d, bitrate)) in synced.iter().zip(bitrate_per_dub_kbps.iter()).enumerate() {
        let n = synced_first_idx + i;
        if d.synced.pre_encoded {
            // Track was already encoded directly via PipeAudioEncoder during splice;
            // stream-copy into the final MKV without a second encode pass.
            cmd.args([format!("-c:a:{n}").as_str(), "copy"]);
        } else {
            cmd.args([format!("-c:a:{n}").as_str(), codec_name]);
            if let Some(kbps) = bitrate {
                cmd.args([format!("-b:a:{n}").as_str(), &format!("{kbps}k")]);
            }
        }
    }

    // Subtitle codecs: master subs copy through unchanged; donor synced subs are
    // SRT text, also `copy` (we wrote them in canonical SubRip).
    let total_subs = master_sub_count + donor_synced_subs.len();
    for n in 0..total_subs {
        cmd.args([format!("-c:s:{n}").as_str(), "copy"]);
    }

    // Master anchor metadata (refresh in case the container drops it during remux).
    if master_anchor_present {
        if let Some(lang) = master_anchor_lang {
            cmd.args(["-metadata:s:a:0", &format!("language={lang}")]);
        }
        cmd.args(["-disposition:a:0", "default"]);
    }

    for (i, d) in synced.iter().enumerate() {
        let n = synced_first_idx + i;
        if let Some(lang) = &d.language {
            cmd.args([
                format!("-metadata:s:a:{n}").as_str(),
                &format!("language={lang}"),
            ]);
        }
        let title = d
            .title
            .clone()
            .unwrap_or_else(|| format!("dubsync (track #{})", d.synced.donor_index));
        cmd.args([
            format!("-metadata:s:a:{n}").as_str(),
            &format!("title={title}"),
        ]);
        // When master anchor is absent the first synced track inherits the default
        // disposition; otherwise dubs are non-default.
        let disposition = if !master_anchor_present && i == 0 {
            "default"
        } else {
            "0"
        };
        cmd.args([format!("-disposition:a:{n}").as_str(), disposition]);
    }

    // Donor synced subtitle metadata + disposition. Master subs (when kept)
    // occupy stream indices [0..master_sub_count); donor synced subs follow.
    for (i, sub) in donor_synced_subs.iter().enumerate() {
        let n = master_sub_count + i;
        if let Some(lang) = &sub.language {
            cmd.args([
                format!("-metadata:s:s:{n}").as_str(),
                &format!("language={lang}"),
            ]);
        }
        if let Some(title) = &sub.title {
            cmd.args([
                format!("-metadata:s:s:{n}").as_str(),
                &format!("title={title}"),
            ]);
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
        cmd.args([format!("-disposition:s:{n}").as_str(), &disposition]);
    }

    // Disable the muxer's per-stream interleave-delta gate (output option, so it
    // must sit immediately before the output path). With sparse subtitle packets
    // (one SubRip event every few minutes) and audio coming from a second input
    // (the synced dub WAV) while video copies from the master, the default 10 s
    // gate makes the MKV muxer back-load whole minutes of audio into two giant
    // trailing blocks — decodable by ffmpeg-cli but silent in mpv / VLC /
    // Jellyfin because seek-by-cluster never reaches the audio for the bulk of
    // the timeline. Setting this to 0 forces packets to be written as they
    // arrive, restoring the normal cluster-by-cluster interleaving.
    cmd.args(["-max_interleave_delta", "0"]);
    cmd.arg(output);

    tracing::info!(?cmd, "remuxing");
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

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
                    use std::io::Read;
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

    if !status.success() {
        let mut stderr_buf = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            use std::io::Read;
            let _ = stderr.read_to_string(&mut stderr_buf);
        }
        return Err(DubsyncError::FfmpegFailed { stderr: stderr_buf });
    }
    progress(1.0);
    Ok(())
}

/// Extract one dub track at native sample rate / channel layout as f32le PCM.
pub fn extract_dub(src: &Path, stream_index: u32, out: &Path) -> Result<()> {
    let status = crate::binpath::ffmpeg_command()
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-vn",
            "-sn",
            "-dn",
            "-i",
        ])
        .arg(src)
        .args([
            "-map",
            &format!("0:{stream_index}"),
            "-vn",
            "-sn",
            "-dn",
            "-c:a",
            "pcm_f32le",
            "-f",
            "wav",
        ])
        .arg(out)
        .output()?;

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
/// When `anchor_target_rate` is `Some(out_sr)`, prepends mono downmix
/// (`aformat=channel_layouts=mono`) before resampling/stretching so multi-channel
/// anchors never waste CPU on 6+ channels, and outputs at `out_sr`. For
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
                    "aformat=channel_layouts=mono,aresample=48000,asetrate=48000*{factor:.10},aresample={out_sr}"
                )
            } else {
                format!(
                    "aformat=channel_layouts=mono,asetrate={in_sr}*{factor:.10},aresample={out_sr}"
                )
            }
        }
        (FpsAdjustMethod::KeepPitch, None) => build_atempo_chain(factor),
        (FpsAdjustMethod::KeepPitch, Some(out_sr)) => {
            format!(
                "aformat=channel_layouts=mono,{},aresample={out_sr}",
                build_atempo_chain(factor)
            )
        }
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
    if let Some(out_sr) = anchor_target_rate {
        cmd.args(["-ac", "1", "-ar", &out_sr.to_string()]);
    }
    cmd.args(["-c:a", "pcm_f32le", "-f", "wav"]);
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

/// Pipe buffer size (`1 MiB`) for streaming raw PCM blocks directly into FFmpeg `stdin`.
const PIPE_ENCODER_BUF_BYTES: usize = 1024 * 1024;
/// Batch size (`64 KiB`, multiple of 4) for LE float conversion and silence writes.
const PIPE_BATCH_BYTES: usize = 64 * 1024;
const PIPE_BATCH_SAMPLES: usize = PIPE_BATCH_BYTES / 4;

/// Streaming FFmpeg audio encoder fed directly via `pipe:0` (`Stdio::piped()`),
/// eliminating giant temporary WAV/RF64 files on disk for AC3/E-AC3/AAC/FLAC outputs.
///
/// Drains `stderr` on a dedicated lightweight thread while PCM streams into `stdin`,
/// guaranteeing that the child process can never deadlock on a full pipe buffer on
/// Android/Linux and always surfaces the full FFmpeg diagnostic on failure.
pub struct PipeAudioEncoder {
    child: Option<Child>,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<std::thread::JoinHandle<String>>,
    channels: u64,
    byte_buf: Vec<u8>,
}

impl PipeAudioEncoder {
    /// Spawn FFmpeg reading raw interleaved `f32le` PCM from `pipe:0` at
    /// `sample_rate` Hz / `channels` channels and encoding into `out_path`
    /// (which should live inside the `$TMPDIR` workspace).
    ///
    /// Optional `audio_filter` injects `-af <filter>` (e.g. `atempo`/`asetrate`/
    /// `rubberband`) directly into the encoder command when requested.
    pub fn spawn(
        sample_rate: u32,
        channels: u16,
        codec: DubCodec,
        bitrate_kbps: Option<u32>,
        audio_filter: Option<&str>,
        out_path: &Path,
    ) -> Result<Self> {
        let mut cmd = crate::binpath::ffmpeg_command();
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
            "-i",
            "pipe:0",
            "-vn",
            "-sn",
            "-dn",
        ]);
        if let Some(af) = audio_filter {
            if !af.is_empty() {
                cmd.args(["-af", af]);
            }
        }
        cmd.args(["-c:a", codec.ffmpeg_name()]);
        if let Some(kbps) = bitrate_kbps {
            cmd.args(["-b:a", &format!("{kbps}k")]);
        }
        cmd.args(["-f", codec.temp_container_format()])
            .arg(out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        tracing::info!(
            codec = codec.ffmpeg_name(),
            bitrate_kbps = ?bitrate_kbps,
            sample_rate,
            channels,
            out = %out_path.display(),
            "spawning streaming pipe audio encoder"
        );

        let mut child = cmd.spawn()?;
        let child_stdin = child.stdin.take().ok_or_else(|| DubsyncError::FfmpegFailed {
            stderr: "failed to capture ffmpeg stdin pipe".into(),
        })?;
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
            stdin: Some(BufWriter::with_capacity(PIPE_ENCODER_BUF_BYTES, child_stdin)),
            stderr_thread,
            channels: channels as u64,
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
        self.write_all_checked(bytes)
    }

    fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
        for chunk in samples.chunks(PIPE_BATCH_SAMPLES) {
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
        Ok(())
    }

    fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
        static ZEROS: [u8; PIPE_BATCH_BYTES] = [0u8; PIPE_BATCH_BYTES];
        let mut remaining_bytes = (frame_count as u64)
            .saturating_mul(self.channels)
            .saturating_mul(4);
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

        // Anchor with 6ch 48kHz input downmixes to mono and resamples to 16kHz in one command.
        let anchor_48 =
            build_fps_audio_filter(48_000, ratio, FpsAdjustMethod::PureResample, Some(16_000));
        assert_eq!(
            anchor_48,
            "aformat=channel_layouts=mono,asetrate=48000*0.9600000000,aresample=16000"
        );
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
}
