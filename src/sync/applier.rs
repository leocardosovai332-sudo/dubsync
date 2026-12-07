//! Apply the offset map to each donor dub track.
//!
//! Splice strategy: every interior boundary is *snapped* into a moment that is silent
//! in the master-anchor track when one is available within `snap_radius_s` of the
//! refined boundary. Inside that silence we either insert |Δ| seconds of literal
//! silence (Δ < 0 — donor falls behind master, master needs to "wait") or hard-cut
//! at the silence centre and let the donor jump |Δ| seconds forward (Δ > 0). Either
//! way, the splice lands inside an already-silent master moment, so the cut is
//! imperceptible to the viewer regardless of dub content.
//!
//! When no master-anchor silence is available within `snap_radius_s`, we fall back
//! to mutual donor-dub silence (per-track), and finally to a hard cut + silence-gap
//! at the refined boundary itself. There is **no** WSOLA time-stretch path: stretch
//! cannot smoothly cross a hard donor edit, so it tended to glitch in exactly the
//! cases this module tries to fix.

use crate::audio::stretch;
use crate::audio::vad::{self, SilenceInterval, Verdict};
use crate::audio::wav::{PcmBlockSink, WavStreamReader, WavStreamWriter};
use crate::cli::DubCodec;
use crate::correlation::OffsetMap;
use crate::error::Result;
use crate::ffmpeg::{
    DonorDubPipe, DubPcmFormat, ExtractedDub, MasterRecapPipe, PipeAudioEncoder,
    DONOR_DUB_PIPE_BUF_BYTES, MASTER_RECAP_PIPE_BUF_BYTES, S16_TO_F32_SCALE,
};
use crate::progress::{PhaseId, PipelineEvent, ProgressReporter};
use std::path::{Path, PathBuf};

/// Result of applying the OffsetMap to one dub. The output file lives in the
/// temporary workspace — either a f32le WAV/RF64 (`pre_encoded == false`) or an
/// already-encoded track streamed directly via FFmpeg `pipe:0` (`pre_encoded == true`).
#[derive(Debug, Clone)]
pub struct SyncedDub {
    pub donor_index: u32,
    pub wav: PathBuf,
    pub pre_encoded: bool,
    /// Exact master-time cut point applied at each interior boundary for this dub
    /// (`snap_master_s` for `InMasterSilence`/`InDubSilence`, or the segment boundary
    /// for `AtBoundary`). Empty for single-segment episodes.
    pub effective_cuts_master_s: Vec<f64>,
    /// Exact duration (seconds) of an initial exclusive Master recap that was
    /// effectively filled from Master audio (`--fill-recap-from-master`).
    /// `0.0` when disabled, not triggered, or when it fell back to silence.
    pub master_recap_filled_s: f64,
}

/// Optional direct-to-FFmpeg pipe encoding settings. When set on [`SpliceConfig`],
/// [`apply_to_dubs`] streams synced PCM blocks directly into FFmpeg `pipe:0`
/// (producing `.ac3`/`.eac3`/`.m4a`/`.flac`/`.mka` inside `$TMPDIR`) without writing a
/// multi-hundred-MB intermediate WAV/RF64 to disk.
#[derive(Debug, Clone)]
pub struct DirectEncodeConfig {
    pub codec: DubCodec,
    pub bitrate_override_kbps: Option<u32>,
    /// Opus encoder complexity (`0..=10`), forwarded as `-compression_level`.
    /// Ignored for non-Opus codecs.
    pub opus_complexity: u8,
    /// Optional FFmpeg `-af` filter (e.g. `atempo`/`asetrate`/`rubberband`)
    /// injected directly into the pipe encoder command when active.
    pub audio_filter: Option<String>,
}

/// Compact local slice of mono master-anchor PCM captured around one interior
/// positive-delta boundary before dropping the full anchor buffer in `[5/7]`.
/// Enables `[6/7]` to compute the exact same 5 ms `LocalEnergyPrefix` as reading
/// from `master_anchor_wav` with zero temporary anchor WAV on disk and zero RSS increase.
#[derive(Debug, Clone)]
pub struct MasterAnchorWindow {
    pub start_frame: usize,
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

/// Extract compact local slices of `master_samples` around interior positive-delta
/// boundaries (after dropping `donor_samples` and right before dropping `master_samples`)
/// so `[6/7]` preserves exact 5 ms master-energy auditing without keeping any anchor WAV on disk.
pub fn extract_master_boundary_windows(
    map: &OffsetMap,
    master_samples: &[f32],
    sample_rate: u32,
    master_silences: &[SilenceInterval],
    snap_radius_s: f32,
) -> Vec<Option<MasterAnchorWindow>> {
    if map.segments.len() < 2 || master_samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let radius = f64::from(snap_radius_s);
    let sr = f64::from(sample_rate);
    let mut windows = Vec::with_capacity(map.segments.len() - 1);

    for i in 0..map.segments.len() - 1 {
        let off_a = f64::from(map.segments[i].donor_offset_s);
        let off_b = f64::from(map.segments[i + 1].donor_offset_s);
        let delta = off_b - off_a;
        if delta <= 1e-6 {
            windows.push(None);
            continue;
        }
        let boundary = f64::from(map.segments[i].master_end_s);
        let (guard_lo, guard_hi) = snap_search_bounds(map, i, radius);
        let mut scan_lo = guard_lo.min(boundary);
        let mut scan_hi = guard_hi.max(boundary);
        if let Some((snap_master_s, _)) =
            best_master_silence_for_boundary(map, i, master_silences, radius)
        {
            scan_lo = scan_lo.min(snap_master_s);
            scan_hi = scan_hi.max(snap_master_s);
        }
        let lo_frame =
            (((scan_lo - 0.10) * sr).floor().max(0.0) as usize).min(master_samples.len());
        let hi_frame =
            (((scan_hi + 0.15) * sr).ceil().max(0.0) as usize).min(master_samples.len());
        if hi_frame <= lo_frame {
            windows.push(None);
            continue;
        }
        windows.push(Some(MasterAnchorWindow {
            start_frame: lo_frame,
            sample_rate,
            samples: master_samples[lo_frame..hi_frame].to_vec(),
        }));
    }

    windows
}

/// Optional master source descriptor used on demand to stream an exclusive
/// initial Master recap (`--fill-recap-from-master`) directly into the output sink.
#[derive(Debug, Clone)]
pub struct MasterRecapSource {
    pub master_file: PathBuf,
    pub master_anchor_track: u32,
}

/// All splice-related configuration. Kept in one struct so adding future tunables
/// stays cheap.
#[derive(Debug, Clone)]
pub struct SpliceConfig {
    pub silence_db: f32,
    pub silence_min_ms: u32,
    /// Maximum master-time radius around each refined boundary in which the splicer
    /// is allowed to search for a master-anchor silence. Wider = more chance of
    /// finding a wide-enough silence, but the visual splice moves further from the
    /// detected scene transition.
    pub snap_radius_s: f32,
    /// Equal-power sin crossfade duration applied at every splice (segment ↔ segment,
    /// segment ↔ silence-gap, segment ↔ stretched gap-fill). Default 10 ms (middle of
    /// the perceptually-clean 5–15 ms range). Below this clicks become audible; above
    /// 50 ms the crossfade starts eating into segment audio.
    pub crossfade_ms: u32,
    /// Optional gap-filling — replace the literal silent gap at each splice with a
    /// time-stretched copy of the neighbouring dub audio (via `rubberband`). Speech
    /// is never stretched: if the neighbour buffer is dominated by speech the gap
    /// stays as silence. Default ON.
    pub smooth_gaps: bool,
    /// Automatically patch an exclusive initial Master recap (lead-in `>= 5.0 s`
    /// at `t = 0` or negative-delta recap gap `>= 5.0 s` right after a short shared
    /// opening `<= 35 s`) using audio streamed from `master_recap_source`.
    /// Never activates on short black-screen pauses (`< 5.0 s`) or mid-episode gaps.
    pub fill_recap_from_master: bool,
    /// Optional `(master_file, master_anchor_track)` descriptor used when
    /// `fill_recap_from_master` is active. When `None` (e.g. unit tests without a
    /// master file), falls back cleanly to digital silence.
    pub master_recap_source: Option<MasterRecapSource>,
    /// Length of dub audio sampled before AND after each gap as the stretch source.
    /// Wider = more material to stretch (less artefact), but more risk of catching
    /// dialog (which forces fallback to silence). Default 1.0 s.
    pub gap_fill_margin_s: f32,
    /// Above this dBFS level a neighbour buffer is treated as speech and the gap
    /// stays at silence. RMS+ZCR fallback only; ignored if Silero VAD is in use.
    pub speech_db: f32,
    /// Hard cap on `target / source` ratio for each independent pre/post stretch.
    /// Below the cap the stretched buffer can extend up to `gap_s/2` into the gap
    /// from its side; above the cap residual silence remains in the middle.
    /// Default 1.2 — inaudible on ambient/music; 1.5+ starts to drift on melodic
    /// content. Values < 1.0 are nonsensical and treated as 1.0.
    pub gap_fill_max_ratio: f32,
    /// Length of the soft fade-out (at end of stretched_pre) and fade-in (at start
    /// of stretched_post) used when the ratio cap leaves a residual silence in the
    /// middle of the gap. Wider = gentler transition into silence, less "hard cut"
    /// feel. Default 100 ms. Range [0, 500] — 0 reproduces the old hard-cut edge.
    pub gap_fill_silence_fade_ms: u32,
    /// When true, do not silence the tail-out region `[valid_end_s..master_duration_s]`:
    /// continue copying donor audio using the last valid segment's `donor_offset_s`
    /// until the end of the master (silencing only if the donor WAV ends earlier).
    /// Default false.
    pub keep_tail: bool,
    /// Optional path to the extracted mono master-anchor WAV. When provided, the
    /// positive-delta cut-point selector builds a tiny local O(N) energy prefix sum
    /// on the master around each interior boundary to detect mute-over-active holes
    /// with 5 ms precision (falling back to `master_silences` intervals when `None`).
    pub master_anchor_wav: Option<PathBuf>,
    /// Pre-extracted per-boundary mono master-anchor slices (built in `[5/7]`
    /// before dropping `master_samples` when anchor extraction streams via pipe
    /// with zero anchor WAV on disk). Used whenever `master_anchor_wav` is `None`.
    pub master_anchor_windows: Vec<Option<MasterAnchorWindow>>,
    /// When `Some`, stream synced PCM blocks straight into an FFmpeg `pipe:0`
    /// encoder instead of writing an intermediate WAV/RF64 file on disk.
    pub direct_encode: Option<DirectEncodeConfig>,
}

#[derive(Debug, Clone, Copy)]
enum SpliceStrategy {
    /// Splice centred at `snap_master_s`, an interior point of a master-anchor
    /// silence wide enough to absorb |Δ|. Renders as a hard cut + literal `gap_s`
    /// of silence — donor reads continuously through the gap when Δ < 0, or jumps
    /// `|Δ|` forward in donor time at the splice when Δ > 0. This is the preferred
    /// strategy: master is silent there, so the splice is inaudible.
    InMasterSilence { snap_master_s: f64, gap_s: f64 },
    /// No usable master-anchor silence within `snap_radius_s`, but the dub itself
    /// has mutual silence at both donor positions of the splice. Snap the boundary
    /// per-dub into the dub's silence; render as hard cut + `gap_s` of silence
    /// (`gap_s == |Δ|` for Δ < 0, `0` for Δ ≥ 0). The splice is still inaudible
    /// for that particular dub but moves to a different master time per track.
    InDubSilence { snap_master_s: f64, gap_s: f64 },
    /// Last-resort fallback: no silence (master or dub) within radius. Splice at the
    /// refined boundary with a 20 ms equal-power crossfade. If Δ < 0 we additionally
    /// insert `|Δ|` of silence centred on the boundary — audible but never glitches.
    AtBoundary { gap_s: f64 },
}

/// Internally-mutable view of one segment after boundary adjustments.
#[derive(Debug, Clone, Copy)]
struct AdjSegment {
    master_start_s: f64,
    master_end_s: f64,
    donor_offset_s: f64,
}

/// Hard floor for crossfade duration. Below this every splice becomes a click.
const MIN_CROSSFADE_MS: u32 = 1;
/// Hard ceiling — keeps the operator from accidentally setting it to seconds and
/// eating into segment audio.
const MAX_CROSSFADE_MS: u32 = 50;

/// Safety margin (seconds) kept between a snapped splice and the flanking
/// confirmed high-confidence anchors of the adjacent segments.
const ANCHOR_GUARD_MARGIN_S: f64 = 0.5;

/// Minimum master timestamp (seconds) allowed for any interior boundary snap,
/// preventing an interior cut from ever being pulled onto `t = 0.0`.
const INTERIOR_SNAP_MIN_TIME_S: f64 = 0.5;

/// Silence intervals starting at or before this timestamp are treated as the
/// file-opening silence (`t = 0.0`) and are never eligible targets for an
/// interior segment boundary snap.
const OPENING_SILENCE_EPS_S: f64 = 0.15;

/// Maximum backward margin (seconds) beyond `boundary - max(delta, 0)` that
/// `best_master_silence` may search after boundary refinement.
const MASTER_SNAP_BACK_MARGIN_S: f64 = 2.5;

/// Maximum forward margin (seconds) past `boundary` that `best_master_silence`
/// may search, preventing jumps into unrelated dialogue pauses inside the next scene.
const MASTER_SNAP_FWD_MARGIN_S: f64 = 2.5;

/// Maximum radius (seconds) around `boundary` for the negative-delta (`delta < 0`)
/// local minimum-RMS splice placement search on `dub_pcm`.
const DUB_NEG_RADIUS_S: f64 = 3.0;

/// Bin duration (5 ms) for local O(N) per-channel energy prefix sums.
const ENERGY_BIN_S: f64 = 0.005;
/// Fine step size (5 ms) for positive-delta (`delta > 0`) candidate `t_cut` evaluation.
const POS_CANDIDATE_STEP_S: f64 = 0.005;
/// Step size (10 ms) for negative-delta (`delta < 0`) candidate `t_cut` evaluation.
const CANDIDATE_STEP_S: f64 = 0.010;
/// Sub-window duration (50 ms = 10 × 5 ms bins) for `deleted_peak50_db` RMQ queries.
const PEAK50_SUBWIN_BINS: usize = 10;
/// Floor (dBFS) for dB energy terms in positive-delta scoring.
const POS_SCORE_DB_FLOOR: f64 = -75.0;
/// Minimum total seam window (10 ms) evaluated around `d_start` and `d_end` for `delta > 0`.
const POS_MIN_SEAM_WINDOW_S: f64 = 0.010;
/// Minimum contiguous silence pocket duration (`150 ms` = 30 × 5 ms bins) used to protect
/// final-syllable decay tails (`-35..-45 dBFS`) preceding a silence pocket when `delta > 0`.
const POS_POCKET_MIN_BINS: usize = 30;
/// Maximum lookback (`450 ms` = 90 × 5 ms bins) before a silence pocket to detect preceding
/// voice whose continuous decay tail must not be truncated at `d_start`.
const POS_TAIL_LOOKBACK_BINS: usize = 90;
/// Half-width (`±400 ms` = 80 × 5 ms bins) for local 50 ms room-tone floor estimation.
const POS_LOCAL_FLOOR_HALF_BINS: usize = 80;
/// Level threshold (dBFS) above which an abrupt seam volume step `|seam1_db - seam0_db|`
/// is penalized in `select_positive_delta_strategy` to avoid pasting low scene-entry audio
/// directly into louder audio `delta` ahead.
const POS_SEAM_STEP_ACTIVE_DB: f64 = -50.0;
/// Level threshold (dBFS) above which a hard-cut splice (`gap_s == 0`) is treated as
/// non-silent and automatically widens its crossfade to at least `ADAPTIVE_MIN_CROSSFADE_MS`
/// using a zero-DC-step Hann/cosine curve.
const ADAPTIVE_NON_SILENT_SEAM_DB: f64 = -48.0;
/// Minimum effective crossfade duration (ms) applied automatically to non-silent hard-cut
/// splices (`max(seam0_db, seam1_db) > -48.0 dBFS`).
const ADAPTIVE_MIN_CROSSFADE_MS: u32 = 35;
/// Half-width (`±20 ms`) for splice-edge smoothness RMS in negative-delta search.
const EDGE_SMOOTH_HALF_S: f64 = 0.020;

/// Minimum initial exclusive Master recap duration (`5.0 s`) required to patch from
/// the Master anchor track instead of inserting digital silence.
const MASTER_RECAP_MIN_GAP_S: f64 = 5.0;
/// Maximum master timestamp (`35.0 s`) of the first interior boundary eligible for
/// Case B (short shared vinheta/opening followed by an exclusive Master recap).
const MASTER_RECAP_MAX_BOUNDARY_S: f64 = 35.0;
/// Maximum end timestamp (`30.0 s`) of a short shared cold-open (`seg[0]`) for
/// Case B when a very long recap pushes the centered boundary midpoint past 35 s.
const MASTER_RECAP_MAX_OPENING_END_S: f64 = 30.0;
/// Complementary Hann crossfade duration (`30 ms`) applied at the junction(s)
/// between Master recap audio and donor dub audio.
const MASTER_RECAP_XFADE_S: f64 = 0.030;

fn clamp_crossfade_ms(cfg: &SpliceConfig) -> u32 {
    cfg.crossfade_ms.clamp(MIN_CROSSFADE_MS, MAX_CROSSFADE_MS)
}

fn crossfade_s(cfg: &SpliceConfig) -> f64 {
    clamp_crossfade_ms(cfg) as f64 * 0.001
}

/// Number of interleaved frames processed per streaming render block.
/// 16,384 frames @ 48 kHz ≈ 341 ms (~384 KiB for 5.1 f32, ~128 KiB for stereo).
const STREAM_BLOCK_FRAMES: usize = 16_384;

/// Track descriptor for [`apply_to_dubs_direct_pipe`] (`Segments == 1` fast-path).
/// Points at the fast local `$TMPDIR/donor_dub_<track>.mka` cache (with `stream_index = 0`)
/// or directly at a donor container/WAV in unit tests.
#[derive(Debug, Clone)]
pub struct DirectPipeDubTrack {
    pub donor_index: u32,
    pub source_path: PathBuf,
    pub stream_index: u32,
    pub sample_rate: u32,
    pub channels: u16,
    /// When `true`, delete `source_path` immediately once this track finishes
    /// encoding (used for local `$TMPDIR/donor_dub_<track>.mka` when `--keep-temp`
    /// is disabled).
    pub remove_source_after: bool,
}

/// Local-pipe Fast-Path for single-segment episodes (`map.segments.len() == 1`,
/// zero interior boundaries): decodes each track sequentially from `t = 0` via
/// [`DonorDubPipe`] (`64 KiB` chunk buffer) directly into [`PipeAudioEncoder`]
/// (or [`WavStreamWriter`] when `cfg.direct_encode` is `None`), running decode
/// and encode in parallel across separate CPU cores with `O(1)` RAM (`<= 128 KiB`
/// of pipe buffers) and bit-exact sample parity against the disk `RawS16Le`/`RawF32Le` path.
#[allow(clippy::too_many_arguments)]
pub fn apply_to_dubs_direct_pipe(
    tracks: &[DirectPipeDubTrack],
    map: &OffsetMap,
    out_dir: &Path,
    cfg: &SpliceConfig,
    fps_stretch_ratio: Option<f64>,
    keep_pitch: bool,
    decode_threads: Option<u32>,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<SyncedDub>> {
    if map.segments.len() != 1 {
        return Err(crate::error::DubsyncError::FfmpegFailed {
            stderr: format!(
                "direct pipe fast-path requires exactly 1 segment, got {}",
                map.segments.len()
            ),
        });
    }
    if cfg.crossfade_ms != clamp_crossfade_ms(cfg) {
        tracing::warn!(
            requested = cfg.crossfade_ms,
            applied = clamp_crossfade_ms(cfg),
            "crossfade_ms clamped to allowed range [1, 50]"
        );
    }

    let seg = build_segments(map)[0];
    let xfade_s = crossfade_s(cfg);
    let dub_pcm = cfg
        .direct_encode
        .as_ref()
        .map(|enc| DubPcmFormat::for_codec(enc.codec))
        .unwrap_or(DubPcmFormat::S16Le);
    let total = tracks.len().max(1);
    let mut synced = Vec::with_capacity(tracks.len());

    for (idx, track) in tracks.iter().enumerate() {
        let audio_filter = fps_stretch_ratio.map(|ratio| {
            let method = crate::ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
            crate::ffmpeg::build_fps_audio_filter(track.sample_rate, ratio, method, None)
        });

        tracing::info!(
            track = track.donor_index,
            source = %track.source_path.display(),
            stream = track.stream_index,
            channels = track.channels,
            rate = track.sample_rate,
            offset_s = format!("{:+.4}", seg.donor_offset_s),
            pcm = dub_pcm.ffmpeg_codec(),
            fps_filter = ?audio_filter,
            "applying single-segment offset map via local pipe fast-path"
        );

        let mut pipe = DonorDubPipe::spawn(
            &track.source_path,
            track.stream_index,
            track.sample_rate,
            track.channels,
            dub_pcm,
            audio_filter.as_deref(),
            decode_threads,
        )?;

        let (out_path, pre_encoded, master_recap_filled_s) =
            if let Some(enc) = cfg.direct_encode.as_ref() {
                let out_path = out_dir.join(format!(
                    "synced_dub_{}.{}",
                    track.donor_index,
                    enc.codec.temp_extension()
                ));
                let bitrate = enc
                    .bitrate_override_kbps
                    .or_else(|| enc.codec.default_bitrate_kbps(track.channels as u32));
                let pipe_sink = PipeAudioEncoder::spawn(
                    track.sample_rate,
                    track.channels,
                    enc.codec,
                    bitrate,
                    enc.opus_complexity,
                    enc.audio_filter.as_deref(),
                    &out_path,
                )?;
                let filled_s = render_single_segment_from_donor_pipe(
                    &mut pipe,
                    pipe_sink,
                    seg,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    xfade_s,
                    cfg,
                    track.donor_index,
                )?;
                (out_path, true, filled_s)
            } else {
                let out_path = out_dir.join(format!("synced_dub_{}.wav", track.donor_index));
                let sr = track.sample_rate as f64;
                let total_frames = (map.master_duration_s as f64 * sr).round().max(0.0) as u64;
                let spec = hound::WavSpec {
                    channels: track.channels,
                    sample_rate: track.sample_rate,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                };
                let writer = WavStreamWriter::create(&out_path, spec, total_frames)?;
                let filled_s = render_single_segment_from_donor_pipe(
                    &mut pipe,
                    writer,
                    seg,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    xfade_s,
                    cfg,
                    track.donor_index,
                )?;
                (out_path, false, filled_s)
            };

        let allow_early_stop = !pipe.hit_eof();
        pipe.close(allow_early_stop)?;

        if track.remove_source_after {
            match std::fs::remove_file(&track.source_path) {
                Ok(()) => tracing::info!(
                    track = track.donor_index,
                    path = %track.source_path.display(),
                    "removed local .mka cache after encoding"
                ),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => tracing::warn!(
                    track = track.donor_index,
                    path = %track.source_path.display(),
                    error = %e,
                    "failed to remove local .mka cache after encoding"
                ),
            }
        }

        let n = idx + 1;
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::Splice,
            fraction: n as f32 / total as f32,
            detail: Some(format!("{n}/{total} tracks (local pipe)")),
        });

        synced.push(SyncedDub {
            donor_index: track.donor_index,
            wav: out_path,
            pre_encoded,
            effective_cuts_master_s: Vec::new(),
            master_recap_filled_s,
        });
    }

    Ok(synced)
}

/// Apply the offset map to every dub **sequentially** (one track at a time) using
/// blockwise WAV streaming so peak RSS stays bounded to a few MiB regardless of
/// track duration or channel count.
///
/// Emits `PhaseProgress` after each dub finishes so the UI can render a 1/N… N/N bar.
pub fn apply_to_dubs(
    dubs: &[ExtractedDub],
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    out_dir: &Path,
    cfg: &SpliceConfig,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<SyncedDub>> {
    let silence_min_s = cfg.silence_min_ms as f32 / 1000.0;
    let radius = cfg.snap_radius_s as f64;
    if cfg.crossfade_ms != clamp_crossfade_ms(cfg) {
        tracing::warn!(
            requested = cfg.crossfade_ms,
            applied = clamp_crossfade_ms(cfg),
            "crossfade_ms clamped to allowed range [1, 50]"
        );
    }

    // Compute master-side strategy decisions once: where master is silent, the same
    // splice geometry applies to every dub. Returns one entry per interior boundary
    // (None = no master silence available; per-dub mutual silence will be tried).
    let master_decisions: Vec<Option<MasterSnap>> =
        master_snap_per_boundary(map, master_silences, radius);
    log_master_snaps(map, &master_decisions);

    // Open the mono master anchor WAV lazily (if provided) so positive-delta
    // boundaries can inspect exact local master energy via O(N) prefix sums
    // (~16 KiB per boundary) without reloading the full anchor into RAM.
    let mut master_reader = match cfg.master_anchor_wav.as_deref() {
        Some(path) => match WavStreamReader::open(path) {
            Ok(r) => Some(r),
            Err(e) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "failed to open master anchor WAV for splice audit — falling back to master_silences"
                );
                None
            }
        },
        None => None,
    };

    let total = dubs.len().max(1);
    let mut synced = Vec::with_capacity(dubs.len());

    for (idx, dub) in dubs.iter().enumerate() {
        let mut reader = WavStreamReader::open(&dub.wav)?;
        let mut segments = build_segments(map);

        // Only scan local donor silence intervals for negative-delta fallback
        // boundaries that did not snap to a master-anchor silence; positive-delta
        // boundaries are audited and optimized directly via O(N) local prefix sums.
        let local_ranges = collect_dub_silence_ranges(
            map,
            &segments,
            &master_decisions,
            radius,
            silence_min_s as f64,
        );
        let dub_silences = if local_ranges.is_empty() {
            Vec::new()
        } else {
            vad::detect_silence_in_ranges(&mut reader, &local_ranges, cfg.silence_db, silence_min_s)?
        };

        tracing::info!(
            track = dub.donor_index,
            channels = reader.channels(),
            rate = reader.sample_rate(),
            duration_s = format!("{:.2}", reader.duration_s()),
            silences = dub_silences.len(),
            "applying offset map"
        );

        let strategies = classify_strategies_for_dub(
            map,
            &segments,
            &master_decisions,
            master_silences,
            &dub_silences,
            &mut reader,
            master_reader.as_mut(),
            cfg,
            dub.donor_index,
        )?;
        let mut effective_cuts_master_s = Vec::with_capacity(strategies.len());
        for (i, strat) in strategies.iter().enumerate() {
            let boundary_s = segments[i].master_end_s;
            let delta_s = segments[i + 1].donor_offset_s - segments[i].donor_offset_s;
            let eff_cut = match *strat {
                SpliceStrategy::InMasterSilence { snap_master_s, .. }
                | SpliceStrategy::InDubSilence { snap_master_s, .. } => snap_master_s,
                SpliceStrategy::AtBoundary { .. } => boundary_s,
            };
            effective_cuts_master_s.push(eff_cut);
            tracing::info!(
                track = dub.donor_index,
                boundary = i,
                boundary_master_s = format!("{:.3}", boundary_s),
                effective_cut_master_s = format!("{:.3}", eff_cut),
                shift_s = format!("{:+.3}", eff_cut - boundary_s),
                delta_s = format!("{:+.3}", delta_s),
                strategy = format!("{:?}", strat),
                "splice strategy"
            );
        }
        let xfade_s = crossfade_s(cfg);
        let boundary_fades =
            compute_boundary_fades(&segments, &strategies, &mut reader, xfade_s, cfg)?;
        apply_segment_geometry_with_fades(&mut segments, &strategies, &boundary_fades, xfade_s);

        let (out_path, pre_encoded, master_recap_filled_s) =
            if let Some(enc) = cfg.direct_encode.as_ref() {
                let out_path = out_dir.join(format!(
                    "synced_dub_{}.{}",
                    dub.donor_index,
                    enc.codec.temp_extension()
                ));
                let bitrate = enc
                    .bitrate_override_kbps
                    .or_else(|| enc.codec.default_bitrate_kbps(reader.channels() as u32));
                let pipe_sink = PipeAudioEncoder::spawn(
                    reader.sample_rate(),
                    reader.channels() as u16,
                    enc.codec,
                    bitrate,
                    enc.opus_complexity,
                    enc.audio_filter.as_deref(),
                    &out_path,
                )?;
                let filled_s = render_and_fill_streaming_to_sink_with_fades(
                    &mut reader,
                    pipe_sink,
                    &segments,
                    &boundary_fades,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    xfade_s,
                    cfg,
                    out_dir,
                    dub.donor_index,
                )?;
                (out_path, true, filled_s)
            } else {
                let out_path = out_dir.join(format!("synced_dub_{}.wav", dub.donor_index));
                let filled_s = render_and_fill_streaming_with_fades(
                    &mut reader,
                    &out_path,
                    &segments,
                    &boundary_fades,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    xfade_s,
                    cfg,
                    out_dir,
                    dub.donor_index,
                )?;
                (out_path, false, filled_s)
            };
        // Drop the reader explicitly before moving on to the next track.
        drop(reader);

        let n = idx + 1;
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::Splice,
            fraction: n as f32 / total as f32,
            detail: Some(format!("{n}/{total} tracks")),
        });

        synced.push(SyncedDub {
            donor_index: dub.donor_index,
            wav: out_path,
            pre_encoded,
            effective_cuts_master_s,
            master_recap_filled_s,
        });
    }

    Ok(synced)
}

/// Compute the safe master-time search interval `[lo, hi]` for silence snapping
/// around interior boundary `boundary_idx` (between `map.segments[boundary_idx]`
/// and `map.segments[boundary_idx + 1]`).
///
/// Intersects `--snap-radius-s` with:
/// - Adjacent segment bounds (with a non-zero floor so an interior boundary can
///   never be pulled to `t = 0.0` or collapse a segment).
/// - Confirmed high-confidence flanking anchors in `map.boundary_guards` (with
///   `ANCHOR_GUARD_MARGIN_S` headroom) so snapping never crosses into verified
///   synchronized dialogue or SFX of either segment, even with large `--snap-radius-s`.
pub fn snap_search_bounds(map: &OffsetMap, boundary_idx: usize, radius: f64) -> (f64, f64) {
    let seg_a = map.segments[boundary_idx];
    let seg_b = map.segments[boundary_idx + 1];
    let boundary = seg_a.master_end_s as f64;
    let seg_a_start = seg_a.master_start_s as f64;
    let seg_b_end = seg_b.master_end_s as f64;
    let delta = seg_b.donor_offset_s as f64 - seg_a.donor_offset_s as f64;

    let seg_a_floor = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S).min(boundary);
    let seg_b_ceil = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);

    let base_lo = (boundary - radius)
        .max(seg_a_floor)
        .max(INTERIOR_SNAP_MIN_TIME_S.min(boundary));
    let base_hi = (boundary + radius).min(seg_b_ceil);
    let mut lo = base_lo;
    let mut hi = base_hi;

    if let Some(g) = map.boundary_guards.get(boundary_idx) {
        let prev_c = g.prev_anchor_center_s() as f64;
        let next_c = g.next_anchor_center_s() as f64;
        if delta > 0.0 {
            // An anchor timestamp is the center of an 8 s (opening) or 25 s (body)
            // correlation window, so a real commercial-break silence pocket 3.5–6+ s
            // away must never be blocked by `prev_c` / `next_c`. Allow the full
            // `--snap-radius-s` reach for positive-delta cuts while respecting file/segment
            // limits and non-overlap with adjacent interior splices (the progressive
            // distance penalty in `select_positive_delta_strategy` prevents jumping to
            // distant unrelated pauses).
            let non_overlap_lo = if boundary_idx > 0 {
                base_lo.max((seg_a_start + boundary) * 0.5)
            } else {
                base_lo
            };
            let non_overlap_hi = if boundary_idx + 1 < map.segments.len() - 1 {
                base_hi.min((boundary + seg_b_end) * 0.5)
            } else {
                base_hi
            };
            lo = non_overlap_lo;
            hi = non_overlap_hi;
        } else {
            let anchor_lo = (prev_c + ANCHOR_GUARD_MARGIN_S).min(boundary);
            let anchor_hi = (next_c - ANCHOR_GUARD_MARGIN_S).max(boundary);
            lo = lo.max(anchor_lo);
            hi = hi.min(anchor_hi);
        }
    }

    (lo.min(boundary), hi.max(boundary))
}

/// Build the local donor-time search windows needed by `find_dub_mutual_silence` for
/// every interior boundary that did not resolve via a master-anchor silence.
fn collect_dub_silence_ranges(
    map: &OffsetMap,
    segs: &[AdjSegment],
    master_decisions: &[Option<MasterSnap>],
    radius: f64,
    silence_min_s: f64,
) -> Vec<(f64, f64)> {
    if segs.len() < 2 {
        return Vec::new();
    }
    // Pad beyond the guarded search interval by `silence_min_s + 2*hop_s` (0.04 s)
    // so any silence straddling the edges still satisfies `min_duration_s`.
    let pad = silence_min_s + 0.04;
    let mut ranges = Vec::new();
    for i in 0..segs.len() - 1 {
        if master_decisions.get(i).and_then(|x| x.as_ref()).is_some() {
            continue;
        }
        let off_a = segs[i].donor_offset_s;
        let off_b = segs[i + 1].donor_offset_s;
        if off_b - off_a > 0.0 {
            continue;
        }
        let (lo_m, hi_m) = snap_search_bounds(map, i, radius);
        ranges.push((lo_m + off_a - pad, hi_m + off_a + pad));
        ranges.push((lo_m + off_b - pad, hi_m + off_b + pad));
    }
    ranges
}

/// Snap decision computed from master-anchor silences. `gap_s` is the amount of
/// silence the renderer should insert (0 for Δ ≥ 0, |Δ| for Δ < 0).
#[derive(Debug, Clone, Copy)]
struct MasterSnap {
    snap_master_s: f64,
    gap_s: f64,
    silence_width_s: f64,
}

/// Compute the tightened post-refinement master-silence search window around
/// interior boundary `boundary_idx`:
/// `[boundary - min(radius, max(delta, 0) + 2.5), boundary + min(radius, 2.5)]`,
/// intersected with `snap_search_bounds` (flanking confirmed anchors & segment
/// limits) and kept strictly above `OPENING_SILENCE_EPS_S` (`0.15 s`).
///
/// Prevents a refined interior boundary from jumping 8–20 s into the next scene
/// just to grab a wider dialogue pause when `--snap-radius-s` is large.
fn master_silence_search_bounds(
    map: &OffsetMap,
    boundary_idx: usize,
    delta: f64,
    radius: f64,
) -> (f64, f64) {
    let boundary = map.segments[boundary_idx].master_end_s as f64;
    let (guard_lo, guard_hi) = snap_search_bounds(map, boundary_idx, radius);
    let pos_delta = delta.max(0.0);
    let max_back = radius.min(pos_delta + MASTER_SNAP_BACK_MARGIN_S);
    let max_fwd = radius.min(MASTER_SNAP_FWD_MARGIN_S);
    let lo = guard_lo
        .max(boundary - max_back)
        .max(OPENING_SILENCE_EPS_S);
    let hi = guard_hi.min(boundary + max_fwd);
    (lo.min(boundary), hi.max(boundary))
}

/// Find the best master-anchor silence for interior boundary `boundary_idx`
/// respecting `--snap-radius-s`, post-refinement tight local reach, and the
/// anchor/opening-silence safety locks.
/// Returns `Some((snap_master_s, silence_width_s))` when a qualifying silence exists.
pub fn best_master_silence_for_boundary(
    map: &OffsetMap,
    boundary_idx: usize,
    master_silences: &[SilenceInterval],
    radius: f64,
) -> Option<(f64, f64)> {
    let boundary = map.segments[boundary_idx].master_end_s as f64;
    let delta = map.segments[boundary_idx + 1].donor_offset_s as f64
        - map.segments[boundary_idx].donor_offset_s as f64;
    let (search_lo, search_hi) = master_silence_search_bounds(map, boundary_idx, delta, radius);
    best_master_silence(
        boundary,
        delta,
        master_silences,
        radius,
        search_lo,
        search_hi,
    )
    .map(|m| (m.snap_master_s, m.silence_width_s))
}

fn master_snap_per_boundary(
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    radius: f64,
) -> Vec<Option<MasterSnap>> {
    if map.segments.len() < 2 {
        return Vec::new();
    }
    (0..map.segments.len() - 1)
        .map(|i| {
            let boundary = map.segments[i].master_end_s as f64;
            let delta =
                map.segments[i + 1].donor_offset_s as f64 - map.segments[i].donor_offset_s as f64;
            let (search_lo, search_hi) = master_silence_search_bounds(map, i, delta, radius);
            best_master_silence(boundary, delta, master_silences, radius, search_lo, search_hi)
        })
        .collect()
}

/// Pick the master silence best suited to absorb |Δ| at this boundary. We require
/// the silence to be at least `|Δ|` wide so the inserted gap fits *entirely inside*
/// the silence — the 20 ms crossfade at the gap edges then lands in silent content
/// and is therefore inaudible.
///
/// The candidate centre must stay within `[search_lo, search_hi]` (enforcing
/// post-refinement local bounds, `--snap-radius-s`, flanking confirmed anchors,
/// and non-zero floor) and must never target the file-opening silence
/// (`start <= OPENING_SILENCE_EPS_S`).
///
/// Scoring heavily penalizes distance outside the transition interval
/// `[boundary - max(delta, 0), boundary]` so a wider unrelated pause never beats
/// the real transition; ties prefer proximity to the cut start and extra width.
fn best_master_silence(
    boundary: f64,
    delta: f64,
    silences: &[SilenceInterval],
    radius: f64,
    search_lo: f64,
    search_hi: f64,
) -> Option<MasterSnap> {
    let needed = delta.abs();
    let gap_s = if delta < 0.0 { needed } else { 0.0 };
    let trans_lo = boundary - delta.max(0.0);
    let trans_hi = boundary;
    let target = if delta > 0.0 { trans_lo } else { boundary };
    let mut best: Option<(f64, f64, f64)> = None; // (score, width, center)
    for s in silences {
        let start = s.start_s as f64;
        let end = s.end_s as f64;
        // Never snap an interior boundary into the file-opening silence at t = 0.0.
        if start <= OPENING_SILENCE_EPS_S {
            continue;
        }
        let width = end - start;
        if width < needed {
            continue;
        }
        let center = (start + end) * 0.5;
        if center <= OPENING_SILENCE_EPS_S || center < search_lo || center > search_hi {
            continue;
        }
        // Keep the inserted silence gap away from t = 0.0 as well.
        if gap_s > 0.0 && center - gap_s * 0.5 <= OPENING_SILENCE_EPS_S {
            continue;
        }
        let dist = (center - boundary).abs();
        if dist > radius {
            continue;
        }
        let out_dist = if center < trans_lo {
            trans_lo - center
        } else if center > trans_hi {
            center - trans_hi
        } else {
            0.0
        };
        let target_dist = (center - target).abs();
        let score = out_dist * 10.0 + target_dist - (width - needed).min(2.0) * 0.05;
        let better = match best {
            None => true,
            Some((best_score, best_w, _)) => {
                score < best_score || ((score - best_score).abs() < 1e-9 && width > best_w)
            }
        };
        if better {
            best = Some((score, width, center));
        }
    }
    best.map(|(_, w, c)| MasterSnap {
        snap_master_s: c,
        gap_s,
        silence_width_s: w,
    })
}

fn log_master_snaps(map: &OffsetMap, decisions: &[Option<MasterSnap>]) {
    for (i, d) in decisions.iter().enumerate() {
        let boundary = map.segments[i].master_end_s as f64;
        let delta =
            map.segments[i + 1].donor_offset_s as f64 - map.segments[i].donor_offset_s as f64;
        match d {
            Some(s) => tracing::info!(
                boundary = i,
                refined_s = format!("{:.3}", boundary),
                snap_s = format!("{:.3}", s.snap_master_s),
                shift_s = format!("{:+.3}", s.snap_master_s - boundary),
                gap_s = format!("{:.3}", s.gap_s),
                silence_width_s = format!("{:.3}", s.silence_width_s),
                delta_s = format!("{:+.3}", delta),
                "master-silence snap"
            ),
            None => tracing::info!(
                boundary = i,
                refined_s = format!("{:.3}", boundary),
                delta_s = format!("{:+.3}", delta),
                "no master-anchor silence within radius — will try dub silence per track"
            ),
        }
    }
}

fn build_segments(map: &OffsetMap) -> Vec<AdjSegment> {
    map.segments
        .iter()
        .map(|s| AdjSegment {
            master_start_s: s.master_start_s as f64,
            master_end_s: s.master_end_s as f64,
            donor_offset_s: s.donor_offset_s as f64,
        })
        .collect()
}

/// Decide one strategy per interior boundary by combining the precomputed master-
/// silence decisions with this dub's own silence intervals. Master silence is
/// preferred; mutual dub silence is the second choice; AtBoundary is the fallback.
#[cfg(test)]
fn classify_strategies(
    map: &OffsetMap,
    segs: &[AdjSegment],
    master_decisions: &[Option<MasterSnap>],
    dub_silences: &[SilenceInterval],
    radius: f64,
) -> Vec<SpliceStrategy> {
    if segs.len() < 2 {
        return Vec::new();
    }
    (0..segs.len() - 1)
        .map(|i| {
            let boundary = segs[i].master_end_s;
            let off_a = segs[i].donor_offset_s;
            let off_b = segs[i + 1].donor_offset_s;
            let delta = off_b - off_a;
            let abs_delta = delta.abs();

            if let Some(m) = master_decisions.get(i).and_then(|x| x.as_ref()) {
                return SpliceStrategy::InMasterSilence {
                    snap_master_s: m.snap_master_s,
                    gap_s: m.gap_s,
                };
            }

            let (search_lo, search_hi) = snap_search_bounds(map, i, radius);
            if let Some(t) = find_dub_mutual_silence(
                boundary,
                off_a,
                off_b,
                dub_silences,
                search_lo,
                search_hi,
            ) {
                return SpliceStrategy::InDubSilence {
                    snap_master_s: t,
                    gap_s: if delta < 0.0 { abs_delta } else { 0.0 },
                };
            }

            SpliceStrategy::AtBoundary {
                gap_s: if delta < 0.0 { abs_delta } else { 0.0 },
            }
        })
        .collect()
}

/// Local O(N) per-channel energy prefix sum built from a small streaming read of
/// `WavStreamReader` around one interior boundary. Keeps peak memory small
/// even for 5.1/7.1 tracks while answering arbitrary RMS window queries in O(1).
struct LocalEnergyPrefix {
    start_s: f64,
    bin_s: f64,
    num_bins: usize,
    channels: usize,
    /// Flattened `[channel][bin + 1]` cumulative sums of per-bin mean squared energy.
    prefix: Vec<f64>,
    /// Per-bin maximum across channels of mean-squared energy (`len == num_bins`).
    bin_max_msq: Vec<f64>,
}

impl LocalEnergyPrefix {
    fn from_reader(reader: &mut WavStreamReader, start_s: f64, end_s: f64) -> Result<Self> {
        Self::from_reader_impl(reader, start_s, end_s, false)
    }

    /// Same as [`from_reader`], but snaps `start_frame` to an exact integer multiple
    /// of `bin_frames` so 5 ms bins align cleanly to the 5 ms candidate grid.
    fn from_reader_aligned(reader: &mut WavStreamReader, start_s: f64, end_s: f64) -> Result<Self> {
        Self::from_reader_impl(reader, start_s, end_s, true)
    }

    /// Build a mono `LocalEnergyPrefix` directly from a pre-extracted [`MasterAnchorWindow`],
    /// matching `LocalEnergyPrefix::from_reader` bit-for-bit on the same mono f32 PCM.
    fn from_mono_window(win: &MasterAnchorWindow, start_s: f64, end_s: f64) -> Self {
        let sr = win.sample_rate.max(1) as f64;
        let bin_frames = (ENERGY_BIN_S * sr).round().max(1.0) as usize;
        let bin_s = bin_frames as f64 / sr;
        let start_frame = (start_s * sr).floor() as i64;
        let end_frame = (end_s * sr).ceil() as i64;
        let total_frames = (end_frame - start_frame).max(bin_frames as i64) as usize;
        let num_bins = total_frames.div_ceil(bin_frames);
        let mut prefix = vec![0.0_f64; num_bins + 1];
        let mut bin_max_msq = vec![0.0_f64; num_bins];

        let win_start = win.start_frame as i64;
        let win_end = win_start + win.samples.len() as i64;
        for b in 0..num_bins {
            let bin_lo = start_frame + (b * bin_frames) as i64;
            let mut sum_sq = 0.0_f64;
            for f in 0..bin_frames {
                let abs_f = bin_lo + f as i64;
                if abs_f >= win_start && abs_f < win_end {
                    let s = win.samples[(abs_f - win_start) as usize] as f64;
                    sum_sq += s * s;
                }
            }
            let mean_sq = sum_sq / bin_frames as f64;
            prefix[b + 1] = prefix[b] + mean_sq;
            bin_max_msq[b] = mean_sq;
        }

        Self {
            start_s: start_frame as f64 / sr,
            bin_s,
            num_bins,
            channels: 1,
            prefix,
            bin_max_msq,
        }
    }

    fn from_reader_impl(
        reader: &mut WavStreamReader,
        start_s: f64,
        end_s: f64,
        align_to_bin: bool,
    ) -> Result<Self> {
        let sr = reader.sample_rate().max(1) as f64;
        let channels = reader.channels().max(1);
        let bin_frames = (ENERGY_BIN_S * sr).round().max(1.0) as usize;
        let bin_s = bin_frames as f64 / sr;

        let start_frame = if align_to_bin {
            let start_bin = (start_s / bin_s).floor() as i64;
            start_bin * bin_frames as i64
        } else {
            (start_s * sr).floor() as i64
        };
        let end_frame = (end_s * sr).ceil() as i64;
        let total_frames = (end_frame - start_frame).max(bin_frames as i64) as usize;
        let num_bins = total_frames.div_ceil(bin_frames);
        let stride = num_bins + 1;
        let mut prefix = vec![0.0_f64; channels * stride];
        let mut bin_max_msq = vec![0.0_f64; num_bins];

        let bins_per_block = (STREAM_BLOCK_FRAMES / bin_frames).max(1);
        let mut buf: Vec<f32> = Vec::new();
        let mut bin_idx = 0usize;
        while bin_idx < num_bins {
            let batch_bins = bins_per_block.min(num_bins - bin_idx);
            let batch_frames = batch_bins * bin_frames;
            let req_frame = start_frame + (bin_idx * bin_frames) as i64;
            reader.read_frames_into(req_frame, batch_frames, &mut buf)?;

            for b in 0..batch_bins {
                let global_b = bin_idx + b;
                let frame_lo = b * bin_frames;
                let frame_hi = frame_lo + bin_frames;
                let mut max_ch = 0.0_f64;
                for c in 0..channels {
                    let mut sum_sq = 0.0_f64;
                    for f in frame_lo..frame_hi {
                        let s = buf[f * channels + c] as f64;
                        sum_sq += s * s;
                    }
                    let mean_sq = sum_sq / bin_frames as f64;
                    if mean_sq > max_ch {
                        max_ch = mean_sq;
                    }
                    let base = c * stride;
                    prefix[base + global_b + 1] = prefix[base + global_b] + mean_sq;
                }
                bin_max_msq[global_b] = max_ch;
            }
            bin_idx += batch_bins;
        }

        Ok(Self {
            start_s: start_frame as f64 / sr,
            bin_s,
            num_bins,
            channels,
            prefix,
            bin_max_msq,
        })
    }

    fn bin_floor(&self, t_s: f64) -> usize {
        if t_s <= self.start_s {
            0
        } else {
            (((t_s - self.start_s) / self.bin_s).floor() as usize).min(self.num_bins)
        }
    }

    fn bin_ceil(&self, t_s: f64) -> usize {
        if t_s <= self.start_s {
            0
        } else {
            (((t_s - self.start_s) / self.bin_s).ceil() as usize).min(self.num_bins)
        }
    }

    fn bin_round(&self, t_s: f64) -> usize {
        if t_s <= self.start_s {
            0
        } else {
            (((t_s - self.start_s) / self.bin_s).round() as usize).min(self.num_bins)
        }
    }

    /// O(1) maximum per-channel mean-squared amplitude over bin range `[b0, b1)`.
    fn max_channel_mean_sq_bins(&self, b0: usize, b1: usize) -> f64 {
        let count = b1.saturating_sub(b0);
        if count == 0 || self.num_bins == 0 {
            return 0.0;
        }
        let b1 = b1.min(self.num_bins);
        let b0 = b0.min(b1);
        let count = b1 - b0;
        if count == 0 {
            return 0.0;
        }
        let stride = self.num_bins + 1;
        let inv_count = 1.0 / count as f64;
        let mut best = 0.0_f64;
        for c in 0..self.channels {
            let base = c * stride;
            let mean_sq = ((self.prefix[base + b1] - self.prefix[base + b0]) * inv_count).max(0.0);
            if mean_sq > best {
                best = mean_sq;
            }
        }
        best
    }

    /// O(1) maximum per-channel mean-squared amplitude over `[lo_s, hi_s]`.
    /// For mono this equals the exact mean-squared amplitude; for 5.1/7.1 it
    /// detects center-channel voiceovers without ~7.8 dB surround dilution.
    fn max_channel_mean_sq(&self, lo_s: f64, hi_s: f64) -> f64 {
        if self.num_bins == 0 {
            return 0.0;
        }
        let b0 = self.bin_floor(lo_s).min(self.num_bins.saturating_sub(1));
        let mut b1 = self.bin_ceil(hi_s);
        if b1 <= b0 {
            b1 = (b0 + 1).min(self.num_bins);
        }
        self.max_channel_mean_sq_bins(b0, b1)
    }

    /// O(1) maximum per-channel mean-squared amplitude over `[lo_s, hi_s]` snapping
    /// endpoints to the nearest 5 ms bin boundary (zero outer-bin inflation on tight pockets).
    fn max_channel_mean_sq_rounded(&self, lo_s: f64, hi_s: f64) -> f64 {
        if self.num_bins == 0 {
            return 0.0;
        }
        let b0 = self.bin_round(lo_s).min(self.num_bins.saturating_sub(1));
        let mut b1 = self.bin_round(hi_s);
        if b1 <= b0 {
            b1 = (b0 + 1).min(self.num_bins);
        }
        self.max_channel_mean_sq_bins(b0, b1)
    }

    fn max_channel_rms(&self, lo_s: f64, hi_s: f64) -> f64 {
        self.max_channel_mean_sq(lo_s, hi_s).sqrt()
    }
}

/// O(1) range-maximum query (Sparse Table) over 50 ms sliding-window mean-squared
/// energy on 5 ms bins, strictly inside `[b0, b1)` without boundary leakage.
struct Peak50Rmq {
    win_bins: usize,
    table: Vec<Vec<f64>>,
}

impl Peak50Rmq {
    fn build(energy: &LocalEnergyPrefix, win_bins: usize) -> Self {
        let n = energy.num_bins;
        if win_bins == 0 || n < win_bins {
            return Self {
                win_bins: win_bins.max(1),
                table: Vec::new(),
            };
        }
        let valid_starts = n - win_bins + 1;
        let mut level0 = Vec::with_capacity(valid_starts);
        for i in 0..valid_starts {
            level0.push(energy.max_channel_mean_sq_bins(i, i + win_bins));
        }
        let mut table = Vec::new();
        table.push(level0);
        let mut step = 1usize;
        while step * 2 <= valid_starts {
            let prev = table.last().unwrap();
            let len = valid_starts - step * 2 + 1;
            let mut next = Vec::with_capacity(len);
            for i in 0..len {
                next.push(prev[i].max(prev[i + step]));
            }
            table.push(next);
            step *= 2;
        }
        Self { win_bins, table }
    }

    /// O(1) maximum 50 ms sliding-window mean-squared energy strictly inside `[b0, b1)`.
    fn query(&self, energy: &LocalEnergyPrefix, b0: usize, b1: usize) -> f64 {
        if b1 <= b0 {
            return 0.0;
        }
        if b1 - b0 <= self.win_bins || self.table.is_empty() {
            return energy.max_channel_mean_sq_bins(b0, b1);
        }
        let hi_start = b1 - self.win_bins;
        let max_valid = self.table[0].len().saturating_sub(1);
        let lo = b0.min(max_valid);
        let hi = hi_start.min(max_valid);
        if hi < lo {
            return energy.max_channel_mean_sq_bins(b0, b1);
        }
        let span = hi - lo + 1;
        let k = (usize::BITS - 1 - span.leading_zeros()) as usize;
        let half = 1usize << k;
        self.table[k][lo].max(self.table[k][hi + 1 - half])
    }
}

/// Precomputed O(1) query index over 5 ms bins for positive-delta (`delta > 0`)
/// discarded-window evaluation: cumulative speech-frame count, cumulative active-frame
/// count, and 50 ms peak-energy RMQ.
struct PositiveSliceIndex {
    speech_prefix: Vec<u32>,
    active_prefix: Vec<u32>,
    peak50_rmq: Peak50Rmq,
}

impl PositiveSliceIndex {
    fn build(energy: &LocalEnergyPrefix, speech_sq: f64, silence_sq: f64) -> Self {
        let n = energy.num_bins;
        let mut speech_prefix = Vec::with_capacity(n + 1);
        let mut active_prefix = Vec::with_capacity(n + 1);
        speech_prefix.push(0);
        active_prefix.push(0);
        let mut sp_acc = 0u32;
        let mut ac_acc = 0u32;
        for &msq in &energy.bin_max_msq {
            if msq > speech_sq {
                sp_acc += 1;
            }
            if msq > silence_sq {
                ac_acc += 1;
            }
            speech_prefix.push(sp_acc);
            active_prefix.push(ac_acc);
        }
        let peak50_rmq = Peak50Rmq::build(energy, PEAK50_SUBWIN_BINS);
        Self {
            speech_prefix,
            active_prefix,
            peak50_rmq,
        }
    }

    /// O(1) evaluation of the discarded slice `[d0, d1]` strictly inside its rounded 5 ms bins.
    fn eval(&self, energy: &LocalEnergyPrefix, d0: f64, d1: f64) -> DiscardSliceStats {
        if energy.num_bins == 0 {
            return DiscardSliceStats {
                deleted_speech_frames: 0,
                speech_frac: 0.0,
                active_frac: 0.0,
                deleted_span_db: POS_SCORE_DB_FLOOR,
                deleted_peak50_db: POS_SCORE_DB_FLOOR,
            };
        }
        let b0 = energy.bin_round(d0).min(energy.num_bins.saturating_sub(1));
        let mut b1 = energy.bin_round(d1);
        if b1 <= b0 {
            b1 = (b0 + 1).min(energy.num_bins);
        }
        let total_bins = (b1 - b0).max(1);
        let deleted_speech_frames = self.speech_prefix[b1] - self.speech_prefix[b0];
        let deleted_active_frames = self.active_prefix[b1] - self.active_prefix[b0];
        let span_msq = energy.max_channel_mean_sq_bins(b0, b1);
        let peak50_msq = self.peak50_rmq.query(energy, b0, b1);
        DiscardSliceStats {
            deleted_speech_frames,
            speech_frac: deleted_speech_frames as f64 / total_bins as f64,
            active_frac: deleted_active_frames as f64 / total_bins as f64,
            deleted_span_db: mean_sq_to_db(span_msq, POS_SCORE_DB_FLOOR),
            deleted_peak50_db: mean_sq_to_db(peak50_msq, POS_SCORE_DB_FLOOR),
        }
    }
}

enum MasterActivity<'a> {
    Prefix {
        energy: LocalEnergyPrefix,
        silence_sq: f64,
    },
    Silences(&'a [SilenceInterval]),
}

impl MasterActivity<'_> {
    fn is_active(&self, lo_s: f64, hi_s: f64) -> bool {
        match self {
            MasterActivity::Prefix { energy, silence_sq } => {
                energy.max_channel_mean_sq(lo_s, hi_s) >= *silence_sq
            }
            MasterActivity::Silences(silences) => {
                let mid = (lo_s + hi_s) * 0.5;
                !silences
                    .iter()
                    .any(|s| s.start_s as f64 <= mid && mid <= s.end_s as f64)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DeepSilencePocket {
    start_bin: usize,
    end_bin: usize,
    has_preceding_voice: bool,
}

/// Detect contiguous deep-silence pockets (`>= 150 ms`) inside `energy` down to the
/// true syllable-tail floor (`min(silence_db - 6.0, -43.0)` dBFS, or within +3 dB of
/// the local room-tone floor when already below `silence_db`).
///
/// Each pocket records whether active voice (`> min(speech_db, -34 dBFS)`) occurred
/// within the preceding `450 ms`, identifying exact final-syllable decay endings that
/// `d_start` must never truncate.
fn detect_deep_silence_pockets(
    energy: &LocalEnergyPrefix,
    silence_db: f64,
    speech_db: f64,
    silence_sq: f64,
) -> Vec<DeepSilencePocket> {
    let n = energy.num_bins;
    if n < POS_POCKET_MIN_BINS {
        return Vec::new();
    }

    let tail_floor_db = (silence_db - 6.0).min(-43.0);
    let tail_floor_sq = db_to_linear_sq(tail_floor_db as f32);
    let tail_seed_db = speech_db.min(-34.0).max(silence_db + 2.0);
    let tail_seed_sq = db_to_linear_sq(tail_seed_db as f32);

    // 50 ms sustained mean-squared energy starting at each bin.
    let mut win50 = Vec::with_capacity(n);
    for b in 0..n {
        let b1 = (b + PEAK50_SUBWIN_BINS).min(n);
        win50.push(energy.max_channel_mean_sq_bins(b, b1));
    }

    // Centered ±400 ms sliding minimum over `win50` in O(N) via monotonic deque.
    let mut local_min_50 = vec![0.0_f64; n];
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut right = 0usize;
    for b in 0..n {
        let win_hi = (b + POS_LOCAL_FLOOR_HALF_BINS + 1).min(n);
        while right < win_hi {
            while let Some(&back) = dq.back() {
                if win50[back] >= win50[right] {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(right);
            right += 1;
        }
        let win_lo = b.saturating_sub(POS_LOCAL_FLOOR_HALF_BINS);
        while let Some(&front) = dq.front() {
            if front < win_lo {
                dq.pop_front();
            } else {
                break;
            }
        }
        local_min_50[b] = dq.front().map(|&idx| win50[idx]).unwrap_or(0.0);
    }

    let mut pockets = Vec::new();
    let mut run_start: Option<usize> = None;
    for b in 0..n {
        let msq = energy.bin_max_msq[b];
        let is_deep =
            msq <= tail_floor_sq || (msq <= silence_sq && msq <= local_min_50[b] * 2.0);
        if is_deep {
            if run_start.is_none() {
                run_start = Some(b);
            }
        } else if let Some(s) = run_start.take() {
            if b - s >= POS_POCKET_MIN_BINS {
                let look_lo = s.saturating_sub(POS_TAIL_LOOKBACK_BINS);
                let has_preceding_voice =
                    (look_lo..s).any(|k| energy.bin_max_msq[k] > tail_seed_sq);
                pockets.push(DeepSilencePocket {
                    start_bin: s,
                    end_bin: b,
                    has_preceding_voice,
                });
            }
        }
    }
    if let Some(s) = run_start {
        if n - s >= POS_POCKET_MIN_BINS {
            let look_lo = s.saturating_sub(POS_TAIL_LOOKBACK_BINS);
            let has_preceding_voice = (look_lo..s).any(|k| energy.bin_max_msq[k] > tail_seed_sq);
            pockets.push(DeepSilencePocket {
                start_bin: s,
                end_bin: n,
                has_preceding_voice,
            });
        }
    }
    pockets
}

#[derive(Debug, Clone, Copy)]
struct DiscardSliceStats {
    deleted_speech_frames: u32,
    speech_frac: f64,
    active_frac: f64,
    deleted_span_db: f64,
    deleted_peak50_db: f64,
}

#[derive(Debug, Clone, Copy)]
struct PositiveCutCandidate {
    t_cut: f64,
    cost: f64,
    stats: DiscardSliceStats,
    mute_before_s: f64,
    left_trunc_bins: usize,
}

fn db_to_linear_sq(db: f32) -> f64 {
    let lin = 10_f64.powf(f64::from(db) / 20.0);
    lin * lin
}

fn mean_sq_to_db(msq: f64, floor_db: f64) -> f64 {
    if msq <= 1e-15 {
        return floor_db;
    }
    (10.0 * msq.log10()).max(floor_db)
}

/// Per-dub surgical cut-point selection combining:
/// - A1: Post-refinement tightened `master_decisions`.
/// - A2: `dub_pcm` audit before accepting `InMasterSilence` when `delta > 0`.
/// - A3: O(N) prefix-sum discarded-window optimizer `[t_cut + off_a, t_cut + off_b]`
///   for `delta > 0` (protects dub-only voiceovers & eliminates mute holes over active scenes).
/// - A4: Local minimum-RMS splice placement within `±3.0 s` for `delta < 0`
///   (with `find_dub_mutual_silence` and `AtBoundary` fallbacks).
#[allow(clippy::too_many_arguments)]
fn classify_strategies_for_dub(
    map: &OffsetMap,
    segs: &[AdjSegment],
    master_decisions: &[Option<MasterSnap>],
    master_silences: &[SilenceInterval],
    dub_silences: &[SilenceInterval],
    dub_reader: &mut WavStreamReader,
    mut master_reader: Option<&mut WavStreamReader>,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Result<Vec<SpliceStrategy>> {
    if segs.len() < 2 {
        return Ok(Vec::new());
    }
    let radius = cfg.snap_radius_s as f64;
    let silence_sq = db_to_linear_sq(cfg.silence_db);
    let speech_sq = db_to_linear_sq(cfg.speech_db);
    let silence_lin = silence_sq.sqrt();
    let speech_lin = speech_sq.sqrt();

    let mut out = Vec::with_capacity(segs.len() - 1);
    for i in 0..segs.len() - 1 {
        let boundary = segs[i].master_end_s;
        let off_a = segs[i].donor_offset_s;
        let off_b = segs[i + 1].donor_offset_s;
        let delta = off_b - off_a;
        let abs_delta = delta.abs();

        if delta > 1e-6 {
            let strat = select_positive_delta_strategy(
                map,
                i,
                boundary,
                off_a,
                off_b,
                delta,
                master_decisions.get(i).and_then(|x| x.as_ref()),
                master_silences,
                dub_reader,
                master_reader.as_deref_mut(),
                cfg.master_anchor_windows.get(i).and_then(Option::as_ref),
                radius,
                crossfade_s(cfg),
                f64::from(cfg.silence_db),
                f64::from(cfg.speech_db),
                silence_sq,
                speech_sq,
                track_id,
            )?;
            out.push(strat);
            continue;
        }

        if let Some(m) = master_decisions.get(i).and_then(|x| x.as_ref()) {
            out.push(SpliceStrategy::InMasterSilence {
                snap_master_s: m.snap_master_s,
                gap_s: m.gap_s,
            });
            continue;
        }

        if delta < -1e-6 {
            if let Some(t_cut) = select_negative_delta_dub_cut(
                map,
                i,
                boundary,
                off_a,
                off_b,
                abs_delta,
                dub_reader,
                radius,
                silence_lin,
                speech_lin,
            )? {
                out.push(SpliceStrategy::InDubSilence {
                    snap_master_s: t_cut,
                    gap_s: abs_delta,
                });
                continue;
            }
            let (search_lo, search_hi) = snap_search_bounds(map, i, radius);
            if let Some(t) = find_dub_mutual_silence(
                boundary,
                off_a,
                off_b,
                dub_silences,
                search_lo,
                search_hi,
            ) {
                out.push(SpliceStrategy::InDubSilence {
                    snap_master_s: t,
                    gap_s: abs_delta,
                });
                continue;
            }
        }

        out.push(SpliceStrategy::AtBoundary {
            gap_s: if delta < 0.0 { abs_delta } else { 0.0 },
        });
    }
    Ok(out)
}

/// Positive-delta (`delta > 0`) audit (A2) and O(1)-per-candidate 5 ms prefix-sum
/// discarded-window optimizer (A3) on `dub_pcm`.
///
/// Evaluates `[d_start, d_end] = [t_cut + off_a, t_cut + off_b]` across the guarded
/// `[boundary - snap_radius_s, boundary + snap_radius_s]` range at 5 ms resolution:
/// - Counts 5 ms speech frames (`> speech_db`) and 50 ms peak energy strictly inside
///   `[d_start, d_end]` (O(1) via prefix sum + RMQ) so speech is never clipped.
/// - Evaluates seam energy only inside the real crossfade zone (`max(crossfade_s, 10 ms)`)
///   so tight smash-cut silence pockets are never poisoned by neighbouring syllables or attacks.
/// - Applies a continuous progressive dB distance penalty so a distant silence (5–8 s away)
///   can never beat a real transition with a light musical tail.
#[allow(clippy::too_many_arguments)]
fn select_positive_delta_strategy(
    map: &OffsetMap,
    boundary_idx: usize,
    boundary: f64,
    off_a: f64,
    off_b: f64,
    delta: f64,
    master_snap: Option<&MasterSnap>,
    master_silences: &[SilenceInterval],
    dub_reader: &mut WavStreamReader,
    master_reader: Option<&mut WavStreamReader>,
    master_window: Option<&MasterAnchorWindow>,
    radius: f64,
    xfade_s: f64,
    silence_db: f64,
    speech_db: f64,
    silence_sq: f64,
    speech_sq: f64,
    track_id: u32,
) -> Result<SpliceStrategy> {
    let (guard_lo, guard_hi) = snap_search_bounds(map, boundary_idx, radius);
    let donor_dur_s = dub_reader.duration_s();
    // Never treat pre-SOF (< 0) or post-EOF (> donor_dur_s) zero-padding as real dub silence.
    let donor_valid_lo = -off_a;
    let donor_valid_hi = donor_dur_s - off_b;
    let mut cand_lo = guard_lo.max(OPENING_SILENCE_EPS_S);
    let mut cand_hi = guard_hi;
    if donor_valid_lo <= donor_valid_hi {
        cand_lo = cand_lo.max(donor_valid_lo);
        cand_hi = cand_hi.min(donor_valid_hi);
    }
    let (cand_lo, cand_hi) = if cand_lo <= cand_hi {
        (cand_lo, cand_hi)
    } else {
        let clamped = boundary.max(OPENING_SILENCE_EPS_S);
        (clamped, clamped)
    };

    // Cover both the candidate grid and `master_snap` (if any) plus real crossfade seam margins.
    let mut scan_lo_m = cand_lo;
    let mut scan_hi_m = cand_hi;
    if let Some(ms) = master_snap {
        scan_lo_m = scan_lo_m.min(ms.snap_master_s);
        scan_hi_m = scan_hi_m.max(ms.snap_master_s);
    }

    let half_cf = xfade_s.max(POS_MIN_SEAM_WINDOW_S) * 0.5;
    let dub_lo_s = scan_lo_m + off_a - half_cf - 0.05;
    let dub_hi_s = scan_hi_m + off_b + half_cf + 0.05;
    let dub_energy = LocalEnergyPrefix::from_reader_aligned(dub_reader, dub_lo_s, dub_hi_s)?;
    let slice_index = PositiveSliceIndex::build(&dub_energy, speech_sq, silence_sq);
    let deep_pockets =
        detect_deep_silence_pockets(&dub_energy, silence_db, speech_db, silence_sq);

    let master_activity = match (master_reader, master_window) {
        (Some(mr), _) => MasterActivity::Prefix {
            energy: LocalEnergyPrefix::from_reader(mr, scan_lo_m - 0.05, scan_hi_m + 0.05)?,
            silence_sq,
        },
        (None, Some(win)) => MasterActivity::Prefix {
            energy: LocalEnergyPrefix::from_mono_window(win, scan_lo_m - 0.05, scan_hi_m + 0.05),
            silence_sq,
        },
        (None, None) => MasterActivity::Silences(master_silences),
    };

    // Track contiguous mute-over-active duration immediately preceding each 5 ms step:
    // consecutive intervals `[t, t + 5ms]` right before `t_cut` where `dub_pcm` (at `t + off_a`)
    // already dropped into commercial silence while `master` is active. Using contiguous run
    // length prevents unrelated pauses earlier in Scene A from polluting the transition score.
    let num_steps = ((cand_hi - cand_lo) / POS_CANDIDATE_STEP_S).floor().max(0.0) as usize;
    let mut mute_run = vec![0.0_f64; num_steps + 1];
    for k in 0..num_steps {
        let t0 = cand_lo + k as f64 * POS_CANDIDATE_STEP_S;
        let t1 = (t0 + POS_CANDIDATE_STEP_S).min(cand_hi);
        let dub_silent = dub_energy.max_channel_mean_sq_rounded(t0 + off_a, t1 + off_a) < silence_sq;
        let master_active = master_activity.is_active(t0, t1);
        mute_run[k + 1] = if dub_silent && master_active {
            mute_run[k] + (t1 - t0)
        } else {
            0.0
        };
    }

    let mute_before_at = |t: f64| -> f64 {
        if t <= cand_lo || num_steps == 0 {
            return 0.0;
        }
        let step_f = ((t - cand_lo) / POS_CANDIDATE_STEP_S).clamp(0.0, num_steps as f64);
        let idx = (step_f.round() as usize).min(num_steps);
        mute_run[idx]
    };

    let trans_lo = boundary - delta;
    let evaluate = |t_cut: f64| -> PositiveCutCandidate {
        let d0 = t_cut + off_a;
        let d1 = t_cut + off_b;
        let stats = slice_index.eval(&dub_energy, d0, d1);
        let seam0_msq = dub_energy.max_channel_mean_sq_rounded(d0 - half_cf, d0 + half_cf);
        let seam1_msq = dub_energy.max_channel_mean_sq_rounded(d1 - half_cf, d1 + half_cf);
        let seam0_db = mean_sq_to_db(seam0_msq, POS_SCORE_DB_FLOOR);
        let seam1_db = mean_sq_to_db(seam1_msq, POS_SCORE_DB_FLOOR);
        // Asymmetric dB seam weighting: prioritize a clean silence edge at `d_start`
        // (never clipping a final syllable) over the post-cut onset at `d_end`.
        let seam_db = 0.65 * seam0_db + 0.35 * seam1_db;
        let mute_before_s = mute_before_at(t_cut);

        let (left_trunc_bins, right_spill_frac) = if dub_energy.num_bins > 0 {
            let b0 = dub_energy
                .bin_round(d0)
                .min(dub_energy.num_bins.saturating_sub(1));
            let mut b1 = dub_energy.bin_round(d1);
            if b1 <= b0 {
                b1 = (b0 + 1).min(dub_energy.num_bins);
            }
            let total_bins = (b1 - b0).max(1);

            // Detect left-edge truncation of active speech or its continuous decay tail
            // (`-35..-45 dBFS`) immediately preceding a deep-silence pocket.
            let mut trunc = 0usize;
            for p in &deep_pockets {
                if p.has_preceding_voice && b0 < p.start_bin && p.start_bin < b1 {
                    trunc = p.start_bin - b0;
                    break;
                }
            }

            // When `d_start` lands cleanly inside a genuine silence pocket that covers at
            // least half of `delta_s` (`pocket_width < delta_s`), the remaining bins past
            // `p.end_bin` at `d_end` absorb post-cut scene onset rather than clipping speech.
            let mut spill_frac = None;
            if trunc == 0 {
                for p in &deep_pockets {
                    if p.start_bin <= b0 && b0 < p.end_bin && p.end_bin < b1 {
                        let covered = p.end_bin - b0;
                        if covered * 2 >= total_bins {
                            spill_frac = Some((b1 - p.end_bin) as f64 / total_bins as f64);
                        }
                        break;
                    }
                }
            }

            (trunc, spill_frac)
        } else {
            (0, None)
        };

        let out_dist = if t_cut < trans_lo {
            trans_lo - t_cut
        } else if t_cut > boundary {
            t_cut - boundary
        } else {
            0.0
        };

        // Joint continuous dB cost (true 1x dB audio scale + asymmetric speech-tail guard +
        // progressive distance penalty):
        // - Convex audio blend (weights sum to 1.0) keeps audio energy and distance
        //   penalty directly comparable in dB.
        // - Truncating the end of a spoken phrase or its `-35..-45 dBFS` decay tail right
        //   before a silent pocket incurs a heavy asymmetric penalty so `d_start` always
        //   lands after the final syllable finishes, even if `pocket_width < delta_s` and
        //   `d_end` must absorb the first milliseconds of the next scene's attack.
        // - Any other deleted 5 ms speech frame inside `[d0, d1]` incurs a heavy step + linear
        //   penalty so 0-speech-frame cuts within ~0.5–3 s always win over clipping words.
        // - Progressive distance penalty (`4.5*d + 0.45*d^2` dB) adds ~2.5 dB at 0.55 s
        //   (smash cut), ~5 dB at 1.0 s (voiceover), but ~34–60 dB at 5–8 s, mathematically
        //   blocking distant scene pauses from beating a nearby light musical tail.
        let audio_db =
            0.55 * stats.deleted_span_db + 0.25 * stats.deleted_peak50_db + 0.20 * seam_db;
        let speech_penalty_db = if let Some(sf) = right_spill_frac {
            12.0 * sf
        } else if stats.deleted_speech_frames > 0 {
            25.0 + 35.0 * stats.speech_frac
        } else {
            0.0
        };
        let left_trunc_penalty_db = if left_trunc_bins > 0 {
            let total_bins = (delta / dub_energy.bin_s).round().max(1.0);
            70.0 + 50.0 * (left_trunc_bins as f64 / total_bins).min(1.0)
        } else {
            0.0
        };
        // Penalize abrupt seam level jumps (`|seam1_db - seam0_db|`) and ascending ramps
        // when the splice does not sit in deep silence (`max(seam0_db, seam1_db) > -50 dBFS`),
        // preventing pasting a quiet scene-entry tail directly into louder audio `delta` ahead.
        let seam_max_db = seam0_db.max(seam1_db);
        let seam_step_penalty_db = if seam_max_db > POS_SEAM_STEP_ACTIVE_DB {
            let step_excess = ((seam1_db - seam0_db).abs() - 3.0).max(0.0);
            let ramp_excess = (seam1_db - seam0_db - 3.0).max(0.0);
            let raw_pen = 0.60 * step_excess + 0.30 * ramp_excess;
            if right_spill_frac.is_some() {
                // When a deep silence pocket after a decaying syllable is narrower than
                // `delta`, `d_end` must absorb the next scene's onset; keep a mild tiebreaker
                // without overriding the syllable-tail guard.
                raw_pen * 0.25
            } else {
                raw_pen
            }
        } else {
            0.0
        };
        let distance_penalty_db =
            4.5 * out_dist + 0.45 * out_dist * out_dist + 0.15 * (t_cut - boundary).abs();

        let cost = audio_db
            + speech_penalty_db
            + left_trunc_penalty_db
            + seam_step_penalty_db
            + distance_penalty_db
            + 6.0 * mute_before_s;

        PositiveCutCandidate {
            t_cut,
            cost,
            stats,
            mute_before_s,
            left_trunc_bins,
        }
    };

    // Sweep aligned 5 ms grid across `[cand_lo, cand_hi]`, plus exact endpoints and anchors.
    let mut best = evaluate(cand_lo);
    let first_grid = (cand_lo / POS_CANDIDATE_STEP_S).ceil() as i64;
    let last_grid = (cand_hi / POS_CANDIDATE_STEP_S).floor() as i64;
    for g in first_grid..=last_grid {
        let t_cut = g as f64 * POS_CANDIDATE_STEP_S;
        if t_cut > cand_lo && t_cut < cand_hi {
            let cand = evaluate(t_cut);
            if cand.cost < best.cost {
                best = cand;
            }
        }
    }
    for special in [cand_hi, trans_lo, boundary] {
        if special >= cand_lo && special <= cand_hi {
            let cand = evaluate(special);
            if cand.cost < best.cost {
                best = cand;
            }
        }
    }

    tracing::debug!(
        track = track_id,
        boundary = boundary_idx,
        boundary_master_s = format!("{:.3}", boundary),
        search_lo_s = format!("{:.3}", cand_lo),
        search_hi_s = format!("{:.3}", cand_hi),
        best_cut_s = format!("{:.3}", best.t_cut),
        cost_db = format!("{:.2}", best.cost),
        deleted_speech_frames = best.stats.deleted_speech_frames,
        left_trunc_bins = best.left_trunc_bins,
        deleted_span_db = format!("{:.1}", best.stats.deleted_span_db),
        deleted_peak50_db = format!("{:.1}", best.stats.deleted_peak50_db),
        pockets = deep_pockets.len(),
        "positive-delta dub cut search"
    );

    // A2: Audit master_snap on `dub_pcm` before accepting it.
    // Reject any master silence whose discarded donor window `[d_start, d_end]` cuts active
    // speech (`deleted_speech_frames > 0`, `deleted_peak50_db > speech_db`, or final-syllable
    // decay tail `left_trunc_bins > 0`), leaves a mute hole over active master audio, or cuts
    // active audio when a silent donor pocket exists within `±2.5 s`.
    if let Some(ms) = master_snap {
        let t_ms = ms.snap_master_s;
        let ms_cand = evaluate(t_ms);
        let cuts_speech = ms_cand.stats.deleted_speech_frames > 0
            || ms_cand.stats.deleted_peak50_db > speech_db
            || ms_cand.left_trunc_bins > 0;
        let leaves_mute_hole = ms_cand.mute_before_s > best.mute_before_s + 0.15
            && best.stats.deleted_speech_frames == 0;
        let cuts_active_while_clean_dub_exists = ms_cand.stats.active_frac > 0.05
            && best.stats.active_frac == 0.0
            && (best.t_cut - t_ms).abs() <= MASTER_SNAP_FWD_MARGIN_S
            && best.mute_before_s <= ms_cand.mute_before_s + 0.10;

        if !cuts_speech && !leaves_mute_hole && !cuts_active_while_clean_dub_exists {
            return Ok(SpliceStrategy::InMasterSilence {
                snap_master_s: t_ms,
                gap_s: 0.0,
            });
        }
        tracing::info!(
            track = track_id,
            boundary = boundary_idx,
            master_snap_s = format!("{:.3}", t_ms),
            chosen_dub_s = format!("{:.3}", best.t_cut),
            ms_speech_frames = ms_cand.stats.deleted_speech_frames,
            ms_left_trunc_bins = ms_cand.left_trunc_bins,
            ms_peak50_db = format!("{:.1}", ms_cand.stats.deleted_peak50_db),
            ms_mute_before_s = format!("{:.2}", ms_cand.mute_before_s),
            best_mute_before_s = format!("{:.2}", best.mute_before_s),
            "rejected master-silence snap after dub_pcm audit — using optimal dub cut"
        );
    }

    let boundary_cand = evaluate(boundary.clamp(cand_lo, cand_hi));
    // Only move away from the refined boundary when `best` actually finds a
    // non-speech / lower-speech window in `dub_pcm` (never drift across continuous
    // full-speech audio solely for minor RMS ripples).
    if best.stats.speech_frac < 1.0
        && (best.stats.deleted_speech_frames < boundary_cand.stats.deleted_speech_frames
            || best.stats.active_frac < 1.0
            || best.cost + 1e-6 < boundary_cand.cost)
    {
        Ok(SpliceStrategy::InDubSilence {
            snap_master_s: best.t_cut,
            gap_s: 0.0,
        })
    } else {
        Ok(SpliceStrategy::AtBoundary { gap_s: 0.0 })
    }
}

/// Negative-delta (`delta < 0`) local minimum-RMS splice placement (A4) inside
/// `[boundary - 3.0, boundary + 3.0]` clamped by `snap_search_bounds`.
/// Picks the quietest donor point `d_splice = t_cut + (off_a + off_b) / 2` (and
/// `d_next = t_cut + off_b`) so gap-fill / room-tone never splits a word in half.
#[allow(clippy::too_many_arguments)]
fn select_negative_delta_dub_cut(
    map: &OffsetMap,
    boundary_idx: usize,
    boundary: f64,
    off_a: f64,
    off_b: f64,
    gap_s: f64,
    dub_reader: &mut WavStreamReader,
    radius: f64,
    silence_lin: f64,
    speech_lin: f64,
) -> Result<Option<f64>> {
    let (guard_lo, guard_hi) = snap_search_bounds(map, boundary_idx, radius);
    let donor_dur_s = dub_reader.duration_s();
    let max_span = radius.min(DUB_NEG_RADIUS_S);
    let min_safe_t = OPENING_SILENCE_EPS_S + gap_s * 0.5;
    let mid_off = (off_a + off_b) * 0.5;
    let mut cand_lo = guard_lo.max(boundary - max_span).max(min_safe_t);
    let mut cand_hi = guard_hi.min(boundary + max_span);
    let donor_valid_lo = -off_b.min(mid_off);
    let donor_valid_hi = donor_dur_s - off_a.max(mid_off);
    if donor_valid_lo <= donor_valid_hi {
        cand_lo = cand_lo.max(donor_valid_lo);
        cand_hi = cand_hi.min(donor_valid_hi);
    }
    if cand_lo > cand_hi {
        return Ok(None);
    }
    let dub_lo_s = (cand_lo + off_b.min(mid_off)) - 0.05;
    let dub_hi_s = (cand_hi + off_a.max(mid_off)) + 0.05;
    let dub_energy = LocalEnergyPrefix::from_reader(dub_reader, dub_lo_s, dub_hi_s)?;

    let eval_neg = |t_cut: f64| -> (f64, f64, f64) {
        let d_splice = t_cut + mid_off;
        let d_next = t_cut + off_b;
        let rms_splice = dub_energy.max_channel_rms(d_splice - 0.030, d_splice + 0.030);
        let rms_next = dub_energy.max_channel_rms(d_next - EDGE_SMOOTH_HALF_S, d_next + EDGE_SMOOTH_HALF_S);
        let local_rms = rms_splice + 0.35 * rms_next;
        let score = local_rms + 0.002 * (t_cut - boundary).abs();
        (score, rms_splice, local_rms)
    };

    let num_steps = ((cand_hi - cand_lo) / CANDIDATE_STEP_S).floor().max(0.0) as usize;
    let mut best_t = cand_lo;
    let (mut best_score, mut best_rms_splice, mut best_local_rms) = eval_neg(cand_lo);
    for k in 1..=num_steps {
        let t_cut = (cand_lo + k as f64 * CANDIDATE_STEP_S).min(cand_hi);
        let (score, rms_splice, local_rms) = eval_neg(t_cut);
        if score < best_score {
            best_t = t_cut;
            best_score = score;
            best_rms_splice = rms_splice;
            best_local_rms = local_rms;
        }
    }
    if boundary >= cand_lo && boundary <= cand_hi {
        let (score, rms_splice, local_rms) = eval_neg(boundary);
        if score < best_score {
            best_t = boundary;
            best_rms_splice = rms_splice;
            best_local_rms = local_rms;
        }
    }

    let (_, _, boundary_local_rms) = eval_neg(boundary.clamp(cand_lo, cand_hi));
    if best_rms_splice < silence_lin
        || (best_rms_splice < speech_lin && best_local_rms < boundary_local_rms * 0.75)
    {
        Ok(Some(best_t))
    } else {
        Ok(None)
    }
}

/// Mutual-silence search on the donor dub itself: find a master time `t'` inside
/// `[search_lo, search_hi]` (enforcing `--snap-radius-s`, anchor safety locks,
/// and non-zero floor) such that *both* donor reads (`t' + off_a` and `t' + off_b`)
/// sit inside detected dub silence intervals, never snapping into file-opening silence.
fn find_dub_mutual_silence(
    boundary: f64,
    off_a: f64,
    off_b: f64,
    silences: &[SilenceInterval],
    search_lo: f64,
    search_hi: f64,
) -> Option<f64> {
    let delta = off_b - off_a;
    let gap_s = if delta < 0.0 { delta.abs() } else { 0.0 };
    let s_a_iter = silences.iter().filter(|s| {
        let (ss, se) = (s.start_s as f64, s.end_s as f64);
        let m_start = ss - off_a;
        !(ss <= OPENING_SILENCE_EPS_S && m_start <= OPENING_SILENCE_EPS_S)
            && se >= search_lo + off_a
            && ss <= search_hi + off_a
    });
    let s_b_set: Vec<&SilenceInterval> = silences
        .iter()
        .filter(|s| {
            let (ss, se) = (s.start_s as f64, s.end_s as f64);
            let m_start = ss - off_b;
            !(ss <= OPENING_SILENCE_EPS_S && m_start <= OPENING_SILENCE_EPS_S)
                && se >= search_lo + off_b
                && ss <= search_hi + off_b
        })
        .collect();

    let mut best: Option<(f64, f64)> = None;
    for s_a in s_a_iter {
        let m_a_lo = s_a.start_s as f64 - off_a;
        let m_a_hi = s_a.end_s as f64 - off_a;
        for s_b in &s_b_set {
            let m_b_lo = s_b.start_s as f64 - off_b;
            let m_b_hi = s_b.end_s as f64 - off_b;
            let lo = m_a_lo.max(m_b_lo).max(search_lo);
            let hi = m_a_hi.min(m_b_hi).min(search_hi);
            if lo > hi {
                continue;
            }
            let t_prime = boundary.clamp(lo, hi);
            if t_prime <= OPENING_SILENCE_EPS_S {
                continue;
            }
            if gap_s > 0.0 && t_prime - gap_s * 0.5 <= OPENING_SILENCE_EPS_S {
                continue;
            }
            let dev = (t_prime - boundary).abs();
            if best.map_or(true, |(d, _)| dev < d) {
                best = Some((dev, t_prime));
            }
        }
    }
    best.map(|(_, t)| t)
}

/// Per-interior-boundary adaptive crossfade configuration.
#[derive(Debug, Clone, Copy)]
struct BoundaryFade {
    xfade_s: f64,
    use_hann: bool,
    left_overlap_s: f64,
    right_overlap_s: f64,
}

impl BoundaryFade {
    fn symmetric_sin(xfade_s: f64) -> Self {
        Self {
            xfade_s,
            use_hann: false,
            left_overlap_s: xfade_s * 0.5,
            right_overlap_s: xfade_s * 0.5,
        }
    }
}

/// Measure local maximum per-channel RMS (dBFS) over `[lo_s, hi_s]`
/// from `reader` using a tiny single-window read (~10–20 ms).
fn measure_window_db(reader: &mut WavStreamReader, lo_s: f64, hi_s: f64) -> Result<f64> {
    let sr = reader.sample_rate().max(1) as f64;
    let lo_f = (lo_s * sr).floor() as i64;
    let hi_f = (hi_s * sr).ceil() as i64;
    let frames = (hi_f - lo_f).max(1) as usize;
    measure_window_db_frames(reader, lo_f, frames)
}

/// Measure local maximum per-channel RMS (dBFS) over exact `[start_frame .. start_frame + frames)`
/// from `reader`. Shared with the `DonorDubPipe` onset check for bit-identical threshold decisions.
fn measure_window_db_frames(
    reader: &mut WavStreamReader,
    start_frame: i64,
    frames: usize,
) -> Result<f64> {
    let ch = reader.channels().max(1);
    let frames = frames.max(1);
    let mut buf = Vec::new();
    reader.read_frames_into(start_frame, frames, &mut buf)?;
    let mut max_msq = 0.0_f64;
    for c in 0..ch {
        let mut sum_sq = 0.0_f64;
        for f in 0..frames {
            let s = buf[f * ch + c] as f64;
            sum_sq += s * s;
        }
        let msq = sum_sq / frames as f64;
        if msq > max_msq {
            max_msq = msq;
        }
    }
    Ok(mean_sq_to_db(max_msq, POS_SCORE_DB_FLOOR))
}

/// Measure local maximum per-channel RMS (dBFS) directly from raw interleaved PCM bytes
/// (`got_frames` present in `raw`, zero-padded conceptually up to `window_frames`), matching
/// [`measure_window_db_frames`] bit-for-bit.
fn compute_raw_window_db(
    raw: &[u8],
    got_frames: usize,
    window_frames: usize,
    channels: usize,
    pcm_format: DubPcmFormat,
) -> f64 {
    let ch = channels.max(1);
    let denom = window_frames.max(1) as f64;
    let used_frames = got_frames.min(window_frames);
    let sample_bytes = pcm_format.bytes_per_sample();
    let frame_bytes = ch * sample_bytes;
    let mut max_msq = 0.0_f64;

    for c in 0..ch {
        let mut sum_sq = 0.0_f64;
        for f in 0..used_frames {
            let off = f * frame_bytes + c * sample_bytes;
            let s = match pcm_format {
                DubPcmFormat::S16Le => {
                    (i16::from_le_bytes([raw[off], raw[off + 1]]) as f32 * S16_TO_F32_SCALE) as f64
                }
                DubPcmFormat::F32Le => {
                    f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as f64
                }
            };
            sum_sq += s * s;
        }
        let msq = sum_sq / denom;
        if msq > max_msq {
            max_msq = msq;
        }
    }
    mean_sq_to_db(max_msq, POS_SCORE_DB_FLOOR)
}

/// Compute per-boundary adaptive crossfade parameters:
/// - Clean silent cuts (where Segment A has already dropped into deep silence at
///   `[d0, d0 + probe]` and Segment B is still in deep silence at `[d1 - probe, d1]`,
///   both `<= -48 dBFS`) and all silence-gap cuts (`gap_s > 0`, i.e., `delta < 0`) keep
///   the exact configured `crossfade_ms` (`10 ms`) and equal-power `sin` fade.
/// - Non-silent hard cuts (`gap_s == 0` and `max(seam0_db, seam1_db) > -48 dBFS`) widen
///   automatically to `max(crossfade_ms, 35 ms)` with a complementary Hann/cosine curve
///   (`g_out + g_in == 1.0`, zero DC/amplitude step, C¹ edges) to eliminate clicks and
///   abrupt level jumps. When only one side is non-silent, the extra width extends into
///   the silent side so adjacent speech tails or attacks are never invaded.
fn compute_boundary_fades(
    segs: &[AdjSegment],
    strategies: &[SpliceStrategy],
    reader: &mut WavStreamReader,
    base_xfade_s: f64,
    cfg: &SpliceConfig,
) -> Result<Vec<BoundaryFade>> {
    if segs.len() < 2 {
        return Ok(Vec::new());
    }
    let adaptive_s = (clamp_crossfade_ms(cfg).max(ADAPTIVE_MIN_CROSSFADE_MS) as f64) * 0.001;
    let probe_s = base_xfade_s.max(POS_MIN_SEAM_WINDOW_S);
    let mut out = Vec::with_capacity(segs.len() - 1);

    for i in 0..segs.len() - 1 {
        let (snap, gap) = match strategies[i] {
            SpliceStrategy::InMasterSilence {
                snap_master_s,
                gap_s,
            }
            | SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => (snap_master_s, gap_s),
            SpliceStrategy::AtBoundary { gap_s } => (segs[i].master_end_s, gap_s),
        };
        if gap > 0.0 {
            out.push(BoundaryFade::symmetric_sin(base_xfade_s));
            continue;
        }
        let d0 = snap + segs[i].donor_offset_s;
        let d1 = snap + segs[i + 1].donor_offset_s;
        // Measure the exact audio being cut on each side:
        // - `seam0_db`: `[d0, d0 + probe_s]` (the outgoing tail of Segment A being faded out).
        // - `seam1_db`: `[d1 - probe_s, d1]` (the incoming pre-edge of Segment B being faded in).
        // A clean cut inside a tight silence pocket (even 1–5 ms after a word ends or before
        // an attack starts) reads <= -48 dBFS on both probes and keeps `crossfade_ms` intact.
        let seam0_db = measure_window_db(reader, d0, d0 + probe_s)?;
        let seam1_db = measure_window_db(reader, d1 - probe_s, d1)?;
        let seam_max_db = seam0_db.max(seam1_db);

        if seam_max_db > ADAPTIVE_NON_SILENT_SEAM_DB {
            let seg_a_dur = (snap - segs[i].master_start_s).max(0.0);
            let seg_b_dur = (segs[i + 1].master_end_s - snap).max(0.0);
            let max_safe = (seg_a_dur.min(seg_b_dur) * 0.25).max(base_xfade_s);
            let eff_s = adaptive_s.min(max_safe).max(base_xfade_s);
            let (left_overlap_s, right_overlap_s) = if seam0_db <= ADAPTIVE_NON_SILENT_SEAM_DB {
                // Left edge is already deep silence; extend the wider Hann fade forward
                // so a preceding syllable decay tail is never touched.
                let left = (base_xfade_s * 0.5).min(eff_s * 0.5);
                (left, eff_s - left)
            } else if seam1_db <= ADAPTIVE_NON_SILENT_SEAM_DB {
                // Right edge is already deep silence; extend backward into Segment A.
                let right = (base_xfade_s * 0.5).min(eff_s * 0.5);
                (eff_s - right, right)
            } else {
                (eff_s * 0.5, eff_s * 0.5)
            };
            tracing::debug!(
                boundary = i,
                snap_s = format!("{:.3}", snap),
                seam0_db = format!("{:.1}", seam0_db),
                seam1_db = format!("{:.1}", seam1_db),
                eff_xfade_ms = format!("{:.1}", eff_s * 1000.0),
                "non-silent splice — widening adaptive Hann crossfade"
            );
            out.push(BoundaryFade {
                xfade_s: eff_s,
                use_hann: true,
                left_overlap_s,
                right_overlap_s,
            });
        } else {
            out.push(BoundaryFade::symmetric_sin(base_xfade_s));
        }
    }
    Ok(out)
}

/// Bake the per-strategy splice geometry into the segment endpoints.
///
/// After this, each segment's `[master_start_s, master_end_s]` is the exact range
/// that the renderer fills with donor audio at constant offset.
///
/// **Crossfade overlap for `gap_s == 0`:** when adjacent segments would otherwise
/// touch at a single frame (HardCut), expand each side by `xfade_s / 2` so the two
/// renders overlap by `xfade_s`. The renderer's fade-out and fade-in then form a
/// true equal-power overlap-add (sum gain ≈ 1) instead of meeting at zero (which
/// produced a 1-frame near-silent dip — audible as a click on loud splices).
#[cfg_attr(not(test), allow(dead_code))]
fn apply_segment_geometry(segs: &mut [AdjSegment], strategies: &[SpliceStrategy], xfade_s: f64) {
    apply_segment_geometry_with_fades(segs, strategies, &[], xfade_s);
}

fn apply_segment_geometry_with_fades(
    segs: &mut [AdjSegment],
    strategies: &[SpliceStrategy],
    boundary_fades: &[BoundaryFade],
    xfade_s: f64,
) {
    if segs.len() < 2 {
        return;
    }
    for i in 0..segs.len() - 1 {
        let strat = strategies[i];
        let (snap, gap) = match strat {
            SpliceStrategy::InMasterSilence {
                snap_master_s,
                gap_s,
            }
            | SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => (snap_master_s, gap_s),
            SpliceStrategy::AtBoundary { gap_s } => (segs[i].master_end_s, gap_s),
        };
        let bf = boundary_fades
            .get(i)
            .copied()
            .unwrap_or_else(|| BoundaryFade::symmetric_sin(xfade_s));
        // For hard cuts (gap_s == 0) make the two segments overlap by `bf.xfade_s` so the
        // crossfade produces seamless summing instead of two ramps meeting at zero.
        // For real gaps (gap_s > 0) the silence between them already separates the
        // fades — overlap is impossible and unnecessary there.
        let (left_ov, right_ov) = if gap <= 0.0 {
            (bf.left_overlap_s, bf.right_overlap_s)
        } else {
            (0.0, 0.0)
        };
        let half = gap * 0.5;
        let new_end = (snap - half + right_ov).max(segs[i].master_start_s);
        let new_start = (snap + half - left_ov).min(segs[i + 1].master_end_s);
        if new_end > new_start && gap > 0.0 {
            tracing::warn!(
                boundary = i,
                snap_s = format!("{:.3}", snap),
                gap_s = format!("{:.3}", gap),
                "splice geometry collapses adjacent segments — clamping"
            );
        }
        // For gap > 0 we still want new_end <= new_start; for gap = 0 with overlap
        // the relationship inverts (new_end > new_start) and that's intentional.
        if gap > 0.0 {
            segs[i].master_end_s = new_end.min(new_start);
            segs[i + 1].master_start_s = new_start.max(new_end);
        } else {
            segs[i].master_end_s = new_end;
            segs[i + 1].master_start_s = new_start;
        }
    }
}

/// Precomputed integer-frame segment span used inside the streaming render loop.
#[derive(Debug, Clone, Copy)]
struct SegFrames {
    m_start: i64,
    m_end: i64,
    donor_start: i64,
    seg_len: usize,
    fade_in_frames: usize,
    fade_out_frames: usize,
    fade_in_hann: bool,
    fade_out_hann: bool,
}

/// Lightweight geometry description of one candidate `--smooth-gaps` boundary.
/// Holds zero sample buffers until the streaming cursor approaches `zone_start_frame`.
struct GapDescriptor {
    boundary_idx: usize,
    gap_start_s: f64,
    gap_end_s: f64,
    gap_s: f64,
    pre_donor_lo: usize,
    pre_donor_hi: usize,
    post_donor_lo: usize,
    post_donor_hi: usize,
    src_pre_s: f64,
    src_post_s: f64,
    zone_start_frame: i64,
    zone_n: usize,
    prepared: bool,
}

/// Materialised `--smooth-gaps` patch for a single active gap window. Kept in RAM
/// only while the streaming output cursor overlaps `[zone_start_frame, zone_start_frame + zone_n)`.
struct GapPatch {
    boundary_idx: usize,
    zone_start_frame: i64,
    zone_n: usize,
    left_edge: usize,
    right_edge: usize,
    mix: Vec<f32>,
}

impl GapPatch {
    fn zone_end_frame(&self) -> i64 {
        self.zone_start_frame + self.zone_n as i64
    }

    /// Apply this patch to the rendered block `[block_start, block_end)` using
    /// replace-then-crossfade-at-edges semantics identical to the in-memory pass.
    fn apply_to_block(
        &self,
        block_start: i64,
        block_end: i64,
        channels: usize,
        block_out: &mut [f32],
    ) {
        let zone_start = self.zone_start_frame;
        let zone_end = self.zone_end_frame();
        let ov_lo = block_start.max(zone_start);
        let ov_hi = block_end.min(zone_end);
        if ov_hi <= ov_lo {
            return;
        }

        for dst_frame in ov_lo..ov_hi {
            let f = (dst_frame - zone_start) as usize;
            let local = (dst_frame - block_start) as usize;
            if self.left_edge > 0 && f < self.left_edge {
                let t = (f as f32 + 0.5) / self.left_edge as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                let sin_g = (t * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    let existing = block_out[local * channels + c];
                    let new_v = self.mix[f * channels + c];
                    block_out[local * channels + c] = existing * cos_g + new_v * sin_g;
                }
            } else if self.right_edge > 0 && f >= self.zone_n - self.right_edge {
                // s = 0 at start of right-edge window, right_edge-1 at last frame.
                // mix fades 1 → 0, existing (segs[i+1]) fades 0 → 1.
                let s = f - (self.zone_n - self.right_edge);
                let t = (s as f32 + 0.5) / self.right_edge as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                let sin_g = (t * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    let existing = block_out[local * channels + c];
                    let new_v = self.mix[f * channels + c];
                    block_out[local * channels + c] = new_v * cos_g + existing * sin_g;
                }
            } else {
                for c in 0..channels {
                    block_out[local * channels + c] = self.mix[f * channels + c];
                }
            }
        }
    }
}

/// Stream-render the dub onto the master timeline in fixed blocks, lazily computing
/// and discarding `--smooth-gaps` patches as the write cursor crosses each gap.
///
/// Produces output mathematically identical to rendering the entire timeline into a
/// `Vec<f32>` and running a second `fill_gaps` pass, while keeping only the active
/// render block (`STREAM_BLOCK_FRAMES`) and any active gap-fill window in RAM.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn render_and_fill_streaming(
    reader: &mut WavStreamReader,
    out_path: &Path,
    segments: &[AdjSegment],
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<f64> {
    render_and_fill_streaming_with_fades(
        reader,
        out_path,
        segments,
        &[],
        master_duration_s,
        valid_start_s,
        valid_end_s,
        xfade_s,
        cfg,
        workspace,
        track_id,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_and_fill_streaming_with_fades(
    reader: &mut WavStreamReader,
    out_path: &Path,
    segments: &[AdjSegment],
    boundary_fades: &[BoundaryFade],
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<f64> {
    let sr = reader.sample_rate() as f64;
    let total_frames = (master_duration_s * sr).round().max(0.0) as u64;
    let writer = WavStreamWriter::create(out_path, reader.spec(), total_frames)?;
    render_and_fill_streaming_to_sink_with_fades(
        reader,
        writer,
        segments,
        boundary_fades,
        master_duration_s,
        valid_start_s,
        valid_end_s,
        xfade_s,
        cfg,
        workspace,
        track_id,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn render_and_fill_streaming_to_sink<S: PcmBlockSink>(
    reader: &mut WavStreamReader,
    writer: S,
    segments: &[AdjSegment],
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<f64> {
    render_and_fill_streaming_to_sink_with_fades(
        reader,
        writer,
        segments,
        &[],
        master_duration_s,
        valid_start_s,
        valid_end_s,
        xfade_s,
        cfg,
        workspace,
        track_id,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_and_fill_streaming_to_sink_with_fades<S: PcmBlockSink>(
    reader: &mut WavStreamReader,
    mut writer: S,
    segments: &[AdjSegment],
    boundary_fades: &[BoundaryFade],
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<f64> {
    let sr = reader.sample_rate() as f64;
    let channels = reader.channels();
    let total_frames = (master_duration_s * sr).round().max(0.0) as usize;
    let xfade = (xfade_s * sr).round() as usize;
    let valid_lo_frame = (valid_start_s * sr).round() as i64;
    let valid_hi_frame = if cfg.keep_tail {
        total_frames as i64
    } else {
        (valid_end_s * sr).round() as i64
    };

    let mut seg_frames: Vec<SegFrames> = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        let mut m_start = (seg.master_start_s * sr).round() as i64;
        let m_end = (seg.master_end_s * sr).round() as i64;
        if m_end <= m_start {
            continue;
        }
        let mut donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr).round() as i64;
        let mut has_negative_lead_in = false;
        if donor_start < 0 {
            // Negative lead-in (e.g. exclusive Master recap before donor t=0):
            // advance `m_start` to the exact master frame where donor frame 0 enters
            // so `[0 .. m_onset)` takes the zero-copy fast silence path cleanly.
            let shift = -donor_start;
            m_start = m_start.saturating_add(shift);
            donor_start = 0;
            has_negative_lead_in = true;
            if m_end <= m_start {
                continue;
            }
        }
        let (fade_in_frames, fade_in_hann) = if idx > 0 {
            match boundary_fades.get(idx - 1) {
                Some(bf) => ((bf.xfade_s * sr).round() as usize, bf.use_hann),
                None => (xfade, false),
            }
        } else if has_negative_lead_in || donor_start > 0 {
            // Apply a gentle anti-click Hann fade-in at the donor entry point
            // (`donor_start`: either donor t=0 after a negative lead-in or after
            // trimming an initial donor-only segment) ONLY when the donor does not
            // already start in silence (`<= -48 dBFS`); silent openings keep
            // `fade_in_frames = 0` for immediate zero-copy raw passthrough.
            let probe_frames = (0.020 * sr).ceil().max(1.0) as usize;
            let onset_db = measure_window_db_frames(reader, donor_start, probe_frames)?;
            if onset_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                (xfade, true)
            } else {
                (0, false)
            }
        } else {
            (0, false)
        };
        let (fade_out_frames, fade_out_hann) = if idx + 1 < segments.len() {
            match boundary_fades.get(idx) {
                Some(bf) => ((bf.xfade_s * sr).round() as usize, bf.use_hann),
                None => (xfade, false),
            }
        } else {
            (0, false)
        };
        seg_frames.push(SegFrames {
            m_start,
            m_end,
            donor_start,
            seg_len: (m_end - m_start) as usize,
            fade_in_frames,
            fade_out_frames,
            fade_in_hann,
            fade_out_hann,
        });
    }
    if cfg.keep_tail {
        if let Some(last) = seg_frames.last_mut() {
            let master_end_frame = total_frames as i64;
            if last.m_end < master_end_frame {
                last.m_end = master_end_frame;
                last.seg_len = (last.m_end - last.m_start) as usize;
                last.fade_out_frames = 0;
                last.fade_out_hann = false;
            }
        }
    }

    let mut recap_zone = detect_initial_master_recap_zone(
        segments,
        &seg_frames,
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        sr,
        cfg,
    );
    let skip_smooth_boundary = recap_zone.as_ref().and_then(|z| z.boundary_idx);

    let mut gap_descs = if cfg.smooth_gaps {
        build_gap_descriptors(
            segments,
            reader.frames(),
            sr,
            xfade_s,
            cfg,
            track_id,
            skip_smooth_boundary,
        )
    } else {
        Vec::new()
    };
    let mut active_patches: Vec<GapPatch> = Vec::new();

    let mut block_out: Vec<f32> = Vec::new();
    let mut donor_buf: Vec<f32> = Vec::new();
    let donor_total_frames = reader.frames_u64();

    let mut block_start_u = 0usize;
    let mut master_recap_filled_s = 0.0_f64;
    while block_start_u < total_frames {
        let block_start = block_start_u as i64;

        // On-demand streaming Master recap patch (Case A: lead-in >= 5.0 s at t=0,
        // or Case B: negative-delta recap >= 5.0 s right after a short shared opening).
        // Streams `s16le` directly in 64 KiB chunks into `writer` with exact frame count
        // and complementary 30 ms Hann crossfade(s), falling back cleanly to silence on error.
        if let Some(ref mut zone) = recap_zone {
            if !zone.handled && block_start == zone.zone_start_frame() {
                zone.handled = true;
                if let Some(ref source) = cfg.master_recap_source {
                    if let Some(filled_s) = try_stream_master_recap_zone(
                        source,
                        zone,
                        reader,
                        &mut writer,
                        &seg_frames,
                        sr,
                        channels,
                        track_id,
                    )? {
                        master_recap_filled_s += filled_s;
                        let end_f = zone.zone_end_frame();
                        active_patches.retain(|p| p.zone_end_frame() > end_f);
                        block_start_u = end_f as usize;
                        continue;
                    }
                }
            }
        }

        // Fast contiguous span paths when no `--smooth-gaps` patch is active or
        // starting at `block_start`:
        // - Pure silence span (0 overlapping valid segments): emit silent bytes
        //   directly up to the next segment or gap patch.
        // - Single continuous unity-gain segment span (outside fade-in/fade-out
        //   and within donor bounds): seek once and copy raw PCM bytes (`s16le` or
        //   `f32le`) in frame-aligned 256 KiB blocks directly into the sink
        //   (`PipeAudioEncoder` / `WavStreamWriter`) with zero `i16 -> f32 -> i16`
        //   or float mixing overhead.
        let has_patch_at_cursor = active_patches
            .iter()
            .any(|p| p.zone_start_frame <= block_start && p.zone_end_frame() > block_start)
            || gap_descs
                .iter()
                .any(|d| !d.prepared && d.zone_start_frame <= block_start);

        let mut single_fade_in_rem: Option<usize> = None;

        if !has_patch_at_cursor {
            let next_patch_start = active_patches
                .iter()
                .map(|p| p.zone_start_frame)
                .chain(
                    gap_descs
                        .iter()
                        .filter(|d| !d.prepared)
                        .map(|d| d.zone_start_frame),
                )
                .chain(
                    recap_zone
                        .as_ref()
                        .filter(|z| !z.handled)
                        .map(|z| z.zone_start_frame()),
                )
                .filter(|&z| z > block_start)
                .min();

            let mut single_seg: Option<(usize, &SegFrames)> = None;
            let mut overlap_count = 0usize;
            for (seg_idx, seg) in seg_frames.iter().enumerate() {
                let eff_lo = seg.m_start.max(valid_lo_frame);
                let eff_hi = seg.m_end.min(valid_hi_frame);
                if eff_hi <= eff_lo || block_start < eff_lo || block_start >= eff_hi {
                    continue;
                }
                overlap_count += 1;
                if overlap_count == 1 {
                    single_seg = Some((seg_idx, seg));
                } else {
                    break;
                }
            }

            if overlap_count == 0 {
                let mut silence_end = total_frames as i64;
                if let Some(z) = next_patch_start {
                    silence_end = silence_end.min(z);
                }
                for seg in &seg_frames {
                    let eff_lo = seg.m_start.max(valid_lo_frame);
                    let eff_hi = seg.m_end.min(valid_hi_frame);
                    if eff_hi > eff_lo && eff_lo > block_start {
                        silence_end = silence_end.min(eff_lo);
                    }
                }
                if silence_end > block_start {
                    let span_len = (silence_end - block_start) as usize;
                    writer.write_silence_frames(span_len)?;
                    active_patches.retain(|p| p.zone_end_frame() > silence_end);
                    block_start_u += span_len;
                    continue;
                }
            } else if overlap_count == 1 {
                let (seg_idx, seg) = single_seg.unwrap();
                let first_i = (block_start - seg.m_start) as usize;
                let in_fade_in = seg.fade_in_frames > 0 && first_i < seg.fade_in_frames;
                let fade_out_start_i =
                    if seg.fade_out_frames > 0 && seg.seg_len > seg.fade_out_frames {
                        seg.seg_len - seg.fade_out_frames
                    } else {
                        seg.seg_len
                    };
                let in_fade_out = first_i >= fade_out_start_i;
                let src_start = seg.donor_start + first_i as i64;

                if in_fade_in && !in_fade_out {
                    let fade_end = (total_frames as i64)
                        .min(valid_hi_frame)
                        .min(seg.m_end)
                        .min(seg.m_start + seg.fade_in_frames as i64);
                    if fade_end > block_start {
                        single_fade_in_rem = Some((fade_end - block_start) as usize);
                    }
                } else if !in_fade_in
                    && !in_fade_out
                    && src_start >= 0
                    && (src_start as u64) < donor_total_frames
                {
                    let mut raw_end = (total_frames as i64)
                        .min(valid_hi_frame)
                        .min(seg.m_end)
                        .min(seg.m_start + fade_out_start_i as i64);
                    let donor_avail = donor_total_frames - (src_start as u64);
                    raw_end = raw_end.min(block_start.saturating_add(donor_avail.min(i64::MAX as u64) as i64));
                    if let Some(z) = next_patch_start {
                        raw_end = raw_end.min(z);
                    }
                    for (other_idx, other) in seg_frames.iter().enumerate() {
                        if other_idx == seg_idx {
                            continue;
                        }
                        let eff_lo = other.m_start.max(valid_lo_frame);
                        let eff_hi = other.m_end.min(valid_hi_frame);
                        if eff_hi > eff_lo && eff_lo > block_start {
                            raw_end = raw_end.min(eff_lo);
                        }
                    }
                    if raw_end > block_start {
                        let span_len = (raw_end - block_start) as usize;
                        reader.copy_raw_frames_to(src_start as u64, span_len, &mut writer)?;
                        active_patches.retain(|p| p.zone_end_frame() > raw_end);
                        block_start_u += span_len;
                        continue;
                    }
                }
            }
        }

        let mut block_len = STREAM_BLOCK_FRAMES.min(total_frames - block_start_u);
        if let Some(fade_rem) = single_fade_in_rem {
            block_len = block_len.min(fade_rem);
        }
        if let Some(z_start) = recap_zone
            .as_ref()
            .filter(|z| !z.handled)
            .map(|z| z.zone_start_frame())
        {
            if z_start > block_start {
                block_len = block_len.min((z_start - block_start) as usize);
            }
        }
        let block_end = block_start + block_len as i64;

        // 1. Lazily materialise any gap-fill patch whose zone starts before `block_end`.
        //    Each patch stays in RAM only for the blocks intersecting its zone.
        for desc in &mut gap_descs {
            if !desc.prepared && desc.zone_start_frame < block_end {
                desc.prepared = true;
                if let Some(patch) =
                    prepare_gap_patch(desc, reader, xfade, cfg, workspace, track_id)?
                {
                    if patch.zone_end_frame() > block_start {
                        active_patches.push(patch);
                    }
                }
            }
        }
        if active_patches.len() > 1 {
            active_patches.sort_by_key(|p| p.boundary_idx);
        }

        // 2. General path: render all segments overlapping `[block_start, block_end)` into `block_out`.
        let block_samples = block_len * channels;
        block_out.resize(block_samples, 0.0_f32);
        block_out.fill(0.0_f32);

        for seg in &seg_frames {
            if seg.m_end <= block_start || seg.m_start >= block_end {
                continue;
            }
            let ov_lo = seg.m_start.max(block_start).max(valid_lo_frame);
            let ov_hi = seg.m_end.min(block_end).min(valid_hi_frame);
            if ov_hi <= ov_lo {
                continue;
            }

            let count = (ov_hi - ov_lo) as usize;
            let first_i = (ov_lo - seg.m_start) as usize;
            let src_start = seg.donor_start + first_i as i64;
            reader.read_frames_into(src_start, count, &mut donor_buf)?;

            let block_offset = (ov_lo - block_start) as usize;
            let has_fade_in = seg.fade_in_frames > 0 && first_i < seg.fade_in_frames;
            let has_fade_out = seg.fade_out_frames > 0
                && seg.seg_len > seg.fade_out_frames
                && first_i + count > seg.seg_len - seg.fade_out_frames;

            if !has_fade_in && !has_fade_out {
                let dst_slice =
                    &mut block_out[block_offset * channels..(block_offset + count) * channels];
                let src_slice = &donor_buf[..count * channels];
                for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    *d += s;
                }
            } else {
                for k in 0..count {
                    let i = first_i + k;
                    let mut gain = 1.0_f32;
                    if seg.fade_in_frames > 0 && i < seg.fade_in_frames {
                        let t = (i as f32 + 0.5) / seg.fade_in_frames as f32;
                        let g = if seg.fade_in_hann {
                            0.5 * (1.0 - (t * std::f32::consts::PI).cos())
                        } else {
                            (t * std::f32::consts::FRAC_PI_2).sin()
                        };
                        gain *= g;
                    }
                    if seg.fade_out_frames > 0
                        && seg.seg_len > seg.fade_out_frames
                        && i >= seg.seg_len - seg.fade_out_frames
                    {
                        let pos = seg.seg_len - 1 - i;
                        let t = (pos as f32 + 0.5) / seg.fade_out_frames as f32;
                        let g = if seg.fade_out_hann {
                            0.5 * (1.0 - (t * std::f32::consts::PI).cos())
                        } else {
                            (t * std::f32::consts::FRAC_PI_2).sin()
                        };
                        gain *= g;
                    }

                    let dst_base = (block_offset + k) * channels;
                    let src_base = k * channels;
                    for c in 0..channels {
                        block_out[dst_base + c] += donor_buf[src_base + c] * gain;
                    }
                }
            }
        }

        // 3. Overlay any active `--smooth-gaps` patches in boundary order.
        for patch in &active_patches {
            patch.apply_to_block(block_start, block_end, channels, &mut block_out);
        }
        // Drop patches that have completely passed behind the write cursor.
        active_patches.retain(|p| p.zone_end_frame() > block_end);

        // 4. Flush the block directly to the buffered WAV writer.
        writer.write_samples(&block_out)?;
        block_start_u += block_len;
    }

    writer.finalize()?;
    Ok(master_recap_filled_s)
}

/// Describes an exclusive initial Master recap zone eligible to be streamed from
/// `master_anchor_track` directly into the output sink.
#[derive(Debug, Clone, Copy)]
struct MasterRecapZone {
    gap_start_frame: i64,
    gap_end_frame: i64,
    boundary_idx: Option<usize>,
    left_cf_frames: usize,
    right_cf_frames: usize,
    left_seg_idx: Option<usize>,
    right_seg_idx: Option<usize>,
    handled: bool,
}

impl MasterRecapZone {
    fn zone_start_frame(&self) -> i64 {
        self.gap_start_frame - self.left_cf_frames as i64
    }

    fn zone_end_frame(&self) -> i64 {
        self.gap_end_frame + self.right_cf_frames as i64
    }
}

/// Strictly detect whether the timeline opens with an exclusive initial Master recap
/// eligible for streaming Master-audio replacement:
/// - **Case A (direct lead-in at `t = 0`):** `segments[0].donor_offset_s <= -5.0 s`.
/// - **Case B (short shared opening + exclusive recap):** boundary #0 has
///   `delta_s <= -5.0 s` within the opening (`boundary <= 35.0 s` or `seg[0]` ends `<= 30.0 s`).
///
/// Short black-screen pauses (`< 5.0 s`) and any mid-episode negative gap ALWAYS
/// return `None` (keeping pure silence / `--smooth-gaps`).
fn detect_initial_master_recap_zone(
    segments: &[AdjSegment],
    seg_frames: &[SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    sr: f64,
    cfg: &SpliceConfig,
) -> Option<MasterRecapZone> {
    if !cfg.fill_recap_from_master
        || cfg.master_recap_source.is_none()
        || segments.is_empty()
        || seg_frames.is_empty()
        || total_frames == 0
        || sr <= 0.0
    {
        return None;
    }

    let total_i64 = total_frames as i64;
    let base_cf = (MASTER_RECAP_XFADE_S * sr).round().max(1.0) as usize;

    // Case A: direct negative lead-in >= 5.0 s at t = 0.
    if segments[0].master_start_s <= 0.05 && segments[0].donor_offset_s <= -MASTER_RECAP_MIN_GAP_S {
        let m_onset = ((-segments[0].donor_offset_s) * sr).round() as i64;
        let gap_end = m_onset.max(valid_lo_frame).min(total_i64);
        let gap_s = gap_end as f64 / sr;
        if gap_s >= MASTER_RECAP_MIN_GAP_S && gap_end > 0 {
            let right_avail = (seg_frames[0].m_end.min(valid_hi_frame) - gap_end).max(0) as usize;
            let right_cf = if right_avail > 0 && seg_frames[0].m_start <= gap_end {
                base_cf
                    .max(seg_frames[0].fade_in_frames)
                    .min(right_avail / 4)
                    .min((gap_end as usize) / 4)
            } else {
                0
            };
            return Some(MasterRecapZone {
                gap_start_frame: 0,
                gap_end_frame: gap_end,
                boundary_idx: None,
                left_cf_frames: 0,
                right_cf_frames: right_cf,
                left_seg_idx: None,
                right_seg_idx: if right_cf > 0 { Some(0) } else { None },
                handled: false,
            });
        }
    }

    // Case B: short shared opening/vinheta (`seg[0]`) followed by an exclusive
    // Master recap (`delta_s <= -5.0 s`) at the first interior boundary (#0).
    if segments.len() >= 2 && seg_frames.len() >= 2 {
        let delta_s = segments[1].donor_offset_s - segments[0].donor_offset_s;
        let gap_start_s = segments[0].master_end_s;
        let gap_end_s = segments[1].master_start_s;
        let gap_s = gap_end_s - gap_start_s;
        let boundary_mid_s = 0.5 * (gap_start_s + gap_end_s);

        if delta_s <= -MASTER_RECAP_MIN_GAP_S
            && gap_s >= MASTER_RECAP_MIN_GAP_S
            && (boundary_mid_s <= MASTER_RECAP_MAX_BOUNDARY_S
                || gap_start_s <= MASTER_RECAP_MAX_OPENING_END_S)
        {
            let gap_start_frame = seg_frames[0].m_end.max(valid_lo_frame).min(total_i64);
            let gap_end_frame = seg_frames[1].m_start.max(gap_start_frame).min(total_i64);
            if (gap_end_frame - gap_start_frame) as f64 / sr >= MASTER_RECAP_MIN_GAP_S {
                let left_avail =
                    (gap_start_frame - seg_frames[0].m_start.max(valid_lo_frame)).max(0) as usize;
                let right_avail =
                    (seg_frames[1].m_end.min(valid_hi_frame) - gap_end_frame).max(0) as usize;
                let left_cf = if left_avail > 0 {
                    base_cf
                        .max(seg_frames[0].fade_out_frames)
                        .min(left_avail / 4)
                } else {
                    0
                };
                let right_cf = if right_avail > 0 {
                    base_cf
                        .max(seg_frames[1].fade_in_frames)
                        .min(right_avail / 4)
                } else {
                    0
                };
                return Some(MasterRecapZone {
                    gap_start_frame,
                    gap_end_frame,
                    boundary_idx: Some(0),
                    left_cf_frames: left_cf,
                    right_cf_frames: right_cf,
                    left_seg_idx: if left_cf > 0 { Some(0) } else { None },
                    right_seg_idx: if right_cf > 0 { Some(1) } else { None },
                    handled: false,
                });
            }
        }
    }

    None
}

/// Stream an initial exclusive Master recap zone directly from `source` (`s16le` pipe,
/// 64 KiB chunks) into `writer` with exact frame count and complementary Hann crossfade(s).
///
/// Returns `Ok(Some(filled_s))` when the full `[zone_start .. zone_end)` span has been
/// written, where `filled_s` is the exact duration (seconds) of recap body filled from
/// Master audio. Returns `Ok(None)` (without writing a single byte to `writer`) if spawning
/// or pre-reading from FFmpeg fails, allowing an automatic fallback to digital silence.
#[allow(clippy::too_many_arguments)]
fn try_stream_master_recap_zone<S: PcmBlockSink>(
    source: &MasterRecapSource,
    zone: &MasterRecapZone,
    reader: &mut WavStreamReader,
    writer: &mut S,
    seg_frames: &[SegFrames],
    sr: f64,
    channels: usize,
    track_id: u32,
) -> Result<Option<f64>> {
    let zone_start = zone.zone_start_frame();
    let zone_end = zone.zone_end_frame();
    let total_zone_frames = (zone_end - zone_start).max(0) as usize;
    let body_frames = (zone.gap_end_frame - zone.gap_start_frame).max(0) as usize;
    if total_zone_frames == 0 || body_frames == 0 {
        return Ok(None);
    }

    let start_s = zone_start as f64 / sr;
    let duration_s = total_zone_frames as f64 / sr;
    let mut pipe = match MasterRecapPipe::spawn(
        &source.master_file,
        source.master_anchor_track,
        start_s,
        duration_s,
        reader.sample_rate(),
        channels as u16,
    ) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                error = %e,
                "failed to spawn master recap pipe — falling back to silence"
            );
            return Ok(None);
        }
    };

    let frame_bytes = pipe.frame_bytes();
    let mut io_buf = vec![0u8; MASTER_RECAP_PIPE_BUF_BYTES];
    let mut master_edge_f32: Vec<f32> = Vec::new();
    let mut dub_edge_f32: Vec<f32> = Vec::new();
    let mut preloaded_body_frames = 0usize;

    // Pre-flight read BEFORE committing any frames to `writer` so a broken master
    // stream or missing track cleanly falls back to digital silence with 0 bytes written.
    if zone.left_cf_frames > 0 {
        match pipe.read_frames_f32(&mut master_edge_f32, zone.left_cf_frames, &mut io_buf) {
            Ok(0) => {
                let stderr = pipe.close();
                tracing::warn!(
                    track = track_id,
                    stderr = %stderr.trim(),
                    "master recap pipe produced 0 frames — falling back to silence"
                );
                return Ok(None);
            }
            Ok(_) => {}
            Err(e) => {
                let _ = pipe.close();
                tracing::warn!(
                    track = track_id,
                    error = %e,
                    "master recap pipe read error — falling back to silence"
                );
                return Ok(None);
            }
        }
    } else {
        match pipe.read_frames_s16le(&mut io_buf, body_frames) {
            Ok(0) => {
                let stderr = pipe.close();
                tracing::warn!(
                    track = track_id,
                    stderr = %stderr.trim(),
                    "master recap pipe produced 0 frames — falling back to silence"
                );
                return Ok(None);
            }
            Ok(n) => preloaded_body_frames = n,
            Err(e) => {
                let _ = pipe.close();
                tracing::warn!(
                    track = track_id,
                    error = %e,
                    "master recap pipe read error — falling back to silence"
                );
                return Ok(None);
            }
        }
    }

    // 1. Optional left crossfade (Case B: outgoing dub seg[0] -> incoming master recap).
    if zone.left_cf_frames > 0 {
        let want_samples = zone.left_cf_frames * channels;
        if master_edge_f32.len() < want_samples {
            master_edge_f32.resize(want_samples, 0.0_f32);
        }
        if let Some(left_idx) = zone.left_seg_idx {
            let left_seg = &seg_frames[left_idx];
            let src_start = left_seg.donor_start + (zone_start - left_seg.m_start);
            reader.read_frames_into(src_start, zone.left_cf_frames, &mut dub_edge_f32)?;
        } else {
            dub_edge_f32.resize(want_samples, 0.0_f32);
            dub_edge_f32.fill(0.0_f32);
        }
        for k in 0..zone.left_cf_frames {
            let t = (k as f32 + 0.5) / zone.left_cf_frames as f32;
            let g_in = 0.5 * (1.0 - (t * std::f32::consts::PI).cos());
            let g_out = 1.0 - g_in;
            let base = k * channels;
            for c in 0..channels {
                dub_edge_f32[base + c] =
                    dub_edge_f32[base + c] * g_out + master_edge_f32[base + c] * g_in;
            }
        }
        writer.write_samples(&dub_edge_f32[..want_samples])?;
    }

    // 2. Main recap body: direct 64 KiB `s16le` streaming for exact `body_frames`.
    let mut written_body = 0usize;
    if preloaded_body_frames > 0 {
        writer.write_raw_s16le_bytes(&io_buf[..preloaded_body_frames * frame_bytes])?;
        written_body += preloaded_body_frames;
    }
    while written_body < body_frames {
        let rem = body_frames - written_body;
        match pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                writer.write_raw_s16le_bytes(&io_buf[..got * frame_bytes])?;
                written_body += got;
            }
            Err(e) => {
                tracing::warn!(
                    track = track_id,
                    error = %e,
                    written_body,
                    body_frames,
                    "master recap pipe ended early — padding remaining frames with silence"
                );
                break;
            }
        }
    }
    if written_body < body_frames {
        writer.write_silence_frames(body_frames - written_body)?;
    }

    // 3. Optional right crossfade (master recap -> incoming donor dub).
    if zone.right_cf_frames > 0 {
        let want_samples = zone.right_cf_frames * channels;
        let _ = pipe.read_frames_f32(&mut master_edge_f32, zone.right_cf_frames, &mut io_buf);
        if master_edge_f32.len() < want_samples {
            master_edge_f32.resize(want_samples, 0.0_f32);
        }
        if let Some(right_idx) = zone.right_seg_idx {
            let right_seg = &seg_frames[right_idx];
            let src_start = right_seg.donor_start + (zone.gap_end_frame - right_seg.m_start);
            reader.read_frames_into(src_start, zone.right_cf_frames, &mut dub_edge_f32)?;
        } else {
            dub_edge_f32.resize(want_samples, 0.0_f32);
            dub_edge_f32.fill(0.0_f32);
        }
        for k in 0..zone.right_cf_frames {
            let t = (k as f32 + 0.5) / zone.right_cf_frames as f32;
            let g_in = 0.5 * (1.0 - (t * std::f32::consts::PI).cos());
            let g_out = 1.0 - g_in;
            let base = k * channels;
            for c in 0..channels {
                dub_edge_f32[base + c] =
                    master_edge_f32[base + c] * g_out + dub_edge_f32[base + c] * g_in;
            }
        }
        writer.write_samples(&dub_edge_f32[..want_samples])?;
    }

    let _ = pipe.close();

    let start_gap_s = zone.gap_start_frame as f64 / sr;
    let end_gap_s = zone.gap_end_frame as f64 / sr;
    let filled_s = written_body as f64 / sr;
    tracing::info!(
        track = track_id,
        "[sync] Initial master recap patched from master audio: {:.3}s..{:.3}s ({:.3}s)",
        start_gap_s,
        end_gap_s,
        filled_s
    );
    Ok(Some(filled_s))
}

/// Stream an initial exclusive Master recap zone (Case A, `Segments == 1`) directly
/// from `source` (`MasterRecapPipe`) and crossfade into `donor_pipe` (`DonorDubPipe`)
/// over `zone.right_cf_frames` with complementary Hann weights.
///
/// Pre-flights `MasterRecapPipe` BEFORE writing any bytes to `writer` or consuming
/// any frames from `donor_pipe`, so failure cleanly falls back to digital silence +
/// conditional fade-in with zero lost frames.
#[allow(clippy::too_many_arguments)]
fn try_stream_master_recap_zone_with_donor_pipe<S: PcmBlockSink>(
    source: &MasterRecapSource,
    zone: &MasterRecapZone,
    donor_pipe: &mut DonorDubPipe,
    donor_cursor_frame: &mut i64,
    writer: &mut S,
    sf: &SegFrames,
    sr: f64,
    channels: usize,
    track_id: u32,
) -> Result<Option<f64>> {
    let zone_start = zone.zone_start_frame();
    let zone_end = zone.zone_end_frame();
    let total_zone_frames = (zone_end - zone_start).max(0) as usize;
    let body_frames = (zone.gap_end_frame - zone.gap_start_frame).max(0) as usize;
    if total_zone_frames == 0 || body_frames == 0 {
        return Ok(None);
    }

    let start_s = zone_start as f64 / sr;
    let duration_s = total_zone_frames as f64 / sr;
    let mut recap_pipe = match MasterRecapPipe::spawn(
        &source.master_file,
        source.master_anchor_track,
        start_s,
        duration_s,
        donor_pipe.sample_rate(),
        channels as u16,
    ) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                error = %e,
                "failed to spawn master recap pipe — falling back to silence"
            );
            return Ok(None);
        }
    };

    let recap_frame_bytes = recap_pipe.frame_bytes();
    let mut io_buf = vec![0u8; MASTER_RECAP_PIPE_BUF_BYTES];

    // Pre-flight read BEFORE committing any frames to `writer` or advancing `donor_pipe`.
    let preloaded_body_frames = match recap_pipe.read_frames_s16le(&mut io_buf, body_frames) {
        Ok(0) => {
            let stderr = recap_pipe.close();
            tracing::warn!(
                track = track_id,
                stderr = %stderr.trim(),
                "master recap pipe produced 0 frames — falling back to silence"
            );
            return Ok(None);
        }
        Ok(n) => n,
        Err(e) => {
            let _ = recap_pipe.close();
            tracing::warn!(
                track = track_id,
                error = %e,
                "master recap pipe read error — falling back to silence"
            );
            return Ok(None);
        }
    };

    // 1. Main recap body: direct 64 KiB `s16le` streaming for exact `body_frames`.
    let mut written_body = 0usize;
    if preloaded_body_frames > 0 {
        writer.write_raw_s16le_bytes(&io_buf[..preloaded_body_frames * recap_frame_bytes])?;
        written_body += preloaded_body_frames;
    }
    while written_body < body_frames {
        let rem = body_frames - written_body;
        match recap_pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                writer.write_raw_s16le_bytes(&io_buf[..got * recap_frame_bytes])?;
                written_body += got;
            }
            Err(e) => {
                tracing::warn!(
                    track = track_id,
                    error = %e,
                    written_body,
                    body_frames,
                    "master recap pipe ended early — padding remaining frames with silence"
                );
                break;
            }
        }
    }
    if written_body < body_frames {
        writer.write_silence_frames(body_frames - written_body)?;
    }

    // 2. Right crossfade (master recap -> incoming donor dub from `DonorDubPipe`).
    if zone.right_cf_frames > 0 {
        let want_samples = zone.right_cf_frames * channels;
        let mut master_edge_f32: Vec<f32> = Vec::new();
        let _ = recap_pipe.read_frames_f32(&mut master_edge_f32, zone.right_cf_frames, &mut io_buf);
        if master_edge_f32.len() < want_samples {
            master_edge_f32.resize(want_samples, 0.0_f32);
        }

        let mut dub_edge_f32: Vec<f32> = Vec::new();
        if zone.right_seg_idx.is_some() {
            let want_donor_frame = sf.donor_start + (zone.gap_end_frame - sf.m_start);
            if want_donor_frame > *donor_cursor_frame {
                let skipped = donor_pipe
                    .skip_frames((want_donor_frame - *donor_cursor_frame) as u64, &mut io_buf)?;
                *donor_cursor_frame += skipped as i64;
            }
            if *donor_cursor_frame == want_donor_frame {
                let got =
                    donor_pipe.read_frames_f32(&mut dub_edge_f32, zone.right_cf_frames, &mut io_buf)?;
                *donor_cursor_frame += got as i64;
            }
        }
        if dub_edge_f32.len() < want_samples {
            dub_edge_f32.resize(want_samples, 0.0_f32);
        }

        for k in 0..zone.right_cf_frames {
            let t = (k as f32 + 0.5) / zone.right_cf_frames as f32;
            let g_in = 0.5 * (1.0 - (t * std::f32::consts::PI).cos());
            let g_out = 1.0 - g_in;
            let base = k * channels;
            for c in 0..channels {
                dub_edge_f32[base + c] =
                    master_edge_f32[base + c] * g_out + dub_edge_f32[base + c] * g_in;
            }
        }
        writer.write_samples(&dub_edge_f32[..want_samples])?;
    }

    let _ = recap_pipe.close();

    let start_gap_s = zone.gap_start_frame as f64 / sr;
    let end_gap_s = zone.gap_end_frame as f64 / sr;
    let filled_s = written_body as f64 / sr;
    tracing::info!(
        track = track_id,
        "[sync] Initial master recap patched from master audio: {:.3}s..{:.3}s ({:.3}s)",
        start_gap_s,
        end_gap_s,
        filled_s
    );
    Ok(Some(filled_s))
}

/// Render a single-segment (`Segments == 1`) dub timeline sequentially from
/// [`DonorDubPipe`] directly into any [`PcmBlockSink`] (`PipeAudioEncoder` or
/// `WavStreamWriter`) with `O(1)` RAM (`64 KiB` chunk buffer) and bit-exact
/// sample parity against [`render_and_fill_streaming_to_sink_with_fades`].
#[allow(clippy::too_many_arguments)]
fn render_single_segment_from_donor_pipe<S: PcmBlockSink>(
    pipe: &mut DonorDubPipe,
    mut writer: S,
    seg: AdjSegment,
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Result<f64> {
    let sr = pipe.sample_rate() as f64;
    let channels = pipe.channels();
    let frame_bytes = pipe.frame_bytes();
    let pcm_format = pipe.pcm_format();
    let total_frames = (master_duration_s * sr).round().max(0.0) as usize;
    let total_i64 = total_frames as i64;
    let xfade = (xfade_s * sr).round() as usize;
    let valid_lo_frame = (valid_start_s * sr).round() as i64;
    let valid_hi_frame = if cfg.keep_tail {
        total_i64
    } else {
        (valid_end_s * sr).round() as i64
    };

    let mut m_start = (seg.master_start_s * sr).round() as i64;
    let mut m_end = (seg.master_end_s * sr).round() as i64;
    let mut io_buf = vec![0u8; DONOR_DUB_PIPE_BUF_BYTES];
    let mut donor_cursor_frame: i64 = 0;

    let mut sf_opt: Option<SegFrames> = None;
    if m_end > m_start {
        let mut donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr).round() as i64;
        let mut has_negative_lead_in = false;
        if donor_start < 0 {
            let shift = -donor_start;
            m_start = m_start.saturating_add(shift);
            donor_start = 0;
            has_negative_lead_in = true;
        }
        if m_end > m_start {
            if donor_start > 0 {
                let skipped = pipe.skip_frames(donor_start as u64, &mut io_buf)?;
                donor_cursor_frame = skipped as i64;
            }

            let (fade_in_frames, fade_in_hann) = if has_negative_lead_in || donor_start > 0 {
                let probe_frames = (0.020 * sr).ceil().max(1.0) as usize;
                let onset_db = if donor_cursor_frame == donor_start {
                    let got = pipe.peek_onset_frames(probe_frames)?;
                    compute_raw_window_db(
                        pipe.lookahead_bytes(),
                        got,
                        probe_frames,
                        channels,
                        pcm_format,
                    )
                } else {
                    POS_SCORE_DB_FLOOR
                };
                if onset_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                    (xfade, true)
                } else {
                    (0, false)
                }
            } else {
                (0, false)
            };

            if cfg.keep_tail && m_end < total_i64 {
                m_end = total_i64;
            }
            sf_opt = Some(SegFrames {
                m_start,
                m_end,
                donor_start,
                seg_len: (m_end - m_start) as usize,
                fade_in_frames,
                fade_out_frames: 0,
                fade_in_hann,
                fade_out_hann: false,
            });
        }
    }

    let Some(sf) = sf_opt else {
        if total_frames > 0 {
            writer.write_silence_frames(total_frames)?;
        }
        writer.finalize()?;
        return Ok(0.0);
    };

    let segments_slice = [seg];
    let seg_frames_slice = [sf];
    let recap_zone = detect_initial_master_recap_zone(
        &segments_slice,
        &seg_frames_slice,
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        sr,
        cfg,
    );

    let mut master_cursor: i64 = 0;
    let mut master_recap_filled_s = 0.0_f64;

    // 1. Optional Case A initial Master recap streaming (`off <= -5.0 s`).
    if let (Some(zone), Some(source)) = (recap_zone, cfg.master_recap_source.as_ref()) {
        if zone.zone_start_frame() == 0 {
            if let Some(filled_s) = try_stream_master_recap_zone_with_donor_pipe(
                source,
                &zone,
                pipe,
                &mut donor_cursor_frame,
                &mut writer,
                &sf,
                sr,
                channels,
                track_id,
            )? {
                master_recap_filled_s = filled_s;
                master_cursor = zone.zone_end_frame();
            }
        }
    }

    // 2. Active segment span `[eff_lo .. eff_hi)` within master `[0 .. total_frames)`.
    let eff_lo = sf.m_start.max(valid_lo_frame).max(0).min(total_i64);
    let eff_hi = sf.m_end.min(valid_hi_frame).min(total_i64);

    if eff_hi > eff_lo {
        // Lead-in digital silence when recap fill was disabled, short (`> -5.0s`), or fell back.
        if master_cursor < eff_lo {
            writer.write_silence_frames((eff_lo - master_cursor) as usize)?;
            master_cursor = eff_lo;
        }

        if master_cursor < eff_hi {
            let want_donor_frame = sf.donor_start + (master_cursor - sf.m_start);
            if want_donor_frame > donor_cursor_frame {
                let skipped = pipe
                    .skip_frames((want_donor_frame - donor_cursor_frame) as u64, &mut io_buf)?;
                donor_cursor_frame += skipped as i64;
            }

            // 2a. Conditional fade-in frames (only when donor onset > -48 dBFS).
            let first_i = (master_cursor - sf.m_start) as usize;
            if sf.fade_in_frames > 0 && first_i < sf.fade_in_frames {
                let fade_rem = (sf.fade_in_frames - first_i).min((eff_hi - master_cursor) as usize);
                let mut fade_f32: Vec<f32> = Vec::new();
                if donor_cursor_frame == want_donor_frame {
                    let got = pipe.read_frames_f32(&mut fade_f32, fade_rem, &mut io_buf)?;
                    donor_cursor_frame += got as i64;
                }
                let want_samples = fade_rem * channels;
                if fade_f32.len() < want_samples {
                    fade_f32.resize(want_samples, 0.0_f32);
                }
                for k in 0..fade_rem {
                    let i = first_i + k;
                    let t = (i as f32 + 0.5) / sf.fade_in_frames as f32;
                    let g = if sf.fade_in_hann {
                        0.5 * (1.0 - (t * std::f32::consts::PI).cos())
                    } else {
                        (t * std::f32::consts::FRAC_PI_2).sin()
                    };
                    let base = k * channels;
                    for c in 0..channels {
                        fade_f32[base + c] *= g;
                    }
                }
                writer.write_samples(&fade_f32[..want_samples])?;
                master_cursor += fade_rem as i64;
            }

            // 2b. Unity-gain direct raw PCM passthrough in fixed 64 KiB chunks.
            let mut rem_body = (eff_hi - master_cursor).max(0) as usize;
            let expected_donor_at_body = sf.donor_start + (master_cursor - sf.m_start);
            if rem_body > 0 && donor_cursor_frame == expected_donor_at_body {
                while rem_body > 0 {
                    let got = pipe.read_frames_raw(&mut io_buf, rem_body)?;
                    if got == 0 {
                        break;
                    }
                    let n_bytes = got * frame_bytes;
                    match pcm_format {
                        DubPcmFormat::S16Le => writer.write_raw_s16le_bytes(&io_buf[..n_bytes])?,
                        DubPcmFormat::F32Le => writer.write_raw_le_f32_bytes(&io_buf[..n_bytes])?,
                    }
                    master_cursor += got as i64;
                    rem_body -= got;
                }
            }

            // Pad with silence if donor ended before `eff_hi`.
            if rem_body > 0 {
                writer.write_silence_frames(rem_body)?;
                master_cursor += rem_body as i64;
            }
        }
    }

    // 3. Tail-out digital silence (when `keep_tail == false` or segment ended early).
    if master_cursor < total_i64 {
        writer.write_silence_frames((total_i64 - master_cursor) as usize)?;
    }

    writer.finalize()?;
    Ok(master_recap_filled_s)
}

/// Precompute lightweight descriptors for every interior gap eligible for `--smooth-gaps`.
/// Does not touch sample data; audio is read lazily inside [`prepare_gap_patch`].
fn build_gap_descriptors(
    segments: &[AdjSegment],
    total_donor: usize,
    sr: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    track_id: u32,
    skip_boundary_idx: Option<usize>,
) -> Vec<GapDescriptor> {
    if segments.len() < 2 {
        return Vec::new();
    }
    let margin_s = cfg.gap_fill_margin_s.max(0.0) as f64;
    if margin_s <= 0.0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for i in 0..segments.len() - 1 {
        if skip_boundary_idx == Some(i) {
            continue;
        }
        let gap_start_s = segments[i].master_end_s;
        let gap_end_s = segments[i + 1].master_start_s;
        let gap_s = gap_end_s - gap_start_s;
        if gap_s <= 1.0 / sr {
            continue; // no real gap (HardCut overlap or collapsed boundary)
        }

        // Per-side margin is capped by the segment's own master-time length minus its
        // own fade-in/out zone so gap-fill never overwrites the previous/next splice.
        let segs_i_master_s = segments[i].master_end_s - segments[i].master_start_s;
        let segs_ip1_master_s = segments[i + 1].master_end_s - segments[i + 1].master_start_s;
        let margin_pre_s = margin_s.min((segs_i_master_s - xfade_s).max(0.0));
        let margin_post_s = margin_s.min((segs_ip1_master_s - xfade_s).max(0.0));
        if margin_pre_s <= 0.0 || margin_post_s <= 0.0 {
            tracing::info!(
                track = track_id,
                boundary = i,
                "gap-fill skipped: adjacent segment shorter than crossfade — no margin available"
            );
            continue;
        }
        let margin_pre_frames = (margin_pre_s * sr).round() as usize;
        let margin_post_frames = (margin_post_s * sr).round() as usize;

        let pre_donor_end = ((gap_start_s + segments[i].donor_offset_s) * sr).round() as i64;
        let post_donor_start = ((gap_end_s + segments[i + 1].donor_offset_s) * sr).round() as i64;

        let pre_donor_lo = (pre_donor_end - margin_pre_frames as i64).max(0) as usize;
        let pre_donor_hi = (pre_donor_end.max(0) as usize).min(total_donor);
        let post_donor_lo = post_donor_start.max(0) as usize;
        let post_donor_hi =
            ((post_donor_start + margin_post_frames as i64).max(0) as usize).min(total_donor);

        if pre_donor_hi <= pre_donor_lo || post_donor_hi <= post_donor_lo {
            tracing::info!(
                track = track_id,
                boundary = i,
                "gap-fill skipped: donor neighbour out of bounds"
            );
            continue;
        }

        let src_pre_s = (pre_donor_hi - pre_donor_lo) as f64 / sr;
        let src_post_s = (post_donor_hi - post_donor_lo) as f64 / sr;
        let zone_n = ((gap_s + src_pre_s + src_post_s) * sr).round() as usize;
        if zone_n == 0 {
            continue;
        }
        let zone_start_s = gap_start_s - src_pre_s;
        let zone_start_frame = (zone_start_s * sr).round() as i64;

        out.push(GapDescriptor {
            boundary_idx: i,
            gap_start_s,
            gap_end_s,
            gap_s,
            pre_donor_lo,
            pre_donor_hi,
            post_donor_lo,
            post_donor_hi,
            src_pre_s,
            src_post_s,
            zone_start_frame,
            zone_n,
            prepared: false,
        });
    }
    out
}

/// Materialise one `--smooth-gaps` patch by reading only its pre/post donor margins
/// from `reader`, running speech protection, stretching with `rubberband`, and
/// building the replacement `mix` window.
fn prepare_gap_patch(
    desc: &GapDescriptor,
    reader: &mut WavStreamReader,
    xfade_n: usize,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<Option<GapPatch>> {
    let i = desc.boundary_idx;
    let sr = reader.sample_rate() as f64;
    let sample_rate = reader.sample_rate();
    let channels = reader.channels();
    let max_ratio = cfg.gap_fill_max_ratio.max(1.0) as f64;
    let silence_fade_n = ((cfg.gap_fill_silence_fade_ms as f64 / 1000.0) * sr).round() as usize;

    let mut pre_slice = Vec::new();
    let mut post_slice = Vec::new();
    reader.read_frames_into(
        desc.pre_donor_lo as i64,
        desc.pre_donor_hi - desc.pre_donor_lo,
        &mut pre_slice,
    )?;
    reader.read_frames_into(
        desc.post_donor_lo as i64,
        desc.post_donor_hi - desc.post_donor_lo,
        &mut post_slice,
    )?;

    // Speech protection: if either half looks like dialog, refuse to stretch and
    // leave the gap as silence — preserves lip sync at the cost of missing a fill.
    let v_pre = vad::classify_buffer(&pre_slice, channels, cfg.silence_db, cfg.speech_db);
    let v_post = vad::classify_buffer(&post_slice, channels, cfg.silence_db, cfg.speech_db);
    if matches!(v_pre, Verdict::Speech) || matches!(v_post, Verdict::Speech) {
        tracing::info!(
            track = track_id,
            boundary = i,
            pre = format!("{:?}", v_pre),
            post = format!("{:?}", v_post),
            "gap-fill skipped: speech in neighbour buffer"
        );
        return Ok(None);
    }

    // Skip ONLY if both neighbours are truly digital silence (energy ≈ 0).
    let pre_energy: f64 = pre_slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let post_energy: f64 = post_slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
    if pre_energy < 1e-9 && post_energy < 1e-9 {
        tracing::debug!(
            track = track_id,
            boundary = i,
            "gap-fill skipped: both neighbours are digitally zero (no signal to stretch)"
        );
        return Ok(None);
    }

    let half_gap_s = desc.gap_s * 0.5;
    let ext_pre_s = half_gap_s.min(desc.src_pre_s * (max_ratio - 1.0));
    let ext_post_s = half_gap_s.min(desc.src_post_s * (max_ratio - 1.0));
    let target_pre_s = desc.src_pre_s + ext_pre_s;
    let target_post_s = desc.src_post_s + ext_post_s;

    let stretched_pre = match stretch::stretch_to_duration(
        &pre_slice,
        channels as u16,
        sample_rate,
        target_pre_s,
        workspace,
    ) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                boundary = i,
                error = %e,
                "gap-fill: pre-side rubberband failed — leaving silence"
            );
            return Ok(None);
        }
    };
    drop(pre_slice);

    let stretched_post = match stretch::stretch_to_duration(
        &post_slice,
        channels as u16,
        sample_rate,
        target_post_s,
        workspace,
    ) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                boundary = i,
                error = %e,
                "gap-fill: post-side rubberband failed — leaving silence"
            );
            return Ok(None);
        }
    };
    drop(post_slice);

    let stretched_pre_n = stretched_pre.len() / channels;
    let stretched_post_n = stretched_post.len() / channels;
    let zone_n = desc.zone_n;
    let mut mix = vec![0.0_f32; zone_n * channels];

    let pre_end = stretched_pre_n.min(zone_n);
    let post_start = zone_n.saturating_sub(stretched_post_n);
    let meets = pre_end + stretched_post_n >= zone_n;

    for f in 0..pre_end {
        for c in 0..channels {
            mix[f * channels + c] = stretched_pre[f * channels + c];
        }
    }

    if meets {
        let overlap_n = pre_end - post_start;
        if overlap_n > 0 {
            for k in 0..overlap_n {
                let mix_idx = post_start + k;
                let t = (k as f32 + 0.5) / overlap_n as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                let sin_g = (t * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    let pre_v = mix[mix_idx * channels + c];
                    let post_v = stretched_post[k * channels + c];
                    mix[mix_idx * channels + c] = pre_v * cos_g + post_v * sin_g;
                }
            }
        }
        for k in overlap_n..stretched_post_n {
            let mix_idx = post_start + k;
            if mix_idx >= zone_n {
                break;
            }
            for c in 0..channels {
                mix[mix_idx * channels + c] = stretched_post[k * channels + c];
            }
        }
    } else {
        let fade_n = silence_fade_n.min(pre_end).min(stretched_post_n);
        if fade_n > 0 {
            for k in 0..fade_n {
                let mix_idx = pre_end - fade_n + k;
                let t = (k as f32 + 0.5) / fade_n as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    mix[mix_idx * channels + c] *= cos_g;
                }
            }
        }
        for k in 0..stretched_post_n {
            let mix_idx = post_start + k;
            if mix_idx >= zone_n {
                break;
            }
            let gain = if k < fade_n {
                let t = (k as f32 + 0.5) / fade_n as f32;
                (t * std::f32::consts::FRAC_PI_2).sin()
            } else {
                1.0
            };
            for c in 0..channels {
                mix[mix_idx * channels + c] = stretched_post[k * channels + c] * gain;
            }
        }
    }

    tracing::info!(
        track = track_id,
        boundary = i,
        gap_master_s = format!("[{:.3}, {:.3}]", desc.gap_start_s, desc.gap_end_s),
        gap_s = format!("{:.3}", desc.gap_s),
        stretched_pre_s = format!("{:.3}", stretched_pre_n as f64 / sr),
        stretched_post_s = format!("{:.3}", stretched_post_n as f64 / sr),
        meets,
        "gap-fill: stretched neighbour audio into gap"
    );

    let left_edge = xfade_n.min(stretched_pre_n).min(zone_n / 2);
    let right_edge = xfade_n.min(stretched_post_n).min(zone_n / 2);

    Ok(Some(GapPatch {
        boundary_idx: i,
        zone_start_frame: desc.zone_start_frame,
        zone_n,
        left_edge,
        right_edge,
        mix,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::{self, float_spec, Pcm};
    use crate::correlation::Segment;
    use crate::progress::NullReporter;

    /// Helper that writes `samples` to a temp WAV, runs the production streaming
    /// renderer (`render_and_fill_streaming`), and returns `(samples, master_recap_filled_s)`.
    #[allow(clippy::too_many_arguments)]
    fn render_via_stream_with_recap_filled(
        samples: &[f32],
        channels: u16,
        sr: u32,
        segments: &[AdjSegment],
        master_duration_s: f64,
        valid_start_s: f64,
        valid_end_s: f64,
        xfade_s: f64,
        cfg: &SpliceConfig,
    ) -> (Vec<f32>, f64) {
        let dir = tempfile::tempdir().expect("tempdir");
        let in_path = dir.path().join("donor.wav");
        let out_path = dir.path().join("synced.wav");
        let spec = float_spec(channels, sr);
        wav::write_interleaved_f32(&in_path, samples, &spec).expect("write donor wav");
        let mut reader = WavStreamReader::open(&in_path).expect("open stream reader");
        let filled_s = render_and_fill_streaming(
            &mut reader,
            &out_path,
            segments,
            master_duration_s,
            valid_start_s,
            valid_end_s,
            xfade_s,
            cfg,
            dir.path(),
            0,
        )
        .expect("streaming render");
        let out = wav::read_interleaved_f32(&out_path)
            .expect("read synced wav")
            .samples;
        (out, filled_s)
    }

    /// Helper that writes `samples` to a temp WAV, runs the production streaming
    /// renderer (`render_and_fill_streaming`), and reads back the output samples.
    #[allow(clippy::too_many_arguments)]
    fn render_via_stream(
        samples: &[f32],
        channels: u16,
        sr: u32,
        segments: &[AdjSegment],
        master_duration_s: f64,
        valid_start_s: f64,
        valid_end_s: f64,
        xfade_s: f64,
        cfg: &SpliceConfig,
    ) -> Vec<f32> {
        render_via_stream_with_recap_filled(
            samples,
            channels,
            sr,
            segments,
            master_duration_s,
            valid_start_s,
            valid_end_s,
            xfade_s,
            cfg,
        )
        .0
    }

    /// Reference in-memory renderer used only by tests to assert bit-for-bit
    /// equivalence with the streaming renderer.
    fn render_reference(
        pcm: &Pcm,
        segments: &[AdjSegment],
        master_duration_s: f64,
        valid_start_s: f64,
        valid_end_s: f64,
        xfade_s: f64,
    ) -> Vec<f32> {
        let sr = pcm.sample_rate() as f64;
        let channels = pcm.channels();
        let total_frames = (master_duration_s * sr).round() as usize;
        let mut out = vec![0.0_f32; total_frames * channels];

        let xfade = (xfade_s * sr).round() as usize;
        let valid_lo_frame = (valid_start_s * sr).round() as i64;
        let valid_hi_frame = (valid_end_s * sr).round() as i64;

        for (idx, seg) in segments.iter().enumerate() {
            let m_start = (seg.master_start_s * sr).round() as i64;
            let m_end = (seg.master_end_s * sr).round() as i64;
            if m_end <= m_start {
                continue;
            }
            let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr).round() as i64;
            let seg_len = (m_end - m_start) as usize;
            let fade_in = idx > 0;
            let fade_out = idx + 1 < segments.len();

            for i in 0..seg_len {
                let dst_frame = m_start + i as i64;
                if dst_frame < 0 || dst_frame as usize >= total_frames {
                    continue;
                }
                if dst_frame < valid_lo_frame || dst_frame >= valid_hi_frame {
                    continue;
                }
                let src_frame = donor_start + i as i64;

                let mut gain = 1.0_f32;
                if fade_in && xfade > 0 && i < xfade {
                    let t = (i as f32 + 0.5) / xfade as f32;
                    gain *= (t * std::f32::consts::FRAC_PI_2).sin();
                }
                if fade_out && xfade > 0 && seg_len > xfade && i >= seg_len - xfade {
                    let pos = seg_len - 1 - i;
                    let t = (pos as f32 + 0.5) / xfade as f32;
                    gain *= (t * std::f32::consts::FRAC_PI_2).sin();
                }

                for c in 0..channels {
                    let s = if src_frame >= 0 && (src_frame as usize) < pcm.frames() {
                        pcm.samples[src_frame as usize * channels + c]
                    } else {
                        0.0
                    };
                    out[dst_frame as usize * channels + c] += s * gain;
                }
            }
        }
        out
    }

    #[test]
    fn output_length_matches_master_duration() {
        let sr = 16_000u32;
        let donor_secs = 10.0_f32;
        let donor: Vec<f32> = (0..(donor_secs * sr as f32) as usize)
            .map(|i| (i as f32 / sr as f32).sin() * 0.1)
            .collect();

        let map = OffsetMap {
            segments: vec![Segment {
                master_start_s: 0.0,
                master_end_s: 5.0,
                donor_offset_s: 0.0,
            }],
            master_duration_s: 5.0,
            anchor_count: 1,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 5.0,
            boundary_guards: Vec::new(),
        };
        let segs = build_segments(&map);
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        let out = render_via_stream(
            &donor,
            1,
            sr,
            &segs,
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            0.020,
            &cfg,
        );
        assert_eq!(out.len(), 5 * sr as usize);
    }

    #[test]
    fn master_silence_snap_picks_centred_silence() {
        // Boundary at 100 s, master silence [99.0, 101.0]. Width 2 > |Δ|=1, so the
        // snap is the silence centre = 100.0. Δ=-1 → gap_s=1.
        let silences = vec![SilenceInterval {
            start_s: 99.0,
            end_s: 101.0,
        }];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let decisions = master_snap_per_boundary(&map, &silences, 30.0);
        assert_eq!(decisions.len(), 1);
        let s = decisions[0].expect("expected master snap");
        assert!((s.snap_master_s - 100.0).abs() < 1e-6);
        assert!((s.gap_s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn master_silence_too_narrow_is_rejected() {
        // Width 0.5 < |Δ|=1 → reject.
        let silences = vec![SilenceInterval {
            start_s: 99.75,
            end_s: 100.25,
        }];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let decisions = master_snap_per_boundary(&map, &silences, 30.0);
        assert!(decisions[0].is_none());
    }

    #[test]
    fn classify_falls_back_to_at_boundary() {
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let segs = build_segments(&map);
        let strategies = classify_strategies(&map, &segs, &[None], &[], 30.0);
        match strategies[0] {
            SpliceStrategy::AtBoundary { gap_s } => assert!((gap_s - 1.0).abs() < 1e-6),
            other => panic!("expected AtBoundary, got {other:?}"),
        }
    }

    #[test]
    fn classify_prefers_master_silence_over_dub_silence() {
        let master = vec![SilenceInterval {
            start_s: 99.0,
            end_s: 101.0,
        }];
        let dub = vec![SilenceInterval {
            start_s: 105.0,
            end_s: 107.0,
        }];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master, 30.0);
        let strategies = classify_strategies(&map, &segs, &master_decisions, &dub, 30.0);
        assert!(matches!(
            strategies[0],
            SpliceStrategy::InMasterSilence { .. }
        ));
    }

    #[test]
    fn segment_geometry_inserts_silence_gap_centred_on_snap() {
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 100.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 100.0,
                master_end_s: 200.0,
                donor_offset_s: -1.0,
            },
        ];
        let strategies = vec![SpliceStrategy::InMasterSilence {
            snap_master_s: 100.0,
            gap_s: 1.0,
        }];
        apply_segment_geometry(&mut segs, &strategies, 0.020);
        assert!((segs[0].master_end_s - 99.5).abs() < 1e-6);
        assert!((segs[1].master_start_s - 100.5).abs() < 1e-6);
    }

    #[test]
    fn hardcut_overlap_avoids_zero_dip() {
        // Two adjacent segments meeting via HardCut (gap_s = 0). With the overlap
        // fix, the renderer's fade-out and fade-in produce equal-power summing
        // (sum gain ≈ 1) over the crossfade window — no near-silent dip at the
        // splice frame.
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 100.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 100.0,
                master_end_s: 200.0,
                donor_offset_s: 0.0,
            },
        ];
        let strategies = vec![SpliceStrategy::AtBoundary { gap_s: 0.0 }];
        apply_segment_geometry(&mut segs, &strategies, 0.020);
        // After overlap, segs[0].master_end_s is 100 + 0.010, segs[1].master_start_s
        // is 100 - 0.010 — the segments overlap by 20 ms on the master timeline.
        assert!(
            (segs[0].master_end_s - 100.010).abs() < 1e-6,
            "segs[0].master_end_s = {}",
            segs[0].master_end_s
        );
        assert!(
            (segs[1].master_start_s - 99.990).abs() < 1e-6,
            "segs[1].master_start_s = {}",
            segs[1].master_start_s
        );
    }

    /// Defaults aligned with the CLI/`SpliceConfig` defaults so tests construct
    /// realistic configs without spelling out every field.
    fn test_splice_cfg() -> SpliceConfig {
        SpliceConfig {
            silence_db: -45.0,
            silence_min_ms: 200,
            snap_radius_s: 30.0,
            crossfade_ms: 10,
            smooth_gaps: true,
            fill_recap_from_master: true,
            master_recap_source: None,
            gap_fill_margin_s: 1.0,
            speech_db: -25.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            keep_tail: false,
            master_anchor_wav: None,
            master_anchor_windows: Vec::new(),
            direct_encode: None,
        }
    }

    /// Spawn `rubberband --version` to detect whether the binary is on PATH. Tests
    /// that actually call `stretch_to_duration` short-circuit when this returns
    /// false so they pass on dev machines without a local rubberband.
    fn rubberband_available() -> bool {
        std::process::Command::new("rubberband")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// Build a synthetic donor buffer + two AdjSegments for a gap fixture and run it
    /// through the production streaming render + `--smooth-gaps` path.
    fn run_gap_fixture(
        sr: u32,
        pre_samples: &[f32],
        post_samples: &[f32],
        gap_s: f64,
        cfg: &SpliceConfig,
    ) -> Vec<f32> {
        let body_s = 5.0_f64;
        let total_s = body_s + gap_s + body_s;
        let gap_start_s = body_s;
        let gap_end_s = body_s + gap_s;
        let pre_n = pre_samples.len();
        let post_n = post_samples.len();
        let donor_total_n =
            ((total_s * sr as f64).round() as usize).max(pre_n + post_n + sr as usize);
        let mut donor = vec![0.0_f32; donor_total_n];
        let pre_donor_start = (gap_start_s * sr as f64).round() as usize - pre_n;
        donor[pre_donor_start..pre_donor_start + pre_n].copy_from_slice(pre_samples);
        let post_donor_start = (gap_start_s * sr as f64).round() as usize;
        let upper = (post_donor_start + post_n).min(donor.len());
        donor[post_donor_start..upper].copy_from_slice(&post_samples[..upper - post_donor_start]);

        let segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: gap_start_s,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: gap_end_s,
                master_end_s: total_s,
                donor_offset_s: -gap_s,
            },
        ];
        render_via_stream(&donor, 1, sr, &segs, total_s, 0.0, total_s, 0.010, cfg)
    }

    /// Compute mean abs amplitude in a master-time window of `out[]`.
    fn rms_window(out: &[f32], sr: u32, start_s: f64, end_s: f64) -> f32 {
        let lo = (start_s * sr as f64).round() as usize;
        let hi = ((end_s * sr as f64).round() as usize).min(out.len());
        if hi <= lo {
            return 0.0;
        }
        let sum_sq: f64 = out[lo..hi].iter().map(|&s| (s as f64) * (s as f64)).sum();
        ((sum_sq / (hi - lo) as f64).sqrt()) as f32
    }

    #[test]
    fn fill_gaps_speech_in_pre_leaves_silence() {
        let sr = 16_000u32;
        let n = sr as usize; // 1 s
                             // Speech: 200 Hz sine at amplitude 0.1 → RMS ≈ -23 dBFS, ZCR ≈ 0.025 → Speech.
        let pre: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr as f32).sin() * 0.1)
            .collect();
        // Ambient: alternating +/-0.01 → RMS -40 dBFS, ZCR ≈ 1.0 → Ambient.
        let post: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg);
        // Gap [5.0, 5.5] should remain digital zero — speech protection refuses
        // to stretch, leaving the rendered silence intact.
        let rms = rms_window(&out, sr, 5.05, 5.45);
        assert!(rms < 1e-6, "expected silent gap, got RMS={rms}");
    }

    #[test]
    fn fill_gaps_speech_in_post_leaves_silence() {
        let sr = 16_000u32;
        let n = sr as usize;
        let pre: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();
        let post: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr as f32).sin() * 0.1)
            .collect();
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg);
        let rms = rms_window(&out, sr, 5.05, 5.45);
        assert!(rms < 1e-6, "expected silent gap, got RMS={rms}");
    }

    #[test]
    fn fill_gaps_digital_zero_short_circuits() {
        let sr = 16_000u32;
        let n = sr as usize;
        let pre = vec![0.0_f32; n];
        let post = vec![0.0_f32; n];
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg);
        // Both neighbours are digital zero → fill_gaps must skip. No rubberband
        // invoked (verifies the early return path works without the binary).
        let rms = rms_window(&out, sr, 5.05, 5.45);
        assert!(rms < 1e-6, "expected silent gap, got RMS={rms}");
    }

    #[test]
    fn fill_gaps_zero_margin_returns_immediately() {
        let sr = 16_000u32;
        let n = sr as usize;
        let pre: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();
        let post = pre.clone();
        let mut cfg_off = test_splice_cfg();
        cfg_off.smooth_gaps = false;
        let baseline = run_gap_fixture(sr, &pre, &post, 0.5, &cfg_off);

        let mut cfg_zero = test_splice_cfg();
        cfg_zero.gap_fill_margin_s = 0.0;
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg_zero);
        assert_eq!(out, baseline, "fill_gaps with margin=0 must be a no-op");
    }

    #[test]
    fn fill_gaps_ambient_neighbours_writes_into_gap() {
        if !rubberband_available() {
            eprintln!("skipping: rubberband not in PATH");
            return;
        }
        let sr = 16_000u32;
        let n = sr as usize;
        // Constant low-amplitude alternating signal → broadband Ambient.
        let pre: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.02 } else { -0.02 })
            .collect();
        let post = pre.clone();
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.3, &cfg);
        // gap=0.3 < 2*M*(R-1)=0.4 → full coverage path. Gap region (excluding
        // tiny xfade edges) must contain stretched content.
        let rms = rms_window(&out, sr, 5.05, 5.25);
        assert!(
            rms > 1e-3,
            "expected stretched content in gap, got RMS={rms}"
        );
    }

    #[test]
    fn fill_gaps_ratio_cap_leaves_residual_middle() {
        if !rubberband_available() {
            eprintln!("skipping: rubberband not in PATH");
            return;
        }
        let sr = 16_000u32;
        let margin_n = sr as usize; // 1 s margin
                                    // Wide ambient buffer either side.
        let pre: Vec<f32> = (0..margin_n)
            .map(|i| if i % 2 == 0 { 0.02 } else { -0.02 })
            .collect();
        let post = pre.clone();
        // gap = 1.0 s > 2*M*(R-1) = 0.4 s coverage → 0.6 s residual silence.
        let gap_s = 1.0;
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, gap_s, &cfg);
        // Just inside the gap, near pre's extension end (gap_start + ~0.15 s):
        // stretched content should still be present.
        let rms_pre_ext = rms_window(&out, sr, 5.05, 5.15);
        assert!(
            rms_pre_ext > 1e-3,
            "pre-side extension should have content, got RMS={rms_pre_ext}"
        );
        // Middle of the gap (after the fade-out, before fade-in): residual silence.
        let rms_mid = rms_window(&out, sr, 5.30, 5.70);
        assert!(
            rms_mid < 1e-6,
            "residual middle should be silent, got RMS={rms_mid}"
        );
    }

    #[test]
    fn at_boundary_renders_silence_gap_for_negative_delta() {
        let sr = 16_000u32;
        let donor: Vec<f32> = (0..(20.0 * sr as f32) as usize).map(|_| 0.5).collect();
        let segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 9.5, // 0.5 s gap inserted by AtBoundary { gap_s = 1.0 }
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 10.5,
                master_end_s: 20.0,
                donor_offset_s: -1.0,
            },
        ];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        let out = render_via_stream(&donor, 1, sr, &segs, 20.0, 0.0, 20.0, 0.020, &cfg);
        // Mid-gap at master 10s — must be silent.
        let f = (10.0 * sr as f32) as usize;
        assert_eq!(out[f], 0.0);
        // Bodies should be ~0.5.
        assert!((out[(5.0 * sr as f32) as usize] - 0.5).abs() < 1e-3);
        assert!((out[(15.0 * sr as f32) as usize] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn streaming_render_matches_in_memory_reference_bit_for_bit() {
        // Stereo 16 kHz, 4 s total (64,000 frames > 3 * STREAM_BLOCK_FRAMES) with:
        // - muted lead-in [0, 0.2s) and tail-out [3.8, 4.0s)
        // - HardCut crossfade overlap placed right across STREAM_BLOCK_FRAMES (16384 / 16000 = 1.024 s)
        // - Silence gap [2.5, 2.8s)
        let sr = 16_000u32;
        let channels = 2u16;
        let donor_frames = (5.0 * sr as f64) as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels as usize);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor.push((2.0 * std::f32::consts::PI * 330.0 * t).sin() * 0.4);
            donor.push((2.0 * std::f32::consts::PI * 550.0 * t).cos() * 0.3);
        }

        let boundary_at_block = STREAM_BLOCK_FRAMES as f64 / sr as f64; // exact block edge!
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: boundary_at_block,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: boundary_at_block,
                master_end_s: 2.65,
                donor_offset_s: 0.25,
            },
            AdjSegment {
                master_start_s: 2.65,
                master_end_s: 4.0,
                donor_offset_s: -0.05,
            },
        ];
        let strategies = vec![
            SpliceStrategy::AtBoundary { gap_s: 0.0 },
            SpliceStrategy::AtBoundary { gap_s: 0.3 },
        ];
        let xfade_s = 0.020;
        apply_segment_geometry(&mut segs, &strategies, xfade_s);

        let pcm = Pcm {
            samples: donor.clone(),
            spec: float_spec(channels, sr),
        };
        let expected = render_reference(&pcm, &segs, 4.0, 0.2, 3.8, xfade_s);

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        let actual = render_via_stream(&donor, channels, sr, &segs, 4.0, 0.2, 3.8, xfade_s, &cfg);

        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual, expected, "streaming render must match reference bit-for-bit");
    }

    #[test]
    fn apply_to_dubs_sequential_uses_local_dub_silence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let frames = 10 * sr as usize;

        // Track 1: silent around donor t=[4.0, 5.5] (mutual silence for off_a=0, off_b=-0.5 at master t=5.0)
        // Track 2: continuous tone everywhere (falls back to AtBoundary)
        let mut dub1 = vec![0.3_f32; frames];
        for f in (4 * sr as usize)..(5 * sr as usize + sr as usize / 2) {
            dub1[f] = 0.0;
        }
        let dub2 = vec![0.4_f32; frames];

        let dub1_path = dir.path().join("donor_dub_1.wav");
        let dub2_path = dir.path().join("donor_dub_2.wav");
        wav::write_interleaved_f32(&dub1_path, &dub1, &spec).unwrap();
        wav::write_interleaved_f32(&dub2_path, &dub2, &spec).unwrap();

        let dubs = vec![
            ExtractedDub {
                donor_index: 1,
                wav: dub1_path,
            },
            ExtractedDub {
                donor_index: 2,
                wav: dub2_path,
            },
        ];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 5.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 5.0,
                    master_end_s: 10.0,
                    donor_offset_s: -0.5,
                },
            ],
            master_duration_s: 10.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 10.0,
            boundary_guards: Vec::new(),
        };
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.snap_radius_s = 2.0;

        let reporter = NullReporter;
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &reporter).unwrap();
        assert_eq!(synced.len(), 2);
        assert_eq!(synced[0].donor_index, 1);
        assert_eq!(synced[1].donor_index, 2);

        let out1 = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let out2 = wav::read_interleaved_f32(&synced[1].wav).unwrap();
        assert_eq!(out1.frames(), 10 * sr as usize);
        assert_eq!(out2.frames(), 10 * sr as usize);
        // Both tracks have a 0.5 s gap centred at 5.0 s (master 5.0 s must be zero).
        assert_eq!(out1.samples[5 * sr as usize], 0.0);
        assert_eq!(out2.samples[5 * sr as usize], 0.0);
    }

    #[test]
    fn keep_tail_copies_last_segment_offset_and_preserves_lead_in_silence() {
        // Stereo 16 kHz, 4.0 s total (64,000 frames > 3 * STREAM_BLOCK_FRAMES)
        // Lead-in: [0.0..0.2s), Tail-out: [2.5..4.0s)
        // Last valid segment uses donor_offset_s = +0.5 s.
        let sr = 16_000u32;
        let channels = 2usize;
        let donor_frames = 5 * sr as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor.push((2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.4 + 0.1);
            donor.push((2.0 * std::f32::consts::PI * 330.0 * t).cos() * 0.3 - 0.1);
        }

        let segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 1.5,
                donor_offset_s: 0.1,
            },
            AdjSegment {
                master_start_s: 1.5,
                master_end_s: 4.0,
                donor_offset_s: 0.5,
            },
        ];

        // Default (keep_tail = false): tail-out [2.5..4.0s) is silenced.
        let mut cfg_silence = test_splice_cfg();
        cfg_silence.smooth_gaps = false;
        cfg_silence.keep_tail = false;
        let out_silenced = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            4.0,
            0.2,
            2.5,
            0.010,
            &cfg_silence,
        );
        let tail_start = (2.5 * sr as f64).round() as usize;
        let lead_end = (0.2 * sr as f64).round() as usize;
        assert!(
            out_silenced[tail_start * channels..].iter().all(|&s| s == 0.0),
            "tail-out must be silenced when keep_tail is false"
        );
        assert!(
            out_silenced[..lead_end * channels].iter().all(|&s| s == 0.0),
            "lead-in must be silenced when keep_tail is false"
        );

        // With keep_tail = true: lead-in stays silent, tail-out copies donor at offset +0.5 s.
        let mut cfg_keep = test_splice_cfg();
        cfg_keep.smooth_gaps = false;
        cfg_keep.keep_tail = true;
        let out_kept = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            4.0,
            0.2,
            2.5,
            0.010,
            &cfg_keep,
        );
        assert!(
            out_kept[..lead_end * channels].iter().all(|&s| s == 0.0),
            "lead-in must remain silenced even when keep_tail is true"
        );

        let offset_frames = (0.5 * sr as f64).round() as usize;
        let total_frames = 4 * sr as usize;
        for f in tail_start..total_frames {
            let src_f = f + offset_frames;
            for c in 0..channels {
                assert_eq!(
                    out_kept[f * channels + c],
                    donor[src_f * channels + c],
                    "tail frame {f} ch {c} should match donor frame {src_f}"
                );
            }
        }
    }

    #[test]
    fn keep_tail_silences_only_after_donor_wav_ends() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);

        // Donor WAV is 4.0 s long with non-zero signal throughout.
        let donor_frames = 4 * sr as usize;
        let donor: Vec<f32> = (0..donor_frames)
            .map(|f| 0.25 + 0.15 * (f as f32 / sr as f32).sin())
            .collect();
        let dub_path = dir.path().join("donor_dub_1.wav");
        wav::write_interleaved_f32(&dub_path, &donor, &spec).unwrap();

        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        // Master is 5.0 s, valid_end_s = 2.5 s, last segment donor_offset_s = +0.5 s.
        // Master [2.5..3.5s) maps to donor [3.0..4.0s) (available -> kept).
        // Master [3.5..5.0s) maps to donor [4.0..5.5s) (past donor EOF -> silenced).
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 1.5,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 1.5,
                    master_end_s: 5.0,
                    donor_offset_s: 0.5,
                },
            ],
            master_duration_s: 5.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 2.5,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.keep_tail = true;

        let reporter = NullReporter;
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &reporter).unwrap();
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        assert_eq!(out.frames(), 5 * sr as usize);

        let tail_start = (2.5 * sr as f64).round() as usize;
        let eof_master = (3.5 * sr as f64).round() as usize;
        let offset_frames = (0.5 * sr as f64).round() as usize;

        for f in tail_start..eof_master {
            assert_eq!(
                out.samples[f],
                donor[f + offset_frames],
                "expected donor audio before EOF at master frame {f}"
            );
        }
        assert!(
            out.samples[eof_master..].iter().all(|&s| s == 0.0),
            "expected silence after donor WAV ends at master t=3.5s"
        );
    }

    #[test]
    fn keep_tail_extends_last_segment_past_valid_end_if_truncated() {
        // Even if the last AdjSegment ended at valid_end_s (< master_duration_s),
        // keep_tail continues using its donor_offset_s until master_duration_s.
        let sr = 16_000u32;
        let donor_frames = 5 * sr as usize;
        let donor: Vec<f32> = (0..donor_frames)
            .map(|f| 0.3 + 0.1 * ((f as f32) * 0.01).cos())
            .collect();
        let segs = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 2.0,
            donor_offset_s: 0.25,
        }];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.keep_tail = true;

        let out = render_via_stream(&donor, 1, sr, &segs, 4.0, 0.0, 2.0, 0.010, &cfg);
        let offset_frames = (0.25 * sr as f64).round() as usize;
        for f in (2 * sr as usize)..(4 * sr as usize) {
            assert_eq!(out[f], donor[f + offset_frames]);
        }
    }

    #[test]
    fn fast_linear_block_splice_matches_reference_bit_exact_with_51_and_keep_tail() {
        // 5.1 (6 ch) 16 kHz, 8.0 s (128,000 frames = ~7.8 STREAM_BLOCK_FRAMES) so
        // full pure-linear blocks, pure-silence blocks (lead-in + InMasterSilence gap
        // + tail-out), HardCut crossfades, and --keep-tail past EOF are all exercised.
        let sr = 16_000u32;
        let channels = 6usize;
        let donor_frames = (7.2 * sr as f64) as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            for c in 0..channels {
                let freq = 180.0 + 70.0 * c as f32;
                donor.push((2.0 * std::f32::consts::PI * freq * t).sin() * 0.25 + 0.05);
            }
        }

        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 3.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 3.0,
                master_end_s: 5.5,
                donor_offset_s: 0.3,
            },
            AdjSegment {
                master_start_s: 5.5,
                master_end_s: 8.0,
                donor_offset_s: -0.9,
            },
        ];
        // Boundary 0: HardCut overlap; Boundary 1: InMasterSilence with 1.2 s gap (> 1 full block!).
        let strategies = vec![
            SpliceStrategy::AtBoundary { gap_s: 0.0 },
            SpliceStrategy::InMasterSilence {
                snap_master_s: 5.5,
                gap_s: 1.2,
            },
        ];
        let xfade_s = 0.015;
        apply_segment_geometry(&mut segs, &strategies, xfade_s);

        let pcm = Pcm {
            samples: donor.clone(),
            spec: float_spec(channels as u16, sr),
        };

        // Mode A: keep_tail = false (lead-in [0, 1.2s) and tail-out [7.0, 8.0s) silenced).
        let expected_silenced = render_reference(&pcm, &segs, 8.0, 1.2, 7.0, xfade_s);
        let mut cfg_silenced = test_splice_cfg();
        cfg_silenced.smooth_gaps = false;
        cfg_silenced.keep_tail = false;
        let actual_silenced = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            8.0,
            1.2,
            7.0,
            xfade_s,
            &cfg_silenced,
        );
        assert_eq!(actual_silenced.len(), expected_silenced.len());
        for (idx, (a, e)) in actual_silenced
            .iter()
            .zip(expected_silenced.iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "keep_tail=false bit mismatch at sample {idx}: {a} vs {e}"
            );
        }

        // Mode B: keep_tail = true (tail [7.0, 8.0s) continues at last segment offset).
        let expected_kept = render_reference(&pcm, &segs, 8.0, 1.2, 8.0, xfade_s);
        let mut cfg_kept = test_splice_cfg();
        cfg_kept.smooth_gaps = false;
        cfg_kept.keep_tail = true;
        let actual_kept = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            8.0,
            1.2,
            7.0,
            xfade_s,
            &cfg_kept,
        );
        assert_eq!(actual_kept.len(), expected_kept.len());
        for (idx, (a, e)) in actual_kept.iter().zip(expected_kept.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "keep_tail=true bit mismatch at sample {idx}: {a} vs {e}"
            );
        }
    }

    /// Requirement (c): Anchor safety lock prevents master-silence snap and dub
    /// fallback snap from crossing confirmed flanking anchors OR pulling a
    /// ~15–20s interior cut back to the file-opening silence at `t = 0.0`, even
    /// when `--snap-radius-s` is 30.0.
    #[test]
    fn snap_safety_lock_blocks_crossing_anchors_and_opening_silence() {
        use crate::correlation::BoundaryAnchorGuard;

        // Short 18s recap [0..18s] (offset 0.0s) followed by main episode [18..120s]
        // (offset -1.0s), with confirmed anchors centered at 13.0s and 23.0s.
        let guarded_map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 18.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 18.0,
                    master_end_s: 120.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 120.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 120.0,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 8.0,
                prev_anchor_window_s: 10.0, // center = 13.0s -> lo = 13.5s
                next_anchor_start_s: 18.0,
                next_anchor_window_s: 10.0, // center = 23.0s -> hi = 22.5s
            }],
        };

        // 1. Silences outside the anchor lock (at t=0..3s opening, t=9..12s before
        //    prev anchor, and t=25..28s past next anchor) must ALL be rejected
        //    even with snap_radius_s = 30.0!
        let forbidden_master_silences = vec![
            SilenceInterval {
                start_s: 0.0,
                end_s: 3.0,
            },
            SilenceInterval {
                start_s: 9.0,
                end_s: 12.0,
            },
            SilenceInterval {
                start_s: 25.0,
                end_s: 28.0,
            },
        ];
        let master_decisions =
            master_snap_per_boundary(&guarded_map, &forbidden_master_silences, 30.0);
        assert!(
            master_decisions[0].is_none(),
            "master snap must NOT cross confirmed anchors or pull to t=0.0, got {:?}",
            master_decisions[0]
        );

        // Dub mutual silence fallback must enforce the EXACT same anchor lock and
        // fall back cleanly to AtBoundary when only out-of-bounds dub silences exist.
        let forbidden_dub_silences = vec![
            SilenceInterval {
                start_s: 0.0,
                end_s: 3.5,
            },
            SilenceInterval {
                start_s: 7.0,
                end_s: 12.5,
            },
            SilenceInterval {
                start_s: 24.0,
                end_s: 29.0,
            },
        ];
        let segs = build_segments(&guarded_map);
        let strategies = classify_strategies(
            &guarded_map,
            &segs,
            &master_decisions,
            &forbidden_dub_silences,
            30.0,
        );
        assert!(
            matches!(strategies[0], SpliceStrategy::AtBoundary { .. }),
            "dub fallback must NOT cross confirmed anchors or pull to t=0.0, got {:?}",
            strategies[0]
        );

        // 2. When a valid silence DOES exist inside [13.5, 22.5], both master snap
        //    and dub fallback accept it cleanly!
        let valid_master_silences = vec![
            SilenceInterval {
                start_s: 0.0,
                end_s: 3.0,
            },
            SilenceInterval {
                start_s: 17.5,
                end_s: 19.5, // center 18.5s inside [13.5, 22.5]
            },
        ];
        let master_ok = master_snap_per_boundary(&guarded_map, &valid_master_silences, 30.0);
        let snap = master_ok[0].expect("valid silence between anchors should be accepted");
        assert!((snap.snap_master_s - 18.5).abs() < 1e-6);

        let valid_dub_silences = vec![SilenceInterval {
            start_s: 16.5,
            end_s: 20.5, // covers t'+0 and t'-1 for t'=18.0
        }];
        let dub_ok =
            classify_strategies(&guarded_map, &segs, &[None], &valid_dub_silences, 30.0);
        match dub_ok[0] {
            SpliceStrategy::InDubSilence { snap_master_s, .. } => {
                assert!(
                    (13.5..=22.5).contains(&snap_master_s),
                    "dub snap {snap_master_s} escaped anchor guard"
                );
            }
            other => panic!("expected InDubSilence inside guard, got {other:?}"),
        }

        // 3. Even WITHOUT boundary_guards (e.g. legacy/synthetic map), an interior
        //    cut around 16s must NEVER be pulled into the file-opening silence at t=0.0!
        let unguarded_map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 16.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 16.0,
                    master_end_s: 120.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 120.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 120.0,
            boundary_guards: Vec::new(),
        };
        let opening_only = vec![SilenceInterval {
            start_s: 0.0,
            end_s: 3.0, // center 1.5s, distance 14.5s <= 30.0s radius!
        }];
        let unguarded_master = master_snap_per_boundary(&unguarded_map, &opening_only, 30.0);
        assert!(
            unguarded_master[0].is_none(),
            "interior cut at 16s must NEVER snap to file-opening silence [0..3s], got {:?}",
            unguarded_master[0]
        );
        let unguarded_segs = build_segments(&unguarded_map);
        let unguarded_dub = classify_strategies(
            &unguarded_map,
            &unguarded_segs,
            &unguarded_master,
            &opening_only,
            30.0,
        );
        assert!(
            matches!(unguarded_dub[0], SpliceStrategy::AtBoundary { .. }),
            "dub fallback must NEVER snap an interior cut to file-opening silence [0..3s], got {:?}",
            unguarded_dub[0]
        );
    }

    /// Continuum S01E03 @ 18:20 regression test:
    /// Transition at 1100.5s (`boundary_master_s = 1102.3s`, `delta = +1.80s`) with
    /// continuous active audio in master around 1100.5s, a false dialogue pause in
    /// master at 1110.36s (`width = 2.16s`), and commercial black silence in `dub_pcm`
    /// at `[1100.5 + prev_off, 1102.3 + prev_off]`.
    /// Verifies that 1110.36s is rejected and `t_cut` pins at `~1100.5s`, discarding
    /// the commercial silence cleanly with zero mute hole over `[1100.5, 1102.3]`.
    #[test]
    fn commercial_break_positive_delta_cuts_at_silence_start_without_distant_snap() {
        use crate::correlation::BoundaryAnchorGuard;

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 1_000u32; // exact 5 ms bins (5 frames/bin) with tiny RAM (~4.5 MB for 1120 s)
        let spec = float_spec(1, sr);
        let prev_off = 0.0_f64;
        let next_off = 1.80_f64; // delta = +1.80s
        let boundary_master_s = 1102.3_f64;
        let total_master_s = 1120.0_f64;
        let donor_frames = ((total_master_s + next_off + 2.0) * sr as f64) as usize;

        // Build dub_pcm: active Scene A (< 1100.5s), commercial silence [1100.5, 1102.3),
        // active Scene B (>= 1102.3s) with distinct amplitude so we can verify exact content.
        let mut dub = vec![0.0_f32; donor_frames];
        let comm_start = ((1100.5 + prev_off) * sr as f64).round() as usize;
        let comm_end = ((1102.3 + prev_off) * sr as f64).round() as usize;
        for (f, slot) in dub.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            if f < comm_start {
                *slot = (2.0 * std::f32::consts::PI * 180.0 * t).sin() * 0.25;
            } else if f >= comm_end {
                *slot = (2.0 * std::f32::consts::PI * 310.0 * t).sin() * 0.35;
            }
        }
        let dub_path = dir.path().join("donor_dub_1.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        // Build master anchor: continuous audio everywhere EXCEPT a false pause at [1109.28, 1111.44] (center 1110.36s).
        let master_frames = (total_master_s * sr as f64) as usize;
        let false_lo = (1109.28 * sr as f64).round() as usize;
        let false_hi = (1111.44 * sr as f64).round() as usize;
        let mut master_pcm = vec![0.0_f32; master_frames];
        for (f, slot) in master_pcm.iter_mut().enumerate() {
            if f < false_lo || f >= false_hi {
                let t = f as f32 / sr as f32;
                *slot = (2.0 * std::f32::consts::PI * 240.0 * t).sin() * 0.30;
            }
        }
        let master_path = dir.path().join("master_anchor.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: prev_off as f32,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: total_master_s as f32,
                    donor_offset_s: next_off as f32,
                },
            ],
            master_duration_s: total_master_s as f32,
            anchor_count: 100,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_master_s as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 1085.0,
                prev_anchor_window_s: 10.0, // center 1090.0 -> guard_lo 1090.5
                next_anchor_start_s: 1112.0,
                next_anchor_window_s: 10.0, // center 1117.0 -> guard_hi 1116.5
            }],
        };
        let master_silences = vec![SilenceInterval {
            start_s: 1109.28,
            end_s: 1111.44, // center 1110.36s, width 2.16s > delta 1.80s!
        }];

        // 1. A1 must reject the distant 1110.36s master silence even with snap_radius_s = 20.0.
        assert!(
            best_master_silence_for_boundary(&map, 0, &master_silences, 20.0).is_none(),
            "distant master silence at 1110.36s must be rejected for boundary 1102.3s"
        );

        // 2. End-to-end dub classification + render must pin t_cut at ~1100.5s.
        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 20.0;
        cfg.smooth_gaps = false;
        cfg.master_anchor_wav = Some(master_path.clone());

        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
        let mut master_reader = WavStreamReader::open(&master_path).unwrap();
        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master_silences, 20.0);
        let strategies = classify_strategies_for_dub(
            &map,
            &segs,
            &master_decisions,
            &master_silences,
            &[],
            &mut dub_reader,
            Some(&mut master_reader),
            &cfg,
            1,
        )
        .unwrap();
        match strategies[0] {
            SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => {
                assert!(
                    (snap_master_s - 1100.5).abs() <= 0.05,
                    "expected cut pinned at start of commercial silence (~1100.5s), got {snap_master_s:.3}s"
                );
                assert_eq!(gap_s, 0.0);
            }
            other => panic!("expected InDubSilence at ~1100.5s, got {other:?}"),
        }

        // 3. Full apply_to_dubs must leave NO mute hole over master [1100.55, 1102.25].
        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let synced =
            apply_to_dubs(&dubs, &map, &master_silences, dir.path(), &cfg, &NullReporter).unwrap();
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let active_rms = rms_window(&out.samples, sr, 1100.60, 1102.20);
        assert!(
            active_rms > 0.15,
            "expected active Scene B audio in [1100.60, 1102.20] (no mute hole!), got RMS={active_rms:.4}"
        );
    }

    /// Continuum S01E03 @ 05:26 regression test:
    /// End of opening at 326.0s (`delta = +1.29s`) where `dub_pcm` has a dub-only
    /// studio voiceover ("Versão Brasileira...") in `[325.6 + prev_off, 326.9 + prev_off]`
    /// followed by 1.5s of silence in `dub_pcm` (`[326.9, 328.4]`) before the next
    /// anchor at 329.5s.
    /// Verifies that the discarded window `[t_cut + prev_off, t_cut + next_off]` slides
    /// into the post-voiceover silence (~326.90..328.40), preserving 100% of the studio
    /// voiceover AND exact lip-sync from 328.3s onward — even if a master silence exists
    /// at 326.0s.
    #[test]
    fn studio_voiceover_in_dub_only_is_preserved_across_positive_delta() {
        use crate::correlation::BoundaryAnchorGuard;

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 2_000u32;
        let spec = float_spec(1, sr);
        let prev_off = 0.0_f64;
        let next_off = 1.29_f64; // delta = +1.29s
        let boundary_master_s = 326.0_f64;
        let total_master_s = 340.0_f64;
        let donor_frames = ((total_master_s + next_off + 2.0) * sr as f64) as usize;

        // Build dub_pcm:
        // [0..325.6): opening theme
        // [325.6..326.9): studio voiceover ("Versão Brasileira...") -> strong speech RMS > -25 dBFS
        // [326.9..328.4): 1.5 s silence in dub_pcm
        // [328.4..end): Scene B dialog/audio
        let mut dub = vec![0.0_f32; donor_frames];
        let vo_start = ((325.6 + prev_off) * sr as f64).round() as usize;
        let vo_end = ((326.9 + prev_off) * sr as f64).round() as usize;
        let sil_end = ((328.4 + prev_off) * sr as f64).round() as usize;
        for (f, slot) in dub.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            if f < vo_start {
                *slot = (2.0 * std::f32::consts::PI * 160.0 * t).sin() * 0.20;
            } else if f < vo_end {
                // Distinct studio voiceover waveform (RMS ≈ 0.18 > speech_db = -25 dBFS ≈ 0.056).
                *slot = (2.0 * std::f32::consts::PI * 275.0 * t).sin() * 0.25;
            } else if f >= sil_end {
                // Distinct Scene B waveform.
                *slot = (2.0 * std::f32::consts::PI * 410.0 * t).sin() * 0.30;
            }
        }
        let dub_path = dir.path().join("donor_dub_vo.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: prev_off as f32,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: total_master_s as f32,
                    donor_offset_s: next_off as f32,
                },
            ],
            master_duration_s: total_master_s as f32,
            anchor_count: 40,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_master_s as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 310.0,
                prev_anchor_window_s: 10.0, // center 315.0 -> guard_lo 315.5
                next_anchor_start_s: 329.5,
                next_anchor_window_s: 4.0, // center 331.5 -> guard_hi 331.0 (cand_hi capped at 329.5)
            }],
        };

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 20.0;
        cfg.smooth_gaps = false;

        // Test BOTH: (a) no master silence at 326.0s, and (b) misleading master silence
        // centred at 326.0s (which A2 must reject because dub_pcm has voiceover there!).
        for (label, master_silences) in [
            ("no_master_silence", Vec::new()),
            (
                "misleading_master_silence_over_voiceover",
                vec![SilenceInterval {
                    start_s: 325.2,
                    end_s: 326.8, // width 1.6s >= 1.29s, center 326.0s -> sits right on dub voiceover!
                }],
            ),
        ] {
            let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
            let segs = build_segments(&map);
            let master_decisions = master_snap_per_boundary(&map, &master_silences, 20.0);
            let strategies = classify_strategies_for_dub(
                &map,
                &segs,
                &master_decisions,
                &master_silences,
                &[],
                &mut dub_reader,
                None,
                &cfg,
                1,
            )
            .unwrap();

            let t_cut = match strategies[0] {
                SpliceStrategy::InDubSilence {
                    snap_master_s,
                    gap_s,
                } => {
                    assert_eq!(gap_s, 0.0);
                    snap_master_s
                }
                other => panic!("[{label}] expected InDubSilence past voiceover, got {other:?}"),
            };

            let d0 = t_cut + prev_off;
            let d1 = t_cut + next_off;
            assert!(
                d0 >= 326.89 && d1 <= 328.41,
                "[{label}] discarded slice [{d0:.3}, {d1:.3}] must fall inside post-voiceover silence [326.90, 328.40]"
            );
        }

        // Render full synced output and verify:
        // 1) 100% of studio voiceover [325.60, 326.90) is preserved sample-for-sample.
        // 2) From master 328.30s onward, output matches Scene B at donor offset +1.29s.
        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &NullReporter).unwrap();
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();

        for f in vo_start..vo_end {
            assert!(
                (out.samples[f] - dub[f]).abs() < 1e-5,
                "studio voiceover sample mismatch at frame {f} ({:.3}s): out={} vs dub={}",
                f as f64 / sr as f64,
                out.samples[f],
                dub[f]
            );
        }

        let sync_check_lo = (328.3 * sr as f64).round() as usize;
        let sync_check_hi = (335.0 * sr as f64).round() as usize;
        let next_off_frames = (next_off * sr as f64).round() as usize;
        for f in sync_check_lo..sync_check_hi {
            assert!(
                (out.samples[f] - dub[f + next_off_frames]).abs() < 1e-5,
                "post-cut lip-sync mismatch at master frame {f} ({:.3}s)",
                f as f64 / sr as f64
            );
        }
    }

    /// Part B3 / Part C mandatory test:
    /// Validates that direct streaming encode via FFmpeg `stdin` (`pipe:0`) produces
    /// a valid encoded file (`.eac3` / `.flac`) in `$TMPDIR` with duration matching
    /// the traditional WAV path, without writing an intermediate WAV file.
    #[test]
    fn streaming_pipe_encode_matches_wav_path_duration() {
        let has_ffmpeg = crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !has_ffmpeg {
            eprintln!("skipping pipe encode test: ffmpeg not in PATH");
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let donor_dur_s = 3.5_f64;
        let master_dur_s = 3.0_f64;
        let donor_frames = (donor_dur_s * sr as f64).round() as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels as usize);
        for f in 0..donor_frames {
            let t = f as f64 / sr as f64;
            donor.push((2.0 * std::f64::consts::PI * 330.0 * t).sin() as f32 * 0.35);
            donor.push((2.0 * std::f64::consts::PI * 440.0 * t).cos() as f32 * 0.30);
        }
        let donor_path = dir.path().join("donor_dub_0.wav");
        wav::write_interleaved_f32(&donor_path, &donor, &float_spec(channels, sr)).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 1.5,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 1.5,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: 0.25,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
        };
        let dubs = vec![ExtractedDub {
            donor_index: 0,
            wav: donor_path,
        }];

        // 1. Traditional WAV path.
        let wav_dir = dir.path().join("wav_out");
        std::fs::create_dir_all(&wav_dir).unwrap();
        let mut cfg_wav = test_splice_cfg();
        cfg_wav.smooth_gaps = false;
        cfg_wav.direct_encode = None;
        let synced_wav =
            apply_to_dubs(&dubs, &map, &[], &wav_dir, &cfg_wav, &NullReporter).unwrap();
        assert!(!synced_wav[0].pre_encoded);
        let wav_info = wav::probe_frames(&synced_wav[0].wav).unwrap();
        let wav_dur_s = wav_info.frames as f64 / wav_info.sample_rate as f64;

        // 2. Direct pipe encode path (FLAC + E-AC3 + Opus) without intermediate WAV.
        for codec in [DubCodec::Flac, DubCodec::Eac3, DubCodec::Opus] {
            let pipe_dir = dir.path().join(format!("pipe_{}", codec.ffmpeg_name()));
            std::fs::create_dir_all(&pipe_dir).unwrap();
            let mut cfg_pipe = test_splice_cfg();
            cfg_pipe.smooth_gaps = false;
            cfg_pipe.direct_encode = Some(DirectEncodeConfig {
                codec,
                bitrate_override_kbps: None,
                opus_complexity: crate::cli::DEFAULT_OPUS_COMPLEXITY,
                audio_filter: None,
            });
            let synced_pipe =
                apply_to_dubs(&dubs, &map, &[], &pipe_dir, &cfg_pipe, &NullReporter).unwrap();
            assert!(synced_pipe[0].pre_encoded);
            assert!(synced_pipe[0].wav.exists());
            assert!(
                !pipe_dir.join("synced_dub_0.wav").exists(),
                "pipe encode must NOT create an intermediate WAV on disk"
            );

            // Decode encoded stream via ffmpeg into a probe WAV to verify valid bitstream + duration.
            let decoded_wav = pipe_dir.join("decoded_check.wav");
            let dec = crate::binpath::ffmpeg_command()
                .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
                .arg(&synced_pipe[0].wav)
                .args(["-c:a", "pcm_f32le", "-f", "wav"])
                .arg(&decoded_wav)
                .output()
                .expect("decode pipe output");
            assert!(
                dec.status.success(),
                "pipe-encoded {} failed decode: {}",
                codec.ffmpeg_name(),
                String::from_utf8_lossy(&dec.stderr)
            );
            let dec_info = wav::probe_frames(&decoded_wav).unwrap();
            assert_eq!(dec_info.channels, channels);
            assert_eq!(dec_info.sample_rate, sr);
            let pipe_dur_s = dec_info.frames as f64 / dec_info.sample_rate as f64;
            assert!(
                (pipe_dur_s - wav_dur_s).abs() < 0.05,
                "pipe-encoded {} duration {:.4}s diverged from WAV path {:.4}s",
                codec.ffmpeg_name(),
                pipe_dur_s,
                wav_dur_s
            );
        }
    }

    #[test]
    fn bulk_s16le_passthrough_bit_exact_and_crossfades_2ch_and_51_riff_and_rf64() {
        struct S16CaptureSink {
            channels: usize,
            out_i16: Vec<i16>,
            raw_s16_bytes_written: usize,
            f32_samples_written: usize,
            silence_frames_written: usize,
        }

        impl PcmBlockSink for S16CaptureSink {
            fn write_raw_le_f32_bytes(&mut self, _bytes: &[u8]) -> Result<()> {
                panic!("unexpected raw f32 write for s16le source");
            }
            fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
                assert_eq!(bytes.len() % 2, 0);
                self.raw_s16_bytes_written += bytes.len();
                for c in bytes.chunks_exact(2) {
                    self.out_i16.push(i16::from_le_bytes([c[0], c[1]]));
                }
                Ok(())
            }
            fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
                self.f32_samples_written += samples.len();
                for &s in samples {
                    let v = (s.clamp(-1.0, 1.0) * 32_767.0_f32).round() as i16;
                    self.out_i16.push(v);
                }
                Ok(())
            }
            fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
                self.silence_frames_written += frame_count;
                self.out_i16
                    .resize(self.out_i16.len() + frame_count * self.channels, 0);
                Ok(())
            }
            fn finalize(self) -> Result<()> {
                Ok(())
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let donor_dur_s = 3.0_f64;
        let master_dur_s = 2.4_f64;
        let donor_frames = (donor_dur_s * sr as f64).round() as usize;
        let total_master_frames = (master_dur_s * sr as f64).round() as usize;
        let xfade_s = 0.010_f64; // 10 ms = 480 frames
        let xfade_frames = (xfade_s * sr as f64).round() as usize;

        // 2 segments meeting via 10 ms HardCut crossfade at t = 1.2s (offset 0.0s -> +0.4s),
        // with lead-in silence [0..0.15s] and tail-out silence [2.25..2.40s].
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 1.2,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 1.2,
                master_end_s: master_dur_s,
                donor_offset_s: 0.4,
            },
        ];
        apply_segment_geometry(
            &mut segs,
            &[SpliceStrategy::AtBoundary { gap_s: 0.0 }],
            xfade_s,
        );

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.crossfade_ms = 10;

        for &(label, channels, use_rf64, extensible) in &[
            ("riff_2ch", 2u16, false, false),
            ("rf64_2ch", 2u16, true, false),
            ("riff_51", 6u16, false, true),
            ("rf64_51", 6u16, true, true),
        ] {
            let ch = channels as usize;
            // Generate distinct per-channel waveforms so channel-alignment bugs are impossible to miss.
            let mut donor_i16 = Vec::with_capacity(donor_frames * ch);
            for f in 0..donor_frames {
                let t = f as f64 / sr as f64;
                for c in 0..ch {
                    let freq = 220.0 + 95.0 * c as f64;
                    let v = ((2.0 * std::f64::consts::PI * freq * t).sin() * 18_000.0).round() as i16;
                    donor_i16.push(v);
                }
            }
            let in_path = dir.path().join(format!("donor_{label}.wav"));
            wav::write_interleaved_s16_with_format(
                &in_path,
                &donor_i16,
                channels,
                sr,
                use_rf64,
                extensible,
            )
            .unwrap();

            let mut reader = WavStreamReader::open(&in_path).unwrap();
            assert!(reader.is_raw_s16le(), "{label}");
            let mut sink = S16CaptureSink {
                channels: ch,
                out_i16: Vec::with_capacity(total_master_frames * ch),
                raw_s16_bytes_written: 0,
                f32_samples_written: 0,
                silence_frames_written: 0,
            };

            // Render via a borrowing wrapper so we can inspect sink counters after finalize.
            struct RefSink<'a>(&'a mut S16CaptureSink);
            impl PcmBlockSink for RefSink<'_> {
                fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> Result<()> {
                    self.0.write_raw_le_f32_bytes(bytes)
                }
                fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
                    self.0.write_raw_s16le_bytes(bytes)
                }
                fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
                    self.0.write_samples(samples)
                }
                fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
                    self.0.write_silence_frames(frame_count)
                }
                fn finalize(self) -> Result<()> {
                    Ok(())
                }
            }

            render_and_fill_streaming_to_sink(
                &mut reader,
                RefSink(&mut sink),
                &segs,
                master_dur_s,
                0.15,
                2.25,
                xfade_s,
                &cfg,
                dir.path(),
                0,
            )
            .unwrap();

            assert_eq!(sink.out_i16.len(), total_master_frames * ch, "{label}: output length");
            let total_active_bytes = ((2.10 * sr as f64) as usize) * ch * 2;
            assert!(
                sink.raw_s16_bytes_written > total_active_bytes * 70 / 100,
                "[{label}] expected bulk raw s16le passthrough for continuous spans (raw={} bytes, f32={} samples)",
                sink.raw_s16_bytes_written,
                sink.f32_samples_written
            );
            assert!(sink.silence_frames_written > 0, "{label}: lead-in/tail-out silence");

            // 1. Lead-in [0..0.15s) and tail-out [2.25..2.40s) must be exact digital zero.
            let valid_lo = (0.15 * sr as f64).round() as usize;
            let valid_hi = (2.25 * sr as f64).round() as usize;
            assert!(sink.out_i16[..valid_lo * ch].iter().all(|&s| s == 0), "{label}: lead-in");
            assert!(sink.out_i16[valid_hi * ch..].iter().all(|&s| s == 0), "{label}: tail-out");

            // 2. Continuous unity-gain interior of Segment 0 must be BIT-EXACT (`==`).
            let seg0_check_lo = valid_lo;
            let seg0_check_hi = ((1.2 - xfade_s) * sr as f64).round() as usize;
            assert_eq!(
                &sink.out_i16[seg0_check_lo * ch..seg0_check_hi * ch],
                &donor_i16[seg0_check_lo * ch..seg0_check_hi * ch],
                "[{label}] Segment 0 continuous interior must be bit-exact"
            );

            // 3. Continuous unity-gain interior of Segment 1 (past the 10 ms fade-in) must be BIT-EXACT.
            let seg1_offset_frames = (0.4 * sr as f64).round() as usize;
            let seg1_check_lo = ((1.2 + 0.40) * sr as f64).round() as usize; // well past fade block
            let seg1_check_hi = valid_hi;
            assert_eq!(
                &sink.out_i16[seg1_check_lo * ch..seg1_check_hi * ch],
                &donor_i16[(seg1_check_lo + seg1_offset_frames) * ch
                    ..(seg1_check_hi + seg1_offset_frames) * ch],
                "[{label}] Segment 1 continuous interior must be bit-exact"
            );

            // 4. Crossfade window around t = 1.2s must smoothly match equal-power blend (±2 LSB).
            let xfade_start = ((1.2 - xfade_s * 0.5) * sr as f64).round() as usize;
            for k in 0..xfade_frames {
                let dst_f = xfade_start + k;
                let t_in = (k as f32 + 0.5) / xfade_frames as f32;
                let t_out = ((xfade_frames - 1 - k) as f32 + 0.5) / xfade_frames as f32;
                let g_in = (t_in * std::f32::consts::FRAC_PI_2).sin();
                let g_out = (t_out * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..ch {
                    let s0 = donor_i16[dst_f * ch + c] as f32 / 32_768.0_f32;
                    let s1 = donor_i16[(dst_f + seg1_offset_frames) * ch + c] as f32 / 32_768.0_f32;
                    let expected = ((s0 * g_out + s1 * g_in).clamp(-1.0, 1.0) * 32_767.0_f32).round() as i32;
                    let got = sink.out_i16[dst_f * ch + c] as i32;
                    assert!(
                        (got - expected).abs() <= 2,
                        "[{label}] crossfade mismatch at k={k} ch={c}: got {got}, expected {expected}"
                    );
                }
            }
        }
    }

    /// Smash-cut regression test (`00:19.5125` vs `00:20.040`, `delta = +0.959s`, 6 ms slack):
    /// Donor has speech up to `20.040s` with a deceptive 50 ms micropause at `19.51s`,
    /// a tight silence pocket `[20.040s .. 21.005s]` (`0.965s`, only 6 ms wider than `delta`),
    /// and an abrupt `-12 dBFS` attack at `21.005s`.
    /// Verifies that the 5 ms prefix-sum selector places the cut inside `[20.040s .. 20.046s]`,
    /// preserving 100% of the final speech (`19.56s..20.04s`) without catching the `21.005s` attack
    /// — even if a misleading master silence exists at `19.51s`.
    #[test]
    fn positive_delta_smash_cut_preserves_speech_inside_6ms_slack_pocket() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let boundary_master_s = 19.5125_f64;
        let delta_s = 0.959_f64;
        let master_dur_s = 30.0_f64;
        let donor_frames = ((master_dur_s + delta_s + 1.0) * sr as f64).round() as usize;

        // Amplitudes for sine waves: RMS = amp / sqrt(2)
        // -18 dBFS speech -> amp ≈ 0.178; -12 dBFS abrupt attack -> amp ≈ 0.355.
        let speech_amp = 10_f32.powf(-18.0 / 20.0) * std::f32::consts::SQRT_2;
        let attack_amp = 10_f32.powf(-12.0 / 20.0) * std::f32::consts::SQRT_2;

        let mut dub = vec![0.0_f32; donor_frames];
        let pause_lo = (19.485 * sr as f64).round() as usize;
        let pause_hi = (19.535 * sr as f64).round() as usize; // 50 ms deceptive micropause around 19.51s
        let speech_end = (20.040 * sr as f64).round() as usize;
        let attack_start = (21.005 * sr as f64).round() as usize; // 0.965s pocket (6 ms slack!)

        for (f, slot) in dub.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            if f < pause_lo || (f >= pause_hi && f < speech_end) {
                *slot = (2.0 * std::f32::consts::PI * 240.0 * t).sin() * speech_amp;
            } else if f >= attack_start {
                *slot = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * attack_amp;
            }
        }
        let dub_path = dir.path().join("donor_smash_cut.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 8.0;
        cfg.crossfade_ms = 10;
        cfg.smooth_gaps = false;

        // Test both with no master silence (smash cut) and with a misleading master silence at 19.51s.
        for (label, master_silences) in [
            ("smash_cut_no_master_silence", Vec::new()),
            (
                "misleading_master_silence_at_19_51",
                vec![SilenceInterval {
                    start_s: 19.00,
                    end_s: 20.02, // center = 19.51s, width = 1.02s >= delta -> must be rejected by dub guard!
                }],
            ),
        ] {
            let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
            let segs = build_segments(&map);
            let master_decisions = master_snap_per_boundary(&map, &master_silences, 8.0);
            let strategies = classify_strategies_for_dub(
                &map,
                &segs,
                &master_decisions,
                &master_silences,
                &[],
                &mut dub_reader,
                None,
                &cfg,
                1,
            )
            .unwrap();

            let t_cut = match strategies[0] {
                SpliceStrategy::InDubSilence {
                    snap_master_s,
                    gap_s,
                } => {
                    assert_eq!(gap_s, 0.0);
                    snap_master_s
                }
                other => panic!("[{label}] expected InDubSilence in [20.040..20.046], got {other:?}"),
            };

            assert!(
                (20.040..=20.046).contains(&t_cut),
                "[{label}] expected cut inside [20.040, 20.046], got {t_cut:.4}s (d_end={:.4}s)",
                t_cut + delta_s
            );
        }

        // Full render must preserve the final speech `[19.56s .. 20.035s]` intact and jump cleanly
        // into the `21.005s` attack without cutting into it prematurely.
        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &NullReporter).unwrap();
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();

        let speech_check_lo = (19.56 * sr as f64).round() as usize;
        let speech_check_hi = (20.035 * sr as f64).round() as usize;
        for f in speech_check_lo..speech_check_hi {
            assert!(
                (out.samples[f] - dub[f]).abs() < 1e-5,
                "speech sample mismatch at {:.4}s: out={} vs dub={}",
                f as f64 / sr as f64,
                out.samples[f],
                dub[f]
            );
        }
        let attack_rms = rms_window(&out.samples, sr, 20.055, 20.200);
        assert!(
            attack_rms > 0.20,
            "expected post-cut Scene B attack audio after 20.055s, got RMS={attack_rms:.4}"
        );
    }

    /// Real-world `00:19.51` vs `00:20.05` (`delta = +0.96s`) regression test:
    /// Speech up to `20.05s` with a 60 ms breathing micropause at `19.51s` and commercial silence
    /// in `[20.05s .. 21.01s]` -> must cut at `~20.05s` and preserve 100% of speech in `[19.57s..20.05s]`.
    #[test]
    fn positive_delta_real_0019_vs_0020_preserves_final_word() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let boundary_master_s = 19.51_f64;
        let delta_s = 0.96_f64;
        let master_dur_s = 30.0_f64;
        let donor_frames = ((master_dur_s + delta_s + 1.0) * sr as f64).round() as usize;

        let speech_amp = 10_f32.powf(-18.0 / 20.0) * std::f32::consts::SQRT_2;
        let mut dub = vec![0.0_f32; donor_frames];
        let pause_lo = (19.48 * sr as f64).round() as usize;
        let pause_hi = (19.54 * sr as f64).round() as usize; // 60 ms micropause at 19.51s
        let speech_end = (20.05 * sr as f64).round() as usize;
        let comm_end = (21.01 * sr as f64).round() as usize;

        for (f, slot) in dub.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            if f < pause_lo || (f >= pause_hi && f < speech_end) {
                *slot = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * speech_amp;
            } else if f >= comm_end {
                *slot = (2.0 * std::f32::consts::PI * 350.0 * t).sin() * speech_amp;
            }
        }
        let dub_path = dir.path().join("donor_0019_0020.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 8.0;
        cfg.crossfade_ms = 10;
        cfg.smooth_gaps = false;

        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
        let segs = build_segments(&map);
        let strategies = classify_strategies_for_dub(
            &map,
            &segs,
            &[None],
            &[],
            &[],
            &mut dub_reader,
            None,
            &cfg,
            1,
        )
        .unwrap();

        match strategies[0] {
            SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => {
                assert_eq!(gap_s, 0.0);
                assert!(
                    (snap_master_s - 20.05).abs() <= 0.015,
                    "expected cut near 20.05s, got {snap_master_s:.4}s"
                );
            }
            other => panic!("expected InDubSilence near 20.05s, got {other:?}"),
        }

        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &NullReporter).unwrap();
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let rms_final_word = rms_window(&out.samples, sr, 19.57, 20.045);
        let expected_rms = 10_f32.powf(-18.0 / 20.0);
        assert!(
            (rms_final_word - expected_rms).abs() < 0.01,
            "final word [19.57..20.045] must be preserved intact: got RMS={rms_final_word:.4}, expected ~{expected_rms:.4}"
        );
    }

    /// Distant-pause anti-regression test:
    /// Real transition at `20.0s` (`delta = +1.0s`, `snap_radius_s = 8.0s`) has a light musical
    /// tail (`-30 dBFS`) in `[20.0s .. 21.0s]`, while a dead-silent dramatic pause (`-60 dBFS`)
    /// sits 6.5 s inside the next scene at `[26.5s .. 27.5s]` (also checked for a wider `[26.0..28.0]`).
    /// Progressive distance penalty must NEVER pull the cut to `26.5s`; it must stay at `~20.0s`.
    #[test]
    fn positive_delta_distant_dramatic_pause_never_beats_nearby_music_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let boundary_master_s = 20.0_f64;
        let delta_s = 1.0_f64;
        let master_dur_s = 32.0_f64;
        let donor_frames = ((master_dur_s + delta_s + 1.0) * sr as f64).round() as usize;

        let speech_amp = 10_f32.powf(-18.0 / 20.0) * std::f32::consts::SQRT_2;
        let music_tail_amp = 10_f32.powf(-30.0 / 20.0) * std::f32::consts::SQRT_2;
        let quiet_pause_amp = 10_f32.powf(-60.0 / 20.0) * std::f32::consts::SQRT_2;

        for (label, pause_start_s, pause_end_s) in [
            ("exact_1s_distant_pause", 26.5_f64, 27.5_f64),
            ("wide_2s_distant_pause", 26.0_f64, 28.0_f64),
        ] {
            let mut dub = vec![0.0_f32; donor_frames];
            let tail_lo = (20.0 * sr as f64).round() as usize;
            let tail_hi = (21.0 * sr as f64).round() as usize;
            let pause_lo = (pause_start_s * sr as f64).round() as usize;
            let pause_hi = (pause_end_s * sr as f64).round() as usize;

            for (f, slot) in dub.iter_mut().enumerate() {
                let t = f as f32 / sr as f32;
                if f >= tail_lo && f < tail_hi {
                    *slot = (2.0 * std::f32::consts::PI * 300.0 * t).sin() * music_tail_amp;
                } else if f >= pause_lo && f < pause_hi {
                    *slot = (2.0 * std::f32::consts::PI * 120.0 * t).sin() * quiet_pause_amp;
                } else {
                    *slot = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * speech_amp;
                }
            }
            let dub_path = dir.path().join(format!("donor_distant_{label}.wav"));
            wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

            let map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: boundary_master_s as f32,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: boundary_master_s as f32,
                        master_end_s: master_dur_s as f32,
                        donor_offset_s: delta_s as f32,
                    },
                ],
                master_duration_s: master_dur_s as f32,
                anchor_count: 10,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: master_dur_s as f32,
                boundary_guards: Vec::new(),
            };

            let mut cfg = test_splice_cfg();
            cfg.snap_radius_s = 8.0;
            cfg.crossfade_ms = 10;
            cfg.smooth_gaps = false;

            let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
            let segs = build_segments(&map);
            let strategies = classify_strategies_for_dub(
                &map,
                &segs,
                &[None],
                &[],
                &[],
                &mut dub_reader,
                None,
                &cfg,
                1,
            )
            .unwrap();

            match strategies[0] {
                SpliceStrategy::InDubSilence {
                    snap_master_s,
                    gap_s,
                } => {
                    assert_eq!(gap_s, 0.0);
                    assert!(
                        (snap_master_s - 20.0).abs() <= 0.05,
                        "[{label}] distant pause pulled cut away from real transition 20.0s to {snap_master_s:.3}s"
                    );
                }
                SpliceStrategy::AtBoundary { gap_s } => {
                    assert_eq!(gap_s, 0.0);
                }
                other => panic!("[{label}] unexpected strategy {other:?}"),
            }
        }
    }

    /// Confirms zero regression for `delta_s < 0` (silence insertion path):
    /// both `InMasterSilence` and `InDubSilence` (`select_negative_delta_dub_cut`) keep exact
    /// gap insertion geometry and snap selection.
    #[test]
    fn negative_delta_silence_insertion_behavior_unchanged() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let master_dur_s = 25.0_f64;
        let boundary_master_s = 12.0_f64;
        let delta_s = -1.0_f64;
        let donor_frames = (master_dur_s * sr as f64).round() as usize;

        // Continuous audio everywhere EXCEPT a quiet pocket in donor around 11.8..12.2s
        // (matching mid_off = -0.5 -> master t ≈ 12.5s).
        let mut dub = vec![0.25_f32; donor_frames];
        let q_lo = (11.7 * sr as f64).round() as usize;
        let q_hi = (12.3 * sr as f64).round() as usize;
        for slot in &mut dub[q_lo..q_hi] {
            *slot = 0.0;
        }
        let dub_path = dir.path().join("donor_neg_delta.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 8.0;
        cfg.smooth_gaps = false;

        // 1. With a qualifying master silence [11.0..13.0] -> InMasterSilence at 12.0s, gap_s = 1.0s.
        let master_silences = vec![SilenceInterval {
            start_s: 11.0,
            end_s: 13.0,
        }];
        let master_decisions = master_snap_per_boundary(&map, &master_silences, 8.0);
        let segs = build_segments(&map);
        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
        let strats_master = classify_strategies_for_dub(
            &map,
            &segs,
            &master_decisions,
            &master_silences,
            &[],
            &mut dub_reader,
            None,
            &cfg,
            1,
        )
        .unwrap();
        match strats_master[0] {
            SpliceStrategy::InMasterSilence {
                snap_master_s,
                gap_s,
            } => {
                assert!((snap_master_s - 12.0).abs() < 1e-6);
                assert!((gap_s - 1.0).abs() < 1e-6);
            }
            other => panic!("expected InMasterSilence for delta < 0, got {other:?}"),
        }

        // 2. Without master silence -> InDubSilence via select_negative_delta_dub_cut, gap_s = 1.0s.
        let strats_dub = classify_strategies_for_dub(
            &map,
            &segs,
            &[None],
            &[],
            &[],
            &mut dub_reader,
            None,
            &cfg,
            1,
        )
        .unwrap();
        match strats_dub[0] {
            SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => {
                assert!((gap_s - 1.0).abs() < 1e-6);
                assert!(
                    (12.2..=12.8).contains(&snap_master_s),
                    "expected negative-delta dub snap inside quiet pocket (~12.5s), got {snap_master_s:.3}s"
                );
            }
            other => panic!("expected InDubSilence for delta < 0, got {other:?}"),
        }
    }

    /// Real Continuum S01E06 `17s..24s` measured profile regression test:
    /// `boundary_master_s = 19.5125`, `off_a = -0.7569509`, `off_b = +0.20232813`
    /// (`delta = +0.95927906`), flanking opening anchor centered at `21.0s` (and `20.01s`).
    ///
    /// Measured donor PT-BR profile:
    /// - Active speech `-22..-26 dBFS` up to `t_donor = 20.115s` (`t_master = 20.872s`),
    /// - 5 ms fade at `t_donor = 20.120s` (`-36.7 dBFS`),
    /// - Digital silence (`-78 dBFS`) in `[20.125s..21.215s]` (`1.090 s` > `delta`),
    /// - Scene 2 entry at `t_donor = 21.220s` (`-45 dBFS`) / `21.225s` (`-24 dBFS`),
    /// - Continuous active master anchor (`-15 dBFS`).
    ///
    /// Verifies that:
    /// 1. `snap_search_bounds` is NOT prematurely clamped to `20.50s` or `19.5125s` by the
    ///    flanking 8 s anchor window center, while `delta <= 0` clamping remains untouched.
    /// 2. `apply_to_dubs` places `effective_cut_master_s` AFTER the complete PT-BR speech
    ///    end (`~20.89s`), preserving 100% of the final line `[20.50s..20.87s]`.
    #[test]
    fn positive_delta_s01e06_real_17_to_24s_profile_escapes_anchor_clamp_and_preserves_speech() {
        use crate::correlation::BoundaryAnchorGuard;

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(2, sr);
        let mono_spec = float_spec(1, sr);
        let off_a = -0.756_950_9_f64;
        let off_b = 0.202_328_13_f64;
        let boundary_master_s = 19.5125_f64;
        let master_dur_s = 25.0_f64;
        let donor_frames = ((master_dur_s + off_b + 1.0) * sr as f64).round() as usize;
        let master_frames = (master_dur_s * sr as f64).round() as usize;

        let db_amp = |db: f32| -> f32 { 10_f32.powf(db / 20.0) * std::f32::consts::SQRT_2 };
        let speech_amp = db_amp(-23.0);
        let fade_amp = db_amp(-36.7);
        let floor_amp = db_amp(-78.0);
        let scene2_ramp_amp = db_amp(-45.0);
        let scene2_amp = db_amp(-22.0);
        let master_amp = db_amp(-15.0);

        // Donor PT-BR stereo waveform matching measured 10 ms / 5 ms dBFS profile.
        let mut dub = vec![0.0_f32; donor_frames * 2];
        let speech_end_f = (20.120 * sr as f64).round() as usize;
        let fade_end_f = (20.125 * sr as f64).round() as usize;
        let sil_end_f = (21.220 * sr as f64).round() as usize;
        let ramp_end_f = (21.225 * sr as f64).round() as usize;
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            let s = if f < speech_end_f {
                (2.0 * std::f32::consts::PI * 230.0 * t).sin() * speech_amp
            } else if f < fade_end_f {
                (2.0 * std::f32::consts::PI * 230.0 * t).sin() * fade_amp
            } else if f < sil_end_f {
                (2.0 * std::f32::consts::PI * 60.0 * t).sin() * floor_amp
            } else if f < ramp_end_f {
                (2.0 * std::f32::consts::PI * 340.0 * t).sin() * scene2_ramp_amp
            } else {
                (2.0 * std::f32::consts::PI * 340.0 * t).sin() * scene2_amp
            };
            dub[f * 2] = s;
            dub[f * 2 + 1] = s;
        }
        let dub_path = dir.path().join("s01e06_donor_dub.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        // Continuous active master anchor (-15 dBFS across 17..24s).
        let mut master = vec![0.0_f32; master_frames];
        for (f, slot) in master.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            *slot = (2.0 * std::f32::consts::PI * 260.0 * t).sin() * master_amp;
        }
        let master_path = dir.path().join("s01e06_master_anchor.wav");
        wav::write_interleaved_f32(&master_path, &master, &mono_spec).unwrap();

        // Test both real anchor centers that previously clamped prematurely: 21.0s (-> 20.50s)
        // and 20.01s (-> 19.5125s).
        for next_center_s in [21.0_f32, 20.01_f32] {
            let map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: boundary_master_s as f32,
                        donor_offset_s: off_a as f32,
                    },
                    Segment {
                        master_start_s: boundary_master_s as f32,
                        master_end_s: master_dur_s as f32,
                        donor_offset_s: off_b as f32,
                    },
                ],
                master_duration_s: master_dur_s as f32,
                anchor_count: 20,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: master_dur_s as f32,
                boundary_guards: vec![BoundaryAnchorGuard {
                    prev_anchor_start_s: 12.0,
                    prev_anchor_window_s: 8.0, // center 16.0s
                    next_anchor_start_s: next_center_s - 4.0,
                    next_anchor_window_s: 8.0, // center = next_center_s
                }],
            };

            let (lo, hi) = snap_search_bounds(&map, 0, 30.0);
            assert!(
                lo <= boundary_master_s - 2.5 + 1e-6 && hi >= boundary_master_s + 2.5 - 1e-6,
                "positive-delta snap_search_bounds must guarantee ±2.5s reach despite next_c={next_center_s}, got [{lo:.3}, {hi:.3}]"
            );

            let mut cfg = test_splice_cfg();
            cfg.snap_radius_s = 30.0;
            cfg.crossfade_ms = 10;
            cfg.smooth_gaps = false;
            cfg.master_anchor_wav = Some(master_path.clone());

            let dubs = vec![ExtractedDub {
                donor_index: 1,
                wav: dub_path.clone(),
            }];
            let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &NullReporter).unwrap();
            assert_eq!(synced[0].effective_cuts_master_s.len(), 1);
            let eff_cut = synced[0].effective_cuts_master_s[0];
            assert!(
                (20.880..=20.930).contains(&eff_cut),
                "next_c={next_center_s}: expected effective_cut_master_s right after PT-BR speech end (~20.89s), got {eff_cut:.4}s"
            );

            // Verify 100% of final speech [20.50s..20.87s] is preserved sample-for-sample.
            let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
            let check_lo = (20.50 * sr as f64).round() as usize;
            let check_hi = (20.870 * sr as f64).round() as usize;
            let donor_shift = (off_a * sr as f64).round() as i64;
            for f in check_lo..check_hi {
                let df = (f as i64 + donor_shift) as usize;
                assert!(
                    (out.samples[f * 2] - dub[df * 2]).abs() < 1e-5,
                    "next_c={next_center_s}: final line truncated at master {:.4}s",
                    f as f64 / sr as f64
                );
            }
            // Verify Scene 2 audio enters cleanly after 21.03s master.
            let scene2_rms = rms_window(
                &out.samples.iter().step_by(2).copied().collect::<Vec<_>>(),
                sr,
                21.04,
                21.30,
            );
            assert!(
                scene2_rms > 0.05,
                "expected active Scene 2 audio in [21.04..21.30], got RMS={scene2_rms:.4}"
            );
        }

        // Confirm delta <= 0 anchor clamping stays 100% unchanged.
        let neg_map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 19.5125,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 19.5125,
                    master_end_s: 25.0,
                    donor_offset_s: -0.96,
                },
            ],
            master_duration_s: 25.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 25.0,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 12.0,
                prev_anchor_window_s: 8.0, // center 16.0 -> lo = 16.5
                next_anchor_start_s: 17.0,
                next_anchor_window_s: 8.0, // center 21.0 -> hi = 20.5
            }],
        };
        let (neg_lo, neg_hi) = snap_search_bounds(&neg_map, 0, 30.0);
        assert!((neg_lo - 16.5).abs() < 1e-6);
        assert!((neg_hi - 20.5).abs() < 1e-6);
    }

    /// PT-BR final-syllable decay tail (`-36..-44 dBFS`, below `speech_db`) + short pocket
    /// (`0.80s < delta = 0.96s`) vs abrupt `-12 dBFS` next-scene attack:
    /// Verifies that `d_start` NEVER clips the character's decaying final syllable to dodge
    /// the loud `-12 dBFS` attack at `d_end` — instead `d_start` lands right after the complete
    /// decay tail (`>= 20.250s`), absorbing the missing `160 ms` in `d_end`.
    #[test]
    fn positive_delta_protects_final_syllable_decay_tail_when_pocket_shorter_than_delta() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let boundary_master_s = 19.5125_f64;
        let delta_s = 0.96_f64;
        let master_dur_s = 28.0_f64;
        let donor_frames = ((master_dur_s + delta_s + 1.0) * sr as f64).round() as usize;

        let db_amp = |db: f32| -> f32 { 10_f32.powf(db / 20.0) * std::f32::consts::SQRT_2 };
        let speech_amp = db_amp(-18.0);
        let attack_amp = db_amp(-12.0);

        // [0..20.05): speech (-18 dBFS)
        // [20.05..20.25): continuous final-syllable decay (-36 dBFS -> -44 dBFS, below speech_db=-34!)
        // [20.25..21.05): 0.80 s digital silence pocket (< delta = 0.96 s -> 160 ms short!)
        // [21.05..end): abrupt -12 dBFS next-scene attack
        let mut dub = vec![0.0_f32; donor_frames];
        let speech_end = (20.05 * sr as f64).round() as usize;
        let tail_end = (20.25 * sr as f64).round() as usize;
        let attack_start = (21.05 * sr as f64).round() as usize;
        for (f, slot) in dub.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            if f < speech_end {
                *slot = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * speech_amp;
            } else if f < tail_end {
                let frac = (f - speech_end) as f32 / (tail_end - speech_end) as f32;
                let tail_db = -36.0 - 8.0 * frac; // -36..-44 dBFS
                *slot = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * db_amp(tail_db);
            } else if f >= attack_start {
                *slot = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * attack_amp;
            }
        }
        let dub_path = dir.path().join("donor_short_pocket_tail.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.silence_db = -45.0;
        cfg.speech_db = -34.0;
        cfg.snap_radius_s = 8.0;
        cfg.crossfade_ms = 10;
        cfg.smooth_gaps = false;

        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &NullReporter).unwrap();
        let eff_cut = synced[0].effective_cuts_master_s[0];
        assert!(
            (20.250..=20.270).contains(&eff_cut),
            "expected d_start immediately after complete syllable decay tail (~20.255s), got {eff_cut:.4}s"
        );

        // Verify 100% of both main speech and decaying final syllable [19.80..20.245s] are intact!
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let check_lo = (19.80 * sr as f64).round() as usize;
        let check_hi = (20.245 * sr as f64).round() as usize;
        for f in check_lo..check_hi {
            assert!(
                (out.samples[f] - dub[f]).abs() < 1e-5,
                "syllable decay tail clipped at {:.4}s: out={} vs dub={}",
                f as f64 / sr as f64,
                out.samples[f],
                dub[f]
            );
        }
    }

    /// Continuum S01E03 `37:10` vs `37:13.75` (`delta = +1.43s`) regression test:
    /// Real scene-change commercial pocket (`-75 dBFS` at both splice edges) lies 3.75s
    /// before `boundary_master_s` (`30.0s` vs `33.75s`). After `30.0s`, donor audio returns
    /// quietly (`-44 dBFS`) and ramps up to loud active audio (`-20 dBFS`) across `31.0..36.0s`.
    /// Previously, `snap_search_bounds` clamped at `delta + 1.5s = 2.93s` (`30.82s`), forcing
    /// the cut inside the ramp (`seam0 = -44 dBFS` pasted onto `seam1 = -20 dBFS`), causing an
    /// audible click and volume step.
    ///
    /// Verifies that:
    /// 1. `snap_search_bounds` reaches past `3.75s` despite a nearby `BoundaryAnchorGuard`.
    /// 2. `seam_step_penalty_db` + `select_positive_delta_strategy` picks the silent pocket at
    ///    `~30.0s`, preserving 100% of the quiet entry and natural ramp with zero click/step.
    #[test]
    fn positive_delta_reaches_3_75s_silent_pocket_and_avoids_rising_ambient_step() {
        use crate::correlation::BoundaryAnchorGuard;

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let boundary_master_s = 33.75_f64;
        let delta_s = 1.4312_f64;
        let master_dur_s = 45.0_f64;
        let donor_frames = ((master_dur_s + delta_s + 1.0) * sr as f64).round() as usize;

        let db_amp = |db: f32| -> f32 { 10_f32.powf(db / 20.0) * std::f32::consts::SQRT_2 };
        let scene_a_amp = db_amp(-22.0);
        let pocket_amp = db_amp(-75.0);
        let quiet_entry_amp = db_amp(-44.0);
        let loud_scene_b_amp = db_amp(-20.0);

        // Donor layout (off_a = 0.0, off_b = +1.4312s):
        // [0..29.95): Scene A active (-22 dBFS)
        // [29.95..31.48): Commercial silent pocket (-75 dBFS, covers 30.0..31.4312 cleanly!)
        // [31.48..33.80): Quiet ambient entry (-44 dBFS)
        // [33.80..35.00): Natural rising ramp (-44 dBFS -> -20 dBFS)
        // [35.00..end): Active Scene B (-20 dBFS)
        let mut dub = vec![0.0_f32; donor_frames];
        let p_lo = (29.95 * sr as f64).round() as usize;
        let p_hi = (31.48 * sr as f64).round() as usize;
        let ramp_lo = (33.80 * sr as f64).round() as usize;
        let ramp_hi = (35.00 * sr as f64).round() as usize;
        for (f, slot) in dub.iter_mut().enumerate() {
            let t = f as f32 / sr as f32;
            let amp = if f < p_lo {
                scene_a_amp
            } else if f < p_hi {
                pocket_amp
            } else if f < ramp_lo {
                quiet_entry_amp
            } else if f < ramp_hi {
                let frac = (f - ramp_lo) as f32 / (ramp_hi - ramp_lo) as f32;
                db_amp(-44.0 + 24.0 * frac)
            } else {
                loud_scene_b_amp
            };
            *slot = (2.0 * std::f32::consts::PI * 240.0 * t).sin() * amp;
        }
        let dub_path = dir.path().join("donor_3710_ramp.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_master_s as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_master_s as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 20,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 19.5,
                prev_anchor_window_s: 25.0, // center 32.0 -> old clamp blocked at 30.82s!
                next_anchor_start_s: 23.0,
                next_anchor_window_s: 25.0, // center 35.5
            }],
        };

        let (lo, hi) = snap_search_bounds(&map, 0, 30.0);
        assert!(
            lo <= 29.5 && hi >= 38.0,
            "positive-delta snap_search_bounds must not clamp out 3.75s pocket, got [{lo:.2}, {hi:.2}]"
        );

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 30.0;
        cfg.crossfade_ms = 10;
        cfg.smooth_gaps = false;

        let synced = apply_to_dubs(
            &[ExtractedDub {
                donor_index: 1,
                wav: dub_path,
            }],
            &map,
            &[],
            dir.path(),
            &cfg,
            &NullReporter,
        )
        .unwrap();
        let eff_cut = synced[0].effective_cuts_master_s[0];
        assert!(
            (29.95..=30.06).contains(&eff_cut),
            "expected effective_cut_master_s inside silent pocket ~30.0s (avoiding rising ramp), got {eff_cut:.4}s"
        );

        // Verify the rendered output preserves the quiet ambient entry at master [30.2..32.2]
        // (corresponding to donor [31.63..33.63], -44 dBFS) with zero click at the splice!
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let splice_rms = rms_window(&out.samples, sr, eff_cut - 0.005, eff_cut + 0.005);
        assert!(
            splice_rms < 1e-3,
            "splice at {eff_cut:.3}s must sit in deep silence (zero step/click), got RMS={splice_rms:.5}"
        );
        let quiet_entry_rms = rms_window(&out.samples, sr, 30.5, 32.0);
        let expected_quiet = 10_f32.powf(-44.0 / 20.0);
        assert!(
            (quiet_entry_rms - expected_quiet).abs() < 0.002,
            "quiet scene-entry ambient must remain intact: got RMS={quiet_entry_rms:.5}, expected ~{expected_quiet:.5}"
        );
    }

    /// Adaptive anti-click crossfade test:
    /// - On a forced non-silent splice (`max(seam0_db, seam1_db) > -48 dBFS`, e.g. continuous
    ///   rising ambient `-32 dBFS -> -20 dBFS` with zero silence pockets), `apply_to_dubs`
    ///   automatically widens the crossfade to at least `35 ms` using a complementary Hann/cosine
    ///   curve (`g_out + g_in == 1.0`, zero DC/amplitude step, no click).
    /// - On a clean silent splice (`<= -48 dBFS`), the configured `crossfade_ms` (`10 ms`) is
    ///   preserved intact.
    #[test]
    fn adaptive_hann_crossfade_smooths_non_silent_ambient_step_while_keeping_silent_cuts_short() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let master_dur_s = 12.0_f64;
        let boundary_s = 6.0_f64;
        let delta_s = 1.0_f64;
        let donor_frames = ((master_dur_s + delta_s + 1.0) * sr as f64).round() as usize;

        // 1) Continuous non-silent DC+ambient signal stepping from +0.04 (-28 dBFS) before
        //    6.5s to +0.20 (-14 dBFS) after 6.5s, with NO silence pockets anywhere.
        //    A Hann crossfade of 35 ms (560 frames) produces a smooth S-curve with zero
        //    +3 dB equal-power hump and tiny max sample-to-sample derivative (~0.0005/sample).
        let step_f = (6.5 * sr as f64).round() as usize;
        let mut dub_active = vec![0.0_f32; donor_frames];
        for (f, slot) in dub_active.iter_mut().enumerate() {
            *slot = if f < step_f { 0.04_f32 } else { 0.20_f32 };
        }
        let active_path = dir.path().join("donor_active_step.wav");
        wav::write_interleaved_f32(&active_path, &dub_active, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_s as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_s as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 0.05; // force splice near 6.0s right across the 0.04 -> 0.20 step
        cfg.crossfade_ms = 10;
        cfg.smooth_gaps = false;

        let synced_active = apply_to_dubs(
            &[ExtractedDub {
                donor_index: 1,
                wav: active_path,
            }],
            &map,
            &[],
            dir.path(),
            &cfg,
            &NullReporter,
        )
        .unwrap();
        let eff_cut = synced_active[0].effective_cuts_master_s[0];
        let out_active = wav::read_interleaved_f32(&synced_active[0].wav).unwrap();

        // Check transition across [eff_cut - 25ms .. eff_cut + 25ms]:
        // - Monotonic with zero equal-power +3 dB overshoot (never exceeds 0.2001 or drops < 0.0399).
        // - Smooth >= 35 ms transition: max sample-to-sample diff << 0.002 (a 10 ms linear/sin
        //   fade across 0.16 jump would have a steeper jump and a +0.07 overshoot hump!).
        // - Verify transition actually spans > 25 ms (i.e. widened from 10 ms to 35 ms).
        let lo_f = ((eff_cut - 0.025) * sr as f64).round() as usize;
        let hi_f = ((eff_cut + 0.025) * sr as f64).round() as usize;
        let mut max_step = 0.0_f32;
        let mut first_above = None;
        let mut last_below = 0usize;
        for f in (lo_f + 1)..hi_f {
            let v = out_active.samples[f];
            assert!(
                (0.0395..=0.2005).contains(&v),
                "Hann crossfade must have zero DC/equal-power overshoot, got {v:.5} at frame {f}"
            );
            let d = (v - out_active.samples[f - 1]).abs();
            if d > max_step {
                max_step = d;
            }
            if v > 0.041 && first_above.is_none() {
                first_above = Some(f);
            }
            if v < 0.199 {
                last_below = f;
            }
        }
        let span_ms = (last_below.saturating_sub(first_above.unwrap_or(last_below))) as f64 * 1000.0
            / sr as f64;
        assert!(
            span_ms >= 28.0,
            "expected adaptive crossfade widened to ~35 ms on non-silent splice, measured span={span_ms:.1} ms"
        );
        assert!(
            max_step < 0.001,
            "expected click-free smooth Hann ramp (max sample diff < 0.001), got {max_step:.5}"
        );

        // 2) On a clean silent splice (<= -48 dBFS), `compute_boundary_fades` must keep the
        //    configured 10 ms crossfade and `use_hann == false` intact.
        let mut dub_silent = vec![0.20_f32; donor_frames];
        let sil_lo = (5.90 * sr as f64).round() as usize;
        let sil_hi = (7.10 * sr as f64).round() as usize;
        for slot in &mut dub_silent[sil_lo..sil_hi] {
            *slot = 0.0;
        }
        let silent_path = dir.path().join("donor_silent_cut.wav");
        wav::write_interleaved_f32(&silent_path, &dub_silent, &spec).unwrap();
        let mut reader = WavStreamReader::open(&silent_path).unwrap();
        let segs = build_segments(&map);
        let strats = vec![SpliceStrategy::InDubSilence {
            snap_master_s: boundary_s,
            gap_s: 0.0,
        }];
        let fades = compute_boundary_fades(&segs, &strats, &mut reader, 0.010, &cfg).unwrap();
        assert_eq!(fades.len(), 1);
        assert!(!fades[0].use_hann, "clean silent cut must keep standard sin crossfade");
        assert!(
            (fades[0].xfade_s - 0.010).abs() < 1e-6,
            "clean silent cut must preserve configured 10 ms crossfade, got {:.1} ms",
            fades[0].xfade_s * 1000.0
        );
    }

    /// Verify that `LocalEnergyPrefix::from_mono_window` (used when anchors are
    /// streamed via `s16le` pipe with zero anchor WAV on disk) matches
    /// `LocalEnergyPrefix::from_reader` over a mono WAV bit-for-bit.
    #[test]
    fn master_anchor_window_energy_prefix_matches_wav_reader_bit_for_bit() {
        let dir = tempfile::tempdir().unwrap();
        let sr = 16_000u32;
        let dur_s = 30.0f64;
        let frames = (dur_s * sr as f64) as usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / sr as f32;
                if (12.0..13.5).contains(&t) {
                    0.0
                } else {
                    0.22 * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
                }
            })
            .collect();

        let wav_path = dir.path().join("master_anchor.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        wav::write_interleaved_f32(&wav_path, &samples, &spec).unwrap();

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 15.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 15.0,
                    master_end_s: 30.0,
                    donor_offset_s: 1.5,
                },
            ],
            master_duration_s: dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: dur_s as f32,
            boundary_guards: vec![],
            suppressed_jumps: 0,
        };

        let windows = extract_master_boundary_windows(&map, &samples, sr, &[], 5.0);
        assert_eq!(windows.len(), 1);
        let win = windows[0].as_ref().expect("positive-delta boundary window");

        let mut reader = WavStreamReader::open(&wav_path).unwrap();
        let from_file = LocalEnergyPrefix::from_reader(&mut reader, 10.123, 19.877).unwrap();
        let from_mem = LocalEnergyPrefix::from_mono_window(win, 10.123, 19.877);

        assert_eq!(from_mem.num_bins, from_file.num_bins);
        assert_eq!(from_mem.start_s.to_bits(), from_file.start_s.to_bits());
        assert_eq!(from_mem.bin_s.to_bits(), from_file.bin_s.to_bits());
        for (i, (&a, &b)) in from_mem.prefix.iter().zip(from_file.prefix.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "prefix[{i}] mismatch: {a} vs {b}");
        }
        for (i, (&a, &b)) in from_mem
            .bin_max_msq
            .iter()
            .zip(from_file.bin_max_msq.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "bin_max_msq[{i}] mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn negative_lead_in_single_segment_renders_clean_silence_and_conditional_fade_in() {
        let sr = 16_000u32;
        let channels = 2usize;
        let master_dur_s = 5.0_f64;
        let lead_in_s = 2.25_f64; // donor_offset_s = -2.25s -> donor t=0 enters at master 2.25s
        let onset_frame = (lead_in_s * sr as f64).round() as usize;
        let donor_frames = 4 * sr as usize;

        let segs = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: master_dur_s,
            donor_offset_s: -lead_in_s,
        }];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = true; // must NOT trigger any stretch for single segment
        let xfade_s = 0.010;

        // Case A: Donor starts with 0.2 s of silence -> pure digital silence in [0..2.25s],
        // zero fade-in applied (bit-exact raw passthrough from onset onward).
        let mut silent_donor = vec![0.0_f32; donor_frames * channels];
        let silent_head = (0.2 * sr as f64) as usize;
        for f in silent_head..donor_frames {
            let t = f as f32 / sr as f32;
            silent_donor[f * channels] = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.4;
            silent_donor[f * channels + 1] = (2.0 * std::f32::consts::PI * 330.0 * t).cos() * 0.3;
        }
        let out_a = render_via_stream(
            &silent_donor,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            lead_in_s,
            master_dur_s,
            xfade_s,
            &cfg,
        );
        assert!(
            out_a[..onset_frame * channels].iter().all(|&s| s == 0.0),
            "lead-in [0..{lead_in_s}s] must be bit-zero digital silence"
        );
        let check_len = (2.0 * sr as f64) as usize;
        assert_eq!(
            &out_a[onset_frame * channels..(onset_frame + check_len) * channels],
            &silent_donor[..check_len * channels],
            "silent-start donor must pass through bit-exact from onset"
        );

        // Case B: Donor starts abruptly mid-tone (non-silent at donor[0]) ->
        // pure silence in [0..2.25s], gentle Hann fade-in over xfade_s at onset,
        // then bit-exact steady-state donor afterward.
        let mut abrupt_donor = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            abrupt_donor.push(0.5 + 0.1 * (2.0 * std::f32::consts::PI * 440.0 * t).sin());
            abrupt_donor.push(-0.5 + 0.1 * (2.0 * std::f32::consts::PI * 440.0 * t).cos());
        }
        let out_b = render_via_stream(
            &abrupt_donor,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            0.0, // even if valid_start_s == 0.0, negative lead-in must still silence [0..onset)
            master_dur_s,
            xfade_s,
            &cfg,
        );
        assert!(
            out_b[..onset_frame * channels].iter().all(|&s| s == 0.0),
            "lead-in [0..{lead_in_s}s] must be bit-zero digital silence even when valid_start_s == 0"
        );
        // First sample at onset must be softly ramped near zero (no click/step).
        assert!(
            out_b[onset_frame * channels].abs() < 0.01,
            "abrupt donor onset must fade in softly, got {}",
            out_b[onset_frame * channels]
        );
        // After the 10 ms fade-in, audio must match donor bit-exact.
        let xfade_frames = (xfade_s * sr as f64).round() as usize;
        let post_start = onset_frame + xfade_frames + 16;
        let post_len = sr as usize;
        assert_eq!(
            &out_b[post_start * channels..(post_start + post_len) * channels],
            &abrupt_donor[(post_start - onset_frame) * channels
                ..(post_start - onset_frame + post_len) * channels],
            "post-fade-in audio must match donor bit-exact"
        );
    }

    #[test]
    fn master_recap_fill_case_a_lead_in_exact_frames_smooth_junction_zero_drift() {
        if !std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let channels = 2usize;
        let lead_in_s = 6.0_f64; // >= 5.0 s -> Case A active!
        let master_dur_s = 10.0_f64;
        let master_frames = (master_dur_s * sr as f64).round() as usize;
        let onset_frame = (lead_in_s * sr as f64).round() as usize;

        // Distinct master audio (440/550 Hz) written to a real WAV used as master_file.
        let mut master_pcm = Vec::with_capacity(master_frames * channels);
        for f in 0..master_frames {
            let t = f as f32 / sr as f32;
            master_pcm.push((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.45);
            master_pcm.push((2.0 * std::f32::consts::PI * 550.0 * t).cos() * 0.35);
        }
        let master_path = dir.path().join("master_anchor_recap.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &float_spec(channels as u16, sr))
            .expect("write master wav");

        // Distinct donor dub audio (220/330 Hz) starting abruptly at t = 0.
        let donor_frames = 6 * sr as usize;
        let mut donor_pcm = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor_pcm.push((2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.40);
            donor_pcm.push((2.0 * std::f32::consts::PI * 330.0 * t).cos() * 0.30);
        }

        let segs = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: master_dur_s,
            donor_offset_s: -lead_in_s,
        }];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = true;
        cfg.fill_recap_from_master = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path.clone(),
            master_anchor_track: 0,
        });

        let (out, filled_s) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            lead_in_s,
            master_dur_s,
            0.010,
            &cfg,
        );
        // 1. Exact frame count preserved (zero sample drift) + exact filled duration reported.
        assert_eq!(out.len(), master_frames * channels);
        assert!(
            (filled_s - lead_in_s).abs() < 1e-6,
            "expected master_recap_filled_s == {lead_in_s}, got {filled_s}"
        );

        // 2. Recap region [0.5s .. 5.5s] contains the Master audio (s16le quantization tol).
        let r0 = (0.5 * sr as f64) as usize;
        let r1 = (5.5 * sr as f64) as usize;
        let mut max_recap_err = 0.0_f32;
        for i in r0 * channels..r1 * channels {
            max_recap_err = max_recap_err.max((out[i] - master_pcm[i]).abs());
        }
        assert!(
            max_recap_err < 0.002,
            "recap [0.5..5.5s] must match master audio, max_err={max_recap_err}"
        );

        // 3. Smooth complementary Hann transition across [6.000s .. 6.030s] (no step click).
        let j0 = onset_frame - 8;
        let j1 = onset_frame + (MASTER_RECAP_XFADE_S * sr as f64).round() as usize + 8;
        let mut max_step = 0.0_f32;
        for f in j0..j1 {
            let step = (out[(f + 1) * channels] - out[f * channels]).abs();
            max_step = max_step.max(step);
        }
        assert!(
            max_step < 0.15,
            "expected smooth Hann junction without step/click, got max_step={max_step}"
        );

        // 4. Post-recap donor audio [6.1s .. 9.9s] matches donor[0.1s .. 3.9s] BIT-EXACT
        //    (0 samples of drift!).
        let p0 = (6.1 * sr as f64) as usize;
        let p1 = (9.9 * sr as f64) as usize;
        assert_eq!(
            &out[p0 * channels..p1 * channels],
            &donor_pcm[(p0 - onset_frame) * channels..(p1 - onset_frame) * channels],
            "post-recap dub must align with ZERO sample drift"
        );

        // 5. Disabling `--fill-recap-from-master false` restores bit-zero silence
        //    and reports 0.0 s filled.
        cfg.fill_recap_from_master = false;
        let (out_silent, filled_disabled_s) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            lead_in_s,
            master_dur_s,
            0.010,
            &cfg,
        );
        assert_eq!(filled_disabled_s, 0.0);
        assert!(
            out_silent[..onset_frame * channels].iter().all(|&s| s == 0.0),
            "--fill-recap-from-master false must keep pure digital silence in lead-in"
        );

        // 6. Fallback to silence when master source cannot be opened reports 0.0 s filled.
        cfg.fill_recap_from_master = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: dir.path().join("nonexistent_master.wav"),
            master_anchor_track: 0,
        });
        let (out_fallback, filled_fallback_s) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            lead_in_s,
            master_dur_s,
            0.010,
            &cfg,
        );
        assert_eq!(filled_fallback_s, 0.0);
        assert!(
            out_fallback[..onset_frame * channels]
                .iter()
                .all(|&s| s == 0.0),
            "master recap fallback must keep pure digital silence in lead-in"
        );
    }

    #[test]
    fn master_recap_fill_rejects_short_lead_in_and_mid_episode_gap_while_handling_case_b() {
        if !std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let channels = 2usize;

        // Build a 16 s master WAV with loud distinct 500 Hz tone.
        let master_dur_s = 16.0_f64;
        let master_frames = (master_dur_s * sr as f64).round() as usize;
        let mut master_pcm = Vec::with_capacity(master_frames * channels);
        for f in 0..master_frames {
            let t = f as f32 / sr as f32;
            master_pcm.push((2.0 * std::f32::consts::PI * 500.0 * t).sin() * 0.5);
            master_pcm.push((2.0 * std::f32::consts::PI * 600.0 * t).cos() * 0.4);
        }
        let master_path = dir.path().join("master_short_and_case_b.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &float_spec(channels as u16, sr))
            .expect("write master wav");

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.fill_recap_from_master = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path,
            master_anchor_track: 0,
        });

        // 1. Short lead-in (-1.2 s, < 5.0 s): MUST NOT inject master audio -> stays pure silence!
        let short_lead_s = 1.2_f64;
        let donor_frames = 12 * sr as usize;
        let mut donor_pcm = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor_pcm.push((2.0 * std::f32::consts::PI * 200.0 * t).sin() * 0.35);
            donor_pcm.push((2.0 * std::f32::consts::PI * 250.0 * t).cos() * 0.30);
        }
        let segs_short = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 5.0,
            donor_offset_s: -short_lead_s,
        }];
        let (out_short, filled_short_s) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs_short,
            5.0,
            short_lead_s,
            5.0,
            0.010,
            &cfg,
        );
        assert_eq!(filled_short_s, 0.0);
        let short_onset = (short_lead_s * sr as f64).round() as usize;
        assert!(
            out_short[..short_onset * channels].iter().all(|&s| s == 0.0),
            "short lead-in (-1.2s < 5.0s) must stay pure digital silence (never inject master audio)"
        );

        // 2. Mid-episode negative gap (t = 600 s, delta_s = -8.0 s):
        //    `detect_initial_master_recap_zone` MUST return None!
        let mid_segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 596.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 604.0,
                master_end_s: 1200.0,
                donor_offset_s: -8.0,
            },
        ];
        let mid_seg_frames = vec![
            SegFrames {
                m_start: 0,
                m_end: (596.0 * sr as f64) as i64,
                donor_start: 0,
                seg_len: (596.0 * sr as f64) as usize,
                fade_in_frames: 0,
                fade_out_frames: 160,
                fade_in_hann: false,
                fade_out_hann: false,
            },
            SegFrames {
                m_start: (604.0 * sr as f64) as i64,
                m_end: (1200.0 * sr as f64) as i64,
                donor_start: (596.0 * sr as f64) as i64,
                seg_len: (596.0 * sr as f64) as usize,
                fade_in_frames: 160,
                fade_out_frames: 0,
                fade_in_hann: false,
                fade_out_hann: false,
            },
        ];
        let mid_zone = detect_initial_master_recap_zone(
            &mid_segs,
            &mid_seg_frames,
            (1200.0 * sr as f64) as usize,
            0,
            (1200.0 * sr as f64) as i64,
            sr as f64,
            &cfg,
        );
        assert!(
            mid_zone.is_none(),
            "mid-episode negative gap at t=600s (delta=-8s) must NEVER trigger master recap fill"
        );

        // 3. Case B: short 4.0 s shared opening + 6.0 s exclusive recap [4.0..10.0s]
        //    (boundary = 7.0 s <= 35.0 s, delta_s = -6.0 s <= -5.0 s) -> MUST patch [4.0..10.0s]
        //    with master audio while keeping seg[0] and seg[1] dubs sample-accurate!
        let segs_case_b = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 4.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 10.0,
                master_end_s: 16.0,
                donor_offset_s: -6.0,
            },
        ];
        let (out_b, filled_b_s) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs_case_b,
            16.0,
            0.0,
            16.0,
            0.010,
            &cfg,
        );
        assert_eq!(out_b.len(), master_frames * channels);
        assert!(
            (filled_b_s - 6.0).abs() < 1e-6,
            "Case B must report 6.0s filled from master, got {filled_b_s}"
        );

        // Opening [0.2..3.8s] matches donor dub bit-exact.
        let o0 = (0.2 * sr as f64) as usize;
        let o1 = (3.8 * sr as f64) as usize;
        assert_eq!(&out_b[o0 * channels..o1 * channels], &donor_pcm[o0 * channels..o1 * channels]);

        // Recap gap [4.2..9.8s] matches master audio!
        let g0 = (4.2 * sr as f64) as usize;
        let g1 = (9.8 * sr as f64) as usize;
        let mut max_gap_err = 0.0_f32;
        for i in g0 * channels..g1 * channels {
            max_gap_err = max_gap_err.max((out_b[i] - master_pcm[i]).abs());
        }
        assert!(
            max_gap_err < 0.002,
            "Case B recap gap [4.2..9.8s] must match master audio, max_err={max_gap_err}"
        );

        // Post-recap episode [10.2..15.8s] matches donor[4.2..9.8s] bit-exact (0-sample drift!).
        let e0 = (10.2 * sr as f64) as usize;
        let e1 = (15.8 * sr as f64) as usize;
        let d_shift = (6.0 * sr as f64) as usize;
        assert_eq!(
            &out_b[e0 * channels..e1 * channels],
            &donor_pcm[(e0 - d_shift) * channels..(e1 - d_shift) * channels],
            "Case B post-recap dub must align with ZERO sample drift"
        );
    }

    fn write_s16le_wav_file(path: &Path, sr: u32, channels: u16, samples: &[i16]) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(path, spec).expect("create s16le wav");
        for &s in samples {
            w.write_sample(s).expect("write i16 sample");
        }
        w.finalize().expect("finalize s16le wav");
    }

    /// Capturing `PcmBlockSink` mirroring `PipeAudioEncoder` (`S16Le` mode) so tests
    /// can prove `0`-byte / `max_abs_diff == 0` parity on the exact raw `s16le` stream
    /// delivered to `libopus`.
    struct CapturingS16Sink {
        out: std::sync::Arc<std::sync::Mutex<Vec<i16>>>,
        channels: usize,
    }

    impl CapturingS16Sink {
        fn new(channels: usize) -> (Self, std::sync::Arc<std::sync::Mutex<Vec<i16>>>) {
            let out = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            (
                Self {
                    out: std::sync::Arc::clone(&out),
                    channels,
                },
                out,
            )
        }
    }

    impl PcmBlockSink for CapturingS16Sink {
        fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            for c in bytes.chunks_exact(4) {
                let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let v = if s.is_finite() {
                    (s.clamp(-1.0, 1.0) * 32_767.0_f32).round() as i16
                } else {
                    0
                };
                guard.push(v);
            }
            Ok(())
        }

        fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            for c in bytes.chunks_exact(2) {
                guard.push(i16::from_le_bytes([c[0], c[1]]));
            }
            Ok(())
        }

        fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            for &s in samples {
                let v = if s.is_finite() {
                    (s.clamp(-1.0, 1.0) * 32_767.0_f32).round() as i16
                } else {
                    0
                };
                guard.push(v);
            }
            Ok(())
        }

        fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            let new_len = guard.len() + frame_count * self.channels;
            guard.resize(new_len, 0i16);
            Ok(())
        }

        fn finalize(self) -> Result<()> {
            Ok(())
        }
    }

    /// Compare the `.mka -> DonorDubPipe` fast-path (`apply_to_dubs_direct_pipe`)
    /// against the disk `RawS16Le` path (`apply_to_dubs`) on identical audio,
    /// asserting:
    /// 1. `output_pipe.len() == output_disk.len()` (0 samples difference)
    /// 2. `max_abs_diff == 0.0` AND `a.to_bits() == b.to_bits()` (bit-exact `f32`)
    /// 3. Identical `master_recap_filled_s`
    /// 4. Exact 0-LSB parity on raw `s16le` PCM delivered to `PipeAudioEncoder`
    #[allow(clippy::too_many_arguments)]
    fn assert_mka_pipe_matches_disk_s16le_bit_exact(
        label: &str,
        donor_s16_wav: &Path,
        donor_mka: &Path,
        sr: u32,
        channels: u16,
        map: &OffsetMap,
        cfg: &SpliceConfig,
    ) {
        let dir = tempfile::tempdir().expect("tempdir");
        let disk_dir = dir.path().join("disk");
        let pipe_dir = dir.path().join("pipe");
        std::fs::create_dir_all(&disk_dir).unwrap();
        std::fs::create_dir_all(&pipe_dir).unwrap();

        let mut cfg_wav = cfg.clone();
        cfg_wav.direct_encode = None;

        // 1. Reference disk `RawS16Le` WAV path.
        let disk_synced = apply_to_dubs(
            &[ExtractedDub {
                donor_index: 1,
                wav: donor_s16_wav.to_path_buf(),
            }],
            map,
            &[],
            &disk_dir,
            &cfg_wav,
            &NullReporter,
        )
        .unwrap_or_else(|e| panic!("{label}: disk apply_to_dubs failed: {e}"));

        // 2. `.mka -> DonorDubPipe` fast-path.
        let pipe_synced = apply_to_dubs_direct_pipe(
            &[DirectPipeDubTrack {
                donor_index: 1,
                source_path: donor_mka.to_path_buf(),
                stream_index: 0,
                sample_rate: sr,
                channels,
                remove_source_after: false,
            }],
            map,
            &pipe_dir,
            &cfg_wav,
            None,
            false,
            Some(2),
            &NullReporter,
        )
        .unwrap_or_else(|e| panic!("{label}: .mka DonorDubPipe apply failed: {e}"));

        assert_eq!(disk_synced.len(), 1);
        assert_eq!(pipe_synced.len(), 1);
        assert_eq!(
            pipe_synced[0].master_recap_filled_s.to_bits(),
            disk_synced[0].master_recap_filled_s.to_bits(),
            "{label}: master_recap_filled_s mismatch"
        );

        let disk_pcm = crate::audio::wav::read_interleaved_f32(&disk_synced[0].wav)
            .expect("read disk output");
        let pipe_pcm = crate::audio::wav::read_interleaved_f32(&pipe_synced[0].wav)
            .expect("read pipe output");
        assert_eq!(
            pipe_pcm.samples.len(),
            disk_pcm.samples.len(),
            "{label}: sample length mismatch (pipe={} vs disk={})",
            pipe_pcm.samples.len(),
            disk_pcm.samples.len()
        );
        let mut max_abs_diff = 0.0_f32;
        for (i, (&p, &d)) in pipe_pcm
            .samples
            .iter()
            .zip(disk_pcm.samples.iter())
            .enumerate()
        {
            let diff = (p - d).abs();
            if diff > max_abs_diff {
                max_abs_diff = diff;
            }
            assert_eq!(
                p.to_bits(),
                d.to_bits(),
                "{label}: f32 bit mismatch at sample {i} (pipe={p} vs disk={d})"
            );
        }
        assert_eq!(max_abs_diff, 0.0, "{label}: max_abs_diff must be 0");

        // 3. Also prove 0-LSB parity on the raw `s16le` stream delivered to `PipeAudioEncoder`.
        let seg = build_segments(map)[0];
        let xfade_s = crossfade_s(cfg);
        let (disk_sink, disk_s16) = CapturingS16Sink::new(channels as usize);
        let mut reader = WavStreamReader::open(donor_s16_wav).expect("open s16 wav");
        assert!(reader.is_raw_s16le());
        render_and_fill_streaming_to_sink_with_fades(
            &mut reader,
            disk_sink,
            &[seg],
            &[],
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            xfade_s,
            &cfg_wav,
            &disk_dir,
            1,
        )
        .expect("disk s16 sink render");

        let (pipe_sink, pipe_s16) = CapturingS16Sink::new(channels as usize);
        let mut pipe = DonorDubPipe::spawn(
            donor_mka,
            0,
            sr,
            channels,
            DubPcmFormat::S16Le,
            None,
            Some(2),
        )
        .expect("spawn DonorDubPipe for s16 sink");
        render_single_segment_from_donor_pipe(
            &mut pipe,
            pipe_sink,
            seg,
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            xfade_s,
            &cfg_wav,
            1,
        )
        .expect("pipe s16 sink render");
        let allow_early = !pipe.hit_eof();
        pipe.close(allow_early).expect("close pipe");

        let d_s16 = disk_s16.lock().unwrap();
        let p_s16 = pipe_s16.lock().unwrap();
        assert_eq!(
            p_s16.len(),
            d_s16.len(),
            "{label}: raw s16le sample count mismatch (pipe={} vs disk={})",
            p_s16.len(),
            d_s16.len()
        );
        let max_s16_diff = p_s16
            .iter()
            .zip(d_s16.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_s16_diff, 0,
            "{label}: raw s16le max_abs_diff delivered to libopus must be 0"
        );
    }

    /// End-to-end bit-exact parity across ALL 5 single-segment scenarios between
    /// `.mka -> DonorDubPipe` and `RawS16Le` disk WAV:
    /// 1. `offset == 0.0s`
    /// 2. `offset > 0.0s` (exact frame trim + conditional Hann fade-in `> -48 dBFS` and silent onset `<= -48 dBFS`)
    /// 3. Short negative lead-in `-5.0s < off < 0.0s`
    /// 4. Recap lead-in `off <= -5.0s` with `--fill-recap-from-master` `true` (30 ms Hann crossfade) and `false`
    /// 5. `--keep-tail` `true` and `false`
    /// Plus verifying `remove_source_after` deletes the temporary `.mka` cache after encoding.
    #[test]
    fn mka_donor_pipe_matches_disk_raw_s16le_bit_exact_across_all_five_scenarios() {
        let has_ffmpeg = crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !has_ffmpeg {
            eprintln!("skipping .mka DonorDubPipe parity test: ffmpeg not in PATH");
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 6u16; // 5.1 surround
        let ch = channels as usize;

        // Build a 4.0 s multi-stream MKV containing a 5.1 AC3/PCM dub (loud waveform across
        // [0.0..1.0s] and [1.5..4.0s], deep silence across [1.0..1.5s] so positive-offset
        // tests exercise BOTH active `> -48 dBFS` AND silent `<= -48 dBFS` onsets!).
        let donor_frames = (4.0 * sr as f64) as usize;
        let mut donor_i16 = Vec::with_capacity(donor_frames * ch);
        for f in 0..donor_frames {
            let t = f as f64 / sr as f64;
            let in_silent_pocket = (1.0..1.5).contains(&t);
            for c in 0..ch {
                let v = if in_silent_pocket {
                    0i16
                } else {
                    let freq = 220.0 + 75.0 * c as f64;
                    ((2.0 * std::f64::consts::PI * freq * t).sin() * 14_000.0).round() as i16
                };
                donor_i16.push(v);
            }
        }
        let src_wav = dir.path().join("src_51.wav");
        write_s16le_wav_file(&src_wav, sr, channels, &donor_i16);

        // Mux into a realistic multi-stream MKV (video + stereo anchor + 5.1 AC3 dub),
        // then run single-pass `-c:a copy` into `.mka` AND direct `RawS16Le` WAV extraction.
        let donor_mkv = dir.path().join("donor_multi.mkv");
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
                "testsrc2=size=64x64:rate=24:duration=4.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=330:sample_rate=48000:duration=4.0",
                "-i",
            ])
            .arg(&src_wav)
            .args([
                "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264", "-preset",
                "ultrafast", "-c:a:0", "ac3", "-b:a:0", "192k", "-c:a:1", "ac3", "-b:a:1", "384k",
            ])
            .arg(&donor_mkv)
            .output()
            .expect("mux donor multi-stream mkv");
        assert!(
            mux.status.success(),
            "mux donor mkv failed: {}",
            String::from_utf8_lossy(&mux.stderr)
        );

        let donor_mka = dir.path().join("donor_dub_2.mka");
        crate::ffmpeg::extract_donor_single_pass_pipe_copy_mka(
            &donor_mkv,
            1,
            16_000,
            &[crate::ffmpeg::DonorDubOutput {
                stream_index: 2,
                out_path: &donor_mka,
            }],
            Some(2),
            Some(4.0),
        )
        .expect("single-pass .mka copy");

        let donor_disk_wav = dir.path().join("donor_dub_2_disk.wav");
        crate::ffmpeg::extract_dub_with_options(
            &donor_mkv,
            2,
            &donor_disk_wav,
            Some(2),
            DubPcmFormat::S16Le,
        )
        .expect("direct disk s16le wav");

        // Build a 10.0 s master WAV (5.1) for Scenario 4 (`--fill-recap-from-master`).
        let master_frames = (10.0 * sr as f64) as usize;
        let mut master_i16 = Vec::with_capacity(master_frames * ch);
        for f in 0..master_frames {
            let t = f as f64 / sr as f64;
            for c in 0..ch {
                let freq = 510.0 + 40.0 * c as f64;
                let v = ((2.0 * std::f64::consts::PI * freq * t).sin() * 10_000.0).round() as i16;
                master_i16.push(v);
            }
        }
        let master_wav = dir.path().join("master_51.wav");
        write_s16le_wav_file(&master_wav, sr, channels, &master_i16);

        let make_map = |master_dur: f32,
                        seg_end: f32,
                        offset_s: f32,
                        valid_start: f32,
                        valid_end: f32|
         -> OffsetMap {
            OffsetMap {
                segments: vec![crate::correlation::Segment {
                    master_start_s: 0.0,
                    master_end_s: seg_end,
                    donor_offset_s: offset_s,
                }],
                master_duration_s: master_dur,
                anchor_count: 20,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: valid_start,
                valid_master_end_s: valid_end,
                boundary_guards: Vec::new(),
            }
        };

        let base_cfg = test_splice_cfg();

        // Scenario 1: offset == 0.0s
        let map_zero = make_map(3.5, 3.5, 0.0, 0.0, 3.5);
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario1_offset_zero",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_zero,
            &base_cfg,
        );

        // Scenario 2a: offset > 0.0s landing in loud audio (> -48 dBFS -> conditional Hann fade-in)
        let map_pos_loud = make_map(3.0, 3.0, 0.35, 0.0, 3.0);
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario2a_offset_pos_loud_hann",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_pos_loud,
            &base_cfg,
        );

        // Scenario 2b: offset > 0.0s landing in deep silence (<= -48 dBFS -> zero fade-in passthrough)
        let map_pos_silent = make_map(2.5, 2.5, 1.10, 0.0, 2.5);
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario2b_offset_pos_silent_passthrough",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_pos_silent,
            &base_cfg,
        );

        // Scenario 3: short negative lead-in (-5.0s < off < 0.0s)
        let map_short_neg = make_map(4.5, 4.5, -1.25, 1.25, 4.5);
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario3_short_negative_lead_in",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_short_neg,
            &base_cfg,
        );

        // Scenario 4a: recap lead-in (off <= -5.0s) with --fill-recap-from-master = true
        let map_recap = make_map(9.5, 9.5, -5.5, 5.5, 9.5);
        let mut cfg_recap_on = base_cfg.clone();
        cfg_recap_on.fill_recap_from_master = true;
        cfg_recap_on.master_recap_source = Some(MasterRecapSource {
            master_file: master_wav.clone(),
            master_anchor_track: 0,
        });
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario4a_recap_fill_true",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_recap,
            &cfg_recap_on,
        );

        // Scenario 4b: recap lead-in (off <= -5.0s) with --fill-recap-from-master = false
        let mut cfg_recap_off = cfg_recap_on.clone();
        cfg_recap_off.fill_recap_from_master = false;
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario4b_recap_fill_false",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_recap,
            &cfg_recap_off,
        );

        // Scenario 5a & 5b: --keep-tail false vs true (including donor ending before master_duration_s)
        let map_tail = make_map(4.5, 3.0, 0.0, 0.0, 3.0);
        let mut cfg_tail_off = base_cfg.clone();
        cfg_tail_off.keep_tail = false;
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario5a_keep_tail_false",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_tail,
            &cfg_tail_off,
        );
        let mut cfg_tail_on = base_cfg.clone();
        cfg_tail_on.keep_tail = true;
        assert_mka_pipe_matches_disk_s16le_bit_exact(
            "scenario5b_keep_tail_true",
            &donor_disk_wav,
            &donor_mka,
            sr,
            channels,
            &map_tail,
            &cfg_tail_on,
        );

        // Verify `remove_source_after = true` deletes `.mka` immediately after Opus 5.1 encode.
        let disposable_mka = dir.path().join("disposable_dub.mka");
        std::fs::copy(&donor_mka, &disposable_mka).expect("copy disposable mka");
        assert!(disposable_mka.exists());
        let mut cfg_opus = base_cfg.clone();
        cfg_opus.direct_encode = Some(DirectEncodeConfig {
            codec: DubCodec::Opus,
            bitrate_override_kbps: None, // auto 256k for 5.1
            opus_complexity: 0,
            audio_filter: None,
        });
        let out_dir = dir.path().join("opus_out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let synced = apply_to_dubs_direct_pipe(
            &[DirectPipeDubTrack {
                donor_index: 2,
                source_path: disposable_mka.clone(),
                stream_index: 0,
                sample_rate: sr,
                channels,
                remove_source_after: true,
            }],
            &map_zero,
            &out_dir,
            &cfg_opus,
            None,
            false,
            Some(2),
            &NullReporter,
        )
        .expect("Opus 5.1 direct pipe encode");
        assert_eq!(synced.len(), 1);
        assert!(synced[0].pre_encoded);
        assert!(synced[0].wav.exists());
        assert!(
            !disposable_mka.exists(),
            "local .mka cache must be deleted immediately after track finishes encoding"
        );
    }
}
