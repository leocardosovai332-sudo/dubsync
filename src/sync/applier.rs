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

use crate::audio::ogg_opus;
use crate::audio::stretch;
use crate::audio::vad::{self, SilenceInterval, Verdict};
use crate::audio::wav::{PcmBlockSink, PcmFrameSource, WavStreamReader, WavStreamWriter};
use crate::cli::DubCodec;
use crate::correlation::OffsetMap;
use crate::error::{DubsyncError, Result};
use crate::ffmpeg::{
    probe_stream_pts_sample_offset, reseek_donor_window_cap_bytes, DonorDubPipe, DonorPipeSpec,
    DubPcmFormat, ExtractedDub, MasterRecapPipe, PipeAudioEncoder, ScoutFpsSeekSpec,
    WindowedDonorPipe, DONOR_DUB_PIPE_BUF_BYTES, MASTER_RECAP_PIPE_BUF_BYTES,
    MAX_RESEEK_DONOR_WINDOW_BYTES, MIN_DONOR_WINDOW_BYTES, RESEEK_DONOR_WINDOW_BYTES,
    S16_TO_F32_SCALE,
};
use crate::progress::{PhaseId, PipelineEvent, ProgressReporter};
use crate::report::MasterFilledInterval;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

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
    /// Exact duration (seconds) of unmapped master footage effectively filled
    /// from Master audio (`--fill-recap-from-master`).
    /// `0.0` when disabled, not triggered, or when it fell back to silence.
    pub master_recap_filled_s: f64,
    /// Detailed breakdown of every interval filled from original Master audio
    /// (`recap`, `extra`, `tail`) in ascending timeline order.
    pub master_filled_intervals: Vec<MasterFilledInterval>,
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
pub fn extract_master_boundary_windows<S: crate::audio::AnchorSample>(
    map: &OffsetMap,
    master_samples: &[S],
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
            samples: master_samples[lo_frame..hi_frame]
                .iter()
                .map(|&s| s.to_f32())
                .collect(),
        }));
    }

    windows
}

/// Optional master source descriptor used on demand to stream an exclusive
/// initial Master recap (`--fill-recap-from-master`) or extended scene
/// (`--fill-extended-scenes`) directly into the output sink.
#[derive(Debug, Clone)]
pub struct MasterRecapSource {
    pub master_file: PathBuf,
    pub master_anchor_track: u32,
    /// Probed channel count of `master_anchor_track` (e.g. `6` for 5.1 surround).
    /// When `>= 6` and the output dub track is stereo (`2.0`), `MasterRecapPipe`
    /// uses a dialogue-preserving ITU downmix (`FC * 0.707`, attenuated surrounds).
    pub master_channels: Option<u32>,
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
    /// Automatically patch an exclusive initial Master recap (lead-in `>= 2.0 s`
    /// at `t = 0` or proven incompatible donor opening intro) using audio streamed
    /// from `master_recap_source`. Default ON; mid-episode gaps stay dub silence /
    /// gap-fill unless `fill_extended_scenes` is explicitly enabled.
    pub fill_recap_from_master: bool,
    /// Opt-in flag (`--fill-extended-scenes`, default `false`): when `true`, fill
    /// eligible mid-episode extended scenes (`extra`/`ambience`) and post-EOF /
    /// extended tails from `master_recap_source`. When `false` (default), only
    /// opening `recap` (controlled by `fill_recap_from_master`) may stream Master
    /// audio; mid-episode gaps and post-EOF tails stay dub silence / `--smooth-gaps`.
    pub fill_extended_scenes: bool,
    /// Opt-in flag (`--reordered-scenes`, default `false`): enables global
    /// non-monotonic active-interval mapping and backward donor re-seeks without
    /// injecting English Master audio into mid-episode gaps (unless
    /// `fill_extended_scenes` is also enabled).
    pub reordered_scenes: bool,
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

/// Minimum unmapped master footage duration (`2.0 s`) required to fill from
/// the original Master anchor track under the 3 strict objective proofs
/// (donor pre-start, incompatible donor opening intro, or mid-episode extra scene /
/// post-EOF tail). Shorter gaps (`< 2.0 s`) always stay digital silence / `--smooth-gaps`.
const MASTER_FILL_MIN_GAP_S: f64 = 2.0;
#[cfg(test)]
const MASTER_RECAP_XFADE_S: f64 = 0.030;
/// Adaptive equal-power crossfade bounds used exclusively at `Master <-> Dub`
/// transitions:
/// - Continuous ambience/music without nearby vocal transient: `90..130 ms` (nominal `110 ms`)
/// - Near vocal/speech attack (`< 70 ms` margin): `18..35 ms` placed pre-consonant
/// Normal `Dub <-> Dub` splices remain controlled by `--crossfade-ms` (default `10 ms`).
const MASTER_XFADE_AMBIENT_MIN_S: f64 = 0.090;
const MASTER_XFADE_AMBIENT_TARGET_S: f64 = 0.110;
const MASTER_XFADE_AMBIENT_MAX_S: f64 = 0.130;
const MASTER_XFADE_SPEECH_MARGIN_S: f64 = 0.070;
const MASTER_XFADE_SPEECH_MIN_S: f64 = 0.018;
const MASTER_XFADE_SPEECH_MAX_S: f64 = 0.035;
/// High-resolution RMS valley-snapping step (`15 ms`) and analysis window (`30 ms`).
const VALLEY_STEP_S: f64 = 0.015;
const VALLEY_WIN_S: f64 = 0.030;
/// Search window around a candidate `Master <-> Dub` transition (`-0.5 s .. +2.5 s`).
const VALLEY_BACK_S: f64 = 0.50;
const VALLEY_FWD_S: f64 = 2.50;
/// Safety guard (`15 ms`) keeping the end of a `Master -> Dub` crossfade strictly
/// before the onset of active speech (`>= --speech-db`) in the incoming track.
const VALLEY_ONSET_GUARD_S: f64 = 0.015;
/// Mono analysis sample rate (`16 kHz`) used when probing a short (`<= 3 s`) master
/// slice (`~96 KiB`) for RMS valley snapping.
const VALLEY_MASTER_PROBE_SR: u32 = 16_000;

/// Speech-gated RMS level matching & soft-knee peak limiting constants.
const MASTER_RMS_BLOCK_S: f64 = 0.050;
const MASTER_RMS_GATE_DB: f32 = -48.0;
const MASTER_RMS_REL_GATE_DB: f32 = -10.0;
const MASTER_RMS_MIN_ACTIVE_S: f64 = 0.40;
const MASTER_RMS_NEIGHBOR_S: f64 = 10.0;
const MASTER_RMS_PROBE_SR: u32 = 16_000;
const MASTER_RMS_MAX_PROBE_S: f64 = 120.0;
const MASTER_GAIN_MIN_DB: f32 = -6.0;
const MASTER_GAIN_MAX_DB: f32 = 9.0;
/// Master Ambience Bridge (`--fill-extended-scenes` only) constants:
/// replaces digital zeros (`-inf dBFS`) in short negative-delta gaps with
/// conservatively level-matched Master room tone whenever the Master itself is
/// above the deep black-screen silence floor (`-62 dBFS`).
const AMBIENT_BRIDGE_MIN_GAP_S: f64 = 0.08;
const AMBIENT_BRIDGE_SILENCE_FLOOR_DB: f32 = -62.0;
const AMBIENT_BRIDGE_NOISE_CAP_DB: f32 = -54.0;
const AMBIENT_BRIDGE_GAIN_MIN_DB: f32 = -9.0;
const AMBIENT_BRIDGE_GAIN_MAX_DB: f32 = 3.0;
/// Soft-knee ceiling `-1.0 dBFS` (`10^(-1/20)`) and linear knee onset `-3.0 dBFS` (`10^(-3/20)`).
const MASTER_LIMITER_CEILING: f32 = 0.891_250_94;
const MASTER_LIMITER_KNEE: f32 = 0.707_945_78;
/// Maximum `DonorDubPipe` lookahead buffer (`4 MiB`) when peeking post-recap dub
/// frames for simultaneous valley-snapping + speech-gated RMS matching.
const MAX_DONOR_PIPE_RMS_PEEK_BYTES: usize = 4 * 1024 * 1024;

fn master_fill_xfade_s(cfg: &SpliceConfig) -> f64 {
    let user_s = cfg.crossfade_ms as f64 * 0.001;
    user_s
        .max(MASTER_XFADE_AMBIENT_TARGET_S)
        .min(MASTER_XFADE_AMBIENT_MAX_S)
}

/// Maximum total gap duration (seconds) that `--smooth-gaps` can cover across both
/// sides under `--gap-fill-margin-s` and `--gap-fill-max-ratio`.
fn max_smooth_gap_coverage_s(cfg: &SpliceConfig) -> f64 {
    if !cfg.smooth_gaps {
        return 0.0;
    }
    let margin_s = f64::from(cfg.gap_fill_margin_s.max(0.0));
    let extra_ratio = f64::from((cfg.gap_fill_max_ratio - 1.0).max(0.0));
    2.0 * margin_s * extra_ratio
}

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

        let (out_path, pre_encoded, master_recap_filled_s, master_filled_intervals) =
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
                let (filled_s, intervals) = render_single_segment_from_donor_pipe(
                    &mut pipe,
                    pipe_sink,
                    seg,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    map.donor_intro_end_master_s,
                    xfade_s,
                    cfg,
                    track.donor_index,
                )?;
                (out_path, true, filled_s, intervals)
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
                let (filled_s, intervals) = render_single_segment_from_donor_pipe(
                    &mut pipe,
                    writer,
                    seg,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    map.donor_intro_end_master_s,
                    xfade_s,
                    cfg,
                    track.donor_index,
                )?;
                (out_path, false, filled_s, intervals)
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
            master_filled_intervals,
        });
    }

    Ok(synced)
}

/// Stream a single-segment donor track directly from local `.mka` into an
/// arbitrary [`PcmBlockSink`] (used by single-pass fused `[6-7/7]` muxing).
#[allow(clippy::too_many_arguments)]
pub fn apply_to_dub_direct_pipe_to_sink<S: PcmBlockSink>(
    track: &DirectPipeDubTrack,
    map: &OffsetMap,
    cfg: &SpliceConfig,
    dub_pcm: DubPcmFormat,
    fps_stretch_ratio: Option<f64>,
    keep_pitch: bool,
    decode_threads: Option<u32>,
    sink: S,
) -> Result<SyncedDub> {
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
        "applying single-segment offset map via fused [6-7/7] pipe"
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

    let filled_res = render_single_segment_from_donor_pipe(
        &mut pipe,
        sink,
        seg,
        map.master_duration_s as f64,
        map.valid_master_start_s as f64,
        map.valid_master_end_s as f64,
        map.donor_intro_end_master_s,
        xfade_s,
        cfg,
        track.donor_index,
    );
    let (master_recap_filled_s, master_filled_intervals) = match filled_res {
        Ok(pair) => {
            let allow_early_stop = !pipe.hit_eof();
            pipe.close(allow_early_stop)?;
            pair
        }
        Err(e) => {
            let _ = pipe.close(true);
            return Err(e);
        }
    };

    if track.remove_source_after {
        match std::fs::remove_file(&track.source_path) {
            Ok(()) => tracing::info!(
                track = track.donor_index,
                path = %track.source_path.display(),
                "removed local .mka cache after fused [6-7/7] mux"
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => tracing::warn!(
                track = track.donor_index,
                path = %track.source_path.display(),
                error = %e,
                "failed to remove local .mka cache after fused [6-7/7] mux"
            ),
        }
    }

    Ok(SyncedDub {
        donor_index: track.donor_index,
        wav: PathBuf::new(),
        pre_encoded: true,
        effective_cuts_master_s: Vec::new(),
        master_recap_filled_s,
        master_filled_intervals,
    })
}

/// Stream a single WAV-backed dub track directly into an arbitrary [`PcmBlockSink`]
/// (used by single-pass fused `[6-7/7]` muxing when inputs are WAV files).
pub fn apply_to_dub_wav_to_sink<S: PcmBlockSink>(
    dub: &ExtractedDub,
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    out_dir: &Path,
    cfg: &SpliceConfig,
    sink: S,
) -> Result<SyncedDub> {
    let silence_min_s = cfg.silence_min_ms as f32 / 1000.0;
    let radius = cfg.snap_radius_s as f64;
    if cfg.crossfade_ms != clamp_crossfade_ms(cfg) {
        tracing::warn!(
            requested = cfg.crossfade_ms,
            applied = clamp_crossfade_ms(cfg),
            "crossfade_ms clamped to allowed range [1, 50]"
        );
    }

    let master_decisions: Vec<Option<MasterSnap>> =
        master_snap_per_boundary(map, master_silences, radius);
    log_master_snaps(map, &master_decisions);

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

    let mut reader = WavStreamReader::open(&dub.wav)?;
    let mut segments = build_segments(map);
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
        "applying offset map via fused [6-7/7] WAV sink"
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

    let (master_recap_filled_s, master_filled_intervals) =
        render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut reader,
            sink,
            &segments,
            &boundary_fades,
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            map.donor_intro_end_master_s,
            xfade_s,
            cfg,
            out_dir,
            dub.donor_index,
        )?;
    drop(reader);

    Ok(SyncedDub {
        donor_index: dub.donor_index,
        wav: PathBuf::new(),
        pre_encoded: true,
        effective_cuts_master_s,
        master_recap_filled_s,
        master_filled_intervals,
    })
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

        let (out_path, pre_encoded, master_recap_filled_s, master_filled_intervals) =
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
                let (filled_s, intervals) = render_and_fill_streaming_to_sink_with_fades_and_intro(
                    &mut reader,
                    pipe_sink,
                    &segments,
                    &boundary_fades,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    map.donor_intro_end_master_s,
                    xfade_s,
                    cfg,
                    out_dir,
                    dub.donor_index,
                )?;
                (out_path, true, filled_s, intervals)
            } else {
                let out_path = out_dir.join(format!("synced_dub_{}.wav", dub.donor_index));
                let sr = reader.sample_rate() as f64;
                let total_frames = (map.master_duration_s as f64 * sr).round().max(0.0) as u64;
                let writer = WavStreamWriter::create(&out_path, reader.spec(), total_frames)?;
                let (filled_s, intervals) = render_and_fill_streaming_to_sink_with_fades_and_intro(
                    &mut reader,
                    writer,
                    &segments,
                    &boundary_fades,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    map.donor_intro_end_master_s,
                    xfade_s,
                    cfg,
                    out_dir,
                    dub.donor_index,
                )?;
                (out_path, false, filled_s, intervals)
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
            master_filled_intervals,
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

/// Minimum jump magnitude (`|delta_s| >= 1.0 s`) eligible for expanded
/// act-break master-silence rescue when the primary search finds no silence.
const RESCUE_MIN_JUMP_S: f64 = 1.0;

/// Minimum duration floor (seconds) for a rescued act-break silence outside the
/// primary radius (`max(1.5, 0.75 * |delta_s|)` and `>= |delta_s|`).
const RESCUE_MIN_SILENCE_S: f64 = 1.5;

/// Margin (seconds) padded around confirmed `[last_a .. first_b]` transition edges
/// when building the primary master-silence search window.
const TRANSITION_ZONE_PAD_S: f64 = 2.0;

/// Compute the primary master-silence search window around interior boundary
/// `boundary_idx`:
/// - For `delta <= 0`: covers `union([boundary - radius, boundary + radius],
///   [last_a - 2.0, first_b + 2.0])` within flanking confirmed anchors and segment bounds.
/// - For `delta > 0`: keeps the tight post-refinement reach
///   `[boundary - min(radius, delta + 2.5), boundary + min(radius, 2.5)]` unioned with
///   `[last_a - 2.0, first_b + 2.0]` so distant forward dialogue pauses in Scene B are
///   never grabbed when `--snap-radius-s` is large.
fn master_silence_search_bounds(
    map: &OffsetMap,
    boundary_idx: usize,
    delta: f64,
    radius: f64,
) -> (f64, f64) {
    let seg_a = map.segments[boundary_idx];
    let seg_b = map.segments[boundary_idx + 1];
    let boundary = seg_a.master_end_s as f64;
    let seg_a_start = seg_a.master_start_s as f64;
    let seg_b_end = seg_b.master_end_s as f64;
    let seg_a_floor = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S)
        .min(boundary)
        .max(OPENING_SILENCE_EPS_S);
    let seg_b_ceil = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);
    let (mut guard_lo, mut guard_hi) = snap_search_bounds(map, boundary_idx, radius);
    if map.is_seam_locked(boundary_idx) && !map.dual_edge_seam_in_master_silence(boundary_idx) {
        if let Some((t_cut, _)) = map.dual_edge_seam(boundary_idx) {
            let t_cut_f = f64::from(t_cut);
            guard_lo = guard_lo.max(t_cut_f - DUAL_EDGE_MICRO_SNAP_RADIUS_S);
            guard_hi = guard_hi.min(t_cut_f + DUAL_EDGE_MICRO_SNAP_RADIUS_S);
            if guard_lo > guard_hi {
                let c = t_cut_f.clamp(OPENING_SILENCE_EPS_S, f64::from(map.master_duration_s));
                guard_lo = c;
                guard_hi = c;
            }
        }
    }

    let (mut lo, mut hi) = if delta > 0.0 {
        let max_back = radius.min(delta + MASTER_SNAP_BACK_MARGIN_S);
        let max_fwd = radius.min(MASTER_SNAP_FWD_MARGIN_S);
        (
            guard_lo
                .max(boundary - max_back)
                .max(OPENING_SILENCE_EPS_S),
            guard_hi.min(boundary + max_fwd),
        )
    } else {
        (guard_lo.max(OPENING_SILENCE_EPS_S), guard_hi)
    };

    if let Some((la_opt, fb_opt)) = map.transition_zone(boundary_idx) {
        let non_overlap_lo = if boundary_idx > 0 {
            seg_a_floor.max((seg_a_start + boundary) * 0.5)
        } else {
            seg_a_floor
        };
        let non_overlap_hi = if boundary_idx + 1 < map.segments.len() - 1 {
            seg_b_ceil.min((boundary + seg_b_end) * 0.5)
        } else {
            seg_b_ceil
        };
        let (anchor_lo, anchor_hi) = if delta <= 0.0 {
            match map.boundary_guards.get(boundary_idx) {
                Some(g) => (
                    (g.prev_anchor_center_s() as f64 + ANCHOR_GUARD_MARGIN_S).min(boundary),
                    (g.next_anchor_center_s() as f64 - ANCHOR_GUARD_MARGIN_S).max(boundary),
                ),
                None => (non_overlap_lo, non_overlap_hi),
            }
        } else {
            (non_overlap_lo, non_overlap_hi)
        };
        let tz_min_lo = non_overlap_lo.max(anchor_lo).max(OPENING_SILENCE_EPS_S);
        let tz_max_hi = non_overlap_hi.min(anchor_hi);
        if let Some(la) = la_opt {
            lo = lo.min((f64::from(la) - TRANSITION_ZONE_PAD_S).max(tz_min_lo));
        }
        if let Some(fb) = fb_opt {
            hi = hi.max((f64::from(fb) + TRANSITION_ZONE_PAD_S).min(tz_max_hi));
        }
    }

    (lo.min(boundary), hi.max(boundary))
}

/// Resolve the best master-anchor silence for interior boundary `boundary_idx`:
/// 1. Primary search over `union([boundary ± radius], [last_a - 2.0, first_b + 2.0])`
///    evaluating every intersecting `[s_start, s_end]` with its FULL duration (never
///    truncating partially overlapping silences at `boundary ± radius`).
/// 2. If primary finds nothing on a substantial jump (`|delta_s| >= 1.0s`), run an
///    expanded commercial-break rescue search up to `±max(radius, 0.65 * W + |delta_s|)`
///    (respecting neighboring segment limits and confirmed anchor guards, and keeping
///    positive-delta forward reach bounded) accepting ONLY clear act-break silences of
///    duration `>= max(|delta_s|, max(1.5, 0.75 * |delta_s|))`.
fn resolve_master_snap_for_boundary(
    map: &OffsetMap,
    boundary_idx: usize,
    master_silences: &[SilenceInterval],
    radius: f64,
) -> Option<MasterSnap> {
    if map.boundary_has_independent_edges(boundary_idx) {
        return None;
    }
    let seg_a = map.segments[boundary_idx];
    let seg_b = map.segments[boundary_idx + 1];
    let boundary = seg_a.master_end_s as f64;
    let seg_a_start = seg_a.master_start_s as f64;
    let seg_b_end = seg_b.master_end_s as f64;
    let delta = seg_b.donor_offset_s as f64 - seg_a.donor_offset_s as f64;
    let abs_delta = delta.abs();
    let tz = map.transition_zone(boundary_idx);
    let dual_edge = map.dual_edge_seam(boundary_idx);
    let dual_edge_in_silence = map.dual_edge_seam_in_master_silence(boundary_idx);
    let seam_locked = map.is_seam_locked(boundary_idx);

    // When positive-delta Dual-Edge Seam Lock already pinned `t_cut` directly inside
    // a verified Master silence `[s0, s1]` (with positive directional contrast `d_pre > 0`,
    // `d_post > 0` and zero speech at `t_cut`), snap straight onto `t_cut` inside `[s0, s1]`
    // regardless of `--snap-radius-s` (e.g. `8 s`) so wide silences never drag the splice
    // away from the deepest commercial-break valley and short Master silences (`< delta`,
    // where Donor holds `w + delta` silence) still use `master_silence_used = true`.
    if seam_locked && dual_edge_in_silence && delta > 0.0 {
        if let Some((t_cut, _)) = dual_edge {
            let t_cut_f = f64::from(t_cut);
            let seg_a_floor = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S)
                .min(boundary)
                .max(OPENING_SILENCE_EPS_S);
            let seg_b_ceil = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);
            if let Some(iv) = master_silences
                .iter()
                .filter(|iv| {
                    let s0 = f64::from(iv.start_s);
                    let s1 = f64::from(iv.end_s);
                    s0 > OPENING_SILENCE_EPS_S
                        && s0 <= t_cut_f + 0.15
                        && s1 >= t_cut_f - 0.15
                })
                .max_by(|a, b| {
                    let a_in = f64::from(a.start_s) <= t_cut_f && t_cut_f <= f64::from(a.end_s);
                    let b_in = f64::from(b.start_s) <= t_cut_f && t_cut_f <= f64::from(b.end_s);
                    a_in.cmp(&b_in)
                        .then_with(|| (a.end_s - a.start_s).total_cmp(&(b.end_s - b.start_s)))
                })
            {
                let s0 = f64::from(iv.start_s);
                let s1 = f64::from(iv.end_s);
                let snap_s = t_cut_f.clamp(s0, s1).clamp(seg_a_floor, seg_b_ceil);
                return Some(MasterSnap {
                    snap_master_s: snap_s,
                    gap_s: 0.0,
                    silence_width_s: (s1 - s0).max(0.0),
                });
            }
        }
    }

    // Speech Guard strictly conditioned on a confirmed Dual-Edge Seam Lock (`seam_locked`):
    // When a cut happens over continuous audio/music (no act-break silence covering
    // the seam), never allow `--snap-radius-s` (e.g. 15..30 s) to drag the block across
    // active speech into an unrelated distant silence. When `seam_locked == false` (coarse
    // grid boundary), allow `--snap-radius-s` to find the real act-break silence.
    let allow_dual_edge_snap = |snap: MasterSnap| -> bool {
        if !seam_locked {
            return true;
        }
        let Some((t_in, t_out)) = dual_edge else {
            return true;
        };
        if (delta < 0.0 && -delta <= 0.15) || (delta >= 0.0 && delta < 0.06) {
            return true;
        }
        let t_in_f = f64::from(t_in);
        let t_out_f = f64::from(t_out);
        let dual_center = if delta < 0.0 {
            t_in_f + 0.5 * abs_delta
        } else {
            t_in_f
        };
        if (snap.snap_master_s - dual_center).abs() <= 0.25 {
            return true;
        }
        if !dual_edge_in_silence {
            return false;
        }
        // Even on an act-break silence, require the snapped silence interval to cover the seam.
        master_silences.iter().any(|iv| {
            let s0 = f64::from(iv.start_s);
            let s1 = f64::from(iv.end_s);
            if delta < 0.0 {
                snap.snap_master_s >= s0 - 0.05
                    && snap.snap_master_s <= s1 + 0.05
                    && s0 <= t_in_f + 0.25
                    && s1 >= t_out_f - 0.25
            } else {
                snap.snap_master_s >= s0 - 0.05
                    && snap.snap_master_s <= s1 + 0.05
                    && s0 <= t_in_f + 0.15
                    && s1 >= t_in_f - 0.15
            }
        })
    };

    let (mut search_lo, mut search_hi) =
        master_silence_search_bounds(map, boundary_idx, delta, radius);
    // When `seam_locked == false` on a wide correlation window (>= 15 s) with `delta <= 0`,
    // relax the half-window center clamp to the outer anchor bounds so `--snap-radius-s`
    // can locate a black-screen silence straddled by wide anchors.
    let relax_wide_guard = !seam_locked
        && delta <= 0.0
        && map
            .boundary_guards
            .get(boundary_idx)
            .is_some_and(|g| g.prev_anchor_window_s >= 15.0 || g.next_anchor_window_s >= 15.0);
    if relax_wide_guard {
        if let Some(g) = map.boundary_guards.get(boundary_idx) {
            let seg_a_floor = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S)
                .min(boundary)
                .max(OPENING_SILENCE_EPS_S);
            let seg_b_ceil = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);
            let wide_lo = (boundary - radius)
                .max(seg_a_floor)
                .max(f64::from(g.prev_anchor_start_s) + ANCHOR_GUARD_MARGIN_S)
                .min(boundary);
            let wide_hi = (boundary + radius)
                .min(seg_b_ceil)
                .min(f64::from(g.next_anchor_end_s()) - ANCHOR_GUARD_MARGIN_S)
                .max(boundary);
            search_lo = search_lo.min(wide_lo);
            search_hi = search_hi.max(wide_hi);
        }
    }
    if let Some(snap) = best_master_silence(
        boundary,
        delta,
        master_silences,
        search_lo,
        search_hi,
        seg_a_start,
        seg_b_end,
        abs_delta,
        tz,
    ) {
        if allow_dual_edge_snap(snap) {
            return Some(snap);
        }
        return None;
    }

    if abs_delta < RESCUE_MIN_JUMP_S
        || (seam_locked && dual_edge.is_some() && !dual_edge_in_silence)
    {
        return None;
    }

    let corr_win_s = f64::from(map.correlation_window_s());
    // When `seam_locked == false` (no silent Dual-Edge lock confirmed), allow searching the
    // full transition zone `max(snap_radius_s, 2.0 * correlation_window_s)` (clamped safely
    // to neighbor boundaries and outer anchor bounds) so wide-window lag never forces a
    // per-dub fallback mute hole in an active scene.
    let rescue_radius = if !seam_locked && delta <= 0.0 {
        radius
            .max(2.0 * corr_win_s)
            .max(0.65 * corr_win_s + abs_delta)
    } else {
        radius.max(0.65 * corr_win_s + abs_delta)
    };
    let seg_a_floor = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S)
        .min(boundary)
        .max(OPENING_SILENCE_EPS_S);
    let seg_b_ceil = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);
    let non_overlap_lo = if boundary_idx > 0 {
        seg_a_floor.max((seg_a_start + boundary) * 0.5)
    } else {
        seg_a_floor
    };
    let non_overlap_hi = if boundary_idx + 1 < map.segments.len() - 1 {
        seg_b_ceil.min((boundary + seg_b_end) * 0.5)
    } else {
        seg_b_ceil
    };

    let mut rescue_lo = (boundary - rescue_radius)
        .max(non_overlap_lo)
        .max(OPENING_SILENCE_EPS_S);
    let mut rescue_hi = if delta > 0.0 {
        (boundary + radius.min(MASTER_SNAP_FWD_MARGIN_S)).min(non_overlap_hi)
    } else {
        (boundary + rescue_radius).min(non_overlap_hi)
    };
    if delta <= 0.0 {
        if let Some(g) = map.boundary_guards.get(boundary_idx) {
            let (anchor_lo, anchor_hi) = if relax_wide_guard {
                (
                    (f64::from(g.prev_anchor_start_s) + ANCHOR_GUARD_MARGIN_S).min(boundary),
                    (f64::from(g.next_anchor_end_s()) - ANCHOR_GUARD_MARGIN_S).max(boundary),
                )
            } else {
                (
                    (g.prev_anchor_center_s() as f64 + ANCHOR_GUARD_MARGIN_S).min(boundary),
                    (g.next_anchor_center_s() as f64 - ANCHOR_GUARD_MARGIN_S).max(boundary),
                )
            };
            rescue_lo = rescue_lo.max(anchor_lo);
            rescue_hi = rescue_hi.min(anchor_hi);
        }
    }
    let rescue_lo = rescue_lo.min(boundary);
    let rescue_hi = rescue_hi.max(boundary);
    let rescue_min_width = abs_delta
        .max(RESCUE_MIN_SILENCE_S)
        .max(0.75 * abs_delta);

    let rescued = best_master_silence(
        boundary,
        delta,
        master_silences,
        rescue_lo,
        rescue_hi,
        seg_a_start,
        seg_b_end,
        rescue_min_width,
        tz,
    );
    if let Some(snap) = rescued {
        if !allow_dual_edge_snap(snap) {
            return None;
        }
        tracing::info!(
            boundary = boundary_idx,
            refined_s = format!("{:.3}", boundary),
            snap_s = format!("{:.3}", snap.snap_master_s),
            silence_width_s = format!("{:.3}", snap.silence_width_s),
            delta_s = format!("{:+.3}", delta),
            rescue_radius_s = format!("{:.2}", rescue_radius),
            "rescued act-break master-anchor silence via expanded search"
        );
    }
    rescued
}

/// Find the best master-anchor silence for interior boundary `boundary_idx`
/// respecting `--snap-radius-s`, transition-zone coverage, non-truncation of
/// intersecting intervals, wide-window commercial-break rescue, and anchor/opening
/// silence safety locks.
/// Returns `Some((snap_master_s, silence_width_s))` when a qualifying silence exists.
pub fn best_master_silence_for_boundary(
    map: &OffsetMap,
    boundary_idx: usize,
    master_silences: &[SilenceInterval],
    radius: f64,
) -> Option<(f64, f64)> {
    resolve_master_snap_for_boundary(map, boundary_idx, master_silences, radius)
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
        .map(|i| resolve_master_snap_for_boundary(map, i, master_silences, radius))
        .collect()
}

/// Pick the master silence best suited to absorb |Δ| at this boundary.
///
/// Any interval `[start, end]` that **intersects** `[search_lo, search_hi]` is
/// evaluated with its **full** duration `end - start` (never amputating `start` at
/// `search_lo` or `end` at `search_hi`, nor rejecting a real commercial break simply
/// because one endpoint extends past `±snap_radius_s`). We still require full
/// `width >= min_width_s` (at least `|Δ|`) so the inserted gap fits entirely inside
/// silent content, and never target the file-opening silence (`start <= 0.15 s`).
#[allow(clippy::too_many_arguments)]
fn best_master_silence(
    boundary: f64,
    delta: f64,
    silences: &[SilenceInterval],
    search_lo: f64,
    search_hi: f64,
    seg_a_start: f64,
    seg_b_end: f64,
    min_width_s: f64,
    transition_zone: Option<(Option<f32>, Option<f32>)>,
) -> Option<MasterSnap> {
    let needed = delta.abs();
    let req_width = min_width_s.max(needed);
    let gap_s = if delta < 0.0 { needed } else { 0.0 };
    let trans_lo = boundary - delta.max(0.0);
    let trans_hi = boundary;
    let target = if delta > 0.0 { trans_lo } else { boundary };
    let min_center = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S)
        .min(boundary)
        .max(OPENING_SILENCE_EPS_S);
    let max_center = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);

    let mut best: Option<(f64, f64, f64)> = None; // (score, width, center)
    for s in silences {
        let start = s.start_s as f64;
        let end = s.end_s as f64;
        // Never snap an interior boundary into the file-opening silence at t = 0.0.
        if start <= OPENING_SILENCE_EPS_S {
            continue;
        }
        // Require intersection with `[search_lo, search_hi]`, preserving full `[start, end]`.
        if end < search_lo || start > search_hi {
            continue;
        }
        let width = end - start;
        if width < req_width {
            continue;
        }

        // Default to the full interval's center. If an over-wide silence merged into
        // confirmed quiet post-cut foley (e.g. `-42 dB` under `--silence-db=-35`) while
        // the sub-span before `first_b` (and after `last_a`) already fits `needed`,
        // center inside that non-invading sub-span so the splice stays in the black screen.
        let mut eff_start = start;
        let mut eff_end = end;
        if let Some((la_opt, fb_opt)) = transition_zone {
            // Trim trailing leak into confirmed Segment B quiet foley FIRST so it
            // takes priority if the black screen before `first_b` already fits `needed`.
            if let Some(fb) = fb_opt {
                let fb_f = f64::from(fb);
                if eff_end > fb_f + 0.25 && fb_f - eff_start >= needed {
                    eff_end = fb_f;
                }
            }
            if let Some(la) = la_opt {
                let la_f = f64::from(la);
                if eff_start < la_f - 0.25 && eff_end - la_f >= needed {
                    eff_start = la_f;
                }
            }
        }
        let center = (eff_start + eff_end) * 0.5;
        if center <= OPENING_SILENCE_EPS_S || center < min_center || center > max_center {
            continue;
        }
        // Keep the inserted silence gap inside the valid neighbor segment bounds and away from t = 0.0.
        if gap_s > 0.0
            && (center - gap_s * 0.5 <= OPENING_SILENCE_EPS_S
                || center - gap_s * 0.5 < seg_a_start
                || center + gap_s * 0.5 > seg_b_end)
        {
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
                dub_fallback_transition_bounds(map, i),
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
    start_frame: i64,
    bin_frames: usize,
    bin_s: f64,
    num_bins: usize,
    channels: usize,
    /// Flattened `[channel][bin + 1]` cumulative sums of per-bin mean squared energy.
    prefix: Vec<f64>,
    /// Per-bin maximum across channels of mean-squared energy (`len == num_bins`).
    bin_max_msq: Vec<f64>,
}

impl LocalEnergyPrefix {
    fn from_reader<S: PcmFrameSource>(reader: &mut S, start_s: f64, end_s: f64) -> Result<Self> {
        Self::from_reader_impl(reader, start_s, end_s, false)
    }

    /// Same as [`from_reader`], but snaps `start_frame` to an exact integer multiple
    /// of `bin_frames` so 5 ms bins align cleanly to the 5 ms candidate grid.
    fn from_reader_aligned<S: PcmFrameSource>(
        reader: &mut S,
        start_s: f64,
        end_s: f64,
    ) -> Result<Self> {
        Self::from_reader_impl(reader, start_s, end_s, true)
    }

    /// Shrink this prefix table to its first `new_num_bins` bins with zero floating-point
    /// arithmetic (0-ULP bit-identical to building over the shorter range).
    fn truncate_bins(&mut self, new_num_bins: usize) {
        if new_num_bins >= self.num_bins {
            return;
        }
        let old_stride = self.num_bins + 1;
        let new_stride = new_num_bins + 1;
        let mut new_prefix = vec![0.0_f64; self.channels * new_stride];
        for c in 0..self.channels {
            let old_base = c * old_stride;
            let new_base = c * new_stride;
            new_prefix[new_base..new_base + new_stride]
                .copy_from_slice(&self.prefix[old_base..old_base + new_stride]);
        }
        self.prefix = new_prefix;
        self.bin_max_msq.truncate(new_num_bins);
        self.num_bins = new_num_bins;
    }

    /// Slice this aligned prefix table to `[offset_bins .. offset_bins + new_num_bins)`.
    fn subslice_bins(&self, offset_bins: usize, new_num_bins: usize, sr: f64) -> Self {
        let old_stride = self.num_bins + 1;
        let new_stride = new_num_bins + 1;
        let mut new_prefix = vec![0.0_f64; self.channels * new_stride];
        for c in 0..self.channels {
            let old_base = c * old_stride;
            let new_base = c * new_stride;
            let base_val = self.prefix[old_base + offset_bins];
            for b in 0..=new_num_bins {
                new_prefix[new_base + b] =
                    (self.prefix[old_base + offset_bins + b] - base_val).max(0.0);
            }
        }
        let new_start_frame = self.start_frame + (offset_bins * self.bin_frames) as i64;
        Self {
            start_s: new_start_frame as f64 / sr,
            start_frame: new_start_frame,
            bin_frames: self.bin_frames,
            bin_s: self.bin_s,
            num_bins: new_num_bins,
            channels: self.channels,
            prefix: new_prefix,
            bin_max_msq: self.bin_max_msq[offset_bins..offset_bins + new_num_bins].to_vec(),
        }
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
            start_frame,
            bin_frames,
            bin_s,
            num_bins,
            channels: 1,
            prefix,
            bin_max_msq,
        }
    }

    fn from_reader_impl<S: PcmFrameSource>(
        reader: &mut S,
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
            if req_frame > 0 {
                reader.hint_sequential_consume_before(req_frame as u64);
            }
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
            start_frame,
            bin_frames,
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

    /// Total duration (seconds) of 5 ms bins strictly inside `[lo_s, hi_s]` whose
    /// loudest channel exceeds `speech_sq`.
    fn active_speech_duration_s(&self, lo_s: f64, hi_s: f64, speech_sq: f64) -> f64 {
        if self.num_bins == 0 || hi_s <= lo_s {
            return 0.0;
        }
        let b0 = self.bin_floor(lo_s).min(self.num_bins);
        let b1 = self.bin_ceil(hi_s).min(self.num_bins);
        if b1 <= b0 {
            return 0.0;
        }
        let active_bins = self.bin_max_msq[b0..b1]
            .iter()
            .filter(|&&msq| msq >= speech_sq)
            .count();
        active_bins as f64 * self.bin_s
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
fn classify_strategies_for_dub<R: PcmFrameSource>(
    map: &OffsetMap,
    segs: &[AdjSegment],
    master_decisions: &[Option<MasterSnap>],
    master_silences: &[SilenceInterval],
    dub_silences: &[SilenceInterval],
    dub_reader: &mut R,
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

        // Non-linear discontinuous-donor boundary (reordered scene or substituted scene):
        // preserve the independently refined edges `[m_end_a .. m_start_b]` and true
        // Master gap `W_gap = m_start_b - m_end_a` instead of deriving a gap from `delta_s`.
        if map.boundary_has_independent_edges(i) {
            let m_end_a = segs[i].master_end_s;
            let m_start_b = segs[i + 1].master_start_s;
            let w_gap = (m_start_b - m_end_a).max(0.0);
            let snap = 0.5 * (m_end_a + m_start_b);
            let donor_discontinuous = ((m_start_b + off_b) - (m_end_a + off_a)).abs() > 0.50;
            let gap_s = if w_gap < NON_LINEAR_INDEPENDENT_MIN_EXTRA_GAP_S
                || (w_gap < NON_LINEAR_MIN_EXTRA_GAP_S
                    && (delta >= -0.35 || donor_discontinuous))
            {
                0.0
            } else {
                w_gap
            };
            out.push(SpliceStrategy::InDubSilence {
                snap_master_s: snap,
                gap_s,
            });
            continue;
        }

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

        if delta < -0.15 && map.is_seam_locked(i) {
            if let Some((t_in, t_out)) = map.dual_edge_seam(i) {
                let strat = select_dual_edge_guarded_strategy(
                    map,
                    i,
                    f64::from(t_in),
                    f64::from(t_out),
                    off_a,
                    off_b,
                    abs_delta,
                    master_decisions.get(i).and_then(|x| x.as_ref()),
                    master_silences,
                    dub_reader,
                    speech_sq,
                    track_id,
                )?;
                out.push(strat);
                continue;
            }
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
                dub_fallback_transition_bounds(map, i),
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
/// Effective `(guard_lo, guard_hi)` search bounds for a positive-delta boundary,
/// applying the exact dual-edge micro-snap lock used by [`select_positive_delta_strategy`].
/// Shared by `select_positive_delta_strategy`, `assess_multi_segment_streaming`, and
/// `resolve_strategy_jit` so `fits_in_main` and `scout_pipe` seeks match the real scan span.
fn positive_delta_guard_bounds(map: &OffsetMap, boundary_idx: usize, radius: f64) -> (f64, f64) {
    let (mut guard_lo, mut guard_hi) = snap_search_bounds(map, boundary_idx, radius);
    if map.is_seam_locked(boundary_idx) && !map.dual_edge_seam_in_master_silence(boundary_idx) {
        if let Some((t_cut, _)) = map.dual_edge_seam(boundary_idx) {
            let t_cut_f = f64::from(t_cut);
            guard_lo = guard_lo.max(t_cut_f - DUAL_EDGE_MICRO_SNAP_RADIUS_S);
            guard_hi = guard_hi.min(t_cut_f + DUAL_EDGE_MICRO_SNAP_RADIUS_S);
            if guard_lo > guard_hi {
                let c = t_cut_f.clamp(OPENING_SILENCE_EPS_S, f64::from(map.master_duration_s));
                guard_lo = c;
                guard_hi = c;
            }
        }
    }
    (guard_lo, guard_hi)
}

#[allow(clippy::too_many_arguments)]
fn select_positive_delta_strategy<S: PcmFrameSource>(
    map: &OffsetMap,
    boundary_idx: usize,
    boundary: f64,
    off_a: f64,
    off_b: f64,
    delta: f64,
    master_snap: Option<&MasterSnap>,
    master_silences: &[SilenceInterval],
    dub_reader: &mut S,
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
    let (guard_lo, guard_hi) = positive_delta_guard_bounds(map, boundary_idx, radius);
    let sr = dub_reader.sample_rate().max(1) as f64;
    let half_cf = xfade_s.max(POS_MIN_SEAM_WINDOW_S) * 0.5;

    let compute_bounds = |donor_dur_s: Option<f64>| -> (f64, f64, f64, f64) {
        let mut cand_lo = guard_lo.max(OPENING_SILENCE_EPS_S);
        let mut cand_hi = guard_hi;
        let donor_valid_lo = -off_a;
        match donor_dur_s {
            Some(dur_s) => {
                let donor_valid_hi = dur_s - off_b;
                if donor_valid_lo <= donor_valid_hi {
                    cand_lo = cand_lo.max(donor_valid_lo);
                    cand_hi = cand_hi.min(donor_valid_hi);
                }
            }
            None => {
                // Optimistic pre-EOF bound (donor_dur_s assumed >= scan_hi + off_b >= delta).
                cand_lo = cand_lo.max(donor_valid_lo);
            }
        }
        let (cand_lo, cand_hi) = if cand_lo <= cand_hi {
            (cand_lo, cand_hi)
        } else {
            let clamped = boundary.max(OPENING_SILENCE_EPS_S);
            (clamped, clamped)
        };
        let mut scan_lo_m = cand_lo;
        let mut scan_hi_m = cand_hi;
        if let Some(ms) = master_snap {
            scan_lo_m = scan_lo_m.min(ms.snap_master_s);
            scan_hi_m = scan_hi_m.max(ms.snap_master_s);
        }
        (cand_lo, cand_hi, scan_lo_m, scan_hi_m)
    };

    let known_dur_before = dub_reader.known_total_frames().map(|f| f as f64 / sr);
    let (mut cand_lo, mut cand_hi, mut scan_lo_m, mut scan_hi_m) =
        compute_bounds(known_dur_before);

    let dub_lo_s_init = scan_lo_m + off_a - half_cf - 0.05;
    let dub_hi_s_init = scan_hi_m + off_b + half_cf + 0.05;
    let mut dub_energy =
        LocalEnergyPrefix::from_reader_aligned(dub_reader, dub_lo_s_init, dub_hi_s_init)?;

    // If we started before EOF and discovered exact donor EOF during the read,
    // recompute exact `(cand_lo, cand_hi, scan_lo_m, scan_hi_m)` and slice `dub_energy`
    // to match `WavStreamReader` bit-for-bit.
    if known_dur_before.is_none() {
        if let Some(eof_frames) = dub_reader.known_total_frames() {
            let exact_dur_s = eof_frames as f64 / sr;
            let (e_cand_lo, e_cand_hi, e_scan_lo, e_scan_hi) = compute_bounds(Some(exact_dur_s));
            cand_lo = e_cand_lo;
            cand_hi = e_cand_hi;
            scan_lo_m = e_scan_lo;
            scan_hi_m = e_scan_hi;

            let exact_dub_lo_s = scan_lo_m + off_a - half_cf - 0.05;
            let exact_dub_hi_s = scan_hi_m + off_b + half_cf + 0.05;
            let bin_frames = dub_energy.bin_frames;
            let bin_s = dub_energy.bin_s;
            let exact_start_bin = (exact_dub_lo_s / bin_s).floor() as i64;
            let exact_start_frame = exact_start_bin * bin_frames as i64;
            let exact_end_frame = (exact_dub_hi_s * sr).ceil() as i64;
            let exact_total_frames = (exact_end_frame - exact_start_frame).max(bin_frames as i64) as usize;
            let exact_num_bins = exact_total_frames.div_ceil(bin_frames);

            if exact_start_frame == dub_energy.start_frame && exact_num_bins <= dub_energy.num_bins
            {
                dub_energy.truncate_bins(exact_num_bins);
            } else if exact_start_frame >= dub_energy.start_frame {
                let offset_bins = ((exact_start_frame - dub_energy.start_frame) / bin_frames as i64)
                    as usize;
                if offset_bins + exact_num_bins <= dub_energy.num_bins {
                    dub_energy = dub_energy.subslice_bins(offset_bins, exact_num_bins, sr);
                } else {
                    dub_energy = LocalEnergyPrefix::from_reader_aligned(
                        dub_reader,
                        exact_dub_lo_s,
                        exact_dub_hi_s,
                    )?;
                }
            } else {
                dub_energy = LocalEnergyPrefix::from_reader_aligned(
                    dub_reader,
                    exact_dub_lo_s,
                    exact_dub_hi_s,
                )?;
            }
        }
    }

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
    let tz_bounds = dub_fallback_transition_bounds(map, boundary_idx);
    let in_tz = |t: f64| -> bool {
        match tz_bounds {
            Some((lo_opt, hi_opt)) => {
                lo_opt.map_or(true, |lo| t >= lo) && hi_opt.map_or(true, |hi| t <= hi)
            }
            None => false,
        }
    };
    let mut best = evaluate(cand_lo);
    let mut best_in_tz: Option<PositiveCutCandidate> = in_tz(cand_lo).then_some(best);
    let mut consider_pos = |cand: PositiveCutCandidate| {
        if cand.cost < best.cost {
            best = cand;
        }
        if in_tz(cand.t_cut) && best_in_tz.map_or(true, |prev| cand.cost < prev.cost) {
            best_in_tz = Some(cand);
        }
    };
    let first_grid = (cand_lo / POS_CANDIDATE_STEP_S).ceil() as i64;
    let last_grid = (cand_hi / POS_CANDIDATE_STEP_S).floor() as i64;
    for g in first_grid..=last_grid {
        let t_cut = g as f64 * POS_CANDIDATE_STEP_S;
        if t_cut > cand_lo && t_cut < cand_hi {
            consider_pos(evaluate(t_cut));
        }
    }
    for special in [cand_hi, trans_lo, boundary] {
        if special >= cand_lo && special <= cand_hi {
            consider_pos(evaluate(special));
        }
    }
    // Guard against jumping into a dialogue pause inside confirmed next-segment audio
    // (`> first_b + 1.0s`) when a clean dub pause already exists inside `[last_a - 1.5 .. first_b + 1.0]`.
    if let (Some((_, Some(tz_hi))), Some(tz_cand)) = (tz_bounds, best_in_tz) {
        if best.t_cut > tz_hi
            && tz_cand.stats.deleted_speech_frames == 0
            && tz_cand.left_trunc_bins == 0
            && tz_cand.stats.active_frac < 1.0
        {
            best = tz_cand;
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

/// Preferred transition-zone bounds `[last_a - 1.5, first_b + 1.0]` used to guard
/// `per-dub fallback` (`InDubSilence`) against jumping into a dialogue pause inside
/// audio already confirmed as belonging to the next segment (`> first_b + 1.0 s`).
fn dub_fallback_transition_bounds(
    map: &OffsetMap,
    boundary_idx: usize,
) -> Option<(Option<f64>, Option<f64>)> {
    let (la_opt, fb_opt) = map.transition_zone(boundary_idx)?;
    let tz_lo = la_opt.map(|a| f64::from(a) - 1.5);
    let tz_hi = fb_opt.map(|b| f64::from(b) + 1.0);
    if tz_lo.is_some() || tz_hi.is_some() {
        Some((tz_lo, tz_hi))
    } else {
        None
    }
}

/// Negative-delta (`delta < 0`) local minimum-RMS splice placement (A4) inside
/// `[boundary - 3.0, boundary + 3.0]` clamped by `snap_search_bounds`.
/// Picks the quietest donor point `d_splice = t_cut + (off_a + off_b) / 2` (and
/// `d_next = t_cut + off_b`) so gap-fill / room-tone never splits a word in half.
/// When a confirmed transition zone `[last_a .. first_b]` is recorded, avoids picking
/// a pause inside confirmed next-segment audio (`> first_b + 1.0s`) whenever a valid
/// dub pause exists inside `[last_a - 1.5s .. first_b + 1.0s]`.
const DUAL_EDGE_MICRO_SNAP_RADIUS_S: f64 = 0.250;
const DUAL_EDGE_SPEECH_TRAMPLE_MAX_S: f64 = 0.030;

/// Speech Guard + local `±250 ms` micro-snap for Dual-Edge locked extended scenes
/// (`--fill-extended-scenes`, `delta_s < -1.0`):
/// - Keeps a clean `InMasterSilence` snap ONLY when a real act-break silence covers
///   `t_in` AND shifting from `dual_center` to `snap` traverses zero active dub speech
///   (`> speech_db`).
/// - Otherwise rejects any distant pull and restricts adjustment to a `±250 ms` local
///   micro-snap around the Dual-Edge peak, picking the local minimum-RMS / inter-word
///   valley in the dub track so syllables are never split.
#[allow(clippy::too_many_arguments)]
fn select_dual_edge_guarded_strategy<S: PcmFrameSource>(
    map: &OffsetMap,
    boundary_idx: usize,
    t_in_s: f64,
    t_out_s: f64,
    off_a: f64,
    off_b: f64,
    gap_s: f64,
    master_snap: Option<&MasterSnap>,
    master_silences: &[SilenceInterval],
    dub_reader: &mut S,
    speech_sq: f64,
    track_id: u32,
) -> Result<SpliceStrategy> {
    let seg_a = map.segments[boundary_idx];
    let seg_b = map.segments[boundary_idx + 1];
    let seg_a_start = f64::from(seg_a.master_start_s);
    let seg_b_end = f64::from(seg_b.master_end_s);
    let dual_center = t_in_s + 0.5 * gap_s;
    let mid_off = (off_a + off_b) * 0.5;
    let t_donor = dual_center + mid_off; // == t_in_s + off_a == t_out_s + off_b

    // 1. Check whether a proposed act-break master silence covers `t_in` without crossing dub speech.
    if let Some(m) = master_snap {
        let shift = m.snap_master_s - dual_center;
        let covers_seam = map.dual_edge_seam_in_master_silence(boundary_idx)
            && master_silences.iter().any(|iv| {
                let s0 = f64::from(iv.start_s);
                let s1 = f64::from(iv.end_s);
                m.snap_master_s >= s0 - 0.05
                    && m.snap_master_s <= s1 + 0.05
                    && s0 <= t_in_s + 0.25
                    && s1 >= t_out_s - 0.25
            });
        if covers_seam || shift.abs() <= 0.02 {
            let t_donor_snap = m.snap_master_s + mid_off;
            let disp_lo = t_donor.min(t_donor_snap);
            let disp_hi = t_donor.max(t_donor_snap);
            let tramples_dub_speech = if disp_hi - disp_lo > 0.015 {
                let e = LocalEnergyPrefix::from_reader(
                    dub_reader,
                    (disp_lo - 0.04).max(0.0),
                    disp_hi + 0.04,
                )?;
                e.active_speech_duration_s(disp_lo, disp_hi, speech_sq)
                    >= DUAL_EDGE_SPEECH_TRAMPLE_MAX_S
            } else {
                false
            };
            if !tramples_dub_speech {
                return Ok(SpliceStrategy::InMasterSilence {
                    snap_master_s: m.snap_master_s,
                    gap_s,
                });
            }
            tracing::info!(
                track = track_id,
                boundary = boundary_idx,
                dual_center_s = format!("{:.3}", dual_center),
                rejected_snap_s = format!("{:.3}", m.snap_master_s),
                "dual-edge speech guard rejected master-silence snap across active dub speech"
            );
        }
    }

    // 2. Local `±250 ms` micro-snap around Dual-Edge peak seeking minimum dub RMS / inter-word pause.
    let min_safe_t = (seg_a_start + 0.5 * gap_s + 0.02)
        .max(OPENING_SILENCE_EPS_S + 0.5 * gap_s)
        .max(-mid_off + 0.02);
    let max_safe_t = (seg_b_end - 0.5 * gap_s - 0.02).max(min_safe_t);
    let micro_lo = (dual_center - DUAL_EDGE_MICRO_SNAP_RADIUS_S).max(min_safe_t);
    let mut micro_hi = (dual_center + DUAL_EDGE_MICRO_SNAP_RADIUS_S).min(max_safe_t);
    if let Some(total_f) = dub_reader.known_total_frames() {
        let dub_dur_s = total_f as f64 / dub_reader.sample_rate().max(1) as f64;
        micro_hi = micro_hi.min(dub_dur_s - mid_off - 0.02);
    }
    if micro_lo > micro_hi {
        return Ok(SpliceStrategy::AtBoundary { gap_s });
    }

    let dub_lo_s = (micro_lo + mid_off - 0.05).max(0.0);
    let dub_hi_s = (micro_hi + mid_off + 0.05).max(dub_lo_s + 0.05);
    let dub_energy = LocalEnergyPrefix::from_reader(dub_reader, dub_lo_s, dub_hi_s)?;

    // In uniform-energy background music, a gentle distance tie-breaker keeps the cut
    // pinned right at `dual_center` (< 10 ms error), while an actual inter-word dip
    // (e.g. -40 dB vs -16 dB syllable) cleanly wins inside `±250 ms`.
    let eval_micro = |t_cut: f64| -> (f64, f64) {
        let d_cut = t_cut + mid_off;
        let rms = dub_energy.max_channel_rms(d_cut - 0.020, d_cut + 0.020);
        let score = rms + 0.015 * (t_cut - dual_center).abs();
        (score, rms)
    };

    let num_steps = ((micro_hi - micro_lo) / CANDIDATE_STEP_S).floor().max(0.0) as usize;
    let mut best_t = dual_center.clamp(micro_lo, micro_hi);
    let (mut best_score, mut best_rms) = eval_micro(best_t);
    for k in 0..=num_steps {
        let t_cut = (micro_lo + k as f64 * CANDIDATE_STEP_S).min(micro_hi);
        let (sc, rms) = eval_micro(t_cut);
        if sc < best_score {
            best_score = sc;
            best_t = t_cut;
            best_rms = rms;
        }
    }

    tracing::info!(
        track = track_id,
        boundary = boundary_idx,
        t_in_s = format!("{:.3}", best_t - 0.5 * gap_s),
        t_out_s = format!("{:.3}", best_t + 0.5 * gap_s),
        micro_shift_ms = format!("{:+.1}", (best_t - dual_center) * 1000.0),
        dub_rms_db = format!("{:.1}", 20.0 * best_rms.max(1e-6).log10()),
        "dual-edge speech guard applied local ±250ms micro-snap"
    );

    Ok(SpliceStrategy::InDubSilence {
        snap_master_s: best_t,
        gap_s,
    })
}

#[allow(clippy::too_many_arguments)]
fn select_negative_delta_dub_cut<S: PcmFrameSource>(
    map: &OffsetMap,
    boundary_idx: usize,
    boundary: f64,
    off_a: f64,
    off_b: f64,
    gap_s: f64,
    dub_reader: &mut S,
    radius: f64,
    silence_lin: f64,
    speech_lin: f64,
) -> Result<Option<f64>> {
    let (mut guard_lo, mut guard_hi) = snap_search_bounds(map, boundary_idx, radius);
    if map.is_seam_locked(boundary_idx) && !map.dual_edge_seam_in_master_silence(boundary_idx) {
        if let Some((t_cut, _)) = map.dual_edge_seam(boundary_idx) {
            let t_cut_f = f64::from(t_cut);
            guard_lo = guard_lo.max(t_cut_f - DUAL_EDGE_MICRO_SNAP_RADIUS_S);
            guard_hi = guard_hi.min(t_cut_f + DUAL_EDGE_MICRO_SNAP_RADIUS_S);
            if guard_lo > guard_hi {
                let c = t_cut_f.clamp(OPENING_SILENCE_EPS_S, f64::from(map.master_duration_s));
                guard_lo = c;
                guard_hi = c;
            }
        }
    }
    let sr = dub_reader.sample_rate().max(1) as f64;
    let max_span = radius.min(DUB_NEG_RADIUS_S);
    let min_safe_t = OPENING_SILENCE_EPS_S + gap_s * 0.5;
    let mid_off = (off_a + off_b) * 0.5;
    let donor_valid_lo = -off_b.min(mid_off);

    let compute_neg_bounds = |donor_dur_s: Option<f64>| -> (f64, f64) {
        let mut cand_lo = guard_lo.max(boundary - max_span).max(min_safe_t);
        let mut cand_hi = guard_hi.min(boundary + max_span);
        match donor_dur_s {
            Some(dur_s) => {
                let donor_valid_hi = dur_s - off_a.max(mid_off);
                if donor_valid_lo <= donor_valid_hi {
                    cand_lo = cand_lo.max(donor_valid_lo);
                    cand_hi = cand_hi.min(donor_valid_hi);
                }
            }
            None => {
                cand_lo = cand_lo.max(donor_valid_lo);
            }
        }
        (cand_lo, cand_hi)
    };

    let known_dur_before = dub_reader.known_total_frames().map(|f| f as f64 / sr);
    let (mut cand_lo, mut cand_hi) = compute_neg_bounds(known_dur_before);
    if cand_lo > cand_hi {
        return Ok(None);
    }
    let dub_lo_s = (cand_lo + off_b.min(mid_off)) - 0.05;
    let dub_hi_s = (cand_hi + off_a.max(mid_off)) + 0.05;
    let mut dub_energy = LocalEnergyPrefix::from_reader(dub_reader, dub_lo_s, dub_hi_s)?;

    if known_dur_before.is_none() {
        if let Some(eof_frames) = dub_reader.known_total_frames() {
            let exact_dur_s = eof_frames as f64 / sr;
            let (e_lo, e_hi) = compute_neg_bounds(Some(exact_dur_s));
            if e_lo > e_hi {
                return Ok(None);
            }
            cand_lo = e_lo;
            cand_hi = e_hi;
            let exact_dub_lo_s = (cand_lo + off_b.min(mid_off)) - 0.05;
            let exact_dub_hi_s = (cand_hi + off_a.max(mid_off)) + 0.05;
            let exact_start_frame = (exact_dub_lo_s * sr).floor() as i64;
            let exact_end_frame = (exact_dub_hi_s * sr).ceil() as i64;
            let bin_frames = dub_energy.bin_frames;
            let exact_total_frames =
                (exact_end_frame - exact_start_frame).max(bin_frames as i64) as usize;
            let exact_num_bins = exact_total_frames.div_ceil(bin_frames);
            if exact_start_frame == dub_energy.start_frame && exact_num_bins <= dub_energy.num_bins
            {
                dub_energy.truncate_bins(exact_num_bins);
            } else {
                dub_energy =
                    LocalEnergyPrefix::from_reader(dub_reader, exact_dub_lo_s, exact_dub_hi_s)?;
            }
        }
    }

    let eval_neg = |t_cut: f64| -> (f64, f64, f64) {
        let d_splice = t_cut + mid_off;
        let d_next = t_cut + off_b;
        let rms_splice = dub_energy.max_channel_rms(d_splice - 0.030, d_splice + 0.030);
        let rms_next = dub_energy.max_channel_rms(d_next - EDGE_SMOOTH_HALF_S, d_next + EDGE_SMOOTH_HALF_S);
        let local_rms = rms_splice + 0.35 * rms_next;
        let score = local_rms + 0.002 * (t_cut - boundary).abs();
        (score, rms_splice, local_rms)
    };

    let tz_bounds = dub_fallback_transition_bounds(map, boundary_idx);
    let in_tz = |t: f64| -> bool {
        match tz_bounds {
            Some((lo_opt, hi_opt)) => {
                lo_opt.map_or(true, |lo| t >= lo) && hi_opt.map_or(true, |hi| t <= hi)
            }
            None => false,
        }
    };

    let num_steps = ((cand_hi - cand_lo) / CANDIDATE_STEP_S).floor().max(0.0) as usize;
    let mut best_t = cand_lo;
    let (mut best_score, mut best_rms_splice, mut best_local_rms) = eval_neg(cand_lo);
    let mut best_tz: Option<(f64, f64, f64, f64)> =
        in_tz(cand_lo).then_some((cand_lo, best_score, best_rms_splice, best_local_rms));

    let mut consider_neg = |t_cut: f64| {
        let (score, rms_splice, local_rms) = eval_neg(t_cut);
        if score < best_score {
            best_t = t_cut;
            best_score = score;
            best_rms_splice = rms_splice;
            best_local_rms = local_rms;
        }
        if in_tz(t_cut) && best_tz.map_or(true, |(_, bs, _, _)| score < bs) {
            best_tz = Some((t_cut, score, rms_splice, local_rms));
        }
    };
    for k in 1..=num_steps {
        let t_cut = (cand_lo + k as f64 * CANDIDATE_STEP_S).min(cand_hi);
        consider_neg(t_cut);
    }
    if boundary >= cand_lo && boundary <= cand_hi {
        consider_neg(boundary);
    }

    let (_, _, boundary_local_rms) = eval_neg(boundary.clamp(cand_lo, cand_hi));
    let qualifies = |rms_splice: f64, local_rms: f64| -> bool {
        rms_splice < silence_lin
            || (rms_splice < speech_lin && local_rms < boundary_local_rms * 0.75)
    };

    if let (Some((_, Some(tz_hi))), Some((tz_t, _, tz_rms, tz_local))) = (tz_bounds, best_tz) {
        if best_t > tz_hi && qualifies(tz_rms, tz_local) {
            return Ok(Some(tz_t));
        }
    }

    if qualifies(best_rms_splice, best_local_rms) {
        Ok(Some(best_t))
    } else {
        Ok(None)
    }
}

/// Mutual-silence search on the donor dub itself: find a master time `t'` inside
/// `[search_lo, search_hi]` (enforcing `--snap-radius-s`, anchor safety locks,
/// and non-zero floor) such that *both* donor reads (`t' + off_a` and `t' + off_b`)
/// sit inside detected dub silence intervals, never snapping into file-opening silence.
/// When `prefer_zone` (`[last_a - 1.5, first_b + 1.0]`) is provided, avoids choosing
/// a pause inside confirmed next-segment audio (`> first_b + 1.0`) whenever a valid
/// mutual dub silence exists inside the transition zone.
fn find_dub_mutual_silence(
    boundary: f64,
    off_a: f64,
    off_b: f64,
    silences: &[SilenceInterval],
    search_lo: f64,
    search_hi: f64,
    prefer_zone: Option<(Option<f64>, Option<f64>)>,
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
    let mut best_in_tz: Option<(f64, f64)> = None;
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
            if let Some((tz_lo_opt, tz_hi_opt)) = prefer_zone {
                let zlo = tz_lo_opt.map_or(lo, |z| lo.max(z));
                let zhi = tz_hi_opt.map_or(hi, |z| hi.min(z));
                if zlo <= zhi {
                    let tz_t = boundary.clamp(zlo, zhi);
                    if tz_t > OPENING_SILENCE_EPS_S
                        && (gap_s <= 0.0 || tz_t - gap_s * 0.5 > OPENING_SILENCE_EPS_S)
                    {
                        let tz_dev = (tz_t - boundary).abs();
                        if best_in_tz.map_or(true, |(d, _)| tz_dev < d) {
                            best_in_tz = Some((tz_dev, tz_t));
                        }
                    }
                }
            }
        }
    }
    if let (Some((_, Some(tz_hi))), Some((_, tz_t)), Some((_, overall_t))) =
        (prefer_zone, best_in_tz, best)
    {
        if overall_t > tz_hi {
            return Some(tz_t);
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
fn measure_window_db<S: PcmFrameSource>(reader: &mut S, lo_s: f64, hi_s: f64) -> Result<f64> {
    let sr = reader.sample_rate().max(1) as f64;
    let lo_f = (lo_s * sr).floor() as i64;
    let hi_f = (hi_s * sr).ceil() as i64;
    let frames = (hi_f - lo_f).max(1) as usize;
    measure_window_db_frames(reader, lo_f, frames)
}

/// Measure local maximum per-channel RMS (dBFS) over exact `[start_frame .. start_frame + frames)`
/// from `reader`. Shared with the `DonorDubPipe` / `WindowedDonorPipe` onset check for
/// bit-identical threshold decisions.
fn measure_window_db_frames<S: PcmFrameSource>(
    reader: &mut S,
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
#[allow(clippy::too_many_arguments)]
fn compute_boundary_fade_from_seams(
    boundary_idx: usize,
    snap: f64,
    seg_a_start: f64,
    seg_b_end: f64,
    seam0_db: f64,
    seam1_db: f64,
    base_xfade_s: f64,
    adaptive_s: f64,
) -> BoundaryFade {
    let seam_max_db = seam0_db.max(seam1_db);
    if seam_max_db > ADAPTIVE_NON_SILENT_SEAM_DB {
        let seg_a_dur = (snap - seg_a_start).max(0.0);
        let seg_b_dur = (seg_b_end - snap).max(0.0);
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
            boundary = boundary_idx,
            snap_s = format!("{:.3}", snap),
            seam0_db = format!("{:.1}", seam0_db),
            seam1_db = format!("{:.1}", seam1_db),
            eff_xfade_ms = format!("{:.1}", eff_s * 1000.0),
            "non-silent splice — widening adaptive Hann crossfade"
        );
        BoundaryFade {
            xfade_s: eff_s,
            use_hann: true,
            left_overlap_s,
            right_overlap_s,
        }
    } else {
        BoundaryFade::symmetric_sin(base_xfade_s)
    }
}

fn compute_boundary_fades<R: PcmFrameSource>(
    segs: &[AdjSegment],
    strategies: &[SpliceStrategy],
    reader: &mut R,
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
        let is_reordered_direct = (d1 - d0) < -0.5 && cfg.reordered_scenes;
        if is_reordered_direct {
            let seam_max_db = seam0_db.max(seam1_db);
            let eff_s = if seam_max_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                0.040_f64.clamp(0.018, 0.045)
            } else {
                0.020_f64.clamp(0.018, 0.045)
            };
            let max_safe = ((snap - segs[i].master_start_s)
                .min(segs[i + 1].master_end_s - snap)
                * 0.25)
                .max(base_xfade_s);
            out.push(BoundaryFade::symmetric_sin(eff_s.min(max_safe)));
            continue;
        }
        out.push(compute_boundary_fade_from_seams(
            i,
            snap,
            segs[i].master_start_s,
            segs[i + 1].master_end_s,
            seam0_db,
            seam1_db,
            base_xfade_s,
            adaptive_s,
        ));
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

fn apply_single_boundary_geometry(
    segs: &mut [AdjSegment],
    i: usize,
    strat: SpliceStrategy,
    bf: BoundaryFade,
) {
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
        let bf = boundary_fades
            .get(i)
            .copied()
            .unwrap_or_else(|| BoundaryFade::symmetric_sin(xfade_s));
        apply_single_boundary_geometry(segs, i, strategies[i], bf);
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
#[derive(Debug, Clone)]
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
    writer: S,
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
    let (filled_s, _intervals) = render_and_fill_streaming_to_sink_with_fades_and_intro(
        reader,
        writer,
        segments,
        boundary_fades,
        master_duration_s,
        valid_start_s,
        valid_end_s,
        None,
        xfade_s,
        cfg,
        workspace,
        track_id,
    )?;
    Ok(filled_s)
}

#[allow(clippy::too_many_arguments)]
fn render_and_fill_streaming_to_sink_with_fades_and_intro<S: PcmBlockSink>(
    reader: &mut WavStreamReader,
    mut writer: S,
    segments: &[AdjSegment],
    boundary_fades: &[BoundaryFade],
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    donor_intro_end_master_s: Option<f32>,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<(f64, Vec<MasterFilledInterval>)> {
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

    let mut recap_zones = detect_authorized_master_fill_zones(
        segments,
        &seg_frames,
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        donor_intro_end_master_s,
        sr,
        cfg,
    );
    if let Some(ref source) = cfg.master_recap_source {
        let _ = refine_all_master_fill_zones_sorted_by_donor(
            &mut recap_zones,
            source,
            reader,
            &mut seg_frames,
            total_frames,
            valid_lo_frame,
            valid_hi_frame,
            sr,
            cfg,
            track_id,
        );
    }
    let skip_smooth_boundaries: Vec<usize> = recap_zones
        .iter()
        .filter_map(|z| z.boundary_idx)
        .collect();

    let mut gap_descs = if cfg.smooth_gaps {
        build_gap_descriptors(
            segments,
            reader.frames(),
            sr,
            xfade_s,
            cfg,
            track_id,
            &skip_smooth_boundaries,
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
    let mut master_filled_intervals: Vec<MasterFilledInterval> = Vec::new();
    while block_start_u < total_frames {
        let block_start = block_start_u as i64;

        // On-demand streaming Master audio fill for strictly authorized unmapped regions
        // (>= 2.0 s under Rules 1, 2, or 3a). Streams `s16le` directly in 64 KiB chunks
        // with exact frame count and 10–30 ms Hann micro-crossfade(s), falling back
        // cleanly to silence on error.
        if let Some(z_idx) = recap_zones
            .iter()
            .position(|z| !z.handled && block_start == z.zone_start_frame())
        {
            recap_zones[z_idx].handled = true;
            let zone = recap_zones[z_idx];
            if let Some(ref source) = cfg.master_recap_source {
                if let Some(filled_s) = try_stream_master_recap_zone(
                    source,
                    &zone,
                    reader,
                    &mut writer,
                    &seg_frames,
                    sr,
                    channels,
                    track_id,
                )? {
                    master_recap_filled_s += filled_s;
                    master_filled_intervals.push(zone.to_filled_interval(sr, filled_s));
                    let end_f = zone.zone_end_frame();
                    active_patches.retain(|p| p.zone_end_frame() > end_f);
                    block_start_u = end_f as usize;
                    continue;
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
                    recap_zones
                        .iter()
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
                    && (src_start as u64) >= donor_total_frames
                    && seg_idx + 1 == seg_frames.len()
                    && cfg.fill_extended_scenes
                    && cfg.master_recap_source.is_some()
                {
                    // Rule 3b (post-EOF tail): donor audio physically ended while >= 2.0 s
                    // of active master footage remains on the final segment.
                    let mut tail_end = (total_frames as i64).min(valid_hi_frame).min(seg.m_end);
                    if let Some(z) = next_patch_start {
                        tail_end = tail_end.min(z);
                    }
                    if tail_end > block_start {
                        let tail_frames = (tail_end - block_start) as usize;
                        if let Some(ref source) = cfg.master_recap_source {
                            if let Some(filled_s) = try_stream_post_eof_master_tail(
                                source,
                                block_start,
                                tail_end,
                                reader.sample_rate(),
                                channels,
                                cfg,
                                &mut writer,
                                track_id,
                            )? {
                                master_recap_filled_s += filled_s;
                                master_filled_intervals.push(MasterFilledInterval {
                                    kind: "tail".to_string(),
                                    start_s: block_start as f64 / sr,
                                    end_s: tail_end as f64 / sr,
                                    duration_s: filled_s,
                                    gain_db: None,
                                    left_xfade_ms: None,
                                    right_xfade_ms: None,
                                });
                                active_patches.retain(|p| p.zone_end_frame() > tail_end);
                                block_start_u += tail_frames;
                                continue;
                            }
                        }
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
        if let Some(z_start) = recap_zones
            .iter()
            .filter(|z| !z.handled && z.zone_start_frame() > block_start)
            .map(|z| z.zone_start_frame())
            .min()
        {
            block_len = block_len.min((z_start - block_start) as usize);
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
    Ok((master_recap_filled_s, master_filled_intervals))
}

/// Describes an objectively authorized unmapped Master footage zone eligible
/// to be filled via streaming from `master_anchor_track` into the output sink.
#[derive(Debug, Clone, Copy)]
struct MasterRecapZone {
    gap_start_frame: i64,
    gap_end_frame: i64,
    boundary_idx: Option<usize>,
    left_cf_frames: usize,
    right_cf_frames: usize,
    left_seg_idx: Option<usize>,
    right_seg_idx: Option<usize>,
    /// Speech-gated RMS level-matching gain (dB) applied to Master audio (`[-6, +9]` dB).
    gain_db: f32,
    reason: &'static str,
    handled: bool,
}

impl MasterRecapZone {
    fn zone_start_frame(&self) -> i64 {
        self.gap_start_frame - self.left_cf_frames as i64
    }

    fn zone_end_frame(&self) -> i64 {
        self.gap_end_frame + self.right_cf_frames as i64
    }

    fn interval_kind(&self) -> &'static str {
        if self.reason == "exclusive_master_tail" {
            "tail"
        } else if self.reason == "ambient_bridge" {
            "ambience"
        } else if self.boundary_idx.is_none() {
            "recap"
        } else {
            "extra"
        }
    }

    fn to_filled_interval(&self, sr: f64, filled_s: f64) -> MasterFilledInterval {
        let sr = sr.max(1.0);
        MasterFilledInterval {
            kind: self.interval_kind().to_string(),
            start_s: self.gap_start_frame as f64 / sr,
            end_s: self.gap_end_frame as f64 / sr,
            duration_s: filled_s,
            gain_db: Some(self.gain_db),
            left_xfade_ms: Some((self.left_cf_frames as f64 / sr * 1000.0) as f32),
            right_xfade_ms: Some((self.right_cf_frames as f64 / sr * 1000.0) as f32),
        }
    }
}

/// Minimum genuine unmapped Master gap (`W_gap = m_start_{k+1} - m_end_k`) in
/// non-linear active-interval mode:
/// - `NON_LINEAR_ACTIVE_GAP_DETECT_S` (`0.20 s`): detects non-linear active intervals,
///   exclusive Master tail, and Dual-Edge-confirmed pure insertions containing active speech.
/// - `NON_LINEAR_MIN_EXTRA_GAP_S` (`2.0 s`): minimum interior gap duration required before
///   emitting an English `extra` block when `delta_s >= 0` or Dual-Edge did NOT confirm a
///   pure `L = -delta_s` insertion containing active speech.
/// - `NON_LINEAR_INDEPENDENT_MIN_EXTRA_GAP_S` (`0.80 s`): micro-gap floor for independent edges.
const NON_LINEAR_ACTIVE_GAP_DETECT_S: f64 = 0.20;
const NON_LINEAR_MIN_EXTRA_GAP_S: f64 = 2.0;
const NON_LINEAR_INDEPENDENT_MIN_EXTRA_GAP_S: f64 = 0.80;

/// Detect whether `segments` represents a non-linear active-interval timeline
/// (reordered scenes, delayed opening start, or substituted scenes where `W_gap`
/// is decoupled from `delta_s`).
fn is_non_linear_active_segments(segments: &[AdjSegment], cfg: &SpliceConfig) -> bool {
    if cfg.reordered_scenes {
        return true;
    }
    if !cfg.fill_extended_scenes {
        return false;
    }
    if segments
        .first()
        .is_some_and(|s| s.master_start_s > 0.05)
    {
        return true;
    }
    for w in segments.windows(2) {
        let prev_d_end = w[0].master_end_s + w[0].donor_offset_s;
        let next_d_start = w[1].master_start_s + w[1].donor_offset_s;
        if next_d_start < prev_d_end - 0.5 {
            return true;
        }
        let delta = w[1].donor_offset_s - w[0].donor_offset_s;
        let gap = w[1].master_start_s - w[0].master_end_s;
        if delta >= -0.05 && gap >= NON_LINEAR_ACTIVE_GAP_DETECT_S {
            return true;
        }
    }
    false
}

/// Strictly detect an authorized opening Master-fill zone under Rule 1
/// (`donor_time < 0`) and/or Rule 2 (positively proven incompatible donor opening
/// intro `0 <= donor_time < T_entry_donor <= 30 s`), requiring total unmapped
/// duration `>= 2.0 s` (or `>= 0.20 s` unmapped Master opening in non-linear mode).
///
/// Priority to dubbing: NEVER extends past `donor_time = 0` unless
/// `donor_intro_end_master_s` was positively proven by `detect_incompatible_donor_intro`
/// or the non-linear mapper left `[0 .. segments[0].master_start_s]` unmapped.
#[allow(clippy::too_many_arguments)]
fn detect_opening_master_fill_zone(
    segments: &[AdjSegment],
    seg_frames: &[SegFrames],
    total_frames: usize,
    valid_hi_frame: i64,
    donor_intro_end_master_s: Option<f32>,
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
    let is_non_linear = is_non_linear_active_segments(segments, cfg);
    if !is_non_linear && segments[0].master_start_s > 0.05 {
        return None;
    }

    let total_i64 = total_frames as i64;
    let base_cf = (master_fill_xfade_s(cfg) * sr).round().max(1.0) as usize;
    let t_donor0_s = (-segments[0].donor_offset_s).max(0.0);
    let intro_end_s = donor_intro_end_master_s
        .map(f64::from)
        .filter(|&v| v > t_donor0_s + 0.05);
    let unmapped_open_s = if is_non_linear && segments[0].master_start_s >= MASTER_FILL_MIN_GAP_S {
        Some(segments[0].master_start_s.max(t_donor0_s))
    } else {
        None
    };

    let (gap_end_s, reason) = match (intro_end_s, unmapped_open_s) {
        (Some(t_entry), Some(u_open)) => {
            let best = t_entry.max(u_open);
            if best >= MASTER_FILL_MIN_GAP_S {
                (best, "non_linear_opening_recap")
            } else {
                return None;
            }
        }
        (Some(t_entry), None) if t_entry >= MASTER_FILL_MIN_GAP_S => {
            let reason = if t_donor0_s >= 0.5 {
                "donor_pre_start+donor_intro_incompatible"
            } else {
                "donor_intro_incompatible"
            };
            (t_entry, reason)
        }
        (None, Some(u_open)) if u_open >= MASTER_FILL_MIN_GAP_S => {
            (u_open, "non_linear_opening_recap")
        }
        _ if t_donor0_s >= MASTER_FILL_MIN_GAP_S => (t_donor0_s, "donor_pre_start"),
        _ => return None,
    };

    let gap_end = (gap_end_s * sr).round().min(total_i64 as f64) as i64;
    if gap_end <= 0 || (gap_end as f64 / sr) < MASTER_FILL_MIN_GAP_S {
        return None;
    }

    let right_avail = (seg_frames[0].m_end.min(valid_hi_frame) - gap_end).max(0) as usize;
    let right_cf = if right_avail > 0 && seg_frames[0].m_start <= gap_end + 1 {
        base_cf
            .max(seg_frames[0].fade_in_frames)
            .min(right_avail / 4)
            .min((gap_end as usize) / 4)
    } else {
        0
    };
    Some(MasterRecapZone {
        gap_start_frame: 0,
        gap_end_frame: gap_end,
        boundary_idx: None,
        left_cf_frames: 0,
        right_cf_frames: right_cf,
        left_seg_idx: None,
        right_seg_idx: if right_cf > 0 { Some(0) } else { None },
        gain_db: 0.0,
        reason,
        handled: false,
    })
}

/// Strictly detect an authorized interior Master-fill zone at boundary `boundary_idx`.
///
/// - **Legacy linear mode (`!is_non_linear`)**: requires `delta_s <= -2.0 s`,
///   `gap_s >= 2.0 s`, and `gap_s > max_smooth_s`.
/// - **Non-linear active-interval mode (`is_non_linear`)**: routes strictly by the
///   real unmapped Master gap `W_gap = seg_b.master_start_s - seg_a.master_end_s`:
///   - `W_gap < 0.20 s`: returns `None` (direct `Dub -> Dub` re-seek cut, never English).
///   - `W_gap >= 0.20 s`: authorizes `extra` whenever `cfg.fill_extended_scenes == true`
///     (even when `delta_s >= 0.0`, e.g. substituted Master-only scene!).
#[allow(clippy::too_many_arguments)]
fn detect_boundary_master_fill_zone(
    boundary_idx: usize,
    seg_a: AdjSegment,
    seg_b: AdjSegment,
    sf_a: SegFrames,
    sf_b: SegFrames,
    left_compact_idx: usize,
    right_compact_idx: usize,
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    sr: f64,
    cfg: &SpliceConfig,
    is_non_linear: bool,
    allow_short_speech_extra: bool,
) -> Option<MasterRecapZone> {
    if !cfg.fill_extended_scenes
        || cfg.master_recap_source.is_none()
        || total_frames == 0
        || sr <= 0.0
    {
        return None;
    }

    let delta_s = seg_b.donor_offset_s - seg_a.donor_offset_s;
    let gap_start_s = seg_a.master_end_s;
    let gap_end_s = seg_b.master_start_s;
    let gap_s = (gap_end_s - gap_start_s).max(0.0);
    let max_smooth_s = max_smooth_gap_coverage_s(cfg);

    let min_nl_gap_s = if allow_short_speech_extra && delta_s < -0.15 {
        NON_LINEAR_ACTIVE_GAP_DETECT_S
    } else {
        NON_LINEAR_MIN_EXTRA_GAP_S
    };

    let is_extra_zone = if is_non_linear {
        gap_s >= min_nl_gap_s
    } else {
        -delta_s >= MASTER_FILL_MIN_GAP_S
            && gap_s >= MASTER_FILL_MIN_GAP_S
            && (max_smooth_s <= 0.0 || gap_s > max_smooth_s)
    };

    let (min_gap_frames_s, reason) = if is_extra_zone {
        let min_s = if is_non_linear {
            min_nl_gap_s
        } else {
            MASTER_FILL_MIN_GAP_S
        };
        (min_s, "extended_scene_gap")
    } else if delta_s < -0.02 && gap_s >= AMBIENT_BRIDGE_MIN_GAP_S {
        // `--fill-extended-scenes` Ambience Bridge: when a negative-delta gap would
        // otherwise receive digital zeros (`0.0`), probe the Master over the exact
        // gap span. Only leave genuine deep black-screen silence (`<= -62 dBFS`) as
        // zeros; bridge real scene room tone (`> -62 dBFS`) smoothly from the Master.
        let source = cfg.master_recap_source.as_ref()?;
        let probe_ch = source.master_channels.unwrap_or(2).clamp(1, 2) as u16;
        let master_rms_db = measure_master_ungated_rms_db(source, gap_start_s, gap_s, probe_ch)?;
        if master_rms_db <= AMBIENT_BRIDGE_SILENCE_FLOOR_DB {
            return None;
        }
        (AMBIENT_BRIDGE_MIN_GAP_S, "ambient_bridge")
    } else {
        return None;
    };

    let total_i64 = total_frames as i64;
    let gap_start_frame = sf_a.m_end.max(valid_lo_frame).min(total_i64);
    let gap_end_frame = sf_b.m_start.max(gap_start_frame).min(total_i64);
    if (gap_end_frame - gap_start_frame) as f64 / sr < min_gap_frames_s {
        return None;
    }

    let base_cf = (master_fill_xfade_s(cfg) * sr).round().max(1.0) as usize;
    let left_avail = (gap_start_frame - sf_a.m_start.max(valid_lo_frame)).max(0) as usize;
    let right_avail = (sf_b.m_end.min(valid_hi_frame) - gap_end_frame).max(0) as usize;
    let body_frames = (gap_end_frame - gap_start_frame).max(0) as usize;
    let left_cf = if left_avail > 0 {
        base_cf
            .max(sf_a.fade_out_frames)
            .min(left_avail / 4)
            .min((body_frames / 4).max(1))
    } else {
        0
    };
    let right_cf = if right_avail > 0 {
        base_cf
            .max(sf_b.fade_in_frames)
            .min(right_avail / 4)
            .min((body_frames / 4).max(1))
    } else {
        0
    };

    Some(MasterRecapZone {
        gap_start_frame,
        gap_end_frame,
        boundary_idx: Some(boundary_idx),
        left_cf_frames: left_cf,
        right_cf_frames: right_cf,
        left_seg_idx: if left_cf > 0 {
            Some(left_compact_idx)
        } else {
            None
        },
        right_seg_idx: if right_cf > 0 {
            Some(right_compact_idx)
        } else {
            None
        },
        gain_db: 0.0,
        reason,
        handled: false,
    })
}

/// Detect all strictly authorized Master-fill zones (opening recap, interior `extra`,
/// and non-linear exclusive Master tail) across the segment list in ascending
/// master-timeline order.
#[allow(clippy::too_many_arguments)]
fn detect_authorized_master_fill_zones(
    segments: &[AdjSegment],
    seg_frames: &[SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    donor_intro_end_master_s: Option<f32>,
    sr: f64,
    cfg: &SpliceConfig,
) -> Vec<MasterRecapZone> {
    detect_authorized_master_fill_zones_with_mode(
        segments,
        seg_frames,
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        donor_intro_end_master_s,
        sr,
        cfg,
        is_non_linear_active_segments(segments, cfg),
    )
}

#[allow(clippy::too_many_arguments)]
fn detect_authorized_master_fill_zones_with_mode(
    segments: &[AdjSegment],
    seg_frames: &[SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    donor_intro_end_master_s: Option<f32>,
    sr: f64,
    cfg: &SpliceConfig,
    is_non_linear: bool,
) -> Vec<MasterRecapZone> {
    detect_authorized_master_fill_zones_with_map(
        segments,
        seg_frames,
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        donor_intro_end_master_s,
        sr,
        cfg,
        is_non_linear,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn detect_authorized_master_fill_zones_with_map(
    segments: &[AdjSegment],
    seg_frames: &[SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    donor_intro_end_master_s: Option<f32>,
    sr: f64,
    cfg: &SpliceConfig,
    is_non_linear: bool,
    map: Option<&OffsetMap>,
) -> Vec<MasterRecapZone> {
    let mut zones = Vec::new();
    if let Some(opening) = detect_opening_master_fill_zone(
        segments,
        seg_frames,
        total_frames,
        valid_hi_frame,
        donor_intro_end_master_s,
        sr,
        cfg,
    ) {
        zones.push(opening);
    }

    if seg_frames.len() >= 2 && sr > 0.0 {
        let same_len = seg_frames.len() == segments.len();
        for pair_idx in 0..seg_frames.len() - 1 {
            let sf_a = seg_frames[pair_idx];
            let sf_b = seg_frames[pair_idx + 1];
            let (boundary_idx, seg_a, seg_b) = if same_len {
                (pair_idx, segments[pair_idx], segments[pair_idx + 1])
            } else {
                // One or more tiny segments collapsed (`m_end <= m_start`), so
                // `seg_frames` is compacted relative to `segments`. Reconstruct exact
                // `AdjSegment` offsets directly from `sf_a`/`sf_b` (mathematically exact:
                // `donor_offset_s == (donor_start - m_start) / sr` even after lead-in clamp)
                // and map `boundary_idx` to the closest interior boundary in `segments`.
                let seg_a = AdjSegment {
                    master_start_s: sf_a.m_start as f64 / sr,
                    master_end_s: sf_a.m_end as f64 / sr,
                    donor_offset_s: (sf_a.donor_start - sf_a.m_start) as f64 / sr,
                };
                let seg_b = AdjSegment {
                    master_start_s: sf_b.m_start as f64 / sr,
                    master_end_s: sf_b.m_end as f64 / sr,
                    donor_offset_s: (sf_b.donor_start - sf_b.m_start) as f64 / sr,
                };
                let b_idx = if segments.len() >= 2 {
                    (0..segments.len() - 1)
                        .min_by(|&a, &b| {
                            let da = (segments[a].master_end_s - seg_a.master_end_s).abs();
                            let db = (segments[b].master_end_s - seg_a.master_end_s).abs();
                            da.total_cmp(&db)
                        })
                        .unwrap_or(pair_idx)
                } else {
                    pair_idx
                };
                (b_idx, seg_a, seg_b)
            };
                let allow_short_speech_extra = map.is_some_and(|m| {
                    m.is_seam_locked(boundary_idx) && m.dual_edge_seam_has_active_speech(boundary_idx)
                });
                if let Some(z) = detect_boundary_master_fill_zone(
                    boundary_idx,
                    seg_a,
                    seg_b,
                    sf_a,
                    sf_b,
                    pair_idx,
                    pair_idx + 1,
                    total_frames,
                    valid_lo_frame,
                    valid_hi_frame,
                    sr,
                    cfg,
                    is_non_linear,
                    allow_short_speech_extra,
                ) {
                    push_or_merge_master_fill_zone(&mut zones, z);
                }
        }
    }

    // Exclusive Master tail after the final matched segment (e.g. Blu-ray ending
    // scene/credits missing from Donor): authorized when non-linear + `--fill-extended-scenes`
    // and `!cfg.keep_tail`.
    if is_non_linear
        && cfg.fill_extended_scenes
        && !cfg.keep_tail
        && cfg.master_recap_source.is_some()
        && !seg_frames.is_empty()
        && sr > 0.0
    {
        let last_idx = seg_frames.len() - 1;
        let last_sf = seg_frames[last_idx];
        let total_i64 = total_frames as i64;
        let tail_start = last_sf.m_end.max(valid_lo_frame).min(total_i64);
        let tail_end = total_i64;
        let tail_dur_s = (tail_end - tail_start).max(0) as f64 / sr;
        if tail_dur_s >= NON_LINEAR_ACTIVE_GAP_DETECT_S {
            let base_cf = (master_fill_xfade_s(cfg) * sr).round().max(1.0) as usize;
            let left_avail = (tail_start - last_sf.m_start.max(valid_lo_frame)).max(0) as usize;
            let body_frames = (tail_end - tail_start) as usize;
            let left_cf = if left_avail > 0 {
                base_cf
                    .max(last_sf.fade_out_frames)
                    .min(left_avail / 4)
                    .min((body_frames / 4).max(1))
            } else {
                0
            };
            let tail_zone = MasterRecapZone {
                gap_start_frame: tail_start,
                gap_end_frame: tail_end,
                boundary_idx: None,
                left_cf_frames: left_cf,
                right_cf_frames: 0,
                left_seg_idx: if left_cf > 0 { Some(last_idx) } else { None },
                right_seg_idx: None,
                gain_db: 0.0,
                reason: "exclusive_master_tail",
                handled: false,
            };
            let overlaps_prev = zones
                .last()
                .is_some_and(|prev| tail_zone.zone_start_frame() < prev.zone_end_frame());
            if !overlaps_prev {
                zones.push(tail_zone);
            }
        }
    }

    zones
}

/// Backward-compatible wrapper returning the first authorized Master-fill zone
/// (opening or boundary) for unit tests.
#[cfg(test)]
fn detect_initial_master_recap_zone(
    segments: &[AdjSegment],
    seg_frames: &[SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    sr: f64,
    cfg: &SpliceConfig,
) -> Option<MasterRecapZone> {
    detect_authorized_master_fill_zones(
        segments,
        seg_frames,
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        None,
        sr,
        cfg,
    )
    .into_iter()
    .next()
}

/// Result of high-resolution RMS valley snapping around a `Master <-> Dub` boundary.
#[derive(Debug, Clone, Copy)]
struct ValleySnapResult {
    /// Refined master timestamp (seconds) where the switch boundary lands.
    snapped_s: f64,
    /// Effective equal-power crossfade duration (seconds), targeting `>= 200 ms`
    /// and clamped strictly to available margin before incoming active speech.
    effective_xfade_s: f64,
    /// Detected onset timestamp (seconds) of incoming active speech (`>= speech_db`).
    incoming_onset_s: f64,
    /// Local outgoing RMS (dBFS) at the selected valley.
    valley_outgoing_db: f32,
}

/// Compute an RMS envelope (dBFS) on a mono signal at `step_s` cadence over `win_s` windows.
fn compute_mono_rms_envelope_db(
    samples: &[f32],
    sr: f64,
    step_s: f64,
    win_s: f64,
) -> Vec<f32> {
    let step_n = (step_s * sr).round().max(1.0) as usize;
    let win_n = (win_s * sr).round().max(1.0) as usize;
    if samples.len() < win_n {
        return Vec::new();
    }
    let n_steps = (samples.len() - win_n) / step_n + 1;
    let mut out = Vec::with_capacity(n_steps);
    for i in 0..n_steps {
        let start = i * step_n;
        let slice = &samples[start..start + win_n];
        let mean_sq = slice.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / win_n as f64;
        let db = 20.0 * mean_sq.sqrt().max(1e-6).log10();
        out.push(db as f32);
    }
    out
}

/// Compute a per-window **max-channel** RMS envelope (dBFS) on interleaved `f32` PCM.
/// Using the loudest individual channel avoids `-15 dB` Center-channel dialogue dilution
/// on 5.1/7.1 surround tracks while matching mono/stereo exactly.
#[cfg(test)]
fn compute_interleaved_max_ch_rms_db(
    samples: &[f32],
    channels: usize,
    sr: f64,
    step_s: f64,
    win_s: f64,
) -> Vec<f32> {
    if channels == 0 {
        return Vec::new();
    }
    let total_frames = samples.len() / channels;
    let step_n = (step_s * sr).round().max(1.0) as usize;
    let win_n = (win_s * sr).round().max(1.0) as usize;
    if total_frames < win_n {
        return Vec::new();
    }
    let n_steps = (total_frames - win_n) / step_n + 1;
    let mut out = Vec::with_capacity(n_steps);
    let mut ch_sq = vec![0.0_f64; channels];
    for i in 0..n_steps {
        let f0 = i * step_n;
        ch_sq.fill(0.0);
        for f in f0..f0 + win_n {
            let base = f * channels;
            for c in 0..channels {
                let v = samples[base + c] as f64;
                ch_sq[c] += v * v;
            }
        }
        let max_sq = ch_sq.iter().copied().fold(0.0_f64, f64::max) / win_n as f64;
        let db = 20.0 * max_sq.sqrt().max(1e-6).log10();
        out.push(db as f32);
    }
    out
}

/// Compute the same per-window max-channel RMS envelope directly on raw `s16le`/`f32le`
/// bytes buffered in [`DonorDubPipe::lookahead_bytes`], avoiding extra `f32` allocations.
fn compute_raw_pcm_max_ch_rms_db(
    bytes: &[u8],
    channels: usize,
    pcm_format: DubPcmFormat,
    sr: f64,
    step_s: f64,
    win_s: f64,
) -> Vec<f32> {
    let bps = match pcm_format {
        DubPcmFormat::S16Le => 2usize,
        DubPcmFormat::F32Le => 4usize,
    };
    let frame_bytes = channels.saturating_mul(bps);
    if frame_bytes == 0 {
        return Vec::new();
    }
    let total_frames = bytes.len() / frame_bytes;
    let step_n = (step_s * sr).round().max(1.0) as usize;
    let win_n = (win_s * sr).round().max(1.0) as usize;
    if total_frames < win_n {
        return Vec::new();
    }
    let n_steps = (total_frames - win_n) / step_n + 1;
    let mut out = Vec::with_capacity(n_steps);
    let mut ch_sq = vec![0.0_f64; channels];
    for i in 0..n_steps {
        let f0 = i * step_n;
        ch_sq.fill(0.0);
        for f in f0..f0 + win_n {
            let f_off = f * frame_bytes;
            match pcm_format {
                DubPcmFormat::S16Le => {
                    for c in 0..channels {
                        let o = f_off + c * 2;
                        let s = i16::from_le_bytes([bytes[o], bytes[o + 1]]) as f64
                            * f64::from(S16_TO_F32_SCALE);
                        ch_sq[c] += s * s;
                    }
                }
                DubPcmFormat::F32Le => {
                    for c in 0..channels {
                        let o = f_off + c * 4;
                        let s = f32::from_le_bytes([
                            bytes[o],
                            bytes[o + 1],
                            bytes[o + 2],
                            bytes[o + 3],
                        ]) as f64;
                        ch_sq[c] += s * s;
                    }
                }
            }
        }
        let max_sq = ch_sq.iter().copied().fold(0.0_f64, f64::max) / win_n as f64;
        let db = 20.0 * max_sq.sqrt().max(1e-6).log10();
        out.push(db as f32);
    }
    out
}

/// Core high-resolution RMS valley snapper for both `Master -> Dub` (`xfade_extends_forward = true`)
/// and `Dub -> Master` (`xfade_extends_forward = false`) transitions.
///
/// Finds the first natural RMS energy valley in `outgoing_db` within `[search_lo_s .. search_hi_s]`
/// strictly BEFORE active speech onset (`>= speech_db`) in `incoming_db`, sizing the dedicated
/// equal-power crossfade (`desired_xfade_s`, e.g. `200 ms`) to fit cleanly in the free margin
/// before incoming speech without clipping outgoing syllables or encroaching on dubbed speech.
#[allow(clippy::too_many_arguments)]
fn find_transition_valley(
    win_start_s: f64,
    step_s: f64,
    outgoing_db: &[f32],
    incoming_db: &[f32],
    t_cand: f64,
    search_lo_s: f64,
    search_hi_s: f64,
    speech_db: f32,
    desired_xfade_s: f64,
    min_xfade_s: f64,
    xfade_extends_forward: bool,
) -> ValleySnapResult {
    let n = outgoing_db.len().min(incoming_db.len());
    let clamped_cand = t_cand.clamp(search_lo_s, search_hi_s);
    if n == 0 || search_hi_s <= search_lo_s {
        return ValleySnapResult {
            snapped_s: clamped_cand,
            effective_xfade_s: min_xfade_s.min((search_hi_s - search_lo_s).max(0.0)),
            incoming_onset_s: search_hi_s,
            valley_outgoing_db: -60.0,
        };
    }

    // 1. Locate first active onset (>= speech_db) in the incoming track starting near `t_cand`.
    let onset_scan_from = (t_cand - 0.15).max(search_lo_s);
    let mut incoming_onset_s = search_hi_s;
    for (i, &in_db) in incoming_db.iter().take(n).enumerate() {
        let t = win_start_s + i as f64 * step_s;
        if t < onset_scan_from {
            continue;
        }
        if t > search_hi_s {
            break;
        }
        if in_db >= speech_db {
            incoming_onset_s = t;
            break;
        }
    }

    // Hard upper bound keeps the switch + crossfade strictly before incoming active speech.
    let safe_ceiling = (incoming_onset_s - VALLEY_ONSET_GUARD_S)
        .min(search_hi_s)
        .max(search_lo_s);

    // If incoming audio is already active right at `t_cand` and we cannot move earlier
    // (e.g. `donor_t == 0` with immediate speech), keep `t_cand` and clamp crossfade to
    // `min_xfade_s` so we never eat into dubbed dialogue.
    if incoming_onset_s <= clamped_cand + VALLEY_ONSET_GUARD_S
        && clamped_cand <= search_lo_s + VALLEY_ONSET_GUARD_S
    {
        let idx = ((clamped_cand - win_start_s) / step_s)
            .round()
            .clamp(0.0, (n - 1) as f64) as usize;
        let max_avail = if xfade_extends_forward {
            (search_hi_s - clamped_cand).max(0.0)
        } else {
            (clamped_cand - search_lo_s).max(0.0)
        };
        return ValleySnapResult {
            snapped_s: clamped_cand,
            effective_xfade_s: min_xfade_s.min(max_avail),
            incoming_onset_s,
            valley_outgoing_db: outgoing_db[idx],
        };
    }

    let mut best: Option<(f64, ValleySnapResult)> = None;
    for i in 0..n {
        let t = win_start_s + i as f64 * step_s;
        if t < search_lo_s - 1e-6 || t > safe_ceiling + 1e-6 {
            continue;
        }
        // Never snap backward into a loud incoming intro/bumper before `t_cand`.
        if t < clamped_cand && incoming_db[i] >= speech_db {
            continue;
        }

        // Smooth outgoing RMS over a 60 ms lookahead (4 × 15 ms steps) so a single-frame
        // consonant dip never masquerades as a phrase-ending valley.
        let j_end = (i + 4).min(n);
        let local_out =
            outgoing_db[i..j_end].iter().copied().sum::<f32>() / (j_end - i).max(1) as f32;
        let local_in = incoming_db[i..j_end]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);

        let avail_cf = if xfade_extends_forward {
            ((incoming_onset_s - VALLEY_ONSET_GUARD_S) - t)
                .max(0.0)
                .min((search_hi_s - t).max(0.0))
        } else {
            (t - search_lo_s).max(0.0)
        };
        let eff_cf = if avail_cf >= desired_xfade_s {
            desired_xfade_s
        } else {
            avail_cf.max(min_xfade_s).min(if xfade_extends_forward {
                (search_hi_s - t).max(0.0)
            } else {
                (t - search_lo_s).max(0.0)
            })
        };

        // Prefer positions where the full `desired_xfade_s` (200 ms) fits cleanly before
        // incoming speech onset, while softly preferring the FIRST deep valley near `t_cand`.
        let cf_shortfall_pen = if desired_xfade_s > 0.0 && eff_cf < desired_xfade_s {
            ((desired_xfade_s - eff_cf) / desired_xfade_s) * 18.0
        } else {
            0.0
        };
        let dist_pen = if t >= clamped_cand {
            (t - clamped_cand) * 2.5
        } else {
            (clamped_cand - t) * 4.0
        };
        let score = f64::from(local_out.max(-60.0))
            + 0.35 * f64::from(local_in.max(-60.0))
            + cf_shortfall_pen
            + dist_pen;

        if best.as_ref().map(|(s, _)| score < *s).unwrap_or(true) {
            best = Some((
                score,
                ValleySnapResult {
                    snapped_s: t.clamp(search_lo_s, safe_ceiling),
                    effective_xfade_s: eff_cf,
                    incoming_onset_s,
                    valley_outgoing_db: local_out,
                },
            ));
        }
    }

    best.map(|(_, res)| res).unwrap_or(ValleySnapResult {
        snapped_s: clamped_cand.min(safe_ceiling),
        effective_xfade_s: min_xfade_s,
        incoming_onset_s,
        valley_outgoing_db: -60.0,
    })
}

/// Probe a short (`<= 3 s`) mono `16 kHz` window of the original Master anchor track
/// (`~96 KiB`) and return its `15 ms`-step RMS envelope in dBFS.
fn read_master_rms_envelope_db(
    source: &MasterRecapSource,
    win_start_s: f64,
    win_dur_s: f64,
) -> Option<Vec<f32>> {
    if win_dur_s < VALLEY_WIN_S + VALLEY_STEP_S {
        return None;
    }
    let mut pipe = MasterRecapPipe::spawn(
        &source.master_file,
        source.master_anchor_track,
        win_start_s.max(0.0),
        win_dur_s,
        VALLEY_MASTER_PROBE_SR,
        1,
    )
    .ok()?;
    let want_frames = (win_dur_s * f64::from(VALLEY_MASTER_PROBE_SR)).round() as usize;
    let mut mono = Vec::with_capacity(want_frames);
    let mut io_buf = vec![0u8; 16 * 1024];
    let _ = pipe.read_frames_f32(&mut mono, want_frames, &mut io_buf);
    let _ = pipe.close();
    if mono.is_empty() {
        return None;
    }
    Some(compute_mono_rms_envelope_db(
        &mono,
        f64::from(VALLEY_MASTER_PROBE_SR),
        VALLEY_STEP_S,
        VALLEY_WIN_S,
    ))
}

/// Active speech-gated RMS measurement summary.
#[derive(Debug, Clone, Copy, Default)]
struct SpeechGatedRmsStats {
    rms_db: f32,
    active_s: f64,
}

/// Streaming O(1)-RAM vocal-band speech-gated RMS accumulator:
/// - Applies a lightweight 120 Hz 1st-order high-pass per channel to ignore
///   sub-bass LFE rumble while keeping vocal frequencies (`250 Hz..4 kHz`) flat.
/// - Computes `50 ms` block mean-squared energy, ignoring silent/noise blocks
///   below `-48 dBFS` (`MASTER_RMS_GATE_DB`).
/// - Applies an ITU-style `-10 dB` relative gate above the ungated active mean
///   (when `>= 0.4 s` survives) so long quiet pauses cannot bias dialogue level.
struct SpeechGatedRmsAcc {
    channels: usize,
    block_frames: usize,
    block_s: f64,
    gate_msq: f64,
    hpf_alpha: f64,
    prev_x: Vec<f64>,
    prev_y: Vec<f64>,
    cur_sq: f64,
    cur_frames: usize,
    active_blocks_msq: Vec<f32>,
}

impl SpeechGatedRmsAcc {
    fn new(channels: usize, sr: f64) -> Self {
        let ch = channels.max(1);
        let sr = sr.max(1.0);
        let block_frames = (MASTER_RMS_BLOCK_S * sr).round().max(1.0) as usize;
        let block_s = block_frames as f64 / sr;
        let rc = 1.0 / (2.0 * std::f64::consts::PI * 80.0);
        let dt = 1.0 / sr;
        let hpf_alpha = rc / (rc + dt);
        Self {
            channels: ch,
            block_frames,
            block_s,
            gate_msq: db_to_linear_sq(MASTER_RMS_GATE_DB),
            hpf_alpha,
            prev_x: vec![0.0; ch],
            prev_y: vec![0.0; ch],
            cur_sq: 0.0,
            cur_frames: 0,
            active_blocks_msq: Vec::new(),
        }
    }

    fn reset_filter_state(&mut self) {
        self.prev_x.fill(0.0);
        self.prev_y.fill(0.0);
        self.cur_sq = 0.0;
        self.cur_frames = 0;
    }

    fn merge(&mut self, other: &Self) {
        self.active_blocks_msq
            .extend_from_slice(&other.active_blocks_msq);
    }

    fn push_interleaved_f32(&mut self, samples: &[f32]) {
        let ch = self.channels;
        let frames = samples.len() / ch;
        let a = self.hpf_alpha;
        for f in 0..frames {
            let base = f * ch;
            let mut frame_sq = 0.0_f64;
            for c in 0..ch {
                let x = f64::from(samples[base + c]);
                let y = a * (self.prev_y[c] + x - self.prev_x[c]);
                self.prev_x[c] = x;
                self.prev_y[c] = y;
                frame_sq += y * y;
            }
            self.cur_sq += frame_sq / ch as f64;
            self.cur_frames += 1;
            if self.cur_frames >= self.block_frames {
                let mean_sq = self.cur_sq / self.cur_frames as f64;
                if mean_sq >= self.gate_msq {
                    self.active_blocks_msq.push(mean_sq as f32);
                }
                self.cur_sq = 0.0;
                self.cur_frames = 0;
            }
        }
    }

    fn push_raw_bytes(&mut self, bytes: &[u8], pcm_format: DubPcmFormat) {
        let ch = self.channels;
        let bps = match pcm_format {
            DubPcmFormat::S16Le => 2usize,
            DubPcmFormat::F32Le => 4usize,
        };
        let frame_bytes = ch.saturating_mul(bps);
        if frame_bytes == 0 {
            return;
        }
        let frames = bytes.len() / frame_bytes;
        let a = self.hpf_alpha;
        for f in 0..frames {
            let f_off = f * frame_bytes;
            let mut frame_sq = 0.0_f64;
            for c in 0..ch {
                let x = match pcm_format {
                    DubPcmFormat::S16Le => {
                        let o = f_off + c * 2;
                        i16::from_le_bytes([bytes[o], bytes[o + 1]]) as f64
                            * f64::from(S16_TO_F32_SCALE)
                    }
                    DubPcmFormat::F32Le => {
                        let o = f_off + c * 4;
                        f32::from_le_bytes([
                            bytes[o],
                            bytes[o + 1],
                            bytes[o + 2],
                            bytes[o + 3],
                        ]) as f64
                    }
                };
                let y = a * (self.prev_y[c] + x - self.prev_x[c]);
                self.prev_x[c] = x;
                self.prev_y[c] = y;
                frame_sq += y * y;
            }
            self.cur_sq += frame_sq / ch as f64;
            self.cur_frames += 1;
            if self.cur_frames >= self.block_frames {
                let mean_sq = self.cur_sq / self.cur_frames as f64;
                if mean_sq >= self.gate_msq {
                    self.active_blocks_msq.push(mean_sq as f32);
                }
                self.cur_sq = 0.0;
                self.cur_frames = 0;
            }
        }
    }

    fn finish(&self) -> SpeechGatedRmsStats {
        let n = self.active_blocks_msq.len();
        if n == 0 {
            return SpeechGatedRmsStats {
                rms_db: -120.0,
                active_s: 0.0,
            };
        }
        let active_s = n as f64 * self.block_s;
        let mean1: f64 = self
            .active_blocks_msq
            .iter()
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / n as f64;

        let rel_thr = mean1 * 10.0_f64.powf(f64::from(MASTER_RMS_REL_GATE_DB) / 10.0);
        let mut rel_sum = 0.0_f64;
        let mut rel_n = 0usize;
        for &v in &self.active_blocks_msq {
            let vf = f64::from(v);
            if vf >= rel_thr {
                rel_sum += vf;
                rel_n += 1;
            }
        }
        let final_mean = if rel_n as f64 * self.block_s >= MASTER_RMS_MIN_ACTIVE_S {
            rel_sum / rel_n as f64
        } else {
            mean1
        };
        let rms_db = (10.0 * final_mean.max(1e-12).log10()) as f32;
        SpeechGatedRmsStats { rms_db, active_s }
    }
}

/// Compute level-matching gain in dB for a Master fill (`extra` or `recap`):
/// `clamp(dub_rms_db - master_rms_db, -6.0, +9.0)` with noise-floor guard
/// (`0.0 dB` when either side has `< 0.4 s` of active audio above `-48 dBFS`).
fn compute_master_fill_gain_db(
    master_stats: SpeechGatedRmsStats,
    dub_stats: SpeechGatedRmsStats,
) -> f32 {
    if master_stats.active_s < MASTER_RMS_MIN_ACTIVE_S
        || dub_stats.active_s < MASTER_RMS_MIN_ACTIVE_S
    {
        return 0.0;
    }
    let raw = dub_stats.rms_db - master_stats.rms_db;
    if !raw.is_finite() {
        return 0.0;
    }
    raw.clamp(MASTER_GAIN_MIN_DB, MASTER_GAIN_MAX_DB)
}

/// Apply linear gain with a C^1-smooth hyperbolic-tangent soft-knee peak limiter:
/// - Below `-3.0 dBFS`: 100% transparent linear gain (zero coloration).
/// - Above `-3.0 dBFS`: smoothly compresses asymptotically toward `-1.0 dBFS`
///   (`0.89125`), mathematically preventing `i16` hard clipping on boosted peaks.
fn apply_gain_and_soft_knee_limiter(samples: &mut [f32], gain_linear: f32) {
    let headroom = MASTER_LIMITER_CEILING - MASTER_LIMITER_KNEE;
    for s in samples.iter_mut() {
        let y = *s * gain_linear;
        let a = y.abs();
        if a <= MASTER_LIMITER_KNEE {
            *s = y;
        } else {
            let excess = a - MASTER_LIMITER_KNEE;
            let limited = MASTER_LIMITER_KNEE + headroom * (excess / headroom).tanh();
            *s = y.signum() * limited;
        }
    }
}

/// Stream Master `[start_s .. start_s + dur_s]` at `16 kHz` using the exact output
/// channel layout & 5.1->2.0 downmix (`O(1)` RAM) to measure active speech-gated RMS.
fn measure_master_speech_gated_rms(
    source: &MasterRecapSource,
    start_s: f64,
    dur_s: f64,
    out_channels: u16,
) -> Option<SpeechGatedRmsStats> {
    let probe_dur = dur_s.min(MASTER_RMS_MAX_PROBE_S);
    if probe_dur < 0.10 || out_channels == 0 {
        return None;
    }
    let mut pipe = MasterRecapPipe::spawn_with_options(
        &source.master_file,
        source.master_anchor_track,
        start_s.max(0.0),
        probe_dur,
        MASTER_RMS_PROBE_SR,
        out_channels,
        Some(1),
        source.master_channels,
    )
    .ok()?;
    let mut acc = SpeechGatedRmsAcc::new(out_channels as usize, f64::from(MASTER_RMS_PROBE_SR));
    let mut io_buf = vec![0u8; MASTER_RECAP_PIPE_BUF_BYTES];
    let frame_bytes = pipe.frame_bytes();
    let max_frames = (probe_dur * f64::from(MASTER_RMS_PROBE_SR)).round() as usize;
    let mut read_total = 0usize;
    while read_total < max_frames {
        let rem = max_frames - read_total;
        match pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                acc.push_raw_bytes(&io_buf[..got * frame_bytes], DubPcmFormat::S16Le);
                read_total += got;
            }
            Err(_) => break,
        }
    }
    let _ = pipe.close();
    Some(acc.finish())
}

/// Append a newly detected [`MasterRecapZone`], fusing directly if contiguous with the
/// previous zone (e.g. an ambient bridge immediately preceding an `extra` block) or
/// trimming overlapping crossfade aprons across a short intervening Donor segment so
/// neither zone is dropped.
fn push_or_merge_master_fill_zone(zones: &mut Vec<MasterRecapZone>, mut z: MasterRecapZone) -> bool {
    if let Some(prev) = zones.last_mut() {
        if !prev.handled && z.gap_start_frame <= prev.gap_end_frame + 1 {
            prev.gap_end_frame = prev.gap_end_frame.max(z.gap_end_frame);
            prev.right_cf_frames = z.right_cf_frames;
            prev.right_seg_idx = z.right_seg_idx;
            if prev.reason == "ambient_bridge" && z.reason != "ambient_bridge" {
                prev.reason = z.reason;
            }
            return true;
        }
        if z.zone_start_frame() < prev.zone_end_frame() {
            if prev.handled {
                let max_left = (z.gap_start_frame - prev.zone_end_frame()).max(0) as usize;
                z.left_cf_frames = z.left_cf_frames.min(max_left);
                if z.left_cf_frames == 0 {
                    z.left_seg_idx = None;
                }
            } else {
                let between = (z.gap_start_frame - prev.gap_end_frame).max(0) as usize;
                let half = between / 2;
                prev.right_cf_frames = prev.right_cf_frames.min(half);
                if prev.right_cf_frames == 0 {
                    prev.right_seg_idx = None;
                }
                z.left_cf_frames = z
                    .left_cf_frames
                    .min(between.saturating_sub(prev.right_cf_frames));
                if z.left_cf_frames == 0 {
                    z.left_seg_idx = None;
                }
            }
        }
        if z.zone_start_frame() < prev.zone_end_frame() {
            return false;
        }
    }
    zones.push(z);
    true
}

/// Measure ungated mean-square RMS (dBFS) of Master `[start_s .. start_s + dur_s]` at
/// `16 kHz` in `O(1)` RAM using the target output channel count / 5.1->2.0 downmix.
/// Returns `None` if probing fails or reads zero frames.
fn measure_master_ungated_rms_db(
    source: &MasterRecapSource,
    start_s: f64,
    dur_s: f64,
    out_channels: u16,
) -> Option<f32> {
    let probe_dur = dur_s.min(MASTER_RMS_MAX_PROBE_S);
    if probe_dur < 0.04 || out_channels == 0 {
        return None;
    }
    let mut pipe = MasterRecapPipe::spawn_with_options(
        &source.master_file,
        source.master_anchor_track,
        start_s.max(0.0),
        probe_dur,
        MASTER_RMS_PROBE_SR,
        out_channels,
        Some(1),
        source.master_channels,
    )
    .ok()?;
    let mut io_buf = vec![0u8; MASTER_RECAP_PIPE_BUF_BYTES];
    let frame_bytes = pipe.frame_bytes();
    let max_frames = (probe_dur * f64::from(MASTER_RMS_PROBE_SR)).round() as usize;
    let mut read_total = 0usize;
    let mut sum_sq = 0.0_f64;
    let mut sample_cnt = 0usize;
    while read_total < max_frames {
        let rem = max_frames - read_total;
        match pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                let bytes = &io_buf[..got * frame_bytes];
                for c in bytes.chunks_exact(2) {
                    let s = i16::from_le_bytes([c[0], c[1]]) as f64 * f64::from(S16_TO_F32_SCALE);
                    sum_sq += s * s;
                    sample_cnt += 1;
                }
                read_total += got;
            }
            Err(_) => break,
        }
    }
    let _ = pipe.close();
    if sample_cnt == 0 {
        return None;
    }
    let mean_sq = sum_sq / sample_cnt as f64;
    Some(mean_sq_to_db(mean_sq, -120.0) as f32)
}

/// Estimate the local ambient floor (dBFS) from a short (`~0.5 s`) neighbor Donor RMS
/// envelope, preferring non-speech frames below `speech_db` and ignoring digital silence.
fn estimate_edge_ambience_db(env_db: &[f32], speech_db: f32) -> Option<f32> {
    if env_db.is_empty() {
        return None;
    }
    let mut quiet: Vec<f32> = env_db
        .iter()
        .copied()
        .filter(|&d| d.is_finite() && d > -72.0 && d < speech_db)
        .collect();
    if !quiet.is_empty() {
        quiet.sort_by(|a, b| a.total_cmp(b));
        return Some(quiet[quiet.len() / 2]);
    }
    let mut valid: Vec<f32> = env_db
        .iter()
        .copied()
        .filter(|&d| d.is_finite() && d > -72.0)
        .collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(|a, b| a.total_cmp(b));
    Some(valid[valid.len() / 4])
}

/// Compute a conservative RMS level-matching gain (dB) for a pure Master Ambience Bridge:
/// - Matches `master_rms_db` to the immediate neighboring Donor ambient floor (preferring
///   the quiet edge when the opposite edge jumps abruptly into a loud incoming scene/speech).
/// - Clamps gain to `[-9.0, +3.0] dB` (and caps positive gain at `0.0 dB` below `-54 dBFS`)
///   so quiet room tone never inflates hiss.
fn compute_ambient_bridge_gain_db(
    master_rms_db: f32,
    left_env: Option<&[f32]>,
    right_env: Option<&[f32]>,
    speech_db: f32,
) -> f32 {
    if !master_rms_db.is_finite() || master_rms_db <= AMBIENT_BRIDGE_SILENCE_FLOOR_DB {
        return 0.0;
    }
    let l_db = left_env.and_then(|e| estimate_edge_ambience_db(e, speech_db));
    let r_db = right_env.and_then(|e| estimate_edge_ambience_db(e, speech_db));
    let target_db = match (l_db, r_db) {
        (Some(l), Some(r)) => {
            if l < speech_db && r >= speech_db {
                l
            } else if r < speech_db && l >= speech_db {
                r
            } else if (l - r).abs() <= 6.0 {
                0.5 * (l + r)
            } else {
                l.min(r) + 1.5
            }
        }
        (Some(v), None) | (None, Some(v)) if v < speech_db => v,
        _ => return 0.0,
    };
    let raw = target_db - master_rms_db;
    if !raw.is_finite() {
        return 0.0;
    }
    let max_gain = if master_rms_db < AMBIENT_BRIDGE_NOISE_CAP_DB {
        0.0
    } else {
        AMBIENT_BRIDGE_GAIN_MAX_DB
    };
    raw.clamp(AMBIENT_BRIDGE_GAIN_MIN_DB, max_gain)
}

/// Measure speech/vocal-transient free margin (seconds) moving away from `seam_s`
/// in direction `scan_forward` on a `step_s`-cadence dBFS envelope:
/// - On quiet ambience/music (`< speech_db`), returns distance to first frame `>= speech_db`.
/// - On louder continuous stationary music (`>= speech_db`, dynamic range `< 5 dB` and
///   no transient step `>= +6 dB`), treats it as continuous background music (`>= 0.25 s`)
///   so crossfades widen smoothly to `90..130 ms`.
/// - On active modulated speech or a sharp vocal transient (`>= +6 dB` over baseline),
///   returns the exact distance to that attack (`< 0.070 s` contracts crossfade to `18..35 ms`).
fn measure_speech_transient_margin_s(
    env_db: &[f32],
    win_start_s: f64,
    step_s: f64,
    seam_s: f64,
    speech_db: f32,
    scan_forward: bool,
) -> f64 {
    const MAX_SCAN_S: f64 = 0.50;
    if env_db.is_empty() || step_s <= 0.0 {
        return MAX_SCAN_S;
    }
    let n = env_db.len();
    let max_steps = (MAX_SCAN_S / step_s).ceil().max(1.0) as usize;
    let start_idx = ((seam_s - win_start_s) / step_s)
        .round()
        .clamp(0.0, (n - 1) as f64) as usize;

    let mut seq: Vec<(f64, f32)> = Vec::with_capacity(max_steps.min(n) + 1);
    for k in 0..=max_steps {
        let idx = if scan_forward {
            match start_idx.checked_add(k) {
                Some(v) if v < n => v,
                _ => break,
            }
        } else {
            match start_idx.checked_sub(k) {
                Some(v) => v,
                None => break,
            }
        };
        let dist_s = k as f64 * step_s;
        seq.push((dist_s, env_db[idx]));
    }
    if seq.is_empty() {
        return MAX_SCAN_S;
    }

    let base_n = seq.len().min(3);
    let baseline_db = seq[..base_n].iter().map(|&(_, d)| d).sum::<f32>() / base_n as f32;

    if baseline_db < speech_db {
        for &(dist_s, db) in &seq {
            if db >= speech_db {
                return dist_s;
            }
        }
        return MAX_SCAN_S;
    }

    // Already >= speech_db at the seam: distinguish steady continuous music from
    // active vocal transient / loud modulated speech.
    let check_n = seq.len().min((0.20 / step_s).round().max(4.0) as usize);
    let mut min_db = f32::INFINITY;
    let mut max_db = f32::NEG_INFINITY;
    for &(_, db) in &seq[..check_n] {
        min_db = min_db.min(db);
        max_db = max_db.max(db);
    }
    // Check for any sharp vocal transient (+6 dB jump over local baseline).
    for &(dist_s, db) in &seq {
        if db >= baseline_db + 6.0 && db >= -26.0 {
            return dist_s;
        }
    }
    // Smooth stationary background music (low dynamic range < 5 dB and not loud voice).
    if (max_db - min_db) < 5.0 && baseline_db < speech_db + 12.0 {
        return 0.25;
    }
    // Active modulated speech right at the seam.
    0.0
}

const DUB_SPEECH_TAIL_MAX_EXT_S: f64 = 1.20;
const DUB_SPEECH_TAIL_MASTER_GUARD_S: f64 = 0.08;
const DUB_SPEECH_TAIL_MIN_REMAINING_GAP_S: f64 = 0.35;

/// Compute the safe maximum forward extension (seconds) allowed on the exit edge
/// of `left_seg` entering a Master-fill `extra`/`ambience` zone without duplicating
/// `right_seg` donor audio or collapsing the Master-fill zone.
fn compute_max_dub_speech_tail_ext_s(
    zone: &MasterRecapZone,
    left_seg: &SegFrames,
    right_seg_opt: Option<&SegFrames>,
    total_frames: usize,
    valid_hi_frame: i64,
    sr: f64,
) -> f64 {
    if sr <= 0.0 {
        return 0.0;
    }
    let gap_rem_s = ((zone.gap_end_frame - zone.gap_start_frame) as f64 / sr
        - DUB_SPEECH_TAIL_MIN_REMAINING_GAP_S)
        .max(0.0);
    let valid_rem_s =
        ((valid_hi_frame.min(total_frames as i64) - zone.gap_start_frame) as f64 / sr).max(0.0);
    let mut cap = DUB_SPEECH_TAIL_MAX_EXT_S.min(gap_rem_s).min(valid_rem_s);

    if let Some(right_seg) = right_seg_opt {
        let donor_t_in = left_seg.donor_start + (zone.gap_start_frame - left_seg.m_start);
        let right_donor_start = right_seg.donor_start + (zone.gap_end_frame - right_seg.m_start);
        if right_donor_start >= donor_t_in - (0.10 * sr).round() as i64 {
            let donor_headroom_s = (right_donor_start - donor_t_in).max(0) as f64 / sr;
            cap = cap.min(donor_headroom_s);
        }
    }
    if cap >= 0.08 {
        cap
    } else {
        0.0
    }
}

/// Protect an active dub voice actor's trailing syllable at a `Dub -> Master` cut
/// (`t_cand_s`) when the dubbed track (`dub_pcm`) finishes slightly later than the
/// original English anchor while the Master track is still in quiet ambience/pause.
///
/// Returns `Some(extended_t_s)` at the first post-syllable valley in `dub_db`
/// (bounded by `max_ext_s` and any upcoming Master speech minus a guard margin),
/// or `None` if no cut-off dub speech tail is present.
#[allow(clippy::too_many_arguments)]
fn find_dub_speech_tail_extension_s(
    dub_db: &[f32],
    master_db: &[f32],
    dub_lo_s: f64,
    master_lo_s: f64,
    step_s: f64,
    t_cand_s: f64,
    max_ext_s: f64,
    speech_db: f32,
) -> Option<f64> {
    if max_ext_s < 0.08 || step_s <= 0.0 || dub_db.is_empty() || master_db.is_empty() {
        return None;
    }
    let sample_env = |env: &[f32], lo_s: f64, t: f64| -> Option<f32> {
        let idx = ((t - lo_s) / step_s).round() as isize;
        if idx < 0 || (idx as usize) >= env.len() {
            None
        } else {
            Some(env[idx as usize])
        }
    };

    // 1. Verify dub_pcm is actively speaking across `t_cand_s` and continues past it.
    let mut dub_across_max = f32::NEG_INFINITY;
    let mut t = t_cand_s - 0.075;
    while t <= t_cand_s + 0.090 + 1e-6 {
        if let Some(v) = sample_env(dub_db, dub_lo_s, t) {
            dub_across_max = dub_across_max.max(v);
        }
        t += step_s;
    }
    let mut dub_after_max = f32::NEG_INFINITY;
    let mut t = t_cand_s;
    while t <= t_cand_s + 0.120 + 1e-6 {
        if let Some(v) = sample_env(dub_db, dub_lo_s, t) {
            dub_after_max = dub_after_max.max(v);
        }
        t += step_s;
    }
    if dub_across_max < speech_db || dub_after_max < speech_db - 2.0 {
        return None;
    }

    // 2. Verify Master is NOT actively speaking right after `t_cand_s` (quiet pause/ambience).
    //    Start at `t_cand_s + VALLEY_WIN_S` so the 30 ms RMS window never smears the final
    //    English syllable ending AT `t_cand_s` into the post-cut pause check.
    let mut master_at_cut_max = f32::NEG_INFINITY;
    let mut t = t_cand_s + VALLEY_WIN_S;
    while t <= t_cand_s + 0.150 + 1e-6 {
        if let Some(v) = sample_env(master_db, master_lo_s, t) {
            master_at_cut_max = master_at_cut_max.max(v);
        }
        t += step_s;
    }
    if !master_at_cut_max.is_finite() || master_at_cut_max >= speech_db {
        return None;
    }

    // 3. Cap extension before Master's next sustained active speech (>= 45 ms).
    let mut eff_max_ext_s = max_ext_s;
    let mut m_speech_run = 0usize;
    let mut m_speech_start_t = t_cand_s + max_ext_s;
    let mut t = t_cand_s + VALLEY_WIN_S;
    while t <= t_cand_s + max_ext_s + 1e-6 {
        if let Some(v) = sample_env(master_db, master_lo_s, t) {
            if v >= speech_db {
                if m_speech_run == 0 {
                    m_speech_start_t = t;
                }
                m_speech_run += 1;
                if m_speech_run >= 3 {
                    eff_max_ext_s = eff_max_ext_s
                        .min((m_speech_start_t - DUB_SPEECH_TAIL_MASTER_GUARD_S - t_cand_s).max(0.0));
                    break;
                }
            } else {
                m_speech_run = 0;
            }
        }
        t += step_s;
    }
    if eff_max_ext_s < 0.08 {
        return None;
    }

    // 4. Walk forward in `dub_db` to the first post-syllable valley.
    let deep_valley_db = (speech_db - 6.0).min(-40.0);
    let soft_valley_db = speech_db - 4.0;
    let end_t = t_cand_s + eff_max_ext_s;

    let mut deep_run = 0usize;
    let mut soft_run = 0usize;
    let mut valley_onset_t: Option<f64> = None;
    let mut best_dip_t = t_cand_s;
    let mut best_dip_db = f32::INFINITY;

    let mut t = t_cand_s + 0.045;
    while t <= end_t + 1e-6 {
        let Some(v) = sample_env(dub_db, dub_lo_s, t) else {
            break;
        };
        if t >= t_cand_s + 0.12 && v < best_dip_db {
            best_dip_db = v;
            best_dip_t = t;
        }
        if v <= deep_valley_db {
            deep_run += 1;
        } else {
            deep_run = 0;
        }
        if v <= soft_valley_db {
            soft_run += 1;
        } else {
            soft_run = 0;
        }
        // Require a genuine post-word pause (>= 120 ms deep / >= 150 ms soft) rather than
        // a 30..80 ms intra-word voiceless plosive closure (/p/, /t/, /k/ inside e.g. "austríaco").
        let deep_needed = (0.120 / step_s).round().max(2.0) as usize;
        let soft_needed = (0.150 / step_s).round().max(3.0) as usize;
        if deep_run >= deep_needed || soft_run >= soft_needed {
            let run_len = if deep_run >= deep_needed {
                deep_run
            } else {
                soft_run
            };
            valley_onset_t = Some((t - (run_len - 1) as f64 * step_s).max(t_cand_s + 0.045));
            break;
        }
        t += step_s;
    }

    if let Some(onset_t) = valley_onset_t {
        let search_hi = (onset_t + 0.15).min(end_t);
        let mut best_t = onset_t;
        let mut best_db = f32::INFINITY;
        let mut s = onset_t;
        while s <= search_hi + 1e-6 {
            if let Some(v) = sample_env(dub_db, dub_lo_s, s) {
                if v < best_db {
                    best_db = v;
                    best_t = s;
                }
            }
            s += step_s;
        }
        return (best_t > t_cand_s + 0.04).then_some(best_t);
    }

    // Fallback when background music keeps floor slightly above soft_valley_db:
    // accept a clear >= 6 dB dip relative to the voice peak at `t_cand_s`.
    if best_dip_db.is_finite()
        && dub_across_max - best_dip_db >= 6.0
        && best_dip_t > t_cand_s + 0.04
    {
        Some(best_dip_t)
    } else {
        None
    }
}

/// Select adaptive equal-power crossfade duration (seconds) from `free_margin_s`:
/// - Continuous ambience/music (`free_margin_s >= 70 ms`): widens to `90..130 ms`
///   (nominal `110 ms`, bounded by available speech-free margin and `max_avail_s`).
/// - Near vocal/speech attack (`free_margin_s < 70 ms`): dynamically contracts to
///   `18..35 ms` so vocal consonants are preserved cleanly.
fn select_adaptive_master_xfade_s(free_margin_s: f64, max_avail_s: f64) -> f64 {
    if max_avail_s <= 0.0 {
        return 0.0;
    }
    let chosen = if free_margin_s < MASTER_XFADE_SPEECH_MARGIN_S {
        let denom = (MASTER_XFADE_SPEECH_MARGIN_S - MASTER_XFADE_SPEECH_MIN_S).max(1e-6);
        let t = ((free_margin_s - MASTER_XFADE_SPEECH_MIN_S) / denom).clamp(0.0, 1.0);
        let span = MASTER_XFADE_SPEECH_MAX_S - MASTER_XFADE_SPEECH_MIN_S;
        (MASTER_XFADE_SPEECH_MIN_S + t * span)
            .clamp(MASTER_XFADE_SPEECH_MIN_S, MASTER_XFADE_SPEECH_MAX_S)
    } else if free_margin_s >= MASTER_XFADE_AMBIENT_MAX_S {
        MASTER_XFADE_AMBIENT_TARGET_S
    } else if free_margin_s >= MASTER_XFADE_AMBIENT_MIN_S {
        free_margin_s.clamp(MASTER_XFADE_AMBIENT_MIN_S, MASTER_XFADE_AMBIENT_TARGET_S)
    } else {
        // 70..90 ms free margin: fit strictly inside free margin, leaning toward 90 ms.
        free_margin_s.min(MASTER_XFADE_AMBIENT_MIN_S)
    };
    chosen.min(max_avail_s)
}

/// Single strictly-monotonic forward read from `reader` over `[read_lo .. read_hi)`
/// that simultaneously:
/// 1. Accumulates speech-gated RMS over `[rms_lo .. rms_hi)` into `rms_acc` (optional);
/// 2. Computes a `VALLEY_STEP_S`-cadence max-channel RMS envelope over `[env_lo .. env_hi)`
///    (optional).
/// Guarantees zero backward seeks even on a 512 KiB streaming `WindowedDonorPipe`.
#[allow(clippy::too_many_arguments)]
fn read_pcm_source_envelope_and_rms<R: PcmFrameSource>(
    reader: &mut R,
    sr: f64,
    rms_range: Option<(i64, i64)>,
    env_range: Option<(i64, i64)>,
    rms_acc: &mut SpeechGatedRmsAcc,
) -> Result<Vec<f32>> {
    let channels = reader.channels();
    if channels == 0 || sr <= 0.0 {
        return Ok(Vec::new());
    }
    let step_n = (VALLEY_STEP_S * sr).round().max(1.0) as usize;
    let win_n = (VALLEY_WIN_S * sr).round().max(1.0) as usize;

    let mut read_lo = i64::MAX;
    let mut read_hi = i64::MIN;
    if let Some((a, b)) = rms_range {
        if b > a {
            read_lo = read_lo.min(a.max(0));
            read_hi = read_hi.max(b.max(0));
        }
    }
    if let Some((a, b)) = env_range {
        if b > a {
            read_lo = read_lo.min(a.max(0));
            read_hi = read_hi.max(b.max(0));
        }
    }
    if read_lo >= read_hi {
        return Ok(Vec::new());
    }

    rms_acc.reset_filter_state();
    let mut env_pcm: Vec<f32> = Vec::new();
    let (env_lo, env_hi) = env_range
        .map(|(a, b)| (a.max(0), b.max(0)))
        .unwrap_or((0, 0));
    if env_hi > env_lo {
        env_pcm.reserve(((env_hi - env_lo) as usize).saturating_mul(channels));
    }

    let chunk_frames = ((0.50 * sr).round() as usize).max(win_n + step_n);
    let mut buf: Vec<f32> = Vec::new();
    let mut cur = read_lo;
    while cur < read_hi {
        let want = chunk_frames.min((read_hi - cur) as usize);
        reader.read_frames_into(cur, want, &mut buf)?;
        let got = buf.len() / channels;
        if got == 0 {
            break;
        }
        let chunk_end = cur + got as i64;

        if let Some((r_lo, r_hi)) = rms_range {
            let o_lo = cur.max(r_lo.max(0));
            let o_hi = chunk_end.min(r_hi.max(0));
            if o_hi > o_lo {
                let s0 = (o_lo - cur) as usize * channels;
                let s1 = (o_hi - cur) as usize * channels;
                rms_acc.push_interleaved_f32(&buf[s0..s1]);
            }
        }
        if env_hi > env_lo {
            let o_lo = cur.max(env_lo);
            let o_hi = chunk_end.min(env_hi);
            if o_hi > o_lo {
                let s0 = (o_lo - cur) as usize * channels;
                let s1 = (o_hi - cur) as usize * channels;
                env_pcm.extend_from_slice(&buf[s0..s1]);
            }
        }
        cur = chunk_end;
    }

    if env_pcm.is_empty() {
        return Ok(Vec::new());
    }
    let total_env_frames = env_pcm.len() / channels;
    if total_env_frames < win_n {
        return Ok(Vec::new());
    }
    let n_steps = (total_env_frames - win_n) / step_n + 1;
    let mut out = Vec::with_capacity(n_steps);
    let mut ch_sq = vec![0.0_f64; channels];
    for i in 0..n_steps {
        let f0 = i * step_n;
        ch_sq.fill(0.0);
        for f in f0..f0 + win_n {
            let base = f * channels;
            for c in 0..channels {
                let v = f64::from(env_pcm[base + c]);
                ch_sq[c] += v * v;
            }
        }
        let max_sq = ch_sq.iter().copied().fold(0.0_f64, f64::max) / win_n as f64;
        out.push((20.0 * max_sq.sqrt().max(1e-6).log10()) as f32);
    }
    Ok(out)
}

/// Refine a single-segment opening `Master -> Dub` boundary (`DonorDubPipe`) via
/// high-resolution RMS valley snapping, adaptive equal-power crossfade (`90..130 ms`
/// ambient / `18..35 ms` near vocal attack), and speech-gated RMS level matching.
/// Uses `donor_pipe.peek_onset_frames` so zero donor frames are lost or re-decoded.
#[allow(clippy::too_many_arguments)]
fn refine_opening_zone_with_donor_pipe(
    zone: &mut MasterRecapZone,
    source: &MasterRecapSource,
    donor_pipe: &mut DonorDubPipe,
    donor_cursor_frame: &mut i64,
    sf: &SegFrames,
    total_frames: usize,
    valid_hi_frame: i64,
    sr: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Result<()> {
    if zone.right_seg_idx.is_none() || sr <= 0.0 {
        return Ok(());
    }
    let t_cand = zone.gap_end_frame as f64 / sr;
    let t_donor0 = ((sf.m_start - sf.donor_start) as f64 / sr)
        .max(sf.m_start as f64 / sr)
        .max(0.0);
    let min_gap_end_s = (zone.gap_start_frame as f64 / sr + MASTER_FILL_MIN_GAP_S).max(t_donor0);
    let seg_end_s = sf.m_end.min(valid_hi_frame).min(total_frames as i64) as f64 / sr;

    let win_start_s = (t_cand - VALLEY_BACK_S).max(t_donor0).max(0.0);
    let win_end_s = (t_cand + VALLEY_FWD_S).min(seg_end_s);
    let win_dur_s = win_end_s - win_start_s;
    if win_dur_s < VALLEY_WIN_S + 2.0 * VALLEY_STEP_S {
        return Ok(());
    }

    let Some(master_db) = read_master_rms_envelope_db(source, win_start_s, win_dur_s) else {
        return Ok(());
    };
    let win_start_m_frame = (win_start_s * sr).round() as i64;
    let donor_win_start = (sf.donor_start + (win_start_m_frame - sf.m_start)).max(0);
    if donor_win_start < *donor_cursor_frame {
        return Ok(());
    }
    if donor_win_start > *donor_cursor_frame {
        let mut skip_buf = vec![0u8; DONOR_DUB_PIPE_BUF_BYTES];
        let skipped = donor_pipe
            .skip_frames((donor_win_start - *donor_cursor_frame) as u64, &mut skip_buf)?;
        *donor_cursor_frame += skipped as i64;
    }
    if *donor_cursor_frame != donor_win_start {
        return Ok(());
    }
    // Peek enough frames to cover both the valley window and up to 10 s of post-recap
    // dub for speech-gated RMS matching (capped at 4 MiB RAM).
    let rms_end_s = (t_cand + MASTER_RMS_NEIGHBOR_S).min(seg_end_s);
    let max_peek_frames = (MAX_DONOR_PIPE_RMS_PEEK_BYTES / donor_pipe.frame_bytes().max(1)).max(1);
    let want_donor_frames = (((rms_end_s - win_start_s).max(win_dur_s) * sr).round() as usize)
        .min(max_peek_frames);
    let peeked = donor_pipe.peek_onset_frames(want_donor_frames)?;
    if peeked == 0 {
        return Ok(());
    }
    let val_bytes = (((win_dur_s * sr).round() as usize) * donor_pipe.frame_bytes())
        .min(donor_pipe.lookahead_bytes().len());
    let dub_db = compute_raw_pcm_max_ch_rms_db(
        &donor_pipe.lookahead_bytes()[..val_bytes],
        donor_pipe.channels(),
        donor_pipe.pcm_format(),
        sr,
        VALLEY_STEP_S,
        VALLEY_WIN_S,
    );
    if dub_db.is_empty() {
        return Ok(());
    }

    let search_lo_s = win_start_s.max(min_gap_end_s.min(t_cand));
    let search_hi_s = win_end_s;
    let snap = find_transition_valley(
        win_start_s,
        VALLEY_STEP_S,
        &master_db,
        &dub_db,
        t_cand,
        search_lo_s,
        search_hi_s,
        cfg.speech_db,
        master_fill_xfade_s(cfg),
        MASTER_XFADE_SPEECH_MIN_S,
        true,
    );

    let new_gap_end = (snap.snapped_s * sr)
        .round()
        .clamp(
            zone.gap_start_frame as f64 + 1.0,
            (sf.m_end.min(valid_hi_frame)) as f64,
        ) as i64;
    let right_avail = (sf.m_end.min(valid_hi_frame) - new_gap_end).max(0) as usize;
    let body_frames = (new_gap_end - zone.gap_start_frame).max(0) as usize;
    let max_cf_s = (right_avail.min(body_frames / 4)) as f64 / sr;
    let free_margin_s = measure_speech_transient_margin_s(
        &dub_db,
        win_start_s,
        VALLEY_STEP_S,
        new_gap_end as f64 / sr,
        cfg.speech_db,
        true,
    );
    let adaptive_cf_s = select_adaptive_master_xfade_s(free_margin_s, max_cf_s)
        .min(snap.effective_xfade_s.max(MASTER_XFADE_SPEECH_MIN_S));
    let new_cf_frames = ((adaptive_cf_s * sr).round() as usize)
        .min(right_avail)
        .min(body_frames / 4);

    zone.gap_end_frame = new_gap_end;
    zone.right_cf_frames = new_cf_frames;
    if new_cf_frames == 0 {
        zone.right_seg_idx = None;
    }

    // Speech-gated RMS level matching: Master [0 .. new_gap_end] vs post-recap dub lookahead.
    let gap_start_s = zone.gap_start_frame as f64 / sr;
    let gap_end_s = zone.gap_end_frame as f64 / sr;
    let mut dub_rms_acc = SpeechGatedRmsAcc::new(donor_pipe.channels(), sr);
    let rms_start_off_frames = (new_gap_end - win_start_m_frame).max(0) as usize;
    let rms_start_byte = (rms_start_off_frames * donor_pipe.frame_bytes())
        .min(donor_pipe.lookahead_bytes().len());
    dub_rms_acc.push_raw_bytes(
        &donor_pipe.lookahead_bytes()[rms_start_byte..],
        donor_pipe.pcm_format(),
    );
    let dub_stats = dub_rms_acc.finish();
    if let Some(master_stats) = measure_master_speech_gated_rms(
        source,
        gap_start_s,
        (gap_end_s - gap_start_s).max(0.0),
        donor_pipe.channels() as u16,
    ) {
        zone.gain_db = compute_master_fill_gain_db(master_stats, dub_stats);
    }

    tracing::info!(
        track = track_id,
        direction = "master_to_dub",
        candidate_s = format!("{:.3}", t_cand),
        snapped_s = format!("{:.3}", gap_end_s),
        shift_s = format!("{:+.3}", gap_end_s - t_cand),
        dub_onset_s = format!("{:.3}", snap.incoming_onset_s),
        xfade_ms = format!("{:.1}", new_cf_frames as f64 / sr * 1000.0),
        gain_db = format!("{:+.2}", zone.gain_db),
        master_valley_db = format!("{:.1}", snap.valley_outgoing_db),
        "refined Master -> Dub boundary via RMS valley snapping"
    );
    Ok(())
}

/// Refine a [`MasterRecapZone`]'s `Dub -> Master` (left) and/or `Master -> Dub` (right)
/// boundaries with adaptive equal-power crossfades (`90..130 ms` ambient / `18..35 ms`
/// near vocal attack) and Speech-Gated RMS level matching (`[-6, +9]` dB) on any
/// [`PcmFrameSource`] (`WavStreamReader`, `WindowedDonorPipe`, or `SequentialScoutSource`).
///
/// Strictly reads dub audio in monotonically increasing donor-frame order so even a
/// `512 KiB` streaming scout pipe needs zero backward seeks.
#[allow(clippy::too_many_arguments)]
fn refine_master_fill_zone_with_source<R: PcmFrameSource>(
    zone: &mut MasterRecapZone,
    source: &MasterRecapSource,
    reader: &mut R,
    seg_frames: &mut [SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    min_zone_start_frame: i64,
    sr: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Result<()> {
    if sr <= 0.0 {
        return Ok(());
    }

    let is_extra = zone.boundary_idx.is_some() || zone.reason == "exclusive_master_tail";
    let mut dub_rms_acc = SpeechGatedRmsAcc::new(reader.channels(), sr);
    let mut left_dub_env: Option<Vec<f32>> = None;
    let mut right_dub_env: Option<Vec<f32>> = None;

    // 1. Optional left edge (`Dub -> Master`, entering an extended mid-episode scene).
    if let Some(left_idx) = zone.left_seg_idx {
        if let Some(left_seg) = seg_frames.get(left_idx).copied() {
            let right_seg_opt = zone.right_seg_idx.and_then(|idx| seg_frames.get(idx).copied());
            let t_cand = zone.gap_start_frame as f64 / sr;
            let seg_lo_frame = left_seg
                .m_start
                .max(valid_lo_frame)
                .max(min_zone_start_frame);
            let seg_lo_s = seg_lo_frame as f64 / sr;
            let rms_pre_lo_frame = (zone.gap_start_frame - (MASTER_RMS_NEIGHBOR_S * sr).round() as i64)
                .max(seg_lo_frame);
            let donor_rms_pre_lo = left_seg.donor_start + (rms_pre_lo_frame - left_seg.m_start);
            let donor_t_in = left_seg.donor_start + (zone.gap_start_frame - left_seg.m_start);

            if is_extra {
                // Anchor extended scene at the Dual-Edge / guarded seam `t_in`, while
                // probing up to `max_tail_ext_s` (<= 1.2 s) forward in `dub_pcm` so an
                // active dub voice actor's final syllable is never clipped mid-word while
                // the Master is in pause/ambience.
                let max_tail_ext_s = compute_max_dub_speech_tail_ext_s(
                    zone,
                    &left_seg,
                    right_seg_opt.as_ref(),
                    total_frames,
                    valid_hi_frame,
                    sr,
                );
                let env_back_s = 0.50_f64.min((t_cand - seg_lo_s).max(0.0));
                let env_lo_frame = (zone.gap_start_frame - (env_back_s * sr).round() as i64)
                    .max(seg_lo_frame);
                let donor_env_lo = left_seg.donor_start + (env_lo_frame - left_seg.m_start);
                let donor_env_hi = donor_t_in + (max_tail_ext_s * sr).round() as i64;
                let dub_db = read_pcm_source_envelope_and_rms(
                    reader,
                    sr,
                    Some((donor_rms_pre_lo, donor_t_in)),
                    if donor_env_hi > donor_env_lo {
                        Some((donor_env_lo, donor_env_hi))
                    } else {
                        None
                    },
                    &mut dub_rms_acc,
                )?;
                let m_lo_s = (t_cand - 0.50).max(0.0);
                let m_hi_s = (t_cand + max_tail_ext_s + 0.50).min(zone.gap_end_frame as f64 / sr);
                let master_db = read_master_rms_envelope_db(source, m_lo_s, m_hi_s - m_lo_s);

                let mut t_eff = t_cand;
                if max_tail_ext_s >= 0.08 && !dub_db.is_empty() {
                    if let Some(ref mdb) = master_db {
                        if let Some(ext_s) = find_dub_speech_tail_extension_s(
                            &dub_db,
                            mdb,
                            env_lo_frame as f64 / sr,
                            m_lo_s,
                            VALLEY_STEP_S,
                            t_cand,
                            max_tail_ext_s,
                            cfg.speech_db,
                        ) {
                            let new_gap_start = (ext_s * sr).round().clamp(
                                zone.gap_start_frame as f64,
                                (zone.gap_end_frame - 1).max(zone.gap_start_frame) as f64,
                            ) as i64;
                            if new_gap_start > zone.gap_start_frame {
                                zone.gap_start_frame = new_gap_start;
                                if let Some(ls) = seg_frames.get_mut(left_idx) {
                                    if new_gap_start > ls.m_end {
                                        ls.m_end = new_gap_start;
                                        ls.seg_len = (ls.m_end - ls.m_start).max(0) as usize;
                                    }
                                }
                                t_eff = new_gap_start as f64 / sr;
                                tracing::info!(
                                    track = track_id,
                                    orig_start_s = format!("{:.3}", t_cand),
                                    extended_start_s = format!("{:.3}", t_eff),
                                    ext_ms = format!("{:.0}", (t_eff - t_cand) * 1000.0),
                                    "extended dub exit edge across active dub speech tail into post-syllable valley"
                                );
                            }
                        }
                    }
                }

                let out_margin = if !dub_db.is_empty() {
                    measure_speech_transient_margin_s(
                        &dub_db,
                        env_lo_frame as f64 / sr,
                        VALLEY_STEP_S,
                        t_eff,
                        cfg.speech_db,
                        false,
                    )
                } else {
                    0.25
                };
                let in_margin = master_db
                    .as_deref()
                    .map(|mdb| {
                        measure_speech_transient_margin_s(
                            mdb,
                            m_lo_s,
                            VALLEY_STEP_S,
                            t_eff,
                            cfg.speech_db,
                            true,
                        )
                    })
                    .unwrap_or(0.25);
                let free_margin = out_margin.min(in_margin);
                let left_avail = (zone.gap_start_frame - seg_lo_frame).max(0) as usize;
                let body_frames = (zone.gap_end_frame - zone.gap_start_frame).max(0) as usize;
                let max_cf_s = (left_avail.min(body_frames / 4)) as f64 / sr;
                let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s);
                let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                    .min(left_avail)
                    .min(body_frames / 4);
                zone.left_cf_frames = new_cf_frames;
                if new_cf_frames == 0 {
                    zone.left_seg_idx = None;
                }
                if !dub_db.is_empty() {
                    left_dub_env = Some(dub_db);
                }
            } else {
                let max_start_s =
                    ((zone.gap_end_frame as f64 / sr) - MASTER_FILL_MIN_GAP_S).max(t_cand);
                let win_start_s = (t_cand - VALLEY_BACK_S).max(seg_lo_s);
                let win_end_s = (t_cand + VALLEY_FWD_S).min(max_start_s);
                let win_dur_s = win_end_s - win_start_s;
                let win_start_m_frame = (win_start_s * sr).round() as i64;
                let donor_win_start =
                    left_seg.donor_start + (win_start_m_frame - left_seg.m_start);
                let donor_win_end = donor_win_start + (win_dur_s * sr).round() as i64;
                let dub_db = read_pcm_source_envelope_and_rms(
                    reader,
                    sr,
                    Some((donor_rms_pre_lo, donor_t_in)),
                    if win_dur_s >= VALLEY_WIN_S + 2.0 * VALLEY_STEP_S {
                        Some((donor_win_start, donor_win_end))
                    } else {
                        None
                    },
                    &mut dub_rms_acc,
                )?;
                if !dub_db.is_empty() {
                    if let Some(master_db) =
                        read_master_rms_envelope_db(source, win_start_s, win_dur_s)
                    {
                        let snap = find_transition_valley(
                            win_start_s,
                            VALLEY_STEP_S,
                            &dub_db,
                            &master_db,
                            t_cand,
                            win_start_s,
                            win_end_s,
                            cfg.speech_db,
                            master_fill_xfade_s(cfg),
                            MASTER_XFADE_SPEECH_MIN_S,
                            false,
                        );
                        let new_gap_start = (snap.snapped_s * sr)
                            .round()
                            .clamp(
                                (seg_lo_s * sr).round(),
                                (zone.gap_end_frame - 1).max(0) as f64,
                            ) as i64;
                        let left_avail = (new_gap_start - seg_lo_frame).max(0) as usize;
                        let body_frames = (zone.gap_end_frame - new_gap_start).max(0) as usize;
                        let free_margin = measure_speech_transient_margin_s(
                            &master_db,
                            win_start_s,
                            VALLEY_STEP_S,
                            new_gap_start as f64 / sr,
                            cfg.speech_db,
                            true,
                        );
                        let max_cf_s = (left_avail.min(body_frames / 4)) as f64 / sr;
                        let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s)
                            .min(snap.effective_xfade_s.max(MASTER_XFADE_SPEECH_MIN_S));
                        let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                            .min(left_avail)
                            .min(body_frames / 4);
                        zone.gap_start_frame = new_gap_start;
                        zone.left_cf_frames = new_cf_frames;
                        if new_cf_frames == 0 {
                            zone.left_seg_idx = None;
                        }
                    }
                }
            }
        }
    }

    // 2. Optional right edge (`Master -> Dub`, end of opening recap or extended scene).
    if let Some(right_idx) = zone.right_seg_idx {
        if let Some(right_seg) = seg_frames.get(right_idx) {
            let t_cand = zone.gap_end_frame as f64 / sr;
            let seg_hi_frame = right_seg
                .m_end
                .min(valid_hi_frame)
                .min(total_frames as i64);
            let seg_end_s = seg_hi_frame as f64 / sr;
            let rms_post_hi_frame =
                (zone.gap_end_frame + (MASTER_RMS_NEIGHBOR_S * sr).round() as i64).min(seg_hi_frame);
            let donor_t_out = right_seg.donor_start + (zone.gap_end_frame - right_seg.m_start);
            let donor_rms_post_hi = right_seg.donor_start + (rms_post_hi_frame - right_seg.m_start);

            if is_extra {
                // Anchor exit at `t_out` (with optional <= 35 ms pre-consonant tuck if
                // returning dubbed speech starts < 70 ms after `t_out` and master tail is quiet).
                let env_fwd_s = 0.50_f64.min((seg_end_s - t_cand).max(0.0));
                let donor_env_hi = donor_t_out + (env_fwd_s * sr).round() as i64;
                let dub_db = read_pcm_source_envelope_and_rms(
                    reader,
                    sr,
                    Some((donor_t_out, donor_rms_post_hi)),
                    if donor_env_hi > donor_t_out {
                        Some((donor_t_out, donor_env_hi))
                    } else {
                        None
                    },
                    &mut dub_rms_acc,
                )?;
                let m_lo_s = (t_cand - 0.50).max(zone.gap_start_frame as f64 / sr);
                let m_hi_s = (t_cand + 0.50).min(seg_end_s);
                let master_db = read_master_rms_envelope_db(source, m_lo_s, m_hi_s - m_lo_s);

                let in_margin = if !dub_db.is_empty() {
                    measure_speech_transient_margin_s(
                        &dub_db,
                        t_cand,
                        VALLEY_STEP_S,
                        t_cand,
                        cfg.speech_db,
                        true,
                    )
                } else {
                    0.25
                };
                let out_margin = master_db
                    .as_deref()
                    .map(|mdb| {
                        measure_speech_transient_margin_s(
                            mdb,
                            m_lo_s,
                            VALLEY_STEP_S,
                            t_cand,
                            cfg.speech_db,
                            false,
                        )
                    })
                    .unwrap_or(0.25);
                let free_margin = in_margin.min(out_margin);
                let right_avail = (seg_hi_frame - zone.gap_end_frame).max(0) as usize;
                let body_frames = (zone.gap_end_frame - zone.gap_start_frame).max(0) as usize;
                let max_cf_s = (right_avail.min(body_frames / 4)) as f64 / sr;
                let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s);
                let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                    .min(right_avail)
                    .min(body_frames / 4);
                zone.right_cf_frames = new_cf_frames;
                if new_cf_frames == 0 {
                    zone.right_seg_idx = None;
                }
                if !dub_db.is_empty() {
                    right_dub_env = Some(dub_db);
                }
            } else {
                let t_donor0 = ((right_seg.m_start - right_seg.donor_start) as f64 / sr)
                    .max(right_seg.m_start as f64 / sr)
                    .max(0.0);
                let min_gap_end_s =
                    (zone.gap_start_frame as f64 / sr + MASTER_FILL_MIN_GAP_S).max(t_donor0);
                let win_start_s = (t_cand - VALLEY_BACK_S).max(t_donor0).max(0.0);
                let win_end_s = (t_cand + VALLEY_FWD_S).min(seg_end_s);
                let win_dur_s = win_end_s - win_start_s;
                let win_start_m_frame = (win_start_s * sr).round() as i64;
                let donor_win_start =
                    right_seg.donor_start + (win_start_m_frame - right_seg.m_start);
                let donor_win_end = donor_win_start + (win_dur_s * sr).round() as i64;
                let dub_db = read_pcm_source_envelope_and_rms(
                    reader,
                    sr,
                    Some((donor_t_out, donor_rms_post_hi)),
                    if win_dur_s >= VALLEY_WIN_S + 2.0 * VALLEY_STEP_S {
                        Some((donor_win_start, donor_win_end))
                    } else {
                        None
                    },
                    &mut dub_rms_acc,
                )?;
                if !dub_db.is_empty() {
                    if let Some(master_db) =
                        read_master_rms_envelope_db(source, win_start_s, win_dur_s)
                    {
                        let search_lo_s = win_start_s.max(min_gap_end_s.min(t_cand));
                        let snap = find_transition_valley(
                            win_start_s,
                            VALLEY_STEP_S,
                            &master_db,
                            &dub_db,
                            t_cand,
                            search_lo_s,
                            win_end_s,
                            cfg.speech_db,
                            master_fill_xfade_s(cfg),
                            MASTER_XFADE_SPEECH_MIN_S,
                            true,
                        );
                        let new_gap_end = (snap.snapped_s * sr)
                            .round()
                            .clamp(
                                zone.gap_start_frame as f64 + 1.0,
                                (right_seg.m_end.min(valid_hi_frame)) as f64,
                            ) as i64;
                        let right_avail =
                            (right_seg.m_end.min(valid_hi_frame) - new_gap_end).max(0) as usize;
                        let body_frames = (new_gap_end - zone.gap_start_frame).max(0) as usize;
                        let max_cf_s = (right_avail.min(body_frames / 4)) as f64 / sr;
                        let free_margin = measure_speech_transient_margin_s(
                            &dub_db,
                            win_start_s,
                            VALLEY_STEP_S,
                            new_gap_end as f64 / sr,
                            cfg.speech_db,
                            true,
                        );
                        let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s)
                            .min(snap.effective_xfade_s.max(MASTER_XFADE_SPEECH_MIN_S));
                        let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                            .min(right_avail)
                            .min(body_frames / 4);
                        zone.gap_end_frame = new_gap_end;
                        zone.right_cf_frames = new_cf_frames;
                        if new_cf_frames == 0 {
                            zone.right_seg_idx = None;
                        }
                    }
                }
            }
        }
    }

    // 3. Level Matching: conservative ambient matching for `ambient_bridge`,
    //    Speech-Gated RMS matching for `recap` / `extra` / `tail`.
    let gap_start_s = zone.gap_start_frame as f64 / sr;
    let gap_end_s = zone.gap_end_frame as f64 / sr;
    let dub_stats = dub_rms_acc.finish();
    if zone.reason == "ambient_bridge" {
        if let Some(master_rms_db) = measure_master_ungated_rms_db(
            source,
            gap_start_s,
            (gap_end_s - gap_start_s).max(0.0),
            reader.channels() as u16,
        ) {
            zone.gain_db = compute_ambient_bridge_gain_db(
                master_rms_db,
                left_dub_env.as_deref(),
                right_dub_env.as_deref(),
                cfg.speech_db,
            );
        }
    } else if let Some(master_stats) = measure_master_speech_gated_rms(
        source,
        gap_start_s,
        (gap_end_s - gap_start_s).max(0.0),
        reader.channels() as u16,
    ) {
        zone.gain_db = compute_master_fill_gain_db(master_stats, dub_stats);
    }

    tracing::info!(
        track = track_id,
        kind = zone.interval_kind(),
        interval = format!(
            "{}..{}",
            crate::report::format_timestamp_ms(gap_start_s),
            crate::report::format_timestamp_ms(gap_end_s)
        ),
        gain_db = format!("{:+.2}", zone.gain_db),
        left_xfade_ms = format!("{:.1}", zone.left_cf_frames as f64 / sr * 1000.0),
        right_xfade_ms = format!("{:.1}", zone.right_cf_frames as f64 / sr * 1000.0),
        dub_active_s = format!("{:.2}", dub_stats.active_s),
        dub_rms_db = format!("{:.1}", dub_stats.rms_db),
        "prepared Master-fill zone with adaptive equal-power crossfade & speech-gated RMS gain"
    );
    Ok(())
}

/// Non-monotonic batch pre-scanner for all authorized `MasterRecapZone`s:
///
/// With reordered scenes, adjacent Master-fill zones may reference Donor neighbor
/// windows (`~10 s` + edge envelopes) out of chronological Donor order (e.g.
/// `Donor 20:26`, `Donor 04:15`, `Donor 34:01`, `Donor 31:27`).
///
/// Rather than forcing backward seeks on `.mka` pipes, this function collects all
/// Donor read requests across every zone, **sorts them by ascending `donor_read_lo`**,
/// sweeps them in a single strictly monotonic `O(1)`-RAM pass over `reader`, and
/// maps the accumulated Speech-Gated RMS blocks and edge envelopes back onto each
/// zone to finalize adaptive equal-power crossfades and level-matching `gain_db`.
#[allow(clippy::too_many_arguments)]
fn refine_all_master_fill_zones_sorted_by_donor<R: PcmFrameSource>(
    zones: &mut [MasterRecapZone],
    source: &MasterRecapSource,
    reader: &mut R,
    seg_frames: &mut [SegFrames],
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    sr: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Result<()> {
    if zones.is_empty() || sr <= 0.0 {
        return Ok(());
    }

    #[derive(Clone)]
    struct EdgeReadPlan {
        zone_idx: usize,
        is_right: bool,
        is_extra: bool,
        donor_read_lo: i64,
        rms_range: Option<(i64, i64)>,
        env_range: Option<(i64, i64)>,
        seg_lo_frame: i64,
        seg_hi_frame: i64,
        env_lo_s: f64,
        win_start_s: f64,
        win_end_s: f64,
        min_gap_end_s: f64,
        max_tail_ext_s: f64,
    }

    let mut plans: Vec<EdgeReadPlan> = Vec::with_capacity(zones.len() * 2);
    let mut prev_zone_end = 0i64;
    for (z_idx, zone) in zones.iter().enumerate() {
        let is_extra = zone.boundary_idx.is_some() || zone.reason == "exclusive_master_tail";
        let min_zone_start_frame = prev_zone_end;
        prev_zone_end = prev_zone_end.max(zone.zone_end_frame());

        if let Some(left_idx) = zone.left_seg_idx {
            if let Some(left_seg) = seg_frames.get(left_idx) {
                let right_seg_opt = zone.right_seg_idx.and_then(|idx| seg_frames.get(idx));
                let t_cand = zone.gap_start_frame as f64 / sr;
                let seg_lo_frame = left_seg
                    .m_start
                    .max(valid_lo_frame)
                    .max(min_zone_start_frame);
                let seg_lo_s = seg_lo_frame as f64 / sr;
                let rms_pre_lo_frame =
                    (zone.gap_start_frame - (MASTER_RMS_NEIGHBOR_S * sr).round() as i64)
                        .max(seg_lo_frame);
                let donor_rms_pre_lo =
                    left_seg.donor_start + (rms_pre_lo_frame - left_seg.m_start);
                let donor_t_in =
                    left_seg.donor_start + (zone.gap_start_frame - left_seg.m_start);

                let max_tail_ext_s = if is_extra {
                    compute_max_dub_speech_tail_ext_s(
                        zone,
                        left_seg,
                        right_seg_opt,
                        total_frames,
                        valid_hi_frame,
                        sr,
                    )
                } else {
                    0.0
                };

                let (env_range, env_lo_s, win_start_s, win_end_s) = if is_extra {
                    let env_back_s = 0.50_f64.min((t_cand - seg_lo_s).max(0.0));
                    let env_lo_frame = (zone.gap_start_frame - (env_back_s * sr).round() as i64)
                        .max(seg_lo_frame);
                    let donor_env_lo = left_seg.donor_start + (env_lo_frame - left_seg.m_start);
                    let donor_env_hi = donor_t_in + (max_tail_ext_s * sr).round() as i64;
                    (
                        (donor_env_hi > donor_env_lo).then_some((donor_env_lo, donor_env_hi)),
                        env_lo_frame as f64 / sr,
                        seg_lo_s,
                        t_cand + max_tail_ext_s,
                    )
                } else {
                    let max_start_s =
                        ((zone.gap_end_frame as f64 / sr) - MASTER_FILL_MIN_GAP_S).max(t_cand);
                    let win_start_s = (t_cand - VALLEY_BACK_S).max(seg_lo_s);
                    let win_end_s = (t_cand + VALLEY_FWD_S).min(max_start_s);
                    let win_dur_s = win_end_s - win_start_s;
                    let win_start_m_frame = (win_start_s * sr).round() as i64;
                    let donor_win_start =
                        left_seg.donor_start + (win_start_m_frame - left_seg.m_start);
                    let donor_win_end = donor_win_start + (win_dur_s * sr).round() as i64;
                    (
                        (win_dur_s >= VALLEY_WIN_S + 2.0 * VALLEY_STEP_S)
                            .then_some((donor_win_start, donor_win_end)),
                        win_start_s,
                        win_start_s,
                        win_end_s,
                    )
                };
                let rms_range = (donor_t_in > donor_rms_pre_lo)
                    .then_some((donor_rms_pre_lo, donor_t_in));
                let donor_read_lo = [rms_range.map(|r| r.0), env_range.map(|r| r.0)]
                    .into_iter()
                    .flatten()
                    .min()
                    .unwrap_or(0)
                    .max(0);
                plans.push(EdgeReadPlan {
                    zone_idx: z_idx,
                    is_right: false,
                    is_extra,
                    donor_read_lo,
                    rms_range,
                    env_range,
                    seg_lo_frame,
                    seg_hi_frame: zone.gap_start_frame,
                    env_lo_s,
                    win_start_s,
                    win_end_s,
                    min_gap_end_s: 0.0,
                    max_tail_ext_s,
                });
            }
        }

        if let Some(right_idx) = zone.right_seg_idx {
            if let Some(right_seg) = seg_frames.get(right_idx) {
                let t_cand = zone.gap_end_frame as f64 / sr;
                let seg_hi_frame = right_seg
                    .m_end
                    .min(valid_hi_frame)
                    .min(total_frames as i64);
                let seg_end_s = seg_hi_frame as f64 / sr;
                let rms_post_hi_frame =
                    (zone.gap_end_frame + (MASTER_RMS_NEIGHBOR_S * sr).round() as i64)
                        .min(seg_hi_frame);
                let donor_t_out =
                    right_seg.donor_start + (zone.gap_end_frame - right_seg.m_start);
                let donor_rms_post_hi =
                    right_seg.donor_start + (rms_post_hi_frame - right_seg.m_start);

                let (env_range, env_lo_s, win_start_s, win_end_s, min_gap_end_s) = if is_extra {
                    let env_fwd_s = 0.50_f64.min((seg_end_s - t_cand).max(0.0));
                    let donor_env_hi = donor_t_out + (env_fwd_s * sr).round() as i64;
                    (
                        (donor_env_hi > donor_t_out).then_some((donor_t_out, donor_env_hi)),
                        t_cand,
                        t_cand,
                        seg_end_s,
                        0.0,
                    )
                } else {
                    let t_donor0 = ((right_seg.m_start - right_seg.donor_start) as f64 / sr)
                        .max(right_seg.m_start as f64 / sr)
                        .max(0.0);
                    let min_gap_end_s =
                        (zone.gap_start_frame as f64 / sr + MASTER_FILL_MIN_GAP_S).max(t_donor0);
                    let win_start_s = (t_cand - VALLEY_BACK_S).max(t_donor0).max(0.0);
                    let win_end_s = (t_cand + VALLEY_FWD_S).min(seg_end_s);
                    let win_dur_s = win_end_s - win_start_s;
                    let win_start_m_frame = (win_start_s * sr).round() as i64;
                    let donor_win_start =
                        right_seg.donor_start + (win_start_m_frame - right_seg.m_start);
                    let donor_win_end = donor_win_start + (win_dur_s * sr).round() as i64;
                    (
                        (win_dur_s >= VALLEY_WIN_S + 2.0 * VALLEY_STEP_S)
                            .then_some((donor_win_start, donor_win_end)),
                        win_start_s,
                        win_start_s,
                        win_end_s,
                        min_gap_end_s,
                    )
                };
                let rms_range = (donor_rms_post_hi > donor_t_out)
                    .then_some((donor_t_out, donor_rms_post_hi));
                let donor_read_lo = [rms_range.map(|r| r.0), env_range.map(|r| r.0)]
                    .into_iter()
                    .flatten()
                    .min()
                    .unwrap_or(0)
                    .max(0);
                plans.push(EdgeReadPlan {
                    zone_idx: z_idx,
                    is_right: true,
                    is_extra,
                    donor_read_lo,
                    rms_range,
                    env_range,
                    seg_lo_frame: zone.gap_end_frame,
                    seg_hi_frame,
                    env_lo_s,
                    win_start_s,
                    win_end_s,
                    min_gap_end_s,
                    max_tail_ext_s: 0.0,
                });
            }
        }
    }

    // Sort all Donor reads by ascending `donor_read_lo` for a single monotonic O(1)-RAM sweep!
    plans.sort_by_key(|p| (p.donor_read_lo, p.zone_idx, p.is_right));

    struct ScannedZone {
        rms_acc: SpeechGatedRmsAcc,
        left_env: Option<(EdgeReadPlan, Vec<f32>)>,
        right_env: Option<(EdgeReadPlan, Vec<f32>)>,
    }
    let ch = reader.channels();
    let mut scanned: Vec<ScannedZone> = (0..zones.len())
        .map(|_| ScannedZone {
            rms_acc: SpeechGatedRmsAcc::new(ch, sr),
            left_env: None,
            right_env: None,
        })
        .collect();

    for plan in plans {
        let mut edge_acc = SpeechGatedRmsAcc::new(ch, sr);
        let env = read_pcm_source_envelope_and_rms(
            reader,
            sr,
            plan.rms_range,
            plan.env_range,
            &mut edge_acc,
        )?;
        let slot = &mut scanned[plan.zone_idx];
        slot.rms_acc.merge(&edge_acc);
        if plan.is_right {
            slot.right_env = Some((plan, env));
        } else {
            slot.left_env = Some((plan, env));
        }
    }

    // Map pre-scanned Donor RMS & envelopes back to each zone in Master order.
    for (z_idx, zone) in zones.iter_mut().enumerate() {
        let slot = &scanned[z_idx];

        if let Some((ref plan, ref dub_db)) = slot.left_env {
            let t_cand = zone.gap_start_frame as f64 / sr;
            if plan.is_extra {
                let m_lo_s = (t_cand - 0.50).max(0.0);
                let m_hi_s = (t_cand + plan.max_tail_ext_s + 0.50)
                    .min(zone.gap_end_frame as f64 / sr);
                let master_db = read_master_rms_envelope_db(source, m_lo_s, m_hi_s - m_lo_s);

                let mut t_eff = t_cand;
                if plan.max_tail_ext_s >= 0.08 && !dub_db.is_empty() {
                    if let Some(ref mdb) = master_db {
                        if let Some(ext_s) = find_dub_speech_tail_extension_s(
                            dub_db,
                            mdb,
                            plan.env_lo_s,
                            m_lo_s,
                            VALLEY_STEP_S,
                            t_cand,
                            plan.max_tail_ext_s,
                            cfg.speech_db,
                        ) {
                            let new_gap_start = (ext_s * sr).round().clamp(
                                zone.gap_start_frame as f64,
                                (zone.gap_end_frame - 1).max(zone.gap_start_frame) as f64,
                            ) as i64;
                            if new_gap_start > zone.gap_start_frame {
                                zone.gap_start_frame = new_gap_start;
                                if let Some(left_idx) = zone.left_seg_idx {
                                    if let Some(ls) = seg_frames.get_mut(left_idx) {
                                        if new_gap_start > ls.m_end {
                                            ls.m_end = new_gap_start;
                                            ls.seg_len = (ls.m_end - ls.m_start).max(0) as usize;
                                        }
                                    }
                                }
                                t_eff = new_gap_start as f64 / sr;
                                tracing::info!(
                                    track = track_id,
                                    orig_start_s = format!("{:.3}", t_cand),
                                    extended_start_s = format!("{:.3}", t_eff),
                                    ext_ms = format!("{:.0}", (t_eff - t_cand) * 1000.0),
                                    "extended dub exit edge across active dub speech tail into post-syllable valley"
                                );
                            }
                        }
                    }
                }

                let out_margin = if !dub_db.is_empty() {
                    measure_speech_transient_margin_s(
                        dub_db,
                        plan.env_lo_s,
                        VALLEY_STEP_S,
                        t_eff,
                        cfg.speech_db,
                        false,
                    )
                } else {
                    0.25
                };
                let in_margin = master_db
                    .as_deref()
                    .map(|mdb| {
                        measure_speech_transient_margin_s(
                            mdb,
                            m_lo_s,
                            VALLEY_STEP_S,
                            t_eff,
                            cfg.speech_db,
                            true,
                        )
                    })
                    .unwrap_or(0.25);
                let free_margin = out_margin.min(in_margin);
                let left_avail = (zone.gap_start_frame - plan.seg_lo_frame).max(0) as usize;
                let body_frames = (zone.gap_end_frame - zone.gap_start_frame).max(0) as usize;
                let max_cf_s = (left_avail.min(body_frames / 4)) as f64 / sr;
                let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s);
                let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                    .min(left_avail)
                    .min(body_frames / 4);
                zone.left_cf_frames = new_cf_frames;
                if new_cf_frames == 0 {
                    zone.left_seg_idx = None;
                }
            } else if !dub_db.is_empty() {
                let win_dur_s = plan.win_end_s - plan.win_start_s;
                if let Some(master_db) =
                    read_master_rms_envelope_db(source, plan.win_start_s, win_dur_s)
                {
                    let snap = find_transition_valley(
                        plan.win_start_s,
                        VALLEY_STEP_S,
                        dub_db,
                        &master_db,
                        t_cand,
                        plan.win_start_s,
                        plan.win_end_s,
                        cfg.speech_db,
                        master_fill_xfade_s(cfg),
                        MASTER_XFADE_SPEECH_MIN_S,
                        false,
                    );
                    let new_gap_start = (snap.snapped_s * sr)
                        .round()
                        .clamp(
                            plan.seg_lo_frame as f64,
                            (zone.gap_end_frame - 1).max(0) as f64,
                        ) as i64;
                    let left_avail = (new_gap_start - plan.seg_lo_frame).max(0) as usize;
                    let body_frames = (zone.gap_end_frame - new_gap_start).max(0) as usize;
                    let free_margin = measure_speech_transient_margin_s(
                        &master_db,
                        plan.win_start_s,
                        VALLEY_STEP_S,
                        new_gap_start as f64 / sr,
                        cfg.speech_db,
                        true,
                    );
                    let max_cf_s = (left_avail.min(body_frames / 4)) as f64 / sr;
                    let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s)
                        .min(snap.effective_xfade_s.max(MASTER_XFADE_SPEECH_MIN_S));
                    let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                        .min(left_avail)
                        .min(body_frames / 4);
                    zone.gap_start_frame = new_gap_start;
                    zone.left_cf_frames = new_cf_frames;
                    if new_cf_frames == 0 {
                        zone.left_seg_idx = None;
                    }
                }
            }
        }

        if let Some((ref plan, ref dub_db)) = slot.right_env {
            let t_cand = zone.gap_end_frame as f64 / sr;
            if plan.is_extra {
                let m_lo_s = (t_cand - 0.50).max(zone.gap_start_frame as f64 / sr);
                let m_hi_s = (t_cand + 0.50).min(plan.win_end_s);
                let master_db = read_master_rms_envelope_db(source, m_lo_s, m_hi_s - m_lo_s);
                let in_margin = if !dub_db.is_empty() {
                    measure_speech_transient_margin_s(
                        dub_db,
                        t_cand,
                        VALLEY_STEP_S,
                        t_cand,
                        cfg.speech_db,
                        true,
                    )
                } else {
                    0.25
                };
                let out_margin = master_db
                    .as_deref()
                    .map(|mdb| {
                        measure_speech_transient_margin_s(
                            mdb,
                            m_lo_s,
                            VALLEY_STEP_S,
                            t_cand,
                            cfg.speech_db,
                            false,
                        )
                    })
                    .unwrap_or(0.25);
                let free_margin = in_margin.min(out_margin);
                let right_avail = (plan.seg_hi_frame - zone.gap_end_frame).max(0) as usize;
                let body_frames = (zone.gap_end_frame - zone.gap_start_frame).max(0) as usize;
                let max_cf_s = (right_avail.min(body_frames / 4)) as f64 / sr;
                let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s);
                let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                    .min(right_avail)
                    .min(body_frames / 4);
                zone.right_cf_frames = new_cf_frames;
                if new_cf_frames == 0 {
                    zone.right_seg_idx = None;
                }
            } else if !dub_db.is_empty() {
                let win_dur_s = plan.win_end_s - plan.win_start_s;
                if let Some(master_db) =
                    read_master_rms_envelope_db(source, plan.win_start_s, win_dur_s)
                {
                    let search_lo_s = plan.win_start_s.max(plan.min_gap_end_s.min(t_cand));
                    let snap = find_transition_valley(
                        plan.win_start_s,
                        VALLEY_STEP_S,
                        &master_db,
                        dub_db,
                        t_cand,
                        search_lo_s,
                        plan.win_end_s,
                        cfg.speech_db,
                        master_fill_xfade_s(cfg),
                        MASTER_XFADE_SPEECH_MIN_S,
                        true,
                    );
                    let new_gap_end = (snap.snapped_s * sr)
                        .round()
                        .clamp(
                            zone.gap_start_frame as f64 + 1.0,
                            plan.seg_hi_frame as f64,
                        ) as i64;
                    let right_avail = (plan.seg_hi_frame - new_gap_end).max(0) as usize;
                    let body_frames = (new_gap_end - zone.gap_start_frame).max(0) as usize;
                    let max_cf_s = (right_avail.min(body_frames / 4)) as f64 / sr;
                    let free_margin = measure_speech_transient_margin_s(
                        dub_db,
                        plan.win_start_s,
                        VALLEY_STEP_S,
                        new_gap_end as f64 / sr,
                        cfg.speech_db,
                        true,
                    );
                    let eff_cf_s = select_adaptive_master_xfade_s(free_margin, max_cf_s)
                        .min(snap.effective_xfade_s.max(MASTER_XFADE_SPEECH_MIN_S));
                    let new_cf_frames = ((eff_cf_s * sr).round() as usize)
                        .min(right_avail)
                        .min(body_frames / 4);
                    zone.gap_end_frame = new_gap_end;
                    zone.right_cf_frames = new_cf_frames;
                    if new_cf_frames == 0 {
                        zone.right_seg_idx = None;
                    }
                }
            }
        }

        let gap_start_s = zone.gap_start_frame as f64 / sr;
        let gap_end_s = zone.gap_end_frame as f64 / sr;
        let dub_stats = slot.rms_acc.finish();
        if zone.reason == "ambient_bridge" {
            if let Some(master_rms_db) = measure_master_ungated_rms_db(
                source,
                gap_start_s,
                (gap_end_s - gap_start_s).max(0.0),
                ch as u16,
            ) {
                zone.gain_db = compute_ambient_bridge_gain_db(
                    master_rms_db,
                    slot.left_env.as_ref().map(|(_, v)| v.as_slice()),
                    slot.right_env.as_ref().map(|(_, v)| v.as_slice()),
                    cfg.speech_db,
                );
            }
        } else if let Some(master_stats) = measure_master_speech_gated_rms(
            source,
            gap_start_s,
            (gap_end_s - gap_start_s).max(0.0),
            ch as u16,
        ) {
            zone.gain_db = compute_master_fill_gain_db(master_stats, dub_stats);
        }

        tracing::info!(
            track = track_id,
            kind = zone.interval_kind(),
            start_s = format!("{:.3}", gap_start_s),
            end_s = format!("{:.3}", gap_end_s),
            gain_db = format!("{:+.2}", zone.gain_db),
            left_xfade_ms = format!("{:.1}", zone.left_cf_frames as f64 / sr * 1000.0),
            right_xfade_ms = format!("{:.1}", zone.right_cf_frames as f64 / sr * 1000.0),
            dub_active_s = format!("{:.2}", dub_stats.active_s),
            dub_rms_db = format!("{:.1}", dub_stats.rms_db),
            "prepared Master-fill zone (donor-sorted batch) with adaptive equal-power crossfade & speech-gated RMS gain"
        );
    }

    Ok(())
}

/// Stream an initial exclusive Master recap zone directly from `source` (`s16le` pipe,
/// 64 KiB chunks) into `writer` with exact frame count and equal-power (`cos`/`sin`) crossfade(s).
///
/// Returns `Ok(Some(filled_s))` when the full `[zone_start .. zone_end)` span has been
/// written, where `filled_s` is the exact duration (seconds) of recap body filled from
/// Master audio. Returns `Ok(None)` (without writing a single byte to `writer`) if spawning
/// or pre-reading from FFmpeg fails, allowing an automatic fallback to digital silence.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn try_stream_master_recap_zone<R: PcmFrameSource, S: PcmBlockSink>(
    source: &MasterRecapSource,
    zone: &MasterRecapZone,
    reader: &mut R,
    writer: &mut S,
    seg_frames: &[SegFrames],
    sr: f64,
    channels: usize,
    track_id: u32,
) -> Result<Option<f64>> {
    try_stream_master_recap_zone_with_threads(
        source,
        zone,
        reader,
        writer,
        seg_frames,
        sr,
        channels,
        track_id,
        Some(2),
    )
}

#[allow(clippy::too_many_arguments)]
fn try_stream_master_recap_zone_with_threads<R: PcmFrameSource, S: PcmBlockSink>(
    source: &MasterRecapSource,
    zone: &MasterRecapZone,
    reader: &mut R,
    writer: &mut S,
    seg_frames: &[SegFrames],
    sr: f64,
    channels: usize,
    track_id: u32,
    decode_threads: Option<u32>,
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
    let mut pipe = match MasterRecapPipe::spawn_with_options(
        &source.master_file,
        source.master_anchor_track,
        start_s,
        duration_s,
        reader.sample_rate(),
        channels as u16,
        decode_threads,
        source.master_channels,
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

    let gain_lin = 10.0_f32.powf(zone.gain_db / 20.0);
    let need_dsp = zone.gain_db.abs() >= 0.05
        || (channels == 2 && source.master_channels.is_some_and(|mc| mc >= 6));
    let mut body_f32: Vec<f32> = Vec::new();
    let write_body_chunk = |raw_bytes: &[u8],
                            body_f32: &mut Vec<f32>,
                            writer: &mut S|
     -> Result<()> {
        if need_dsp {
            const INV_I16: f32 = 1.0 / 32_768.0;
            body_f32.clear();
            body_f32.reserve(raw_bytes.len() / 2);
            for c in raw_bytes.chunks_exact(2) {
                body_f32.push(i16::from_le_bytes([c[0], c[1]]) as f32 * INV_I16);
            }
            apply_gain_and_soft_knee_limiter(body_f32, gain_lin);
            writer.write_samples(body_f32)?;
        } else {
            writer.write_raw_s16le_bytes(raw_bytes)?;
        }
        Ok(())
    };

    // 1. Optional left crossfade (outgoing dub -> incoming master).
    if zone.left_cf_frames > 0 {
        let want_samples = zone.left_cf_frames * channels;
        if master_edge_f32.len() < want_samples {
            master_edge_f32.resize(want_samples, 0.0_f32);
        }
        if need_dsp {
            apply_gain_and_soft_knee_limiter(&mut master_edge_f32[..want_samples], gain_lin);
        }
        if let Some(left_idx) = zone.left_seg_idx {
            let left_seg = &seg_frames[left_idx];
            let src_start = left_seg.donor_start + (zone_start - left_seg.m_start);
            reader.read_frames_into(src_start, zone.left_cf_frames, &mut dub_edge_f32)?;
        } else {
            dub_edge_f32.resize(want_samples, 0.0_f32);
            dub_edge_f32.fill(0.0_f32);
        }
        // Equal-power (`cos`/`sin`) crossfade: outgoing dub -> incoming master.
        for k in 0..zone.left_cf_frames {
            let t = (k as f32 + 0.5) / zone.left_cf_frames as f32;
            let angle = t * std::f32::consts::FRAC_PI_2;
            let g_out = angle.cos();
            let g_in = angle.sin();
            let base = k * channels;
            for c in 0..channels {
                dub_edge_f32[base + c] =
                    dub_edge_f32[base + c] * g_out + master_edge_f32[base + c] * g_in;
            }
        }
        writer.write_samples(&dub_edge_f32[..want_samples])?;
    }

    // 2. Main Master body: bounded 64 KiB streaming for exact `body_frames`.
    let mut written_body = 0usize;
    if preloaded_body_frames > 0 {
        write_body_chunk(
            &io_buf[..preloaded_body_frames * frame_bytes],
            &mut body_f32,
            writer,
        )?;
        written_body += preloaded_body_frames;
    }
    while written_body < body_frames {
        let rem = body_frames - written_body;
        match pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                write_body_chunk(&io_buf[..got * frame_bytes], &mut body_f32, writer)?;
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

    // 3. Optional right crossfade (master -> incoming donor dub).
    if zone.right_cf_frames > 0 {
        let want_samples = zone.right_cf_frames * channels;
        let _ = pipe.read_frames_f32(&mut master_edge_f32, zone.right_cf_frames, &mut io_buf);
        if master_edge_f32.len() < want_samples {
            master_edge_f32.resize(want_samples, 0.0_f32);
        }
        if need_dsp {
            apply_gain_and_soft_knee_limiter(&mut master_edge_f32[..want_samples], gain_lin);
        }
        if let Some(right_idx) = zone.right_seg_idx {
            let right_seg = &seg_frames[right_idx];
            let src_start = right_seg.donor_start + (zone.gap_end_frame - right_seg.m_start);
            reader.read_frames_into(src_start, zone.right_cf_frames, &mut dub_edge_f32)?;
        } else {
            dub_edge_f32.resize(want_samples, 0.0_f32);
            dub_edge_f32.fill(0.0_f32);
        }
        // Equal-power (`cos`/`sin`) crossfade: outgoing master tail -> incoming donor dub.
        for k in 0..zone.right_cf_frames {
            let t = (k as f32 + 0.5) / zone.right_cf_frames as f32;
            let angle = t * std::f32::consts::FRAC_PI_2;
            let g_out = angle.cos();
            let g_in = angle.sin();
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
        kind = zone.interval_kind(),
        interval = format!(
            "{}..{}",
            crate::report::format_timestamp_ms(start_gap_s),
            crate::report::format_timestamp_ms(end_gap_s)
        ),
        duration_s = format!("{:.3}", filled_s),
        gain_db = format!("{:+.2}", zone.gain_db),
        left_xfade_ms = format!("{:.1}", zone.left_cf_frames as f64 / sr * 1000.0),
        right_xfade_ms = format!("{:.1}", zone.right_cf_frames as f64 / sr * 1000.0),
        reason = zone.reason,
        "filling unmapped master footage with original master audio"
    );
    Ok(Some(filled_s))
}

/// Rule 3b: stream original Master audio for a post-EOF tail (`>= 2.0 s`) where
/// the donor audio physically ended before the end of the master timeline.
/// Applies a gentle 10–30 ms Hann fade-in at `start_frame` and streams the rest in
/// 64 KiB `s16le` chunks. Returns `Ok(None)` without writing bytes on `< 2.0 s`
/// or FFmpeg error (falling back cleanly to silence).
#[allow(clippy::too_many_arguments)]
fn try_stream_post_eof_master_tail<S: PcmBlockSink>(
    source: &MasterRecapSource,
    start_frame: i64,
    end_frame: i64,
    sample_rate: u32,
    channels: usize,
    cfg: &SpliceConfig,
    writer: &mut S,
    track_id: u32,
) -> Result<Option<f64>> {
    try_stream_post_eof_master_tail_with_threads(
        source,
        start_frame,
        end_frame,
        sample_rate,
        channels,
        cfg,
        writer,
        track_id,
        Some(2),
    )
}

#[allow(clippy::too_many_arguments)]
fn try_stream_post_eof_master_tail_with_threads<S: PcmBlockSink>(
    source: &MasterRecapSource,
    start_frame: i64,
    end_frame: i64,
    sample_rate: u32,
    channels: usize,
    cfg: &SpliceConfig,
    writer: &mut S,
    track_id: u32,
    decode_threads: Option<u32>,
) -> Result<Option<f64>> {
    let sr = f64::from(sample_rate.max(1));
    let total_frames = (end_frame - start_frame).max(0) as usize;
    let duration_s = total_frames as f64 / sr;
    if !cfg.fill_extended_scenes
        || duration_s < MASTER_FILL_MIN_GAP_S
        || total_frames == 0
    {
        return Ok(None);
    }

    let start_s = start_frame as f64 / sr;
    let mut pipe = match MasterRecapPipe::spawn_with_options(
        &source.master_file,
        source.master_anchor_track,
        start_s,
        duration_s,
        sample_rate,
        channels as u16,
        decode_threads,
        source.master_channels,
    ) {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                error = %e,
                "failed to spawn master post-EOF tail pipe — falling back to silence"
            );
            return Ok(None);
        }
    };

    let frame_bytes = pipe.frame_bytes();
    let mut io_buf = vec![0u8; MASTER_RECAP_PIPE_BUF_BYTES];
    let fade_frames = ((master_fill_xfade_s(cfg) * sr).round().max(1.0) as usize)
        .min(total_frames / 4);

    let mut fade_f32: Vec<f32> = Vec::new();
    let mut preloaded_body_frames = 0usize;
    if fade_frames > 0 {
        match pipe.read_frames_f32(&mut fade_f32, fade_frames, &mut io_buf) {
            Ok(0) => {
                let _ = pipe.close();
                return Ok(None);
            }
            Ok(_) => {}
            Err(e) => {
                let _ = pipe.close();
                tracing::warn!(
                    track = track_id,
                    error = %e,
                    "master post-EOF tail pipe read error — falling back to silence"
                );
                return Ok(None);
            }
        }
    } else {
        match pipe.read_frames_s16le(&mut io_buf, total_frames) {
            Ok(0) => {
                let _ = pipe.close();
                return Ok(None);
            }
            Ok(n) => preloaded_body_frames = n,
            Err(e) => {
                let _ = pipe.close();
                tracing::warn!(
                    track = track_id,
                    error = %e,
                    "master post-EOF tail pipe read error — falling back to silence"
                );
                return Ok(None);
            }
        }
    }

    let mut written = 0usize;
    if fade_frames > 0 {
        let want_samples = fade_frames * channels;
        if fade_f32.len() < want_samples {
            fade_f32.resize(want_samples, 0.0_f32);
        }
        // Equal-power quarter-sine fade-in (`sin(t * pi/2)`) entering post-EOF master tail.
        for k in 0..fade_frames {
            let t = (k as f32 + 0.5) / fade_frames as f32;
            let g_in = (t * std::f32::consts::FRAC_PI_2).sin();
            let base = k * channels;
            for c in 0..channels {
                fade_f32[base + c] *= g_in;
            }
        }
        writer.write_samples(&fade_f32[..want_samples])?;
        written += fade_frames;
    } else if preloaded_body_frames > 0 {
        writer.write_raw_s16le_bytes(&io_buf[..preloaded_body_frames * frame_bytes])?;
        written += preloaded_body_frames;
    }

    while written < total_frames {
        let rem = total_frames - written;
        match pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                writer.write_raw_s16le_bytes(&io_buf[..got * frame_bytes])?;
                written += got;
            }
            Err(_) => break,
        }
    }
    if written < total_frames {
        writer.write_silence_frames(total_frames - written)?;
    }
    let _ = pipe.close();

    let filled_s = written as f64 / sr;
    tracing::info!(
        track = track_id,
        start_s = format!("{:.3}", start_s),
        end_s = format!("{:.3}", end_frame as f64 / sr),
        duration_s = format!("{:.3}", filled_s),
        reason = "donor_post_eof",
        "filling unmapped master footage with original master audio"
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
    let mut recap_pipe = match MasterRecapPipe::spawn_with_options(
        &source.master_file,
        source.master_anchor_track,
        start_s,
        duration_s,
        donor_pipe.sample_rate(),
        channels as u16,
        Some(2),
        source.master_channels,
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

    let gain_lin = 10.0_f32.powf(zone.gain_db / 20.0);
    let need_dsp = zone.gain_db.abs() >= 0.05
        || (channels == 2 && source.master_channels.is_some_and(|mc| mc >= 6));
    let mut body_f32: Vec<f32> = Vec::new();
    let write_body_chunk = |raw_bytes: &[u8],
                            body_f32: &mut Vec<f32>,
                            writer: &mut S|
     -> Result<()> {
        if need_dsp {
            const INV_I16: f32 = 1.0 / 32_768.0;
            body_f32.clear();
            body_f32.reserve(raw_bytes.len() / 2);
            for c in raw_bytes.chunks_exact(2) {
                body_f32.push(i16::from_le_bytes([c[0], c[1]]) as f32 * INV_I16);
            }
            apply_gain_and_soft_knee_limiter(body_f32, gain_lin);
            writer.write_samples(body_f32)?;
        } else {
            writer.write_raw_s16le_bytes(raw_bytes)?;
        }
        Ok(())
    };

    // 1. Main recap body: bounded 64 KiB streaming for exact `body_frames`.
    let mut written_body = 0usize;
    if preloaded_body_frames > 0 {
        write_body_chunk(
            &io_buf[..preloaded_body_frames * recap_frame_bytes],
            &mut body_f32,
            writer,
        )?;
        written_body += preloaded_body_frames;
    }
    while written_body < body_frames {
        let rem = body_frames - written_body;
        match recap_pipe.read_frames_s16le(&mut io_buf, rem) {
            Ok(0) => break,
            Ok(got) => {
                write_body_chunk(&io_buf[..got * recap_frame_bytes], &mut body_f32, writer)?;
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
        if need_dsp {
            apply_gain_and_soft_knee_limiter(&mut master_edge_f32[..want_samples], gain_lin);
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

        // Equal-power (`cos`/`sin`) crossfade: outgoing master tail -> incoming donor dub.
        for k in 0..zone.right_cf_frames {
            let t = (k as f32 + 0.5) / zone.right_cf_frames as f32;
            let angle = t * std::f32::consts::FRAC_PI_2;
            let g_out = angle.cos();
            let g_in = angle.sin();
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
        kind = zone.interval_kind(),
        interval = format!(
            "{}..{}",
            crate::report::format_timestamp_ms(start_gap_s),
            crate::report::format_timestamp_ms(end_gap_s)
        ),
        duration_s = format!("{:.3}", filled_s),
        gain_db = format!("{:+.2}", zone.gain_db),
        xfade_ms = format!("{:.1}", zone.right_cf_frames as f64 / sr * 1000.0),
        reason = zone.reason,
        "filling unmapped master footage with original master audio"
    );
    Ok(Some(filled_s))
}

/// Render a single-segment (`Segments == 1`) dub timeline sequentially from
/// [`DonorDubPipe`] directly into any [`PcmBlockSink`] (`PipeAudioEncoder`,
/// `PipeFusedMuxEncoder`, or `WavStreamWriter`) with `O(1)` RAM (`64 KiB` chunk
/// buffer) and bit-exact sample parity against [`render_and_fill_streaming_to_sink_with_fades`].
#[allow(clippy::too_many_arguments)]
fn render_single_segment_from_donor_pipe<S: PcmBlockSink>(
    pipe: &mut DonorDubPipe,
    mut writer: S,
    seg: AdjSegment,
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    donor_intro_end_master_s: Option<f32>,
    xfade_s: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Result<(f64, Vec<MasterFilledInterval>)> {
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
        return Ok((0.0, Vec::new()));
    };

    let segments_slice = [seg];
    let seg_frames_slice = [sf];
    let recap_zone = detect_opening_master_fill_zone(
        &segments_slice,
        &seg_frames_slice,
        total_frames,
        valid_hi_frame,
        donor_intro_end_master_s,
        sr,
        cfg,
    );

    let mut master_cursor: i64 = 0;
    let mut master_recap_filled_s = 0.0_f64;
    let mut master_filled_intervals: Vec<MasterFilledInterval> = Vec::new();

    // 1. Optional Case A initial Master recap streaming (`off <= -2.0 s` or incompatible intro),
    //    refined by high-resolution RMS valley snapping + equal-power `>= 200 ms` crossfade.
    if let (Some(mut zone), Some(source)) = (recap_zone, cfg.master_recap_source.as_ref()) {
        if zone.zone_start_frame() == 0 {
            let _ = refine_opening_zone_with_donor_pipe(
                &mut zone,
                source,
                pipe,
                &mut donor_cursor_frame,
                &sf,
                total_frames,
                valid_hi_frame,
                sr,
                cfg,
                track_id,
            );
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
                master_filled_intervals.push(zone.to_filled_interval(sr, filled_s));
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

            // Rule 3b (post-EOF tail): if donor ended >= 2.0 s before `eff_hi`,
            // fill the unmapped post-EOF tail from original master audio; shorter
            // tails (< 2.0 s) stay silent.
            if rem_body > 0 {
                let mut filled_tail = false;
                if let Some(ref source) = cfg.master_recap_source {
                    if let Some(filled_s) = try_stream_post_eof_master_tail(
                        source,
                        master_cursor,
                        master_cursor + rem_body as i64,
                        pipe.sample_rate(),
                        channels,
                        cfg,
                        &mut writer,
                        track_id,
                    )? {
                        let tail_start = master_cursor;
                        let tail_end = master_cursor + rem_body as i64;
                        master_recap_filled_s += filled_s;
                        master_filled_intervals.push(MasterFilledInterval {
                            kind: "tail".to_string(),
                            start_s: tail_start as f64 / sr,
                            end_s: tail_end as f64 / sr,
                            duration_s: filled_s,
                            gain_db: None,
                            left_xfade_ms: None,
                            right_xfade_ms: None,
                        });
                        master_cursor = tail_end;
                        filled_tail = true;
                    }
                }
                if !filled_tail {
                    writer.write_silence_frames(rem_body)?;
                    master_cursor += rem_body as i64;
                }
            }
        }
    }

    // 3. Tail-out digital silence (when `keep_tail == false` or segment ended early).
    if master_cursor < total_i64 {
        writer.write_silence_frames((total_i64 - master_cursor) as usize)?;
    }

    writer.finalize()?;
    Ok((master_recap_filled_s, master_filled_intervals))
}

/// Preflight streaming feasibility & dynamic RAM window plan for multi-segment
/// episodes (`map.segments.len() > 1`) in `[6/7]`.
#[derive(Debug, Clone)]
pub struct MultiSegmentStreamPlan {
    /// `true` when all donor accesses can be served monotonically from
    /// [`WindowedDonorPipe`] within the `16 MiB` RAM ceiling (`MAX_DONOR_WINDOW_BYTES`).
    /// `false` only when genuine backward scene reordering (e.g. Director's Cut) or
    /// extreme `--gap-fill-margin-s` exceeds `16 MiB` of lookback, triggering the
    /// safe `.mka -> .wav` disk fallback.
    pub can_stream: bool,
    /// Dynamically sized ring buffer in bytes for `WindowedDonorPipe`
    /// (`[MIN_DONOR_WINDOW_BYTES ..= MAX_DONOR_WINDOW_BYTES]`, typically ~2–8 MiB).
    pub window_bytes: usize,
    /// Maximum predicted donor lookback in bytes across segments/boundaries.
    pub max_lookback_bytes: usize,
    /// Whether any boundary has a wide search span (`> 16 MiB` of raw PCM, e.g.
    /// 5.1 with default `--snap-radius-s 30` on a commercial cut) that will use a
    /// lazy `512 KiB` sequential scout pipe for JIT `LocalEnergyPrefix` evaluation
    /// so main + scout RAM stays strictly `<= 16 MiB`.
    pub uses_lazy_scout: bool,
    /// Human-readable reason when `can_stream == false`.
    pub fallback_reason: Option<String>,
}

/// Ring buffer budget (`512 KiB`) for the lazy analysis-only scout pipe used when
/// an individual boundary's `LocalEnergyPrefix` / VAD search span exceeds the
/// format-proportional `main_pipe` ring budget (`reseek_donor_window_cap_bytes`).
const SCOUT_PIPE_WINDOW_BYTES: usize = 512 * 1024;
/// Ceiling for `main_pipe` when `uses_lazy_scout` is true, keeping `main + scout`
/// ring buffers strictly `<= MAX_RESEEK_DONOR_WINDOW_BYTES` (`7.5 MiB + 0.5 MiB = 8.0 MiB`).
const MAX_MAIN_WINDOW_WITH_SCOUT_BYTES: usize =
    MAX_RESEEK_DONOR_WINDOW_BYTES - SCOUT_PIPE_WINDOW_BYTES;

/// Plan the lean (`<= 8 MiB`) format-proportional re-seekable streaming window for
/// a multi-segment `OffsetMap`.
///
/// Scales the `main_pipe` ring ceiling proportionally to decoded frame size (targeting
/// `13.0 s`, e.g. `~7.14 MiB` for 5.1 `s16le` @ 48 kHz and `~2.38 MiB` for stereo
/// `s16le`, hard-capped at `8.0 MiB` total including any optional `512 KiB` scout),
/// so common boundary search windows are served directly by `main_pipe`
/// (`fits_in_main == true`) without spawning `LazyScoutPipe` and with ZERO `.wav` fallback.
pub fn assess_multi_segment_streaming(
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    sample_rate: u32,
    channels: u16,
    pcm_format: DubPcmFormat,
    cfg: &SpliceConfig,
) -> MultiSegmentStreamPlan {
    let frame_bytes = (channels as usize).max(1) * pcm_format.bytes_per_sample();
    let sr = f64::from(sample_rate.max(1));
    let bytes_per_sec = sr * frame_bytes as f64;
    let radius = f64::from(cfg.snap_radius_s);
    let xfade_s = crossfade_s(cfg);
    let margin_s = if cfg.smooth_gaps {
        f64::from(cfg.gap_fill_margin_s.max(0.0))
    } else {
        0.0
    };
    let silence_min_s = f64::from(cfg.silence_min_ms) / 1000.0;

    let orig_segs = build_segments(map);
    if orig_segs.len() < 2 {
        return MultiSegmentStreamPlan {
            can_stream: true,
            window_bytes: MIN_DONOR_WINDOW_BYTES,
            max_lookback_bytes: 0,
            uses_lazy_scout: false,
            fallback_reason: None,
        };
    }

    let master_decisions = master_snap_per_boundary(map, master_silences, radius);

    let has_neg_delta = orig_segs
        .windows(2)
        .any(|w| w[1].donor_offset_s - w[0].donor_offset_s < -1e-6);
    let gap_fill_bytes = if has_neg_delta && margin_s > 0.0 {
        ((2.0 * margin_s + 0.45) * bytes_per_sec).ceil() as usize
    } else {
        0
    };

    let simulate_lookback_s = |use_worst_case_snap: bool| -> f64 {
        let mut sim_segs = orig_segs.clone();
        let mut max_backward_s = 0.0_f64;

        for i in 0..sim_segs.len() - 1 {
            let off_a = orig_segs[i].donor_offset_s;
            let off_b = orig_segs[i + 1].donor_offset_s;
            let delta = off_b - off_a;
            let gap = if delta < 0.0 { -delta } else { 0.0 };
            let snap = if let Some(ms) = master_decisions.get(i).and_then(|x| x.as_ref()) {
                ms.snap_master_s
            } else if use_worst_case_snap {
                let (lo, _) = snap_search_bounds(map, i, radius);
                lo.min(orig_segs[i].master_end_s)
            } else {
                orig_segs[i].master_end_s
            };
            let (left_ov, right_ov) = if gap <= 0.0 {
                let eff = (clamp_crossfade_ms(cfg).max(ADAPTIVE_MIN_CROSSFADE_MS) as f64) * 0.001;
                (eff * 0.5, eff * 0.5)
            } else {
                (0.0, 0.0)
            };
            let half = gap * 0.5;
            let new_end = (snap - half + right_ov).max(sim_segs[i].master_start_s);
            let new_start = (snap + half - left_ov).min(sim_segs[i + 1].master_end_s);
            if gap > 0.0 {
                sim_segs[i].master_end_s = new_end.min(new_start);
                sim_segs[i + 1].master_start_s = new_start.max(new_end);
            } else {
                sim_segs[i].master_end_s = new_end;
                sim_segs[i + 1].master_start_s = new_start;
            }
        }

        let mut max_donor_end_s = f64::NEG_INFINITY;
        for seg in &sim_segs {
            if seg.master_end_s <= seg.master_start_s {
                continue;
            }
            let d_start = (seg.master_start_s + seg.donor_offset_s).max(0.0);
            let d_end = (seg.master_end_s + seg.donor_offset_s).max(0.0);
            if max_donor_end_s.is_finite() && d_start < max_donor_end_s {
                max_backward_s = max_backward_s.max(max_donor_end_s - d_start);
            }
            max_donor_end_s = max_donor_end_s.max(d_end);
        }
        max_backward_s
    };

    let max_back_s = simulate_lookback_s(false).max(simulate_lookback_s(true));
    let back_headroom_s = if has_neg_delta { margin_s + 0.35 } else { 0.35 };
    let lookback_bytes = if max_back_s > 0.0 {
        ((max_back_s + back_headroom_s) * bytes_per_sec).ceil() as usize
    } else {
        0
    };
    let max_lookback_bytes = lookback_bytes.max(gap_fill_bytes);

    let base_render_bytes = ((0.90 + 2.0 * margin_s) * bytes_per_sec).ceil() as usize;
    let mut desired_bytes = base_render_bytes
        .max(lookback_bytes)
        .max(MIN_DONOR_WINDOW_BYTES);
    let format_cap = reseek_donor_window_cap_bytes(sample_rate, channels, pcm_format);
    let scout_main_cap = format_cap.min(MAX_MAIN_WINDOW_WITH_SCOUT_BYTES);
    let mut uses_lazy_scout = false;
    let pad = silence_min_s + 0.04;
    let half_cf = xfade_s.max(POS_MIN_SEAM_WINDOW_S) * 0.5;

    for i in 0..orig_segs.len() - 1 {
        let off_a = orig_segs[i].donor_offset_s;
        let off_b = orig_segs[i + 1].donor_offset_s;
        let delta = off_b - off_a;
        let (guard_lo, guard_hi) = snap_search_bounds(map, i, radius);

        let search_span_s = if delta > 1e-6 {
            let (pos_lo, pos_hi) = positive_delta_guard_bounds(map, i, radius);
            let mut scan_lo = pos_lo.max(OPENING_SILENCE_EPS_S).max(-off_a);
            let mut scan_hi = pos_hi;
            if scan_lo > scan_hi {
                let c = orig_segs[i].master_end_s.max(OPENING_SILENCE_EPS_S);
                scan_lo = c;
                scan_hi = c;
            }
            if let Some(ms) = master_decisions.get(i).and_then(|x| x.as_ref()) {
                scan_lo = scan_lo.min(ms.snap_master_s);
                scan_hi = scan_hi.max(ms.snap_master_s);
            }
            let trig_m = guard_lo.min(scan_lo).min(orig_segs[i].master_end_s) - half_cf - 0.12;
            let trig_d = (trig_m + off_a).max(0.0);
            let dub_hi = (scan_hi + off_b + half_cf + 0.05).max(trig_d);
            (dub_hi - trig_d) + 0.30
        } else if delta < -0.15
            && map.is_seam_locked(i)
            && map.dual_edge_seam(i).is_some()
        {
            let (t_in, _) = map.dual_edge_seam(i).unwrap();
            let abs_delta = -delta;
            let dual_center = f64::from(t_in) + 0.5 * abs_delta;
            let mid_off = (off_a + off_b) * 0.5;
            let mut min_d_s = (dual_center - DUAL_EDGE_MICRO_SNAP_RADIUS_S) + mid_off - 0.08;
            let mut max_d_s = (dual_center + DUAL_EDGE_MICRO_SNAP_RADIUS_S) + mid_off + 0.08;
            if let Some(m) = master_decisions.get(i).and_then(|x| x.as_ref()) {
                let d_snap = m.snap_master_s + mid_off;
                min_d_s = min_d_s.min(d_snap - 0.08);
                max_d_s = max_d_s.max(d_snap + 0.08);
            }
            (max_d_s.max(0.0) - min_d_s.max(0.0)) + 0.30
        } else if delta < -1e-6 && master_decisions.get(i).and_then(|x| x.as_ref()).is_none() {
            let gap = -delta;
            let dub_lo = (guard_lo + off_b - pad - 0.05).max(0.0);
            let trig_aff = (guard_lo.min(orig_segs[i].master_end_s)
                - gap * 0.5
                - margin_s
                - xfade_s.max(0.05)
                - 0.12
                + off_a)
                .max(0.0);
            let lo_d = dub_lo.min(trig_aff);
            let dub_hi = (guard_hi + off_a + pad + 0.05).max(lo_d);
            (dub_hi - lo_d) + 0.30
        } else {
            0.0
        };

        if search_span_s > 0.0 {
            let search_bytes = (search_span_s * bytes_per_sec).ceil() as usize;
            if search_bytes <= format_cap {
                desired_bytes = desired_bytes.max(search_bytes);
            } else {
                uses_lazy_scout = true;
            }
        }
    }

    let main_cap = if uses_lazy_scout {
        scout_main_cap
    } else {
        format_cap
    };

    let window_bytes = desired_bytes.clamp(MIN_DONOR_WINDOW_BYTES, main_cap);
    MultiSegmentStreamPlan {
        can_stream: true,
        window_bytes,
        max_lookback_bytes,
        uses_lazy_scout,
        fallback_reason: None,
    }
}

/// Tiny pinned raw PCM snapshot (`<= 165 ms`, ~95–190 KiB) of an outgoing segment's
/// tail across a positive-delta cut so `WindowedDonorPipe` can immediately fast-skip
/// over multi-minute commercial breaks while preserving bit-exact raw passthrough and
/// overlap-add crossfade for the outgoing segment.
struct PinnedDonorSlice {
    seg_idx: usize,
    start_frame: u64,
    frame_count: usize,
    requested_end_frame: u64,
    hit_eof: bool,
    sample_rate: u32,
    channels: usize,
    pcm_format: DubPcmFormat,
    raw_bytes: Vec<u8>,
}

impl PinnedDonorSlice {
    fn covers_range(&self, start_frame: i64, frame_count: usize) -> bool {
        if frame_count == 0 {
            return true;
        }
        let req_end = start_frame.saturating_add(frame_count as i64);
        if req_end <= 0 {
            return true;
        }
        let lo = start_frame.max(0) as u64;
        let hi = req_end as u64;
        if lo < self.start_frame {
            return false;
        }
        hi <= self.requested_end_frame || self.hit_eof
    }

    fn copy_raw_to<S: PcmBlockSink>(
        &self,
        start_frame: u64,
        frame_count: usize,
        writer: &mut S,
    ) -> Result<usize> {
        let avail_end = self.start_frame + self.frame_count as u64;
        if start_frame < self.start_frame || start_frame >= avail_end {
            return Ok(0);
        }
        let count = frame_count.min((avail_end - start_frame) as usize);
        let frame_bytes = self.channels * self.pcm_format.bytes_per_sample();
        let rel = (start_frame - self.start_frame) as usize;
        let bytes = &self.raw_bytes[rel * frame_bytes..(rel + count) * frame_bytes];
        match self.pcm_format {
            DubPcmFormat::S16Le => writer.write_raw_s16le_bytes(bytes)?,
            DubPcmFormat::F32Le => writer.write_raw_le_f32_bytes(bytes)?,
        }
        Ok(count)
    }

    fn read_frames_into_f32(
        &self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) {
        let channels = self.channels;
        let total_samples = frame_count * channels;
        if dst.len() != total_samples {
            dst.resize(total_samples, 0.0_f32);
        }
        if frame_count == 0 {
            return;
        }
        let req_end = start_frame.saturating_add(frame_count as i64);
        let avail_lo = start_frame.max(self.start_frame as i64);
        let avail_hi = req_end.min((self.start_frame + self.frame_count as u64) as i64);
        if avail_hi <= avail_lo {
            dst.fill(0.0_f32);
            return;
        }
        let dst_frame_off = (avail_lo - start_frame) as usize;
        let read_frames = (avail_hi - avail_lo) as usize;
        let lead = dst_frame_off * channels;
        let body_end = (dst_frame_off + read_frames) * channels;
        if lead > 0 {
            dst[..lead].fill(0.0_f32);
        }
        if body_end < total_samples {
            dst[body_end..].fill(0.0_f32);
        }
        let frame_bytes = channels * self.pcm_format.bytes_per_sample();
        let src_rel = (avail_lo as u64 - self.start_frame) as usize;
        let raw = &self.raw_bytes[src_rel * frame_bytes..(src_rel + read_frames) * frame_bytes];
        let target = &mut dst[lead..body_end];
        match self.pcm_format {
            DubPcmFormat::S16Le => {
                for (slot, b) in target.iter_mut().zip(raw.chunks_exact(2)) {
                    *slot = i16::from_le_bytes([b[0], b[1]]) as f32 * S16_TO_F32_SCALE;
                }
            }
            DubPcmFormat::F32Le => {
                for (slot, b) in target.iter_mut().zip(raw.chunks_exact(4)) {
                    *slot = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
    }
}

impl PcmFrameSource for PinnedDonorSlice {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn known_total_frames(&self) -> Option<u64> {
        if self.hit_eof {
            Some(self.start_frame + self.frame_count as u64)
        } else {
            None
        }
    }

    fn read_frames_into(
        &mut self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        self.read_frames_into_f32(start_frame, frame_count, dst);
        Ok(())
    }
}

/// Composite frame source backed by `main_pipe` plus any tiny active `pinned_tails`
/// from outgoing segments across a commercial cut.
struct CompositeDonorSource<'a> {
    main_pipe: &'a mut WindowedDonorPipe,
    pinned_tails: &'a [PinnedDonorSlice],
}

impl PcmFrameSource for CompositeDonorSource<'_> {
    fn sample_rate(&self) -> u32 {
        self.main_pipe.sample_rate()
    }

    fn channels(&self) -> usize {
        self.main_pipe.channels()
    }

    fn known_total_frames(&self) -> Option<u64> {
        self.main_pipe.eof_total_frames()
    }

    fn read_frames_into(
        &mut self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        for pin in self.pinned_tails {
            if pin.covers_range(start_frame, frame_count) {
                pin.read_frames_into_f32(start_frame, frame_count, dst);
                return Ok(());
            }
        }
        self.main_pipe.read_frames_into(start_frame, frame_count, dst)
    }
}

/// Sequential-only wrapper over a `WindowedDonorPipe` (used by the lazy scout pipe)
/// that discards already-scanned frames as `LocalEnergyPrefix` / VAD advances.
struct SequentialScoutSource<'a>(&'a mut WindowedDonorPipe);

impl PcmFrameSource for SequentialScoutSource<'_> {
    fn sample_rate(&self) -> u32 {
        self.0.sample_rate()
    }

    fn channels(&self) -> usize {
        self.0.channels()
    }

    fn known_total_frames(&self) -> Option<u64> {
        self.0.eof_total_frames()
    }

    fn read_frames_into(
        &mut self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        self.0.read_frames_into(start_frame, frame_count, dst)
    }

    fn hint_sequential_consume_before(&mut self, frame: u64) {
        self.0.set_min_retain_frame(frame);
    }
}

/// Lazily-spawned, **analysis-only** secondary [`WindowedDonorPipe`] (`512 KiB` ring buffer)
/// created ONLY when an individual boundary's `LocalEnergyPrefix` / RMS / VAD search span
/// exceeds `main_pipe`'s ring capacity (`fits_in_main == false`) or during Master-fill
/// valley/RMS refinement. Zero samples read from `LazyScoutPipe` ever enter the final
/// rendered audio stream (which reads exclusively from `main_pipe` and `pinned_tails`).
///
/// Seek & alignment policy (documented tolerance):
/// - **First open** (`acquire_at(min_frame)`): opens FFmpeg directly at `min_frame` via
///   [`WindowedDonorPipe::spawn_scout_at_frame`] (never a throwaway `t = 0` decode).
/// - **Without FPS stretch** (`audio_filter.is_none()`): sample-exact hybrid `-ss` seek
///   (`0.5 s` preroll + `pts_offset` correction).
/// - **With FPS stretch** (`audio_filter.is_some()`): analysis-only hybrid `-ss` seek mapping
///   `donor_orig_s = stretched_s / effective_ratio` minus `3.0 s` preroll (`+ 1.0 s` hybrid
///   Matroska cluster margin), achieving `<= ~0.05 ms` alignment for `PureResample`
///   (`asetrate`/`aresample`) and `<= ~10 ms` for `KeepPitch` (`atempo`) across
///   EAC3/AC3/AAC/Opus — well within the `5 ms` energy-bin / `15 ms` valley / `20 ms` VAD
///   analysis cadence, without ever relaxing `main_pipe`'s sample-exact rendering.
/// - **Short forward advances** (`<= SCOUT_FORWARD_RESEEK_JUMP_S`, `8.0 s`): keep the open
///   FFmpeg pipe and discard sequentially instead of respawning.
/// - **Retroactive seeks or large forward jumps (`> 8.0 s`)**: direct `-ss` re-seek near the
///   new target (never rewinding to `t = 0`).
struct LazyScoutPipe {
    source_path: PathBuf,
    stream_index: u32,
    sample_rate: u32,
    channels: u16,
    pcm_format: DubPcmFormat,
    audio_filter: Option<String>,
    fps_seek_spec: Option<ScoutFpsSeekSpec>,
    decode_threads: Option<u32>,
    cached_pts_offset: Option<i64>,
    pipe: Option<WindowedDonorPipe>,
}

impl LazyScoutPipe {
    fn acquire_at(&mut self, min_frame: u64) -> Result<&mut WindowedDonorPipe> {
        if self.pipe.is_none() {
            let spec = DonorPipeSpec {
                source_path: self.source_path.clone(),
                stream_index: self.stream_index,
                sample_rate: self.sample_rate,
                channels: self.channels,
                pcm_format: self.pcm_format,
                audio_filter: self.audio_filter.clone(),
                threads: self.decode_threads,
            };
            let win = WindowedDonorPipe::spawn_scout_at_frame(
                &spec,
                SCOUT_PIPE_WINDOW_BYTES,
                min_frame,
                self.cached_pts_offset,
                self.fps_seek_spec,
            )?;
            self.cached_pts_offset = win.cached_pts_offset_frames().or(self.cached_pts_offset);
            self.pipe = Some(win);
            return Ok(self.pipe.as_mut().unwrap());
        }
        let pipe = self.pipe.as_mut().unwrap();
        if min_frame < pipe.buffered_start_frame() || pipe.should_forward_reseek(min_frame) {
            pipe.reseek_to(min_frame)?;
            self.cached_pts_offset = pipe.cached_pts_offset_frames().or(self.cached_pts_offset);
        }
        Ok(pipe)
    }

    #[cfg(test)]
    fn is_spawned(&self) -> bool {
        self.pipe.is_some()
    }

    fn close(mut self) {
        if let Some(p) = self.pipe.take() {
            let _ = p.close(true);
        }
    }
}

/// Multi-segment Just-In-Time (JIT) boundary resolver & streaming render state.
struct MultiSegStreamState<'a> {
    map: &'a OffsetMap,
    master_silences: &'a [SilenceInterval],
    master_decisions: Vec<Option<MasterSnap>>,
    master_reader: Option<&'a mut WavStreamReader>,
    cfg: &'a SpliceConfig,
    track_id: u32,
    sr: f64,
    channels: usize,
    total_frames: usize,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    xfade_s: f64,
    xfade_n: usize,
    radius: f64,
    silence_min_s: f64,
    adaptive_s: f64,
    probe_s: f64,
    silence_sq: f64,
    speech_sq: f64,
    silence_lin: f64,
    speech_lin: f64,

    orig_segments: Vec<AdjSegment>,
    segments: Vec<AdjSegment>,
    strategies: Vec<Option<SpliceStrategy>>,
    boundary_fades: Vec<Option<BoundaryFade>>,
    boundary_finalized: Vec<bool>,
    gap_desc_checked: Vec<bool>,
    seg_frames: Vec<Option<SegFrames>>,
    gap_descs: Vec<GapDescriptor>,
    recap_zones: Vec<MasterRecapZone>,
    boundary_master_fill_checked: Vec<bool>,
    skip_smooth_boundaries: Vec<usize>,
    pinned_tails: Vec<PinnedDonorSlice>,

    main_pipe: &'a mut WindowedDonorPipe,
    scout_pipe: LazyScoutPipe,
}

impl<'a> MultiSegStreamState<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        map: &'a OffsetMap,
        master_silences: &'a [SilenceInterval],
        master_decisions: Vec<Option<MasterSnap>>,
        master_reader: Option<&'a mut WavStreamReader>,
        cfg: &'a SpliceConfig,
        track_id: u32,
        xfade_s: f64,
        main_pipe: &'a mut WindowedDonorPipe,
        scout_pipe: LazyScoutPipe,
    ) -> Result<Self> {
        let sr = main_pipe.sample_rate() as f64;
        let channels = main_pipe.channels();
        let total_frames = (map.master_duration_s as f64 * sr).round().max(0.0) as usize;
        let xfade_n = (xfade_s * sr).round() as usize;
        let valid_lo_frame = (map.valid_master_start_s as f64 * sr).round() as i64;
        let valid_hi_frame = if cfg.keep_tail {
            total_frames as i64
        } else {
            (map.valid_master_end_s as f64 * sr).round() as i64
        };
        let radius = cfg.snap_radius_s as f64;
        let silence_min_s = cfg.silence_min_ms as f64 / 1000.0;
        let adaptive_s = (clamp_crossfade_ms(cfg).max(ADAPTIVE_MIN_CROSSFADE_MS) as f64) * 0.001;
        let probe_s = xfade_s.max(POS_MIN_SEAM_WINDOW_S);
        let silence_sq = db_to_linear_sq(cfg.silence_db);
        let speech_sq = db_to_linear_sq(cfg.speech_db);
        let silence_lin = silence_sq.sqrt();
        let speech_lin = speech_sq.sqrt();

        let orig_segments = build_segments(map);
        let num_segs = orig_segments.len();
        let num_bounds = num_segs.saturating_sub(1);

        // Initialize Segment 0 start geometry and onset fade-in check (reads only 20 ms
        // at donor_start, matching disk `render_and_fill_streaming_to_sink_with_fades`).
        let seg0 = orig_segments[0];
        let mut m_start0 = (seg0.master_start_s * sr).round() as i64;
        let m_end0 = (seg0.master_end_s * sr).round() as i64;
        let mut donor_start0 = ((seg0.master_start_s + seg0.donor_offset_s) * sr).round() as i64;
        let mut has_neg_lead_in = false;
        if donor_start0 < 0 {
            let shift = -donor_start0;
            m_start0 = m_start0.saturating_add(shift);
            donor_start0 = 0;
            has_neg_lead_in = true;
        }
        let (fade_in_frames0, fade_in_hann0) = if m_end0 > m_start0
            && (has_neg_lead_in || donor_start0 > 0)
        {
            // Keep retention floor <= donor_start0 before probing onset.
            let probe_frames = (0.020 * sr).ceil().max(1.0) as usize;
            let onset_db = measure_window_db_frames(main_pipe, donor_start0, probe_frames)?;
            if onset_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                (xfade_n, true)
            } else {
                (0, false)
            }
        } else {
            (0, false)
        };

        let mut seg_frames = vec![None; num_segs];
        if m_end0 > m_start0 {
            seg_frames[0] = Some(SegFrames {
                m_start: m_start0,
                m_end: m_end0,
                donor_start: donor_start0,
                seg_len: (m_end0 - m_start0) as usize,
                fade_in_frames: fade_in_frames0,
                fade_out_frames: 0,
                fade_in_hann: fade_in_hann0,
                fade_out_hann: false,
            });
        }

        let mut state = Self {
            map,
            master_silences,
            master_decisions,
            master_reader,
            cfg,
            track_id,
            sr,
            channels,
            total_frames,
            valid_lo_frame,
            valid_hi_frame,
            xfade_s,
            xfade_n,
            radius,
            silence_min_s,
            adaptive_s,
            probe_s,
            silence_sq,
            speech_sq,
            silence_lin,
            speech_lin,
            segments: orig_segments.clone(),
            orig_segments,
            strategies: vec![None; num_bounds],
            boundary_fades: vec![None; num_bounds],
            boundary_finalized: vec![false; num_bounds],
            gap_desc_checked: vec![false; num_bounds],
            seg_frames,
            gap_descs: Vec::new(),
            recap_zones: Vec::new(),
            boundary_master_fill_checked: vec![false; num_bounds],
            skip_smooth_boundaries: Vec::new(),
            pinned_tails: Vec::new(),
            main_pipe,
            scout_pipe,
        };

        // Pre-resolve any leading boundaries whose strategy needs zero donor audio
        // (`delta <= 1e-6` with `master_decisions[i].is_some()` and `gap_s > 0.0`).
        state.finalize_zero_read_boundaries(0)?;

        // Detect Case A initial exclusive Master recap at t = 0 (`off <= -5.0 s`).
        state.maybe_detect_case_a_recap()?;

        Ok(state)
    }

    fn num_boundaries(&self) -> usize {
        self.strategies.len()
    }

    /// Lower bound on `segments[seg_idx].master_end_s` after boundary `seg_idx` snaps.
    fn worst_case_min_seg_end_s(&self, seg_idx: usize) -> f64 {
        if seg_idx >= self.num_boundaries() {
            return self.segments[seg_idx].master_end_s;
        }
        if self.boundary_finalized[seg_idx] {
            return self.segments[seg_idx].master_end_s;
        }
        let off_a = self.orig_segments[seg_idx].donor_offset_s;
        let off_b = self.orig_segments[seg_idx + 1].donor_offset_s;
        let delta = off_b - off_a;
        let gap = if delta < 0.0 { -delta } else { 0.0 };
        let min_snap = if let Some(strat) = self.strategies[seg_idx] {
            match strat {
                SpliceStrategy::InMasterSilence { snap_master_s, .. }
                | SpliceStrategy::InDubSilence { snap_master_s, .. } => snap_master_s,
                SpliceStrategy::AtBoundary { .. } => self.orig_segments[seg_idx].master_end_s,
            }
        } else if delta <= 1e-6 {
            if let Some(ms) = self.master_decisions[seg_idx] {
                ms.snap_master_s
            } else {
                let (lo, _) = snap_search_bounds(self.map, seg_idx, self.radius);
                lo.min(self.orig_segments[seg_idx].master_end_s)
            }
        } else {
            let (lo, _) = snap_search_bounds(self.map, seg_idx, self.radius);
            let mut m = lo.min(self.orig_segments[seg_idx].master_end_s);
            if let Some(ms) = self.master_decisions[seg_idx] {
                m = m.min(ms.snap_master_s);
            }
            m
        };
        (min_snap - gap * 0.5).max(self.segments[seg_idx].master_start_s)
    }

    fn compact_seg_frames(&self) -> Vec<SegFrames> {
        self.seg_frames.iter().filter_map(|s| *s).collect()
    }

    fn compact_index_of_seg(&self, raw_seg_idx: usize) -> Option<usize> {
        self.seg_frames.get(raw_seg_idx)?.as_ref()?;
        let compact_idx = self.seg_frames[..raw_seg_idx]
            .iter()
            .filter(|s| s.is_some())
            .count();
        Some(compact_idx)
    }

    fn maybe_detect_case_a_recap(&mut self) -> Result<()> {
        if !self.cfg.fill_recap_from_master
            || self.cfg.master_recap_source.is_none()
            || self.total_frames == 0
        {
            return Ok(());
        }
        let is_non_linear = self.map.is_non_linear()
            || is_non_linear_active_segments(&self.orig_segments, self.cfg);
        if !is_non_linear && self.orig_segments[0].master_start_s > 0.05 {
            return Ok(());
        }
        let m_onset_s = (-self.orig_segments[0].donor_offset_s).max(0.0);
        let unmapped_open_s = if is_non_linear
            && self.orig_segments[0].master_start_s >= MASTER_FILL_MIN_GAP_S
        {
            Some(self.orig_segments[0].master_start_s.max(m_onset_s))
        } else {
            None
        };
        let intro_end_s = self
            .map
            .donor_intro_end_master_s
            .map(f64::from)
            .filter(|&v| v > m_onset_s + 0.05);
        let gap_end_s = match (intro_end_s, unmapped_open_s) {
            (Some(t), Some(u)) => t.max(u),
            (Some(t), None) => t,
            (None, Some(u)) => u,
            (None, None) => m_onset_s,
        };
        if gap_end_s < MASTER_FILL_MIN_GAP_S {
            return Ok(());
        }
        let max_cf_s = master_fill_xfade_s(self.cfg).max(self.xfade_s);
        // Only if `seg[0]` after the recap could be shorter than `4 * max_cf` do we
        // need boundary 0 finalized upfront before measuring `right_avail / 4`.
        if self.worst_case_min_seg_end_s(0) < gap_end_s + 4.0 * max_cf_s + 0.05 {
            self.finalize_boundary_jit(0, 0)?;
        }
        let mut compact = self.compact_seg_frames();
        if let Some(mut z) = detect_opening_master_fill_zone(
            &self.segments,
            &compact,
            self.total_frames,
            self.valid_hi_frame,
            self.map.donor_intro_end_master_s,
            self.sr,
            self.cfg,
        ) {
            if let Some(ref source) = self.cfg.master_recap_source {
                if let Some(sf0) = compact.first().copied() {
                    let t_cand = z.gap_end_frame as f64 / self.sr;
                    let t_donor0 = ((sf0.m_start - sf0.donor_start) as f64 / self.sr).max(0.0);
                    let win_start_s = (t_cand - VALLEY_BACK_S).max(t_donor0).max(0.0);
                    let donor_win_start =
                        (sf0.donor_start + ((win_start_s * self.sr).round() as i64 - sf0.m_start))
                            .max(0) as u64;
                    if let Ok(scout) = self.scout_pipe.acquire_at(donor_win_start) {
                        let mut seq = SequentialScoutSource(scout);
                        let _ = refine_master_fill_zone_with_source(
                            &mut z,
                            source,
                            &mut seq,
                            &mut compact,
                            self.total_frames,
                            self.valid_lo_frame,
                            self.valid_hi_frame,
                            0,
                            self.sr,
                            self.cfg,
                            self.track_id,
                        );
                    }
                }
            }
            self.recap_zones.push(z);
        }
        Ok(())
    }

    /// Rule 3a: check whether finalized interior boundary `i` has an objectively
    /// proven missing scene (`Delta_master - Delta_donor >= 2.0 s`, not covered by
    /// `--gap-fill-max-ratio`) eligible for Master audio fill.
    fn maybe_detect_boundary_master_fill(&mut self, i: usize, cur_block_start: i64) -> Result<()> {
        if i >= self.num_boundaries()
            || self.boundary_master_fill_checked[i]
            || !self.boundary_finalized[i]
        {
            return Ok(());
        }
        self.boundary_master_fill_checked[i] = true;
        if !self.cfg.fill_extended_scenes
            || self.cfg.master_recap_source.is_none()
            || self.segments.len() < i + 2
        {
            return Ok(());
        }
        let seg_a = self.segments[i];
        let seg_b = self.segments[i + 1];
        let delta_s = seg_b.donor_offset_s - seg_a.donor_offset_s;
        let gap_s = (seg_b.master_start_s - seg_a.master_end_s).max(0.0);
        let max_smooth_s = max_smooth_gap_coverage_s(self.cfg);
        let is_non_linear =
            self.map.is_non_linear() || is_non_linear_active_segments(&self.segments, self.cfg);
        let allow_short_speech_extra = delta_s < -0.15
            && self.map.is_seam_locked(i)
            && self.map.dual_edge_seam_has_active_speech(i);
        let min_nl_gap_s = if allow_short_speech_extra {
            NON_LINEAR_ACTIVE_GAP_DETECT_S
        } else {
            NON_LINEAR_MIN_EXTRA_GAP_S
        };
        let qualifies_extra = if is_non_linear {
            gap_s >= min_nl_gap_s
        } else {
            -delta_s >= MASTER_FILL_MIN_GAP_S
                && gap_s >= MASTER_FILL_MIN_GAP_S
                && (max_smooth_s <= 0.0 || gap_s > max_smooth_s)
        };
        let qualifies_ambient = delta_s < -0.02 && gap_s >= AMBIENT_BRIDGE_MIN_GAP_S;
        if !qualifies_extra && !qualifies_ambient {
            return Ok(());
        }

        // Ensure `seg[i+1].m_end` cannot clip `right_avail / 4` below `base_cf.max(fade_in)`.
        let max_cf_s = master_fill_xfade_s(self.cfg).max(self.xfade_s);
        if i + 1 < self.num_boundaries()
            && !self.boundary_finalized[i + 1]
            && self.worst_case_min_seg_end_s(i + 1) < seg_b.master_start_s + 4.0 * max_cf_s + 0.05
        {
            self.finalize_boundary_jit(i + 1, cur_block_start)?;
        }

        let (Some(sf_a), Some(sf_b)) = (self.seg_frames[i], self.seg_frames[i + 1]) else {
            return Ok(());
        };
        let (Some(left_c), Some(right_c)) = (
            self.compact_index_of_seg(i),
            self.compact_index_of_seg(i + 1),
        ) else {
            return Ok(());
        };

        if let Some(mut z) = detect_boundary_master_fill_zone(
            i,
            self.segments[i],
            self.segments[i + 1],
            sf_a,
            sf_b,
            left_c,
            right_c,
            self.total_frames,
            self.valid_lo_frame,
            self.valid_hi_frame,
            self.sr,
            self.cfg,
            is_non_linear,
            allow_short_speech_extra,
        ) {
            let prev_end = self
                .recap_zones
                .iter()
                .map(|p| p.zone_end_frame())
                .max()
                .unwrap_or(0)
                .max(cur_block_start);
            if let Some(ref source) = self.cfg.master_recap_source {
                let mut compact = self.compact_seg_frames();
                let seg_lo_frame = sf_a.m_start.max(self.valid_lo_frame).max(prev_end);
                let rms_pre_lo_frame =
                    (z.gap_start_frame - (MASTER_RMS_NEIGHBOR_S * self.sr).round() as i64)
                        .max(seg_lo_frame);
                let donor_left_hint =
                    (sf_a.donor_start + (rms_pre_lo_frame - sf_a.m_start)).max(0) as u64;
                let donor_right_hint =
                    (sf_b.donor_start + (z.gap_end_frame - sf_b.m_start)).max(0) as u64;
                let min_hint = donor_left_hint.min(donor_right_hint);
                if let Ok(scout) = self.scout_pipe.acquire_at(min_hint) {
                    let mut seq = SequentialScoutSource(scout);
                    let mut one_zone = [z];
                    let _ = refine_all_master_fill_zones_sorted_by_donor(
                        &mut one_zone,
                        source,
                        &mut seq,
                        &mut compact,
                        self.total_frames,
                        self.valid_lo_frame,
                        self.valid_hi_frame,
                        self.sr,
                        self.cfg,
                        self.track_id,
                    );
                    if let Some(updated_left) = compact.get(left_c).copied() {
                        self.seg_frames[i] = Some(updated_left);
                    }
                    z = one_zone.into_iter().next().unwrap();
                }
            }
            if push_or_merge_master_fill_zone(&mut self.recap_zones, z) {
                self.skip_smooth_boundaries.push(i);
            }
        }
        Ok(())
    }

    /// Immediately finalize any chain of consecutive boundaries starting at `from_idx`
    /// that require ZERO donor reads (`delta <= 1e-6`, `master_decisions[i].is_some()`,
    /// and `gap_s > 0.0`).
    fn finalize_zero_read_boundaries(&mut self, from_idx: usize) -> Result<()> {
        for i in from_idx..self.num_boundaries() {
            if self.boundary_finalized[i] {
                continue;
            }
            if i > 0 && !self.boundary_finalized[i - 1] {
                break;
            }
            let off_a = self.orig_segments[i].donor_offset_s;
            let off_b = self.orig_segments[i + 1].donor_offset_s;
            let delta = off_b - off_a;
            if delta <= 1e-6 {
                if let Some(ms) = self.master_decisions[i] {
                    if ms.gap_s > 0.0 {
                        let strat = SpliceStrategy::InMasterSilence {
                            snap_master_s: ms.snap_master_s,
                            gap_s: ms.gap_s,
                        };
                        let bf = BoundaryFade::symmetric_sin(self.xfade_s);
                        self.strategies[i] = Some(strat);
                        self.boundary_fades[i] = Some(bf);
                        self.log_strategy(i, strat);
                        self.apply_finalized_boundary(i, strat, bf, 0)?;
                        continue;
                    }
                }
            }
            break;
        }
        Ok(())
    }

    fn log_strategy(&self, i: usize, strat: SpliceStrategy) {
        let boundary_s = self.orig_segments[i].master_end_s;
        let delta_s = self.orig_segments[i + 1].donor_offset_s - self.orig_segments[i].donor_offset_s;
        let eff_cut = match strat {
            SpliceStrategy::InMasterSilence { snap_master_s, .. }
            | SpliceStrategy::InDubSilence { snap_master_s, .. } => snap_master_s,
            SpliceStrategy::AtBoundary { .. } => boundary_s,
        };
        tracing::info!(
            track = self.track_id,
            boundary = i,
            boundary_master_s = format!("{:.3}", boundary_s),
            effective_cut_master_s = format!("{:.3}", eff_cut),
            shift_s = format!("{:+.3}", eff_cut - boundary_s),
            delta_s = format!("{:+.3}", delta_s),
            strategy = format!("{:?}", strat),
            "splice strategy (streaming JIT)"
        );
    }

    /// Earliest master frame at which Phase 1 (`strategies[i]`) must be resolved
    /// so neither rendering nor donor search frames are ever missed.
    fn strategy_trigger_m_frame(&self, i: usize) -> i64 {
        let off_a = self.orig_segments[i].donor_offset_s;
        let off_b = self.orig_segments[i + 1].donor_offset_s;
        let delta = off_b - off_a;
        let orig_b = self.orig_segments[i].master_end_s;
        let (guard_lo, _) = snap_search_bounds(self.map, i, self.radius);
        let mut min_snap = guard_lo.min(orig_b);
        if let Some(ms) = self.master_decisions[i] {
            min_snap = min_snap.min(ms.snap_master_s);
        }

        let trigger_s = if delta > 1e-6 {
            let half_cf = self.xfade_s.max(POS_MIN_SEAM_WINDOW_S) * 0.5;
            min_snap - half_cf - 0.10
        } else if delta < -1e-6 {
            if self.master_decisions[i].is_some() {
                // Zero donor reads needed.
                return i64::MIN;
            }
            let gap = -delta;
            let margin_s = if self.cfg.smooth_gaps {
                f64::from(self.cfg.gap_fill_margin_s.max(0.0))
            } else {
                0.0
            };
            let pad = self.silence_min_s + 0.04;
            let affected_m = min_snap - gap * 0.5 - margin_s - self.xfade_s.max(0.05) - 0.10;
            // Also trigger before `seg[i]` advances past the earliest donor search frame
            // (`guard_lo + off_b - pad`) so in-window resolution never misses `dub_lo`.
            let search_donor_lo = guard_lo + off_b - pad - 0.05;
            let search_m = search_donor_lo - off_a;
            affected_m.min(search_m)
        } else {
            min_snap - 0.10
        };
        (trigger_s * self.sr).floor() as i64
    }

    /// Earliest master frame at which Phase 2 (`boundary_fades[i]` + geometry
    /// finalization) must run once `strategies[i]` is already known.
    fn fade_trigger_m_frame(&self, i: usize) -> Option<i64> {
        let strat = self.strategies[i]?;
        let (snap, gap) = match strat {
            SpliceStrategy::InMasterSilence {
                snap_master_s,
                gap_s,
            }
            | SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => (snap_master_s, gap_s),
            SpliceStrategy::AtBoundary { gap_s } => (self.orig_segments[i].master_end_s, gap_s),
        };
        if gap > 0.0 {
            // Negative-delta gaps need 0 donor reads for `BoundaryFade` — finalize immediately.
            Some(i64::MIN)
        } else {
            let margin = self.adaptive_s.max(self.probe_s) + 0.015;
            Some(((snap - margin) * self.sr).floor() as i64)
        }
    }

    /// Earliest master frame at which a finalized positive-gap boundary `i` must
    /// build its exact [`GapDescriptor`] (discovering EOF if donor ends mid-gap).
    fn gap_desc_trigger_m_frame(&self, i: usize) -> Option<i64> {
        if !self.cfg.smooth_gaps
            || self.cfg.gap_fill_margin_s <= 0.0
            || !self.boundary_finalized[i]
            || self.gap_desc_checked[i]
            || self.skip_smooth_boundaries.contains(&i)
        {
            return None;
        }
        let gap_start_s = self.segments[i].master_end_s;
        let gap_end_s = self.segments[i + 1].master_start_s;
        if gap_end_s - gap_start_s <= 1.0 / self.sr {
            return None;
        }
        let margin_s = f64::from(self.cfg.gap_fill_margin_s.max(0.0));
        let seg_i_len = self.segments[i].master_end_s - self.segments[i].master_start_s;
        let margin_pre_s = margin_s.min((seg_i_len - self.xfade_s).max(0.0));
        if margin_pre_s <= 0.0 {
            return None;
        }
        let earliest_zone_start_s = gap_start_s - margin_pre_s;
        Some(((earliest_zone_start_s * self.sr).floor() as i64).saturating_sub(1))
    }

    /// Earliest master frame where ANY pending JIT action must fire.
    /// Boundaries are gated strictly in order (`i` only triggers after `i - 1`
    /// is finalized) so a zero-read master-silence boundary `i` never prematurely
    /// forces boundary `i - 1` before the cursor approaches boundary `i - 1`.
    fn next_pending_trigger_m_frame(&self) -> Option<i64> {
        let mut earliest: Option<i64> = None;
        let mut consider = |f: i64| {
            earliest = Some(match earliest {
                Some(cur) => cur.min(f),
                None => f,
            });
        };
        for i in 0..self.num_boundaries() {
            if self.strategies[i].is_none() {
                consider(self.strategy_trigger_m_frame(i));
                break;
            } else if !self.boundary_finalized[i] {
                if let Some(f) = self.fade_trigger_m_frame(i) {
                    consider(f);
                }
                break;
            } else if let Some(f) = self.gap_desc_trigger_m_frame(i) {
                consider(f);
            }
        }
        earliest
    }

    /// Resolve `strategies[i]` Just-In-Time (in-window on `main_pipe` when the search
    /// span fits inside `main_pipe`'s `<= 16 MiB` capacity, else via the lazy `512 KiB`
    /// `scout_pipe` with 0 disk `.wav`).
    fn resolve_strategy_jit(&mut self, i: usize) -> Result<()> {
        if self.strategies[i].is_some() {
            return Ok(());
        }
        let boundary = self.orig_segments[i].master_end_s;
        let off_a = self.orig_segments[i].donor_offset_s;
        let off_b = self.orig_segments[i + 1].donor_offset_s;
        let delta = off_b - off_a;
        let abs_delta = delta.abs();

        let strat = if self.map.boundary_has_independent_edges(i) {
            let m_end_a = self.orig_segments[i].master_end_s;
            let m_start_b = self.orig_segments[i + 1].master_start_s;
            let w_gap = (m_start_b - m_end_a).max(0.0);
            let snap = 0.5 * (m_end_a + m_start_b);
            let donor_discontinuous = ((m_start_b + off_b) - (m_end_a + off_a)).abs() > 0.50;
            let gap_s = if w_gap < NON_LINEAR_INDEPENDENT_MIN_EXTRA_GAP_S
                || (w_gap < NON_LINEAR_MIN_EXTRA_GAP_S
                    && (delta >= -0.35 || donor_discontinuous))
            {
                0.0
            } else {
                w_gap
            };
            SpliceStrategy::InDubSilence {
                snap_master_s: snap,
                gap_s,
            }
        } else if delta > 1e-6 {
            let (guard_lo, guard_hi) = positive_delta_guard_bounds(self.map, i, self.radius);
            let mut cand_lo = guard_lo.max(OPENING_SILENCE_EPS_S).max(-off_a);
            let mut cand_hi = guard_hi;
            if cand_lo > cand_hi {
                let c = boundary.max(OPENING_SILENCE_EPS_S);
                cand_lo = c;
                cand_hi = c;
            }
            let mut scan_lo_m = cand_lo;
            let mut scan_hi_m = cand_hi;
            if let Some(ms) = self.master_decisions[i] {
                scan_lo_m = scan_lo_m.min(ms.snap_master_s);
                scan_hi_m = scan_hi_m.max(ms.snap_master_s);
            }
            let half_cf = self.xfade_s.max(POS_MIN_SEAM_WINDOW_S) * 0.5;
            let dub_lo_s = scan_lo_m + off_a - half_cf - 0.05;
            let dub_hi_s = scan_hi_m + off_b + half_cf + 0.05;
            let bin_frames = (ENERGY_BIN_S * self.sr).round().max(1.0) as i64;
            let bin_s = bin_frames as f64 / self.sr;
            let req_lo_frame = ((dub_lo_s / bin_s).floor() as i64 * bin_frames).max(0) as u64;
            let req_hi_frame = (((dub_hi_s * self.sr).ceil() as i64) + bin_frames).max(0) as u64;

            let main_floor = self
                .main_pipe
                .buffered_start_frame()
                .max(self.main_pipe.min_retain_frame());
            let fits_in_main = req_lo_frame >= main_floor
                && req_hi_frame.saturating_sub(self.main_pipe.min_retain_frame())
                    <= self.main_pipe.capacity_frames() as u64;

            if fits_in_main {
                select_positive_delta_strategy(
                    self.map,
                    i,
                    boundary,
                    off_a,
                    off_b,
                    delta,
                    self.master_decisions[i].as_ref(),
                    self.master_silences,
                    self.main_pipe,
                    self.master_reader.as_deref_mut(),
                    self.cfg.master_anchor_windows.get(i).and_then(Option::as_ref),
                    self.radius,
                    self.xfade_s,
                    f64::from(self.cfg.silence_db),
                    f64::from(self.cfg.speech_db),
                    self.silence_sq,
                    self.speech_sq,
                    self.track_id,
                )?
            } else {
                let scout = self.scout_pipe.acquire_at(req_lo_frame)?;
                let mut seq = SequentialScoutSource(scout);
                select_positive_delta_strategy(
                    self.map,
                    i,
                    boundary,
                    off_a,
                    off_b,
                    delta,
                    self.master_decisions[i].as_ref(),
                    self.master_silences,
                    &mut seq,
                    self.master_reader.as_deref_mut(),
                    self.cfg.master_anchor_windows.get(i).and_then(Option::as_ref),
                    self.radius,
                    self.xfade_s,
                    f64::from(self.cfg.silence_db),
                    f64::from(self.cfg.speech_db),
                    self.silence_sq,
                    self.speech_sq,
                    self.track_id,
                )?
            }
        } else if delta < -0.15
            && self.map.is_seam_locked(i)
            && self.map.dual_edge_seam(i).is_some()
        {
            let (t_in, t_out) = self.map.dual_edge_seam(i).unwrap();
            let dual_center = f64::from(t_in) + 0.5 * abs_delta;
            let mid_off = (off_a + off_b) * 0.5;
            let mut min_d_s = (dual_center - DUAL_EDGE_MICRO_SNAP_RADIUS_S) + mid_off - 0.08;
            let mut max_d_s = (dual_center + DUAL_EDGE_MICRO_SNAP_RADIUS_S) + mid_off + 0.08;
            if let Some(m) = self.master_decisions[i] {
                let d_snap = m.snap_master_s + mid_off;
                min_d_s = min_d_s.min(d_snap - 0.08);
                max_d_s = max_d_s.max(d_snap + 0.08);
            }
            let req_lo_frame = ((min_d_s * self.sr).floor() as i64).max(0) as u64;
            let req_hi_frame = (((max_d_s * self.sr).ceil() as i64) + 1024).max(0) as u64;
            let main_floor = self
                .main_pipe
                .buffered_start_frame()
                .max(self.main_pipe.min_retain_frame());
            let fits_in_main = req_lo_frame >= main_floor
                && req_hi_frame.saturating_sub(self.main_pipe.min_retain_frame())
                    <= self.main_pipe.capacity_frames() as u64;

            if fits_in_main {
                select_dual_edge_guarded_strategy(
                    self.map,
                    i,
                    f64::from(t_in),
                    f64::from(t_out),
                    off_a,
                    off_b,
                    abs_delta,
                    self.master_decisions[i].as_ref(),
                    self.master_silences,
                    self.main_pipe,
                    self.speech_sq,
                    self.track_id,
                )?
            } else {
                let scout = self.scout_pipe.acquire_at(req_lo_frame)?;
                let mut seq = SequentialScoutSource(scout);
                select_dual_edge_guarded_strategy(
                    self.map,
                    i,
                    f64::from(t_in),
                    f64::from(t_out),
                    off_a,
                    off_b,
                    abs_delta,
                    self.master_decisions[i].as_ref(),
                    self.master_silences,
                    &mut seq,
                    self.speech_sq,
                    self.track_id,
                )?
            }
        } else if let Some(m) = self.master_decisions[i] {
            SpliceStrategy::InMasterSilence {
                snap_master_s: m.snap_master_s,
                gap_s: m.gap_s,
            }
        } else if delta < -1e-6 {
            let (guard_lo, guard_hi) = snap_search_bounds(self.map, i, self.radius);
            let pad = self.silence_min_s + 0.04;
            let dub_ranges = self.collect_local_dub_silence_ranges_for(i, pad);
            let min_search_s = dub_ranges
                .iter()
                .map(|&(lo, _)| lo)
                .fold(guard_lo + off_b - pad - 0.05, f64::min);
            let max_search_s = dub_ranges
                .iter()
                .map(|&(_, hi)| hi)
                .fold(guard_hi + off_a + pad + 0.05, f64::max);
            let req_lo_frame = ((min_search_s * self.sr).floor() as i64).max(0) as u64;
            let req_hi_frame = (((max_search_s * self.sr).ceil() as i64) + 1024).max(0) as u64;

            let main_floor = self
                .main_pipe
                .buffered_start_frame()
                .max(self.main_pipe.min_retain_frame());
            let fits_in_main = req_lo_frame >= main_floor
                && req_hi_frame.saturating_sub(self.main_pipe.min_retain_frame())
                    <= self.main_pipe.capacity_frames() as u64;

            let neg_cut = if fits_in_main {
                select_negative_delta_dub_cut(
                    self.map,
                    i,
                    boundary,
                    off_a,
                    off_b,
                    abs_delta,
                    self.main_pipe,
                    self.radius,
                    self.silence_lin,
                    self.speech_lin,
                )?
            } else {
                let scout = self.scout_pipe.acquire_at(req_lo_frame)?;
                let mut seq = SequentialScoutSource(scout);
                select_negative_delta_dub_cut(
                    self.map,
                    i,
                    boundary,
                    off_a,
                    off_b,
                    abs_delta,
                    &mut seq,
                    self.radius,
                    self.silence_lin,
                    self.speech_lin,
                )?
            };

            if let Some(t_cut) = neg_cut {
                SpliceStrategy::InDubSilence {
                    snap_master_s: t_cut,
                    gap_s: abs_delta,
                }
            } else {
                let dub_silences = if dub_ranges.is_empty() {
                    Vec::new()
                } else if fits_in_main {
                    vad::detect_silence_in_ranges_from_source(
                        self.main_pipe,
                        &dub_ranges,
                        self.cfg.silence_db,
                        self.silence_min_s as f32,
                    )?
                } else {
                    let scout = self.scout_pipe.acquire_at(req_lo_frame)?;
                    let mut seq = SequentialScoutSource(scout);
                    vad::detect_silence_in_ranges_from_source(
                        &mut seq,
                        &dub_ranges,
                        self.cfg.silence_db,
                        self.silence_min_s as f32,
                    )?
                };
                if let Some(t) = find_dub_mutual_silence(
                    boundary,
                    off_a,
                    off_b,
                    &dub_silences,
                    guard_lo,
                    guard_hi,
                    dub_fallback_transition_bounds(self.map, i),
                ) {
                    SpliceStrategy::InDubSilence {
                        snap_master_s: t,
                        gap_s: abs_delta,
                    }
                } else {
                    SpliceStrategy::AtBoundary { gap_s: abs_delta }
                }
            }
        } else {
            SpliceStrategy::AtBoundary { gap_s: 0.0 }
        };

        self.strategies[i] = Some(strat);
        self.log_strategy(i, strat);
        self.extend_provisional_seg_end_if_needed(i)?;
        Ok(())
    }

    /// Extend (or provisionally materialize, for short segments) `self.seg_frames[i].m_end`
    /// once `self.strategies[i]` is known and boundary `i` is not yet finalized, whenever
    /// `fade_trigger_m_frame(i)` lies past the current provisional `m_end`.
    ///
    /// Without this, any forward snap (`fade_trigger_m_frame(i) > orig_segments[i].master_end_s`)
    /// leaves `[orig_segments[i].master_end_s .. fade_trigger_m_frame(i))` uncovered by
    /// `seg_frames`, causing `render_multi_segment_from_windowed_pipe` (`overlap_count == 0`)
    /// to emit artificial digital silence before `finalize_boundary_jit(i)` fires.
    ///
    /// Extending to `trig + 1` (clamped safely to the next segment's original end and valid
    /// master bounds, without mutating `orig_segments` or `segments`) keeps the raw fast-path
    /// stopping at `next_trig == trig`, keeps `safe_min_retain_frame(trig)` anchored at `trig`,
    /// and preserves the `<= ~165 ms` `PinnedDonorSlice` RAM bound.
    fn extend_provisional_seg_end_if_needed(&mut self, i: usize) -> Result<()> {
        if i >= self.num_boundaries() || self.boundary_finalized[i] {
            return Ok(());
        }
        let Some(trig) = self.fade_trigger_m_frame(i) else {
            return Ok(());
        };
        if trig <= 0 {
            return Ok(());
        }
        let next_seg_end = (self.orig_segments[i + 1].master_end_s * self.sr).round() as i64;
        let max_end = next_seg_end
            .min(self.valid_hi_frame)
            .min(self.total_frames as i64);
        let target_end = trig.saturating_add(1).min(max_end);

        if let Some(sf) = self.seg_frames[i].as_mut() {
            if trig > sf.m_end && target_end > sf.m_end {
                sf.m_end = target_end;
                sf.seg_len = (sf.m_end - sf.m_start) as usize;
            }
            return Ok(());
        }

        // Short-segment case: `seg_frames[i]` is still `None` (e.g. boundary `i - 1`
        // provisionally collapsed `m_end_n <= m_start_n` before boundary `i` snapped forward,
        // or `resolve_strategy_jit(i)` ran before `apply_finalized_boundary(i - 1)`).
        // Only materialize once `segments[i].master_start_s` is finalized (`i == 0` or
        // `boundary_finalized[i - 1]`).
        if i > 0 && !self.boundary_finalized[i - 1] {
            return Ok(());
        }
        let seg_i = self.segments[i];
        let mut m_start_i = (seg_i.master_start_s * self.sr).round() as i64;
        let mut donor_start_i =
            ((seg_i.master_start_s + seg_i.donor_offset_s) * self.sr).round() as i64;
        let mut has_neg_lead_in = false;
        if donor_start_i < 0 {
            let shift = -donor_start_i;
            m_start_i = m_start_i.saturating_add(shift);
            donor_start_i = 0;
            has_neg_lead_in = true;
        }
        if trig > m_start_i && target_end > m_start_i {
            let (fade_in_frames, fade_in_hann) = if i > 0 {
                let prev_bf = self.boundary_fades[i - 1]
                    .unwrap_or_else(|| BoundaryFade::symmetric_sin(self.xfade_s));
                ((prev_bf.xfade_s * self.sr).round() as usize, prev_bf.use_hann)
            } else if has_neg_lead_in || donor_start_i > 0 {
                let probe_frames = (0.020 * self.sr).ceil().max(1.0) as usize;
                let onset_db =
                    measure_window_db_frames(self.main_pipe, donor_start_i, probe_frames)?;
                if onset_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                    (self.xfade_n, true)
                } else {
                    (0, false)
                }
            } else {
                (0, false)
            };
            self.seg_frames[i] = Some(SegFrames {
                m_start: m_start_i,
                m_end: target_end,
                donor_start: donor_start_i,
                seg_len: (target_end - m_start_i) as usize,
                fade_in_frames,
                fade_out_frames: 0,
                fade_in_hann,
                fade_out_hann: false,
            });
        }
        Ok(())
    }

    /// Collect the local VAD silence-search ranges needed for negative-delta fallback
    /// boundary `i`, merging in any adjacent negative-delta fallback boundary whose
    /// range overlaps in donor time (guaranteeing 100% bit-exact parity with disk
    /// `collect_dub_silence_ranges`).
    fn collect_local_dub_silence_ranges_for(&self, target_i: usize, pad: f64) -> Vec<(f64, f64)> {
        let all = collect_dub_silence_ranges(
            self.map,
            &self.orig_segments,
            &self.master_decisions,
            self.radius,
            self.silence_min_s,
        );
        let (lo_m, hi_m) = snap_search_bounds(self.map, target_i, self.radius);
        let off_a = self.orig_segments[target_i].donor_offset_s;
        let off_b = self.orig_segments[target_i + 1].donor_offset_s;
        let mut seed = vec![
            (lo_m + off_a - pad, hi_m + off_a + pad),
            (lo_m + off_b - pad, hi_m + off_b + pad),
        ];
        // Include any other range in `all` transitively overlapping `seed` (at 20 ms hop granularity).
        let hop_eps = 0.025;
        let mut changed = true;
        while changed {
            changed = false;
            for &(r_lo, r_hi) in &all {
                let overlaps = seed
                    .iter()
                    .any(|&(s_lo, s_hi)| r_lo <= s_hi + hop_eps && r_hi >= s_lo - hop_eps);
                if overlaps && !seed.iter().any(|&(s_lo, s_hi)| s_lo == r_lo && s_hi == r_hi) {
                    seed.push((r_lo, r_hi));
                    changed = true;
                }
            }
        }
        seed
    }

    /// Finalize boundary `i` (Phase 2): compute exact `BoundaryFade` (`seam0_db`,
    /// `seam1_db`), apply segment geometry, finalize `seg_frames[i]`, initialize
    /// `seg_frames[i+1]`, and detect Case B Master recap when `i == 0`.
    fn finalize_boundary_jit(&mut self, i: usize, cur_block_start: i64) -> Result<()> {
        if self.boundary_finalized[i] {
            return Ok(());
        }
        if i > 0 && !self.boundary_finalized[i - 1] {
            self.finalize_boundary_jit(i - 1, cur_block_start)?;
        }
        if self.strategies[i].is_none() {
            self.resolve_strategy_jit(i)?;
        }
        let strat = self.strategies[i].unwrap();
        let (snap, gap) = match strat {
            SpliceStrategy::InMasterSilence {
                snap_master_s,
                gap_s,
            }
            | SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => (snap_master_s, gap_s),
            SpliceStrategy::AtBoundary { gap_s } => (self.orig_segments[i].master_end_s, gap_s),
        };

        let bf = if gap > 0.0 {
            BoundaryFade::symmetric_sin(self.xfade_s)
        } else {
            let off_a = self.orig_segments[i].donor_offset_s;
            let off_b = self.orig_segments[i + 1].donor_offset_s;
            let d0 = snap + off_a;
            let d1 = snap + off_b;
            let d0_lo = (d0 * self.sr).floor() as i64;
            let d0_hi = ((d0 + self.probe_s) * self.sr).ceil() as i64;
            let d1_lo = ((d1 - self.probe_s) * self.sr).floor() as i64;
            let d1_hi = (d1 * self.sr).ceil() as i64;

            // Check whether `d1` fits inside `main_pipe` alongside `seg[i]`'s remaining tail.
            // If `d1` is far ahead (e.g. a 3-minute commercial break), snapshot `seg[i]`'s
            // tiny `<= 165 ms` outgoing tail into `pinned_tails` so `main_pipe` can fast-skip
            // the entire commercial break with 0 extra RAM!
            let seg_i_cur_donor = self.seg_frames[i]
                .map(|sf| sf.donor_start + (cur_block_start.max(sf.m_start) - sf.m_start))
                .unwrap_or(d0_lo);
            let seg_i_max_donor = ((snap + self.adaptive_s + 0.015 + off_a) * self.sr).ceil() as i64;
            let pin_lo = seg_i_cur_donor.min(d0_lo).max(0) as u64;
            let pin_hi = seg_i_max_donor.max(d0_hi).max(0) as u64;

            let d1_seg_lo = ((snap - self.adaptive_s - 0.015 + off_b) * self.sr).floor() as i64;
            let next_need_lo = d1_lo.min(d1_seg_lo).max(0) as u64;
            let backward_jump = next_need_lo < pin_lo;
            let need_pin = backward_jump
                || (d1_hi.max(0) as u64)
                    .saturating_sub(self.main_pipe.min_retain_frame())
                    > self.main_pipe.capacity_frames() as u64
                || next_need_lo > pin_hi;

            let seam0_db = if need_pin && pin_hi > pin_lo {
                let want_frames = (pin_hi - pin_lo) as usize;
                let mut raw_bytes = Vec::new();
                // Check if already covered by an existing pin (e.g. two ultra-close cuts).
                let existing_pin = self
                    .pinned_tails
                    .iter()
                    .position(|p| p.covers_range(pin_lo as i64, want_frames));
                let pin_idx = if let Some(idx) = existing_pin {
                    idx
                } else {
                    let got = self
                        .main_pipe
                        .read_raw_frames_into(pin_lo, want_frames, &mut raw_bytes)?;
                    let hit_eof = got < want_frames || self.main_pipe.eof_total_frames().is_some();
                    self.pinned_tails.push(PinnedDonorSlice {
                        seg_idx: i,
                        start_frame: pin_lo,
                        frame_count: got,
                        requested_end_frame: pin_hi,
                        hit_eof,
                        sample_rate: self.main_pipe.sample_rate(),
                        channels: self.channels,
                        pcm_format: self.main_pipe.pcm_format(),
                        raw_bytes,
                    });
                    self.pinned_tails.len() - 1
                };
                measure_window_db(&mut self.pinned_tails[pin_idx], d0, d0 + self.probe_s)?
            } else {
                let mut comp = CompositeDonorSource {
                    main_pipe: self.main_pipe,
                    pinned_tails: &self.pinned_tails,
                };
                measure_window_db(&mut comp, d0, d0 + self.probe_s)?
            };

            if need_pin && next_need_lo > self.main_pipe.min_retain_frame() {
                // Only advance `main_pipe`'s retention floor if no earlier unpinned
                // segment or gap/recap still needs earlier donor frames.
                let floor_from_others = self.min_retain_excluding_seg(i, cur_block_start);
                let safe_advance = next_need_lo.min(floor_from_others);
                if safe_advance > self.main_pipe.min_retain_frame() {
                    self.main_pipe.set_min_retain_frame(safe_advance);
                }
            }

            let seam1_db = {
                let mut comp = CompositeDonorSource {
                    main_pipe: self.main_pipe,
                    pinned_tails: &self.pinned_tails,
                };
                measure_window_db(&mut comp, d1 - self.probe_s, d1)?
            };

            if self.map.boundary_has_independent_edges(i) {
                let seam_max_db = seam0_db.max(seam1_db);
                let eff_s = if seam_max_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                    0.040_f64.clamp(0.018, 0.045)
                } else {
                    0.020_f64.clamp(0.018, 0.045)
                };
                let max_safe = ((snap - self.orig_segments[i].master_start_s)
                    .min(self.orig_segments[i + 1].master_end_s - snap)
                    * 0.25)
                    .max(self.xfade_s);
                BoundaryFade::symmetric_sin(eff_s.min(max_safe))
            } else {
                compute_boundary_fade_from_seams(
                    i,
                    snap,
                    self.orig_segments[i].master_start_s,
                    self.orig_segments[i + 1].master_end_s,
                    seam0_db,
                    seam1_db,
                    self.xfade_s,
                    self.adaptive_s,
                )
            }
        };

        self.boundary_fades[i] = Some(bf);
        self.apply_finalized_boundary(i, strat, bf, cur_block_start)?;
        Ok(())
    }

    fn apply_finalized_boundary(
        &mut self,
        i: usize,
        strat: SpliceStrategy,
        bf: BoundaryFade,
        cur_block_start: i64,
    ) -> Result<()> {
        apply_single_boundary_geometry(&mut self.segments, i, strat, bf);
        self.boundary_finalized[i] = true;

        // Finalize `seg_frames[i]` with exact `m_end`, `seg_len`, and `fade_out`.
        let seg_i = self.segments[i];
        let mut m_start_i = (seg_i.master_start_s * self.sr).round() as i64;
        let m_end_i = (seg_i.master_end_s * self.sr).round() as i64;
        let mut donor_start_i = ((seg_i.master_start_s + seg_i.donor_offset_s) * self.sr).round() as i64;
        if donor_start_i < 0 {
            let shift = -donor_start_i;
            m_start_i = m_start_i.saturating_add(shift);
            donor_start_i = 0;
        }
        if m_end_i <= m_start_i {
            self.seg_frames[i] = None;
        } else {
            let (fade_in_frames, fade_in_hann) = if let Some(prev) = self.seg_frames[i] {
                (prev.fade_in_frames, prev.fade_in_hann)
            } else if i > 0 {
                let prev_bf = self.boundary_fades[i - 1]
                    .unwrap_or_else(|| BoundaryFade::symmetric_sin(self.xfade_s));
                ((prev_bf.xfade_s * self.sr).round() as usize, prev_bf.use_hann)
            } else {
                (0, false)
            };
            let fade_out_frames = (bf.xfade_s * self.sr).round() as usize;
            self.seg_frames[i] = Some(SegFrames {
                m_start: m_start_i,
                m_end: m_end_i,
                donor_start: donor_start_i,
                seg_len: (m_end_i - m_start_i) as usize,
                fade_in_frames,
                fade_out_frames,
                fade_in_hann,
                fade_out_hann: bf.use_hann,
            });
        }

        // Initialize `seg_frames[i + 1]` with finalized `m_start`, `donor_start`, `fade_in`.
        let seg_next = self.segments[i + 1];
        let mut m_start_n = (seg_next.master_start_s * self.sr).round() as i64;
        let m_end_n = (seg_next.master_end_s * self.sr).round() as i64;
        let mut donor_start_n =
            ((seg_next.master_start_s + seg_next.donor_offset_s) * self.sr).round() as i64;
        if donor_start_n < 0 {
            let shift = -donor_start_n;
            m_start_n = m_start_n.saturating_add(shift);
            donor_start_n = 0;
        }
        if m_end_n <= m_start_n {
            self.seg_frames[i + 1] = None;
        } else {
            let fade_in_frames = (bf.xfade_s * self.sr).round() as usize;
            self.seg_frames[i + 1] = Some(SegFrames {
                m_start: m_start_n,
                m_end: m_end_n,
                donor_start: donor_start_n,
                seg_len: (m_end_n - m_start_n) as usize,
                fade_in_frames,
                fade_out_frames: 0,
                fade_in_hann: bf.use_hann,
                fade_out_hann: false,
            });
        }
        if i + 1 < self.num_boundaries() {
            self.extend_provisional_seg_end_if_needed(i + 1)?;
        }

        // When the very last interior boundary is finalized, apply `--keep-tail`
        // to the last non-collapsed segment (identical to lines 2640–2650).
        if i + 1 == self.num_boundaries() && self.cfg.keep_tail {
            if let Some(last_slot) = self.seg_frames.iter_mut().rev().find(|s| s.is_some()) {
                if let Some(last) = last_slot.as_mut() {
                    let master_end_frame = self.total_frames as i64;
                    if last.m_end < master_end_frame {
                        last.m_end = master_end_frame;
                        last.seg_len = (last.m_end - last.m_start) as usize;
                        last.fade_out_frames = 0;
                        last.fade_out_hann = false;
                    }
                }
            }
        }

        // Check Rule 3a (extended scene / exclusive recap gap >= 2.0 s) for boundary `i`.
        self.maybe_detect_boundary_master_fill(i, cur_block_start)?;

        // Cascade any immediately following zero-read boundaries.
        if i + 1 < self.num_boundaries() {
            self.finalize_zero_read_boundaries(i + 1)?;
        }

        Ok(())
    }

    /// Build exact [`GapDescriptor`] for finalized boundary `i` JIT before the write
    /// cursor reaches `zone_start_frame`.
    fn ensure_gap_descriptor_jit(&mut self, i: usize, cur_block_start: i64) -> Result<()> {
        if self.gap_desc_checked[i] || !self.boundary_finalized[i] {
            return Ok(());
        }
        self.gap_desc_checked[i] = true;
        if !self.cfg.smooth_gaps
            || self.cfg.gap_fill_margin_s <= 0.0
            || self.skip_smooth_boundaries.contains(&i)
        {
            return Ok(());
        }
        let gap_start_s = self.segments[i].master_end_s;
        let gap_end_s = self.segments[i + 1].master_start_s;
        if gap_end_s - gap_start_s <= 1.0 / self.sr {
            return Ok(());
        }
        let margin_s = f64::from(self.cfg.gap_fill_margin_s.max(0.0));
        // If `seg[i+1]` could be shorter than `margin_s + xfade_s`, finalize boundary
        // `i + 1` first so `margin_post_s` matches disk `build_gap_descriptors` bit-for-bit.
        if i + 1 < self.num_boundaries()
            && !self.boundary_finalized[i + 1]
            && self.worst_case_min_seg_end_s(i + 1) - self.segments[i + 1].master_start_s
                < margin_s + self.xfade_s + 0.01
        {
            self.finalize_boundary_jit(i + 1, cur_block_start)?;
        }

        let seg_a = self.segments[i];
        let seg_b = self.segments[i + 1];
        let segs_i_master_s = seg_a.master_end_s - seg_a.master_start_s;
        let segs_ip1_master_s = seg_b.master_end_s - seg_b.master_start_s;
        let margin_pre_s = margin_s.min((segs_i_master_s - self.xfade_s).max(0.0));
        let margin_post_s = margin_s.min((segs_ip1_master_s - self.xfade_s).max(0.0));
        if margin_pre_s <= 0.0 || margin_post_s <= 0.0 {
            return Ok(());
        }
        let margin_post_frames = (margin_post_s * self.sr).round() as i64;
        let pre_donor_end = ((gap_start_s + seg_a.donor_offset_s) * self.sr).round() as i64;
        let post_donor_start = ((gap_end_s + seg_b.donor_offset_s) * self.sr).round() as i64;
        let need_end = pre_donor_end
            .max(post_donor_start + margin_post_frames)
            .max(0) as u64;
        self.main_pipe.ensure_buffered_until(need_end)?;

        let total_donor = self
            .main_pipe
            .eof_total_frames()
            .map(|v| v as usize)
            .unwrap_or(usize::MAX);
        if let Some(desc) = build_single_gap_descriptor(
            i,
            seg_a,
            seg_b,
            total_donor,
            self.sr,
            self.xfade_s,
            self.cfg,
            self.track_id,
        ) {
            self.gap_descs.push(desc);
        }
        Ok(())
    }

    /// Fire all pending JIT actions (Phase 1 strategy, Phase 2 fade+geometry, and
    /// JIT `GapDescriptor` creation) whose trigger is `<= limit_m_frame`, strictly
    /// in boundary order so boundary `i` never prematurely triggers before `i - 1`.
    fn advance_triggers_until(&mut self, limit_m_frame: i64, cur_block_start: i64) -> Result<()> {
        loop {
            let mut progressed = false;
            for i in 0..self.num_boundaries() {
                if self.strategies[i].is_none() {
                    if self.strategy_trigger_m_frame(i) <= limit_m_frame {
                        self.resolve_strategy_jit(i)?;
                        progressed = true;
                    }
                    break;
                } else if !self.boundary_finalized[i] {
                    if let Some(trig) = self.fade_trigger_m_frame(i) {
                        if trig <= limit_m_frame {
                            self.finalize_boundary_jit(i, cur_block_start)?;
                            progressed = true;
                        }
                    }
                    break;
                } else if let Some(trig) = self.gap_desc_trigger_m_frame(i) {
                    if trig <= limit_m_frame {
                        self.ensure_gap_descriptor_jit(i, cur_block_start)?;
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        Ok(())
    }

    /// Compute the safe monotonic donor frame floor that `main_pipe` can discard
    /// before when the render cursor is at `cursor_m_frame`, excluding segment
    /// `exclude_seg` (used when `exclude_seg` has already been pinned into `pinned_tails`).
    fn min_retain_excluding_seg(&self, exclude_seg: usize, cursor_m_frame: i64) -> u64 {
        let mut min_frame: Option<u64> = None;
        let mut consider = |f: i64| {
            let u = f.max(0) as u64;
            min_frame = Some(match min_frame {
                Some(cur) => cur.min(u),
                None => u,
            });
        };

        // Only retain donor frames for segments/gaps/zones near `cursor_m_frame`
        // (within +2.0 s in Master time) so a distant future reordered segment at a
        // lower donor frame never pins the ring buffer (WindowedDonorPipe performs a
        // sample-accurate backward re-seek when that future segment arrives).
        let horizon_m_frame = cursor_m_frame.saturating_add((2.0 * self.sr).round() as i64);

        // 1. Active / imminent non-pinned segments.
        for (idx, sf_opt) in self.seg_frames.iter().enumerate() {
            if idx == exclude_seg {
                continue;
            }
            let Some(sf) = sf_opt else {
                continue;
            };
            if sf.m_end <= cursor_m_frame || sf.m_start > horizon_m_frame {
                continue;
            }
            if self.pinned_tails.iter().any(|p| p.seg_idx == idx) {
                continue;
            }
            let eff_m = cursor_m_frame.max(sf.m_start);
            let d = sf.donor_start + (eff_m - sf.m_start);
            consider(d);
        }

        // 2. Unprepared imminent `GapDescriptor`s.
        for d in &self.gap_descs {
            if !d.prepared && d.zone_start_frame <= horizon_m_frame {
                consider(d.pre_donor_lo as i64);
                consider(d.post_donor_lo as i64);
            }
        }

        // 3. Finalized positive-gap boundaries whose `GapDescriptor` hasn't been built yet.
        if self.cfg.smooth_gaps && self.cfg.gap_fill_margin_s > 0.0 {
            let margin_s = f64::from(self.cfg.gap_fill_margin_s.max(0.0));
            for i in 0..self.num_boundaries() {
                if self.boundary_finalized[i]
                    && !self.gap_desc_checked[i]
                    && !self.skip_smooth_boundaries.contains(&i)
                {
                    let gap_start_s = self.segments[i].master_end_s;
                    let gap_end_s = self.segments[i + 1].master_start_s;
                    if gap_end_s - gap_start_s > 1.0 / self.sr {
                        let pre_lo = ((gap_start_s + self.segments[i].donor_offset_s - margin_s)
                            * self.sr)
                            .floor() as i64;
                        let post_lo =
                            ((gap_end_s + self.segments[i + 1].donor_offset_s) * self.sr).floor()
                                as i64;
                        consider(pre_lo);
                        consider(post_lo);
                    }
                }
            }
        }

        // 4. Unhandled Master-fill zone crossfade edges.
        if !self.recap_zones.is_empty() {
            let compact = self.compact_seg_frames();
            for z in &self.recap_zones {
                if !z.handled {
                    if z.left_cf_frames > 0 {
                        if let Some(left_idx) = z.left_seg_idx {
                            if let Some(left_seg) = compact.get(left_idx) {
                                consider(
                                    left_seg.donor_start + (z.zone_start_frame() - left_seg.m_start),
                                );
                            }
                        }
                    }
                    if z.right_cf_frames > 0 {
                        if let Some(right_idx) = z.right_seg_idx {
                            if let Some(right_seg) = compact.get(right_idx) {
                                consider(
                                    right_seg.donor_start + (z.gap_end_frame - right_seg.m_start),
                                );
                            }
                        }
                    }
                }
            }
        }

        min_frame.unwrap_or(u64::MAX)
    }

    fn safe_min_retain_frame(&self, cursor_m_frame: i64) -> u64 {
        self.min_retain_excluding_seg(usize::MAX, cursor_m_frame)
    }

    fn prune_finished_pins(&mut self, cursor_m_frame: i64) {
        self.pinned_tails.retain(|pin| {
            self.seg_frames
                .get(pin.seg_idx)
                .and_then(|s| *s)
                .map(|sf| sf.m_end > cursor_m_frame)
                .unwrap_or(false)
        });
    }

    /// Resolve any remaining trailing interior boundaries (e.g. past `valid_hi_frame`
    /// or `master_duration_s`) so `effective_cuts_master_s` is 100% populated and
    /// matches `apply_to_dubs`.
    fn finalize_remaining_strategies_for_report(&mut self) -> Result<Vec<f64>> {
        let mut cuts = Vec::with_capacity(self.num_boundaries());
        for i in 0..self.num_boundaries() {
            if self.strategies[i].is_none() {
                self.resolve_strategy_jit(i)?;
            }
            let strat = self.strategies[i].unwrap();
            let eff_cut = match strat {
                SpliceStrategy::InMasterSilence { snap_master_s, .. }
                | SpliceStrategy::InDubSilence { snap_master_s, .. } => snap_master_s,
                SpliceStrategy::AtBoundary { .. } => self.orig_segments[i].master_end_s,
            };
            cuts.push(eff_cut);
        }
        Ok(cuts)
    }
}

/// Stream-render a multi-segment (`map.segments.len() >= 2`) dub timeline from
/// [`WindowedDonorPipe`] directly into any [`PcmBlockSink`] (`PipeAudioEncoder` or
/// `WavStreamWriter`) with JIT boundary resolution, `<= 16 MiB` RAM ceiling, and
/// 100% bit-exact parity against [`apply_to_dubs`].
///
/// Returns `(effective_cuts_master_s, master_recap_filled_s, master_filled_intervals)`.
#[allow(clippy::too_many_arguments)]
fn render_multi_segment_from_windowed_pipe<S: PcmBlockSink>(
    main_pipe: &mut WindowedDonorPipe,
    scout_pipe: LazyScoutPipe,
    mut writer: S,
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    master_decisions: Vec<Option<MasterSnap>>,
    master_reader: Option<&mut WavStreamReader>,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<(Vec<f64>, f64, Vec<MasterFilledInterval>)> {
    let mut state = MultiSegStreamState::new(
        map,
        master_silences,
        master_decisions,
        master_reader,
        cfg,
        track_id,
        xfade_s,
        main_pipe,
        scout_pipe,
    )?;

    let mut active_patches: Vec<GapPatch> = Vec::new();
    let mut block_out: Vec<f32> = Vec::new();
    let mut donor_buf: Vec<f32> = Vec::new();
    let total_frames = state.total_frames;
    let channels = state.channels;
    let sr = state.sr;
    let valid_lo_frame = state.valid_lo_frame;
    let valid_hi_frame = state.valid_hi_frame;
    let xfade_n = state.xfade_n;

    let mut block_start_u = 0usize;
    let mut master_recap_filled_s = 0.0_f64;
    let mut master_filled_intervals: Vec<MasterFilledInterval> = Vec::new();

    while block_start_u < total_frames {
        let block_start = block_start_u as i64;

        // 0. Fire any JIT boundary actions whose trigger has been reached.
        state.advance_triggers_until(block_start, block_start)?;
        state.prune_finished_pins(block_start);

        // 1. On-demand streaming Master audio fill for authorized regions (Rules 1, 2, 3a).
        if let Some(z_idx) = state
            .recap_zones
            .iter()
            .position(|z| !z.handled && block_start == z.zone_start_frame())
        {
            state.recap_zones[z_idx].handled = true;
            let zone = state.recap_zones[z_idx];
            if let Some(ref source) = cfg.master_recap_source {
                let compact_segs = state.compact_seg_frames();
                let mut comp = CompositeDonorSource {
                    main_pipe: state.main_pipe,
                    pinned_tails: &state.pinned_tails,
                };
                if let Some(filled_s) = try_stream_master_recap_zone(
                    source,
                    &zone,
                    &mut comp,
                    &mut writer,
                    &compact_segs,
                    sr,
                    channels,
                    track_id,
                )? {
                    master_recap_filled_s += filled_s;
                    master_filled_intervals.push(zone.to_filled_interval(sr, filled_s));
                    let end_f = zone.zone_end_frame();
                    active_patches.retain(|p| p.zone_end_frame() > end_f);
                    block_start_u = end_f as usize;
                    let retain = state.safe_min_retain_frame(end_f);
                    state.main_pipe.set_min_retain_frame(retain);
                    continue;
                }
            }
        }

        let next_trig = state.next_pending_trigger_m_frame().filter(|&t| t > block_start);

        // 2. Fast contiguous span paths (pure silence or unity-gain raw PCM passthrough),
        //    matching `render_and_fill_streaming_to_sink_with_fades` span boundaries identically.
        let has_patch_at_cursor = active_patches
            .iter()
            .any(|p| p.zone_start_frame <= block_start && p.zone_end_frame() > block_start)
            || state
                .gap_descs
                .iter()
                .any(|d| !d.prepared && d.zone_start_frame <= block_start);

        let mut single_fade_in_rem: Option<usize> = None;

        if !has_patch_at_cursor {
            let next_patch_start = active_patches
                .iter()
                .map(|p| p.zone_start_frame)
                .chain(
                    state
                        .gap_descs
                        .iter()
                        .filter(|d| !d.prepared)
                        .map(|d| d.zone_start_frame),
                )
                .chain(
                    state
                        .recap_zones
                        .iter()
                        .filter(|z| !z.handled)
                        .map(|z| z.zone_start_frame()),
                )
                .filter(|&z| z > block_start)
                .min();

            let mut single_seg: Option<(usize, SegFrames)> = None;
            let mut overlap_count = 0usize;
            for (seg_idx, sf_opt) in state.seg_frames.iter().enumerate() {
                let Some(seg) = *sf_opt else {
                    continue;
                };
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
                if let Some(t) = next_trig {
                    silence_end = silence_end.min(t);
                }
                for sf_opt in &state.seg_frames {
                    let Some(seg) = *sf_opt else {
                        continue;
                    };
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
                } else if !in_fade_in && !in_fade_out && src_start >= 0 {
                    let eof_reached = state
                        .main_pipe
                        .eof_total_frames()
                        .map(|eof| (src_start as u64) >= eof)
                        .unwrap_or(false);
                    let pin_idx = state
                        .pinned_tails
                        .iter()
                        .position(|p| p.seg_idx == seg_idx && p.covers_range(src_start, 1));
                    let can_try_raw = pin_idx.is_some() || !eof_reached;
                    if can_try_raw {
                        let mut raw_end = (total_frames as i64)
                            .min(valid_hi_frame)
                            .min(seg.m_end)
                            .min(seg.m_start + fade_out_start_i as i64);
                        if let Some(z) = next_patch_start {
                            raw_end = raw_end.min(z);
                        }
                        if let Some(t) = next_trig {
                            raw_end = raw_end.min(t);
                        }
                        for (other_idx, other_opt) in state.seg_frames.iter().enumerate() {
                            if other_idx == seg_idx {
                                continue;
                            }
                            let Some(other) = *other_opt else {
                                continue;
                            };
                            let eff_lo = other.m_start.max(valid_lo_frame);
                            let eff_hi = other.m_end.min(valid_hi_frame);
                            if eff_hi > eff_lo && eff_lo > block_start {
                                raw_end = raw_end.min(eff_lo);
                            }
                        }
                        if raw_end > block_start {
                            let span_len = (raw_end - block_start) as usize;
                            let got = if let Some(pidx) = pin_idx {
                                state.pinned_tails[pidx].copy_raw_to(
                                    src_start as u64,
                                    span_len,
                                    &mut writer,
                                )?
                            } else {
                                let next_retain = state.safe_min_retain_frame(raw_end);
                                state.main_pipe.copy_raw_frames_to(
                                    src_start as u64,
                                    span_len,
                                    next_retain,
                                    &mut writer,
                                )?
                            };
                            if got > 0 {
                                let new_end = block_start + got as i64;
                                active_patches.retain(|p| p.zone_end_frame() > new_end);
                                block_start_u += got;
                                continue;
                            }
                        }
                    } else if eof_reached
                        && seg_idx + 1 == state.seg_frames.len()
                        && cfg.fill_extended_scenes
                        && cfg.master_recap_source.is_some()
                    {
                        // Rule 3b (post-EOF tail): donor physically ended with >= 2.0 s
                        // of active master footage remaining on the final segment.
                        let mut tail_end = (total_frames as i64).min(valid_hi_frame).min(seg.m_end);
                        if let Some(z) = next_patch_start {
                            tail_end = tail_end.min(z);
                        }
                        if let Some(t) = next_trig {
                            tail_end = tail_end.min(t);
                        }
                        if tail_end > block_start {
                            let tail_frames = (tail_end - block_start) as usize;
                            if let Some(ref source) = cfg.master_recap_source {
                                if let Some(filled_s) = try_stream_post_eof_master_tail(
                                    source,
                                    block_start,
                                    tail_end,
                                    state.main_pipe.sample_rate(),
                                    channels,
                                    cfg,
                                    &mut writer,
                                    track_id,
                                )? {
                                    master_recap_filled_s += filled_s;
                                    master_filled_intervals.push(MasterFilledInterval {
                                        kind: "tail".to_string(),
                                        start_s: block_start as f64 / sr,
                                        end_s: tail_end as f64 / sr,
                                        duration_s: filled_s,
                                        gain_db: None,
                                        left_xfade_ms: None,
                                        right_xfade_ms: None,
                                    });
                                    active_patches.retain(|p| p.zone_end_frame() > tail_end);
                                    block_start_u += tail_frames;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. General `f32` block path: ensure every JIT trigger inside `[block_start .. block_end)`
        //    is resolved BEFORE computing `block_out` so `block_len`, `seg_frames`, `gap_descs`,
        //    and `recap_zone` match disk mode bit-for-bit.
        let mut block_len = STREAM_BLOCK_FRAMES.min(total_frames - block_start_u);
        if let Some(fade_rem) = single_fade_in_rem {
            block_len = block_len.min(fade_rem);
        }
        let prelim_end = block_start + block_len as i64;
        state.advance_triggers_until(prelim_end - 1, block_start)?;

        if let Some(z_start) = state
            .recap_zones
            .iter()
            .filter(|z| !z.handled && z.zone_start_frame() > block_start)
            .map(|z| z.zone_start_frame())
            .min()
        {
            block_len = block_len.min((z_start - block_start) as usize);
        }
        let block_end = block_start + block_len as i64;

        // 3a. Lazily materialise any `--smooth-gaps` patch whose zone starts before `block_end`.
        for desc in &mut state.gap_descs {
            if !desc.prepared && desc.zone_start_frame < block_end {
                desc.prepared = true;
                let mut comp = CompositeDonorSource {
                    main_pipe: state.main_pipe,
                    pinned_tails: &state.pinned_tails,
                };
                if let Some(patch) =
                    prepare_gap_patch(desc, &mut comp, xfade_n, cfg, workspace, track_id)?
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

        // 3b. Render all segments overlapping `[block_start, block_end)` into `block_out`.
        let block_samples = block_len * channels;
        block_out.resize(block_samples, 0.0_f32);
        block_out.fill(0.0_f32);

        for (seg_idx, sf_opt) in state.seg_frames.iter().enumerate() {
            let Some(seg) = *sf_opt else {
                continue;
            };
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
            if let Some(pin) = state
                .pinned_tails
                .iter()
                .find(|p| p.seg_idx == seg_idx && p.covers_range(src_start, count))
            {
                pin.read_frames_into_f32(src_start, count, &mut donor_buf);
            } else {
                let mut comp = CompositeDonorSource {
                    main_pipe: state.main_pipe,
                    pinned_tails: &state.pinned_tails,
                };
                comp.read_frames_into(src_start, count, &mut donor_buf)?;
            }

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

        // 3c. Overlay any active `--smooth-gaps` patches in boundary order.
        for patch in &active_patches {
            patch.apply_to_block(block_start, block_end, channels, &mut block_out);
        }
        active_patches.retain(|p| p.zone_end_frame() > block_end);

        // 3d. Flush the block to the sink and advance retention floor.
        writer.write_samples(&block_out)?;
        block_start_u += block_len;
        state.prune_finished_pins(block_end);
        let next_retain = state
            .safe_min_retain_frame(block_end)
            .min(state.main_pipe.buffered_end_frame());
        state.main_pipe.set_min_retain_frame(next_retain);
    }

    writer.finalize()?;
    let effective_cuts_master_s = state.finalize_remaining_strategies_for_report()?;
    state.scout_pipe.close();
    Ok((
        effective_cuts_master_s,
        master_recap_filled_s,
        master_filled_intervals,
    ))
}

/// Multi-segment 100% streaming `[6/7]` pipeline (`map.segments.len() > 1`):
/// decodes each `$TMPDIR/donor_dub_<track>.mka` sequentially from `t = 0` via
/// [`WindowedDonorPipe`] (`<= 16 MiB` bounded sliding window) directly into
/// [`PipeAudioEncoder`] (or [`WavStreamWriter`] when `cfg.direct_encode` is `None`),
/// resolving `per-dub fallback` silence snaps Just-In-Time with **0 bytes** of
/// temporary `.wav`/`.raw` files written to `$TMPDIR` and 100% bit-exact parity
/// against [`apply_to_dubs`].
///
/// If a track hits [`DubsyncError::DonorWindowExceeded`] (e.g. a genuine Director's Cut
/// backward jump beyond the `16 MiB` ceiling), any partial output is deleted and that
/// error is returned so the caller can transparently fall back to local `.mka -> .wav`.
#[allow(clippy::too_many_arguments)]
pub fn apply_to_dubs_multi_segment_pipe(
    tracks: &[DirectPipeDubTrack],
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    out_dir: &Path,
    cfg: &SpliceConfig,
    fps_stretch_ratio: Option<f64>,
    keep_pitch: bool,
    decode_threads: Option<u32>,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<SyncedDub>> {
    let dub_pcm = cfg
        .direct_encode
        .as_ref()
        .map(|enc| DubPcmFormat::for_codec(enc.codec))
        .unwrap_or(DubPcmFormat::S16Le);
    apply_to_dubs_multi_segment_pipe_with_pcm(
        tracks,
        map,
        master_silences,
        out_dir,
        cfg,
        dub_pcm,
        fps_stretch_ratio,
        keep_pitch,
        decode_threads,
        reporter,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn apply_to_dubs_multi_segment_pipe_with_pcm(
    tracks: &[DirectPipeDubTrack],
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    out_dir: &Path,
    cfg: &SpliceConfig,
    dub_pcm: DubPcmFormat,
    fps_stretch_ratio: Option<f64>,
    keep_pitch: bool,
    decode_threads: Option<u32>,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<SyncedDub>> {
    if map.segments.len() < 2 {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "multi-segment streaming pipe requires >= 2 segments, got {}",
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

    let radius = cfg.snap_radius_s as f64;
    let xfade_s = crossfade_s(cfg);
    let master_decisions = master_snap_per_boundary(map, master_silences, radius);
    log_master_snaps(map, &master_decisions);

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

    let total = tracks.len().max(1);
    let mut synced = Vec::with_capacity(tracks.len());

    for (idx, track) in tracks.iter().enumerate() {
        let plan = assess_multi_segment_streaming(
            map,
            master_silences,
            track.sample_rate,
            track.channels,
            dub_pcm,
            cfg,
        );
        if !plan.can_stream {
            return Err(DubsyncError::DonorWindowExceeded {
                reason: plan
                    .fallback_reason
                    .unwrap_or_else(|| "multi-segment streaming exceeds 16 MiB window".into()),
            });
        }

        let audio_filter = fps_stretch_ratio.map(|ratio| {
            let method = crate::ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
            crate::ffmpeg::build_fps_audio_filter(track.sample_rate, ratio, method, None)
        });
        let fps_seek_spec = fps_stretch_ratio
            .map(|ratio| ScoutFpsSeekSpec::from_fps_ratio(track.sample_rate, ratio, keep_pitch));

        tracing::info!(
            track = track.donor_index,
            source = %track.source_path.display(),
            stream = track.stream_index,
            segments = map.segments.len(),
            channels = track.channels,
            rate = track.sample_rate,
            pcm = dub_pcm.ffmpeg_codec(),
            window_mib = format!("{:.2}", plan.window_bytes as f64 / (1024.0 * 1024.0)),
            lazy_scout = plan.uses_lazy_scout,
            fps_filter = ?audio_filter,
            "applying multi-segment offset map via windowed local pipe (0 PCM WAV)"
        );

        let raw_pipe = DonorDubPipe::spawn(
            &track.source_path,
            track.stream_index,
            track.sample_rate,
            track.channels,
            dub_pcm,
            audio_filter.as_deref(),
            decode_threads,
        )?;
        let mut main_pipe = WindowedDonorPipe::new(raw_pipe, plan.window_bytes);
        let scout_pipe = LazyScoutPipe {
            source_path: track.source_path.clone(),
            stream_index: track.stream_index,
            sample_rate: track.sample_rate,
            channels: track.channels,
            pcm_format: dub_pcm,
            audio_filter: audio_filter.clone(),
            fps_seek_spec,
            decode_threads,
            cached_pts_offset: None,
            pipe: None,
        };

        let (out_path, pre_encoded) = if let Some(enc) = cfg.direct_encode.as_ref() {
            (
                out_dir.join(format!(
                    "synced_dub_{}.{}",
                    track.donor_index,
                    enc.codec.temp_extension()
                )),
                true,
            )
        } else {
            (
                out_dir.join(format!("synced_dub_{}.wav", track.donor_index)),
                false,
            )
        };

        let render_res = if let Some(enc) = cfg.direct_encode.as_ref() {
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
            render_multi_segment_from_windowed_pipe(
                &mut main_pipe,
                scout_pipe,
                pipe_sink,
                map,
                master_silences,
                master_decisions.clone(),
                master_reader.as_mut(),
                xfade_s,
                cfg,
                out_dir,
                track.donor_index,
            )
        } else {
            let sr = track.sample_rate as f64;
            let total_frames = (map.master_duration_s as f64 * sr).round().max(0.0) as u64;
            let spec = hound::WavSpec {
                channels: track.channels,
                sample_rate: track.sample_rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let writer = WavStreamWriter::create(&out_path, spec, total_frames)?;
            render_multi_segment_from_windowed_pipe(
                &mut main_pipe,
                scout_pipe,
                writer,
                map,
                master_silences,
                master_decisions.clone(),
                master_reader.as_mut(),
                xfade_s,
                cfg,
                out_dir,
                track.donor_index,
            )
        };

        let (effective_cuts_master_s, master_recap_filled_s, master_filled_intervals) =
            match render_res {
                Ok(triple) => {
                    let allow_early_stop = !main_pipe.hit_eof();
                    main_pipe.close(allow_early_stop)?;
                    triple
                }
                Err(e) => {
                    let _ = main_pipe.close(true);
                    let _ = std::fs::remove_file(&out_path);
                    return Err(e);
                }
            };

        if track.remove_source_after {
            match std::fs::remove_file(&track.source_path) {
                Ok(()) => tracing::info!(
                    track = track.donor_index,
                    path = %track.source_path.display(),
                    "removed local .mka cache after multi-segment streaming encode"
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
            detail: Some(format!("{n}/{total} tracks (windowed pipe)")),
        });

        synced.push(SyncedDub {
            donor_index: track.donor_index,
            wav: out_path,
            pre_encoded,
            effective_cuts_master_s,
            master_recap_filled_s,
            master_filled_intervals,
        });
    }

    Ok(synced)
}

/// Stream a multi-segment donor track directly from local `.mka` via re-seekable
/// [`WindowedDonorPipe`] into an arbitrary [`PcmBlockSink`] (used by single-pass
/// fused `[6-7/7]` muxing).
#[allow(clippy::too_many_arguments)]
pub fn apply_to_dub_multi_segment_pipe_to_sink<S: PcmBlockSink>(
    track: &DirectPipeDubTrack,
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    out_dir: &Path,
    cfg: &SpliceConfig,
    dub_pcm: DubPcmFormat,
    fps_stretch_ratio: Option<f64>,
    keep_pitch: bool,
    decode_threads: Option<u32>,
    sink: S,
) -> Result<SyncedDub> {
    if map.segments.len() < 2 {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "multi-segment streaming pipe requires >= 2 segments, got {}",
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

    let radius = cfg.snap_radius_s as f64;
    let xfade_s = crossfade_s(cfg);
    let master_decisions = master_snap_per_boundary(map, master_silences, radius);
    log_master_snaps(map, &master_decisions);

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

    let plan = assess_multi_segment_streaming(
        map,
        master_silences,
        track.sample_rate,
        track.channels,
        dub_pcm,
        cfg,
    );
    let audio_filter = fps_stretch_ratio.map(|ratio| {
        let method = crate::ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
        crate::ffmpeg::build_fps_audio_filter(track.sample_rate, ratio, method, None)
    });
    let fps_seek_spec = fps_stretch_ratio
        .map(|ratio| ScoutFpsSeekSpec::from_fps_ratio(track.sample_rate, ratio, keep_pitch));

    tracing::info!(
        track = track.donor_index,
        source = %track.source_path.display(),
        stream = track.stream_index,
        segments = map.segments.len(),
        channels = track.channels,
        rate = track.sample_rate,
        pcm = dub_pcm.ffmpeg_codec(),
        window_mib = format!("{:.2}", plan.window_bytes as f64 / (1024.0 * 1024.0)),
        lazy_scout = plan.uses_lazy_scout,
        fps_filter = ?audio_filter,
        "applying multi-segment offset map via fused [6-7/7] windowed pipe (0 PCM WAV)"
    );

    let raw_pipe = DonorDubPipe::spawn(
        &track.source_path,
        track.stream_index,
        track.sample_rate,
        track.channels,
        dub_pcm,
        audio_filter.as_deref(),
        decode_threads,
    )?;
    let mut main_pipe = WindowedDonorPipe::new(raw_pipe, plan.window_bytes);
    let scout_pipe = LazyScoutPipe {
        source_path: track.source_path.clone(),
        stream_index: track.stream_index,
        sample_rate: track.sample_rate,
        channels: track.channels,
        pcm_format: dub_pcm,
        audio_filter,
        fps_seek_spec,
        decode_threads,
        cached_pts_offset: None,
        pipe: None,
    };

    let render_res = render_multi_segment_from_windowed_pipe(
        &mut main_pipe,
        scout_pipe,
        sink,
        map,
        master_silences,
        master_decisions,
        master_reader.as_mut(),
        xfade_s,
        cfg,
        out_dir,
        track.donor_index,
    );

    let (effective_cuts_master_s, master_recap_filled_s, master_filled_intervals) =
        match render_res {
            Ok(triple) => {
                let allow_early_stop = !main_pipe.hit_eof();
                main_pipe.close(allow_early_stop)?;
                triple
            }
            Err(e) => {
                let _ = main_pipe.close(true);
                return Err(e);
            }
        };

    if track.remove_source_after {
        match std::fs::remove_file(&track.source_path) {
            Ok(()) => tracing::info!(
                track = track.donor_index,
                path = %track.source_path.display(),
                "removed local .mka cache after fused [6-7/7] mux"
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => tracing::warn!(
                track = track.donor_index,
                path = %track.source_path.display(),
                error = %e,
                "failed to remove local .mka cache after fused [6-7/7] mux"
            ),
        }
    }

    Ok(SyncedDub {
        donor_index: track.donor_index,
        wav: PathBuf::new(),
        pre_encoded: true,
        effective_cuts_master_s,
        master_recap_filled_s,
        master_filled_intervals,
    })
}

/// Build a single [`GapDescriptor`] for interior boundary `i` between `seg_a`
/// and `seg_b`, or `None` if there is no positive gap / insufficient margin /
/// donor neighbour out of bounds. Shared between disk (`build_gap_descriptors`)
/// and multi-segment streaming JIT gap-fill for bit-identical zone geometry.
#[allow(clippy::too_many_arguments)]
fn build_single_gap_descriptor(
    boundary_idx: usize,
    seg_a: AdjSegment,
    seg_b: AdjSegment,
    total_donor: usize,
    sr: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Option<GapDescriptor> {
    let margin_s = cfg.gap_fill_margin_s.max(0.0) as f64;
    if margin_s <= 0.0 {
        return None;
    }
    let gap_start_s = seg_a.master_end_s;
    let gap_end_s = seg_b.master_start_s;
    let gap_s = gap_end_s - gap_start_s;
    if gap_s <= 1.0 / sr {
        return None; // no real gap (HardCut overlap or collapsed boundary)
    }

    // Per-side margin is capped by the segment's own master-time length minus its
    // own fade-in/out zone so gap-fill never overwrites the previous/next splice.
    let segs_i_master_s = seg_a.master_end_s - seg_a.master_start_s;
    let segs_ip1_master_s = seg_b.master_end_s - seg_b.master_start_s;
    let margin_pre_s = margin_s.min((segs_i_master_s - xfade_s).max(0.0));
    let margin_post_s = margin_s.min((segs_ip1_master_s - xfade_s).max(0.0));
    if margin_pre_s <= 0.0 || margin_post_s <= 0.0 {
        tracing::info!(
            track = track_id,
            boundary = boundary_idx,
            "gap-fill skipped: adjacent segment shorter than crossfade — no margin available"
        );
        return None;
    }
    let margin_pre_frames = (margin_pre_s * sr).round() as usize;
    let margin_post_frames = (margin_post_s * sr).round() as usize;

    let pre_donor_end = ((gap_start_s + seg_a.donor_offset_s) * sr).round() as i64;
    let post_donor_start = ((gap_end_s + seg_b.donor_offset_s) * sr).round() as i64;

    let pre_donor_lo = (pre_donor_end - margin_pre_frames as i64).max(0) as usize;
    let pre_donor_hi = (pre_donor_end.max(0) as usize).min(total_donor);
    let post_donor_lo = post_donor_start.max(0) as usize;
    let post_donor_hi =
        ((post_donor_start + margin_post_frames as i64).max(0) as usize).min(total_donor);

    if pre_donor_hi <= pre_donor_lo || post_donor_hi <= post_donor_lo {
        tracing::info!(
            track = track_id,
            boundary = boundary_idx,
            "gap-fill skipped: donor neighbour out of bounds"
        );
        return None;
    }

    let src_pre_s = (pre_donor_hi - pre_donor_lo) as f64 / sr;
    let src_post_s = (post_donor_hi - post_donor_lo) as f64 / sr;
    let zone_n = ((gap_s + src_pre_s + src_post_s) * sr).round() as usize;
    if zone_n == 0 {
        return None;
    }
    let zone_start_s = gap_start_s - src_pre_s;
    let zone_start_frame = (zone_start_s * sr).round() as i64;

    Some(GapDescriptor {
        boundary_idx,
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
    })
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
    skip_boundary_indices: &[usize],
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
        if skip_boundary_indices.contains(&i) {
            continue;
        }
        if let Some(desc) = build_single_gap_descriptor(
            i,
            segments[i],
            segments[i + 1],
            total_donor,
            sr,
            xfade_s,
            cfg,
            track_id,
        ) {
            out.push(desc);
        }
    }
    out
}

/// Materialise one `--smooth-gaps` patch by reading only its pre/post donor margins
/// from `reader`, running speech protection, stretching with coupled WSOLA
/// (falling back to `rubberband` for extreme ratios or very short margins), and
/// building the replacement `mix` window.
fn prepare_gap_patch<R: PcmFrameSource>(
    desc: &GapDescriptor,
    reader: &mut R,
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

    let src_pre_frames = pre_slice.len() / channels;
    let target_pre_frames = (target_pre_s * sr).round() as usize;
    let use_wsola_pre = stretch::can_use_wsola(src_pre_frames, target_pre_frames, sample_rate);
    let stretched_pre = if use_wsola_pre {
        stretch::stretch_wsola_coupled(&pre_slice, channels, sample_rate, target_pre_frames)
    } else {
        match stretch::stretch_to_duration(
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
        }
    };
    drop(pre_slice);

    let src_post_frames = post_slice.len() / channels;
    let target_post_frames = (target_post_s * sr).round() as usize;
    let use_wsola_post = stretch::can_use_wsola(src_post_frames, target_post_frames, sample_rate);
    let stretched_post = if use_wsola_post {
        stretch::stretch_wsola_coupled(&post_slice, channels, sample_rate, target_post_frames)
    } else {
        match stretch::stretch_to_duration(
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
        pre_engine = if use_wsola_pre { "wsola" } else { "rubberband" },
        post_engine = if use_wsola_post { "wsola" } else { "rubberband" },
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

// ═══════════════════════════════════════════════════════════════════════════════
// Parallel block-wise `libopus` encoding (`[6-7/7]` at 48 kHz)
// ═══════════════════════════════════════════════════════════════════════════════

/// Required native sample rate for parallel block-wise Opus encoding.
pub const OPUS_PARALLEL_SAMPLE_RATE: u32 = 48_000;
/// Fixed 20 ms Opus packet size at 48 kHz (`960` samples).
pub const OPUS_PARALLEL_FRAME_SAMPLES: u64 = 960;
/// Preroll packets (`W = 10` = `9600` samples = `200 ms`) decoded/encoded before
/// each internal cut `p_k` so MDCT/SILK/CELT state stabilizes identically.
pub const OPUS_PARALLEL_PREROLL_PACKETS: u64 = 10;
/// Extra safety guard margin (`24_000` samples = `500 ms`) on both sides of the
/// cut/preroll/lookahead window inside a continuous stable dub segment.
pub const OPUS_PARALLEL_CUT_MARGIN_FRAMES: u64 = 24_000;
/// Minimum Master duration (`120.0 s` = `5_760_000` frames at 48 kHz) to enable
/// parallel block-wise Opus encoding.
pub const OPUS_PARALLEL_MIN_DURATION_FRAMES: u64 = 5_760_000;
/// Duration threshold (`240.0 s` = `11_520_000` frames at 48 kHz) below which the
/// target worker count is capped at `3` blocks.
pub const OPUS_PARALLEL_THREE_BLOCK_MAX_FRAMES: u64 = 11_520_000;
/// Search half-window (`±45 s` at 48 kHz) around each ideal cut `k * N_total / K`.
pub const OPUS_PARALLEL_SEARCH_WINDOW_FRAMES: u64 = 45 * 48_000;
/// Minimum packet spacing between consecutive cuts (`p_{k+1} - p_k > W + 50`).
pub const OPUS_PARALLEL_MIN_CUT_SPACING_PACKETS: u64 = OPUS_PARALLEL_PREROLL_PACKETS + 51;
/// Minimum cataloged silence duration (`200 ms`) preferred for split points.
const OPUS_PARALLEL_MIN_SILENCE_S: f64 = 0.200;
/// Maximum half-window (`±10 s`) scanned via streaming RMS fallback when no
/// cataloged silence qualifies in `±45 s`.
const OPUS_PARALLEL_RMS_SCAN_HALF_FRAMES: u64 = 10 * 48_000;
/// Maximum per-worker `WindowedDonorPipe` ring buffer size (`1 MiB`) so 4
/// parallel workers stay strictly low-RAM on Termux ARM64.
const OPUS_PARALLEL_WORKER_WINDOW_BYTES: usize = 1024 * 1024;
/// Progress bar ceiling (`82%`) allocated to parallel Opus chunk encoding before
/// the final Matroska stream-copy remux (`82%..100%`).
pub const OPUS_PARALLEL_ENCODE_PROGRESS_WEIGHT: f32 = 0.82;

/// Eligibility verdict for parallel block-wise Opus encoding in `[6-7/7]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParallelOpusEligibility {
    Eligible {
        target_blocks: usize,
        total_frames: u64,
    },
    Ineligible {
        reason: String,
    },
}

/// Choose the target number of parallel Opus blocks `K`:
/// `K = clamp(available_parallelism / 2, 2, 4)`, capped at `3` for episodes
/// strictly shorter than `240 s` (`11_520_000` frames at 48 kHz).
pub fn choose_parallel_opus_blocks(available_parallelism: usize, total_frames: u64) -> usize {
    let base = (available_parallelism / 2).clamp(2, 4);
    if total_frames < OPUS_PARALLEL_THREE_BLOCK_MAX_FRAMES {
        base.min(3)
    } else {
        base
    }
}

/// Evaluate the static Section 1 eligibility criteria for parallel block-wise
/// `libopus` encoding in `[6-7/7]`.
pub fn check_parallel_opus_eligibility(
    codec: DubCodec,
    sample_rate: u32,
    no_fused_mux: bool,
    fps_filter: Option<&str>,
    master_duration_s: f64,
    available_parallelism: usize,
) -> ParallelOpusEligibility {
    if no_fused_mux {
        return ParallelOpusEligibility::Ineligible {
            reason: "--no-fused-mux is enabled".into(),
        };
    }
    if codec != DubCodec::Opus {
        return ParallelOpusEligibility::Ineligible {
            reason: format!("dub codec is `{}` (parallel chunking requires libopus)", codec.as_token()),
        };
    }
    if sample_rate != OPUS_PARALLEL_SAMPLE_RATE {
        return ParallelOpusEligibility::Ineligible {
            reason: format!(
                "sample_rate is {sample_rate} Hz (parallel Opus requires {} Hz)",
                OPUS_PARALLEL_SAMPLE_RATE
            ),
        };
    }
    if fps_filter.is_some() {
        return ParallelOpusEligibility::Ineligible {
            reason: "FPS audio filter is active (continuous filter state required from sample 0)"
                .into(),
        };
    }
    if !master_duration_s.is_finite() || master_duration_s <= 0.0 {
        return ParallelOpusEligibility::Ineligible {
            reason: "invalid master duration".into(),
        };
    }
    let total_frames = (master_duration_s * f64::from(OPUS_PARALLEL_SAMPLE_RATE))
        .round()
        .max(0.0) as u64;
    if total_frames < OPUS_PARALLEL_MIN_DURATION_FRAMES {
        return ParallelOpusEligibility::Ineligible {
            reason: format!(
                "master duration {:.1}s < 120.0s ({total_frames} < {} frames)",
                master_duration_s, OPUS_PARALLEL_MIN_DURATION_FRAMES
            ),
        };
    }
    let target_blocks = choose_parallel_opus_blocks(available_parallelism, total_frames);
    ParallelOpusEligibility::Eligible {
        target_blocks,
        total_frames,
    }
}

/// Compute the exact `[block_start_frame .. block_end_frame)` global Master frame
/// ranges sent to each of the `K = split_packets.len() + 1` Opus workers:
/// - Block `0`: `[0 .. min(N_total, 960 * (p_1 + 1)))`
/// - Block `k` (`1 <= k < K - 1`): `[960 * (p_k - W) .. min(N_total, 960 * (p_{k+1} + 1)))`
/// - Block `K - 1`: `[960 * (p_{K-1} - W) .. N_total)`
pub fn compute_parallel_opus_block_ranges(
    split_packets: &[u64],
    total_frames: u64,
) -> Vec<(u64, u64)> {
    let k_count = split_packets.len() + 1;
    let mut ranges = Vec::with_capacity(k_count);
    for k in 0..k_count {
        let start = if k == 0 {
            0
        } else {
            OPUS_PARALLEL_FRAME_SAMPLES * (split_packets[k - 1] - OPUS_PARALLEL_PREROLL_PACKETS)
        };
        let end = if k + 1 < k_count {
            total_frames.min(OPUS_PARALLEL_FRAME_SAMPLES * (split_packets[k] + 1))
        } else {
            total_frames
        };
        ranges.push((start, end));
    }
    ranges
}

/// One continuous, fade-free, unity-gain, single-segment dub interval on the
/// Master timeline `[lo .. hi)` where a parallel Opus split neighborhood can safely land.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StableDubSpan {
    lo: u64,
    hi: u64,
    seg_idx: usize,
    m_start: i64,
    donor_start: i64,
}

/// Subtract an excluded half-open interval `[ex_lo .. ex_hi)` from `spans`.
fn subtract_interval_from_spans(spans: Vec<StableDubSpan>, ex_lo: u64, ex_hi: u64) -> Vec<StableDubSpan> {
    if ex_hi <= ex_lo {
        return spans;
    }
    let mut out = Vec::with_capacity(spans.len() + 1);
    for s in spans {
        if ex_hi <= s.lo || ex_lo >= s.hi {
            out.push(s);
        } else {
            if ex_lo > s.lo {
                out.push(StableDubSpan { hi: ex_lo, ..s });
            }
            if ex_hi < s.hi {
                out.push(StableDubSpan { lo: ex_hi, ..s });
            }
        }
    }
    out
}

/// Compute all stable dub spans strictly outside segment fades, segment overlaps,
/// Master fill (`recap`/`extra`/`tail`) zones, and `--smooth-gaps` (`rubberband`) zones.
fn compute_stable_dub_spans(
    seg_frames: &[SegFrames],
    recap_zones: &[MasterRecapZone],
    gap_descs: &[GapDescriptor],
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    total_frames: u64,
    donor_safe_end_frame: Option<u64>,
) -> Vec<StableDubSpan> {
    let total_i64 = total_frames as i64;
    let mut all_spans: Vec<StableDubSpan> = Vec::new();

    for (seg_idx, seg) in seg_frames.iter().enumerate() {
        let fade_in_end = seg.m_start.saturating_add(seg.fade_in_frames as i64);
        let fade_out_start = if seg.fade_out_frames > 0 && seg.seg_len > seg.fade_out_frames {
            seg.m_start
                .saturating_add((seg.seg_len - seg.fade_out_frames) as i64)
        } else {
            seg.m_end
        };
        let lo_i64 = seg.m_start.max(valid_lo_frame).max(fade_in_end).max(0);
        let mut hi_i64 = seg.m_end.min(valid_hi_frame).min(fade_out_start).min(total_i64);

        if let Some(safe_end) = donor_safe_end_frame {
            let max_m_from_donor = seg
                .m_start
                .saturating_add((safe_end as i64).saturating_sub(seg.donor_start));
            hi_i64 = hi_i64.min(max_m_from_donor);
        }
        if hi_i64 <= lo_i64 {
            continue;
        }

        let mut spans = vec![StableDubSpan {
            lo: lo_i64 as u64,
            hi: hi_i64 as u64,
            seg_idx,
            m_start: seg.m_start,
            donor_start: seg.donor_start,
        }];

        // Exclude any overlapping region with another segment (crossfade overlaps).
        for (other_idx, other) in seg_frames.iter().enumerate() {
            if other_idx == seg_idx {
                continue;
            }
            let o_lo = other.m_start.max(valid_lo_frame).max(0) as u64;
            let o_hi = other.m_end.min(valid_hi_frame).min(total_i64).max(0) as u64;
            spans = subtract_interval_from_spans(spans, o_lo, o_hi);
        }

        // Exclude every interior segment splice (including direct reordered
        // `Dub -> Dub` re-seek seams) with an extra 500 ms guard margin on both
        // sides so parallel Opus block cuts `p_k` stay >= 1.0 s isolated from
        // every splice and non-monotonic re-seek transition.
        for pair in seg_frames.windows(2) {
            let s_lo = pair[0]
                .m_end
                .saturating_sub(pair[0].fade_out_frames as i64)
                .min(pair[1].m_start)
                .max(0) as u64;
            let s_hi = pair[1]
                .m_start
                .saturating_add(pair[1].fade_in_frames as i64)
                .max(pair[0].m_end)
                .max(0) as u64;
            let guard_lo = s_lo.saturating_sub(OPUS_PARALLEL_CUT_MARGIN_FRAMES);
            let guard_hi = s_hi
                .saturating_add(OPUS_PARALLEL_CUT_MARGIN_FRAMES)
                .min(total_frames);
            spans = subtract_interval_from_spans(spans, guard_lo, guard_hi);
        }

        // Exclude Master-fill (`recap` / `extra`) zones plus an extra 500 ms guard
        // margin on both edges so parallel Opus block cuts `p_k` stay >= 1.0 s clear
        // of any `Dub <-> Master` crossfade or level-matched boundary.
        for z in recap_zones {
            let z_lo = (z.zone_start_frame().max(0) as u64)
                .saturating_sub(OPUS_PARALLEL_CUT_MARGIN_FRAMES);
            let z_hi = (z.zone_end_frame().max(0) as u64)
                .saturating_add(OPUS_PARALLEL_CUT_MARGIN_FRAMES)
                .min(total_frames);
            spans = subtract_interval_from_spans(spans, z_lo, z_hi);
        }

        // Exclude `--smooth-gaps` (`rubberband`) zones.
        for d in gap_descs {
            let d_lo = d.zone_start_frame.max(0) as u64;
            let d_hi = (d.zone_start_frame + d.zone_n as i64).max(0).min(total_i64) as u64;
            spans = subtract_interval_from_spans(spans, d_lo, d_hi);
        }

        all_spans.extend(spans);
    }

    all_spans.sort_by_key(|s| s.lo);
    all_spans
}

/// Returns the containing [`StableDubSpan`] if the entire cut neighborhood
/// `[960 * (p - W) - 24000 .. 960 * (p + 2) + 24000]` lies strictly within
/// `[0 .. total_frames]` and inside a single continuous stable dub span.
fn find_stable_span_for_packet(
    p: u64,
    total_frames: u64,
    spans: &[StableDubSpan],
) -> Option<StableDubSpan> {
    if p <= OPUS_PARALLEL_PREROLL_PACKETS {
        return None;
    }
    let preroll_start = OPUS_PARALLEL_FRAME_SAMPLES.checked_mul(p - OPUS_PARALLEL_PREROLL_PACKETS)?;
    let neigh_lo = preroll_start.checked_sub(OPUS_PARALLEL_CUT_MARGIN_FRAMES)?;
    let lookahead_end = OPUS_PARALLEL_FRAME_SAMPLES.checked_mul(p.checked_add(2)?)?;
    let neigh_hi = lookahead_end.checked_add(OPUS_PARALLEL_CUT_MARGIN_FRAMES)?;
    if neigh_hi > total_frames {
        return None;
    }
    spans
        .iter()
        .copied()
        .find(|s| s.lo <= neigh_lo && neigh_hi <= s.hi)
}

/// Valid global packet range `[p_min ..= p_max]` inside `span` (clamped to `[win_lo .. win_hi]`).
fn valid_packet_range_in_span(
    span: StableDubSpan,
    win_lo: u64,
    win_hi: u64,
    total_frames: u64,
) -> Option<(u64, u64)> {
    // Require `960 * (p - W) - 24000 >= span.lo` -> `960 * p >= span.lo + 24000 + 960 * W`.
    let min_split_from_span = span
        .lo
        .saturating_add(OPUS_PARALLEL_CUT_MARGIN_FRAMES)
        .saturating_add(OPUS_PARALLEL_FRAME_SAMPLES * OPUS_PARALLEL_PREROLL_PACKETS);
    let min_split = min_split_from_span.max(win_lo);
    let p_min = min_split.div_ceil(OPUS_PARALLEL_FRAME_SAMPLES);

    // Require `960 * (p + 2) + 24000 <= span.hi.min(total_frames)`.
    let hi_bound = span.hi.min(total_frames);
    let need_tail = OPUS_PARALLEL_CUT_MARGIN_FRAMES + 2 * OPUS_PARALLEL_FRAME_SAMPLES;
    if hi_bound < need_tail {
        return None;
    }
    let max_split = (hi_bound - need_tail).min(win_hi);
    let p_max = max_split / OPUS_PARALLEL_FRAME_SAMPLES;

    if p_min <= p_max && p_min > OPUS_PARALLEL_PREROLL_PACKETS {
        Some((p_min, p_max))
    } else {
        None
    }
}

/// Stream a compact donor audio slice over valid packet range `[p_lo ..= p_hi]`
/// inside `span` and return the packet index `p` with the lowest local RMS energy
/// (evaluated over a centered 60 ms = `3 * 960` sample window around `960 * p`).
fn find_lowest_rms_packet_in_span(
    span: StableDubSpan,
    p_lo: u64,
    p_hi: u64,
    target_p: u64,
    source: &mut dyn PcmFrameSource,
) -> Result<Option<(u64, f64)>> {
    if p_lo > p_hi {
        return Ok(None);
    }
    // Cap streaming RMS scan to `±10 s` around the closest point to `target_p`
    // so fallback selection finishes in a few milliseconds with O(1) RAM.
    let center_p = target_p.clamp(p_lo, p_hi);
    let half_pkts = OPUS_PARALLEL_RMS_SCAN_HALF_FRAMES / OPUS_PARALLEL_FRAME_SAMPLES;
    let scan_lo = p_lo.max(center_p.saturating_sub(half_pkts));
    let scan_hi = p_hi.min(center_p.saturating_add(half_pkts));

    let pkt_f = OPUS_PARALLEL_FRAME_SAMPLES as usize;
    let ch = source.channels().max(1);
    let mut buf: Vec<f32> = Vec::new();
    let mut pkt_energies: Vec<f64> = Vec::with_capacity((scan_hi - scan_lo + 3) as usize);

    // Read `[scan_lo - 1 ..= scan_hi + 1]` packet-by-packet (3-packet centered RMS).
    let read_p_lo = scan_lo.saturating_sub(1);
    let read_p_hi = scan_hi + 1;
    let total_pkts = (read_p_hi - read_p_lo + 1) as usize;
    let batch_pkts = 16usize; // ~320 ms per read
    let mut done_pkts = 0usize;
    while done_pkts < total_pkts {
        let take_pkts = (total_pkts - done_pkts).min(batch_pkts);
        let m_frame = (read_p_lo + done_pkts as u64) * OPUS_PARALLEL_FRAME_SAMPLES;
        let donor_frame = span.donor_start + (m_frame as i64 - span.m_start);
        source.read_frames_into(donor_frame, take_pkts * pkt_f, &mut buf)?;
        for j in 0..take_pkts {
            let slice = &buf[j * pkt_f * ch..(j + 1) * pkt_f * ch];
            let sum_sq: f64 = slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
            pkt_energies.push(sum_sq / (slice.len().max(1) as f64));
        }
        done_pkts += take_pkts;
    }

    let mut best: Option<(u64, f64)> = None;
    for p in scan_lo..=scan_hi {
        let idx = (p - read_p_lo) as usize;
        // Centered 3-packet (60 ms) mean square energy around `960 * p`.
        let e_prev = pkt_energies[idx.saturating_sub(1)];
        let e_curr = pkt_energies[idx];
        let e_next = pkt_energies[(idx + 1).min(pkt_energies.len() - 1)];
        let mean_sq = (e_prev + e_curr + e_next) / 3.0;
        let dist = p.abs_diff(target_p) as f64 / (half_pkts.max(1) as f64);
        // Tiny distance tie-breaker (1e-9) prefers cuts closer to `target_p` on digital silence.
        let score = mean_sq + dist * 1e-9;
        let better = match best {
            None => true,
            Some((_, best_score)) => score < best_score,
        };
        if better {
            best = Some((p, score));
        }
    }
    Ok(best)
}

/// Select `K - 1` internal global packet cut indices `p_1 < p_2 < ... < p_{K-1}`
/// for `target_blocks` (`K`) blocks (stepping down `K` to `2` if a higher `K`
/// cannot find clean cuts in all `±45 s` windows).
fn select_parallel_opus_split_points(
    target_blocks: usize,
    total_frames: u64,
    spans: &[StableDubSpan],
    master_silences: &[SilenceInterval],
    mut rms_source: Option<&mut dyn PcmFrameSource>,
) -> Result<Option<(usize, Vec<u64>, Vec<&'static str>)>> {
    let sr = f64::from(OPUS_PARALLEL_SAMPLE_RATE);
    let max_k = target_blocks.clamp(2, 4);

    for k_try in (2..=max_k).rev() {
        let mut cuts: Vec<u64> = Vec::with_capacity(k_try - 1);
        let mut reasons: Vec<&'static str> = Vec::with_capacity(k_try - 1);
        let mut all_ok = true;

        for b in 1..k_try {
            let target_frame = (b as u64).saturating_mul(total_frames) / (k_try as u64);
            let target_p = (target_frame + OPUS_PARALLEL_FRAME_SAMPLES / 2)
                / OPUS_PARALLEL_FRAME_SAMPLES;
            let win_lo = target_frame.saturating_sub(OPUS_PARALLEL_SEARCH_WINDOW_FRAMES);
            let win_hi = target_frame
                .saturating_add(OPUS_PARALLEL_SEARCH_WINDOW_FRAMES)
                .min(total_frames);
            let min_p_from_prev = cuts
                .last()
                .map(|&prev| prev.saturating_add(OPUS_PARALLEL_MIN_CUT_SPACING_PACKETS))
                .unwrap_or(OPUS_PARALLEL_MIN_CUT_SPACING_PACKETS);
            let max_p_from_end = (total_frames / OPUS_PARALLEL_FRAME_SAMPLES)
                .saturating_sub(OPUS_PARALLEL_MIN_CUT_SPACING_PACKETS);

            // Priority 1: midpoint (snapped to nearest 960-sample multiple) of the
            // best detected silence interval (`>= 200 ms`) in `[win_lo .. win_hi]`.
            let mut best_silence: Option<(u64, f64)> = None;
            for iv in master_silences {
                let dur = f64::from(iv.end_s - iv.start_s);
                if dur < OPUS_PARALLEL_MIN_SILENCE_S {
                    continue;
                }
                let mid_s = 0.5 * f64::from(iv.start_s + iv.end_s);
                let mid_frame = (mid_s * sr).round().max(0.0) as u64;
                if mid_frame < win_lo || mid_frame > win_hi {
                    continue;
                }
                let p_mid =
                    (mid_frame + OPUS_PARALLEL_FRAME_SAMPLES / 2) / OPUS_PARALLEL_FRAME_SAMPLES;
                if p_mid < min_p_from_prev || p_mid > max_p_from_end {
                    continue;
                }
                if find_stable_span_for_packet(p_mid, total_frames, spans).is_none() {
                    continue;
                }
                let split_s = (p_mid * OPUS_PARALLEL_FRAME_SAMPLES) as f64 / sr;
                let clearance_s = (split_s - f64::from(iv.start_s))
                    .min(f64::from(iv.end_s) - split_s)
                    .clamp(0.0, 1.0);
                let dist_frac = (p_mid * OPUS_PARALLEL_FRAME_SAMPLES).abs_diff(target_frame) as f64
                    / (OPUS_PARALLEL_SEARCH_WINDOW_FRAMES as f64);
                let score = clearance_s * 2.0 + dur.min(2.0) * 0.5 - dist_frac * 0.8;
                if best_silence.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best_silence = Some((p_mid, score));
                }
            }

            if let Some((p, _)) = best_silence {
                cuts.push(p);
                reasons.push("silence");
                continue;
            }

            // Priority 2: lowest local RMS multiple of 960 inside any stable region in `±45 s`.
            let mut best_rms: Option<(u64, f64)> = None;
            for &span in spans {
                let Some((s_lo, s_hi)) =
                    valid_packet_range_in_span(span, win_lo, win_hi, total_frames)
                else {
                    continue;
                };
                let eff_lo = s_lo.max(min_p_from_prev);
                let eff_hi = s_hi.min(max_p_from_end);
                if eff_lo > eff_hi {
                    continue;
                }
                if let Some(src) = rms_source.as_deref_mut() {
                    if let Some((p, score)) =
                        find_lowest_rms_packet_in_span(span, eff_lo, eff_hi, target_p, src)?
                    {
                        if best_rms.map(|(_, bs)| score < bs).unwrap_or(true) {
                            best_rms = Some((p, score));
                        }
                    }
                } else {
                    // Unit-test path without a PCM reader: pick the closest stable packet to target.
                    let p = target_p.clamp(eff_lo, eff_hi);
                    let dist = p.abs_diff(target_p) as f64;
                    if best_rms.map(|(_, bs)| dist < bs).unwrap_or(true) {
                        best_rms = Some((p, dist));
                    }
                }
            }

            if let Some((p, _)) = best_rms {
                cuts.push(p);
                reasons.push("min-rms");
            } else {
                all_ok = false;
                break;
            }
        }

        if all_ok && cuts.len() == k_try - 1 {
            // Final verification of strict minimum spacing across consecutive cuts.
            let spacing_ok = cuts
                .windows(2)
                .all(|w| w[1].saturating_sub(w[0]) >= OPUS_PARALLEL_MIN_CUT_SPACING_PACKETS);
            if spacing_ok {
                return Ok(Some((k_try, cuts, reasons)));
            }
        }
    }

    Ok(None)
}

/// Complete immutable timeline plan shared read-only across all `K` parallel
/// Opus chunk worker threads.
struct ParallelOpusTimelinePlan {
    total_frames: u64,
    valid_lo_frame: i64,
    valid_hi_frame: i64,
    seg_frames: Vec<SegFrames>,
    recap_zones: Vec<MasterRecapZone>,
    gap_descs: Vec<GapDescriptor>,
    effective_cuts_master_s: Vec<f64>,
    xfade_n: usize,
    split_packets: Vec<u64>,
    block_ranges: Vec<(u64, u64)>,
    split_reasons: Vec<&'static str>,
    pts_offset_frames: i64,
}

/// Verify that every non-trivial zone (`recap_zones`, `gap_descs`, and interior
/// segment splices / silence gaps) is cleanly isolated inside ONE unique block's
/// non-overlapping range (never straddling a split point or preroll/lookahead overlap).
fn verify_zones_isolated_in_blocks(
    block_ranges: &[(u64, u64)],
    seg_frames: &[SegFrames],
    recap_zones: &[MasterRecapZone],
    gap_descs: &[GapDescriptor],
) -> std::result::Result<(), String> {
    let check_zone = |label: &str, z_lo: i64, z_hi: i64| -> std::result::Result<(), String> {
        let lo = z_lo.max(0) as u64;
        let hi = z_hi.max(0) as u64;
        if hi <= lo {
            return Ok(());
        }
        let mut containing = 0usize;
        for &(b_lo, b_hi) in block_ranges {
            let overlaps = lo < b_hi && hi > b_lo;
            if overlaps {
                if lo < b_lo || hi > b_hi {
                    return Err(format!(
                        "{label} [{lo}..{hi}) straddles parallel block boundary [{b_lo}..{b_hi})"
                    ));
                }
                containing += 1;
            }
        }
        if containing != 1 {
            return Err(format!(
                "{label} [{lo}..{hi}) matched {containing} parallel blocks (expected exactly 1)"
            ));
        }
        Ok(())
    };

    for pair in seg_frames.windows(2) {
        let s_lo = pair[0].m_end.saturating_sub(pair[0].fade_out_frames as i64);
        let s_hi = pair[1].m_start.saturating_add(pair[1].fade_in_frames as i64);
        let lo = s_lo.min(pair[1].m_start);
        let hi = s_hi.max(pair[0].m_end);
        check_zone("interior splice/gap", lo, hi)?;
    }
    for z in recap_zones {
        check_zone(
            z.interval_kind(),
            z.zone_start_frame(),
            z.zone_end_frame(),
        )?;
    }
    for d in gap_descs {
        check_zone(
            "smooth-gaps rubberband",
            d.zone_start_frame,
            d.zone_start_frame + d.zone_n as i64,
        )?;
    }
    Ok(())
}

/// Donor source abstraction for parallel Opus workers (supports both compressed
/// `.mka` caches via [`WindowedDonorPipe`] and fallback `.wav` files via
/// [`WavStreamReader`]).
#[derive(Debug, Clone)]
pub enum ParallelOpusDonorInput {
    CachedMka(DirectPipeDubTrack),
    ExtractedWav {
        donor_index: u32,
        wav_path: PathBuf,
        sample_rate: u32,
        channels: u16,
    },
}

impl ParallelOpusDonorInput {
    pub fn donor_index(&self) -> u32 {
        match self {
            Self::CachedMka(t) => t.donor_index,
            Self::ExtractedWav { donor_index, .. } => *donor_index,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        match self {
            Self::CachedMka(t) => t.sample_rate,
            Self::ExtractedWav { sample_rate, .. } => *sample_rate,
        }
    }

    pub fn channels(&self) -> u16 {
        match self {
            Self::CachedMka(t) => t.channels,
            Self::ExtractedWav { channels, .. } => *channels,
        }
    }
}

/// Outcome of attempting parallel block-wise Opus encoding + Ogg Opus stitching.
pub enum ParallelOpusOutcome {
    /// Parallel encode + Ogg Opus stitch succeeded. The caller must stream-copy
    /// `stitched_opus_path` into the final MKV and delete it afterward.
    Stitched {
        stitched_opus_path: PathBuf,
        synced_meta: SyncedDub,
        blocks_used: usize,
        stitch_stats: ogg_opus::StitchOpusStats,
    },
    /// Timeline or runtime constraints required transparent fallback to the
    /// single-stream `[6-7/7]` pipeline.
    Fallback { reason: String },
}

/// Atomic progress tracker coordinating monotonic `[6-7/7]` progress across `K`
/// parallel Opus worker threads (`0%..82%`) and the subsequent final remux (`82%..100%`).
pub struct ParallelOpusProgress<'a> {
    written_frames: AtomicU64,
    total_worker_frames: AtomicU64,
    last_pct: AtomicI32,
    reporter: &'a dyn ProgressReporter,
}

impl<'a> ParallelOpusProgress<'a> {
    pub fn new(total_worker_frames: u64, reporter: &'a dyn ProgressReporter) -> Self {
        Self {
            written_frames: AtomicU64::new(0),
            total_worker_frames: AtomicU64::new(total_worker_frames.max(1)),
            last_pct: AtomicI32::new(-1),
            reporter,
        }
    }

    pub fn set_total_worker_frames(&self, total_worker_frames: u64) {
        self.total_worker_frames
            .store(total_worker_frames.max(1), Ordering::Relaxed);
    }

    fn emit_monotonic(&self, frac: f32) {
        let clamped = frac.clamp(0.0, 1.0);
        let pct = (clamped * 100.0) as i32;
        loop {
            let prev = self.last_pct.load(Ordering::Relaxed);
            if pct <= prev {
                return;
            }
            if self
                .last_pct
                .compare_exchange(prev, pct, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                self.reporter.emit(PipelineEvent::PhaseProgress {
                    id: PhaseId::SpliceAndRemux,
                    fraction: clamped,
                    detail: None,
                });
                return;
            }
        }
    }

    pub fn add_worker_frames(&self, frames: usize) {
        let done = self
            .written_frames
            .fetch_add(frames as u64, Ordering::Relaxed)
            .saturating_add(frames as u64);
        let total = self.total_worker_frames.load(Ordering::Relaxed).max(1);
        let worker_frac = (done as f64 / total as f64).clamp(0.0, 1.0) as f32;
        self.emit_monotonic(worker_frac * OPUS_PARALLEL_ENCODE_PROGRESS_WEIGHT);
    }

    pub fn update_remux_fraction(&self, remux_frac: f32) {
        let clamped = remux_frac.clamp(0.0, 1.0);
        let overall = OPUS_PARALLEL_ENCODE_PROGRESS_WEIGHT
            + (1.0 - OPUS_PARALLEL_ENCODE_PROGRESS_WEIGHT) * clamped;
        self.emit_monotonic(overall);
    }
}

struct ParallelChunkProgressSink<'a, S: PcmBlockSink> {
    inner: S,
    channels: usize,
    progress: &'a ParallelOpusProgress<'a>,
}

impl<S: PcmBlockSink> PcmBlockSink for ParallelChunkProgressSink<'_, S> {
    fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_raw_le_f32_bytes(bytes)?;
        self.progress
            .add_worker_frames(bytes.len() / (4 * self.channels));
        Ok(())
    }

    fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_raw_s16le_bytes(bytes)?;
        self.progress
            .add_worker_frames(bytes.len() / (2 * self.channels));
        Ok(())
    }

    fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
        self.inner.write_samples(samples)?;
        self.progress.add_worker_frames(samples.len() / self.channels);
        Ok(())
    }

    fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
        self.inner.write_silence_frames(frame_count)?;
        self.progress.add_worker_frames(frame_count);
        Ok(())
    }

    fn finalize(self) -> Result<()> {
        self.inner.finalize()
    }
}

/// Donor reader enum used inside each parallel worker thread.
enum WorkerDonorReader {
    Windowed(WindowedDonorPipe),
    Wav(WavStreamReader),
}

impl WorkerDonorReader {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Windowed(p) => p.sample_rate(),
            Self::Wav(r) => r.sample_rate(),
        }
    }

    fn eof_reached_at(&self, donor_frame: u64) -> bool {
        match self {
            Self::Windowed(p) => p
                .eof_total_frames()
                .map(|eof| donor_frame >= eof)
                .unwrap_or(false),
            Self::Wav(r) => donor_frame >= r.frames_u64(),
        }
    }

    fn copy_raw_frames_to<S: PcmBlockSink>(
        &mut self,
        start_frame: u64,
        frame_count: usize,
        retain_from_frame: u64,
        writer: &mut S,
    ) -> Result<usize> {
        match self {
            Self::Windowed(p) => {
                p.copy_raw_frames_to(start_frame, frame_count, retain_from_frame, writer)
            }
            Self::Wav(r) => {
                let avail = r.frames_u64().saturating_sub(start_frame);
                let take = (frame_count as u64).min(avail) as usize;
                if take == 0 {
                    return Ok(0);
                }
                r.copy_raw_frames_to(start_frame, take, writer)?;
                Ok(take)
            }
        }
    }

    fn set_min_retain_frame(&mut self, frame: u64) {
        if let Self::Windowed(p) = self {
            let clamped = frame.min(p.buffered_end_frame());
            p.set_min_retain_frame(clamped);
        }
    }

    fn close(self, allow_early_stop: bool) -> Result<()> {
        match self {
            Self::Windowed(p) => p.close(allow_early_stop),
            Self::Wav(_) => Ok(()),
        }
    }
}

impl PcmFrameSource for WorkerDonorReader {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Windowed(p) => p.sample_rate(),
            Self::Wav(r) => r.sample_rate(),
        }
    }

    fn channels(&self) -> usize {
        match self {
            Self::Windowed(p) => p.channels(),
            Self::Wav(r) => r.channels(),
        }
    }

    fn known_total_frames(&self) -> Option<u64> {
        match self {
            Self::Windowed(p) => p.known_total_frames(),
            Self::Wav(r) => r.known_total_frames(),
        }
    }

    fn read_frames_into(
        &mut self,
        start_frame: i64,
        frame_count: usize,
        dst: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            Self::Windowed(p) => p.read_frames_into(start_frame, frame_count, dst),
            Self::Wav(r) => r.read_frames_into(start_frame, frame_count, dst),
        }
    }
}

/// Build the complete [`ParallelOpusTimelinePlan`] for a single track (supporting
/// both 1-segment and multi-segment / Master-fill timelines), returning `Ok(None)`
/// with a human-readable fallback reason if clean parallel split points cannot be
/// guaranteed.
#[allow(clippy::too_many_arguments)]
fn build_parallel_opus_timeline_plan(
    input: &ParallelOpusDonorInput,
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    cfg: &SpliceConfig,
    target_blocks: usize,
    total_frames: u64,
) -> Result<std::result::Result<ParallelOpusTimelinePlan, String>> {
    let sr = f64::from(OPUS_PARALLEL_SAMPLE_RATE);
    let track_id = input.donor_index();
    let xfade_s = crossfade_s(cfg);
    let xfade_n = (xfade_s * sr).round() as usize;
    let silence_min_s = cfg.silence_min_ms as f32 / 1000.0;
    let radius = f64::from(cfg.snap_radius_s);
    let valid_lo_frame = (f64::from(map.valid_master_start_s) * sr).round() as i64;
    let valid_hi_frame = if cfg.keep_tail {
        total_frames as i64
    } else {
        (f64::from(map.valid_master_end_s) * sr).round() as i64
    };

    // Probe `pts_offset_frames` and approximate donor duration ONCE up front.
    let (pts_offset_frames, donor_est_frames, donor_safe_end_frame) = match input {
        ParallelOpusDonorInput::CachedMka(track) => {
            let pts_off = probe_stream_pts_sample_offset(
                &track.source_path,
                track.stream_index,
                track.sample_rate,
            );
            let dur_s = crate::ffprobe::probe_duration_s(&track.source_path)
                .ok()
                .flatten();
            let est = dur_s
                .filter(|&d| d.is_finite() && d > 0.0)
                .map(|d| (d * sr).floor() as u64);
            let safe_end = dur_s
                .filter(|&d| d.is_finite() && d > 0.0)
                .map(|d| ((d - 2.0).max(0.0) * sr).floor() as u64);
            (pts_off, est, safe_end)
        }
        ParallelOpusDonorInput::ExtractedWav { wav_path, .. } => {
            let info = crate::audio::wav::probe_frames(wav_path)?;
            let safe_end = Some(info.frames.saturating_sub(2 * u64::from(OPUS_PARALLEL_SAMPLE_RATE)));
            (0i64, Some(info.frames), safe_end)
        }
    };

    let mut master_reader = match cfg.master_anchor_wav.as_deref() {
        Some(path) => WavStreamReader::open(path).ok(),
        None => None,
    };

    // Lazily open a planning donor reader only if boundary/onset/valley/RMS reads need it.
    let mut planning_reader: Option<WorkerDonorReader> = None;
    fn ensure_planning_reader<'a>(
        slot: &'a mut Option<WorkerDonorReader>,
        input: &ParallelOpusDonorInput,
        pts_offset_frames: i64,
    ) -> Result<&'a mut WorkerDonorReader> {
        if slot.is_none() {
            let r = match input {
                ParallelOpusDonorInput::CachedMka(track) => {
                    let spec = DonorPipeSpec {
                        source_path: track.source_path.clone(),
                        stream_index: track.stream_index,
                        sample_rate: track.sample_rate,
                        channels: track.channels,
                        pcm_format: DubPcmFormat::S16Le,
                        audio_filter: None,
                        threads: Some(2),
                    };
                    let win = WindowedDonorPipe::spawn_at_frame(
                        &spec,
                        RESEEK_DONOR_WINDOW_BYTES,
                        0,
                        Some(pts_offset_frames),
                    )?;
                    WorkerDonorReader::Windowed(win)
                }
                ParallelOpusDonorInput::ExtractedWav { wav_path, .. } => {
                    WorkerDonorReader::Wav(WavStreamReader::open(wav_path)?)
                }
            };
            *slot = Some(r);
        }
        Ok(slot.as_mut().unwrap())
    }

    let mut segments = build_segments(map);
    let mut effective_cuts_master_s: Vec<f64> = Vec::new();
    let boundary_fades: Vec<BoundaryFade>;

    if segments.len() >= 2 {
        let master_decisions = master_snap_per_boundary(map, master_silences, radius);
        log_master_snaps(map, &master_decisions);

        let local_ranges = collect_dub_silence_ranges(
            map,
            &segments,
            &master_decisions,
            radius,
            f64::from(silence_min_s),
        );
        let reader = ensure_planning_reader(&mut planning_reader, input, pts_offset_frames)?;
        let dub_silences = if local_ranges.is_empty() {
            Vec::new()
        } else {
            vad::detect_silence_in_ranges_from_source(
                reader,
                &local_ranges,
                cfg.silence_db,
                silence_min_s,
            )?
        };
        let strategies = classify_strategies_for_dub(
            map,
            &segments,
            &master_decisions,
            master_silences,
            &dub_silences,
            reader,
            master_reader.as_mut(),
            cfg,
            track_id,
        )?;
        effective_cuts_master_s.reserve(strategies.len());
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
                track = track_id,
                boundary = i,
                boundary_master_s = format!("{:.3}", boundary_s),
                effective_cut_master_s = format!("{:.3}", eff_cut),
                shift_s = format!("{:+.3}", eff_cut - boundary_s),
                delta_s = format!("{:+.3}", delta_s),
                strategy = format!("{:?}", strat),
                "splice strategy (parallel Opus plan)"
            );
        }
        boundary_fades = compute_boundary_fades(&segments, &strategies, reader, xfade_s, cfg)?;
        apply_segment_geometry_with_fades(&mut segments, &strategies, &boundary_fades, xfade_s);
    } else {
        boundary_fades = Vec::new();
    }

    // Build exact integer-frame `SegFrames` identically to `render_and_fill_streaming_to_sink_with_fades_and_intro`.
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
                None => (xfade_n, false),
            }
        } else if has_negative_lead_in || donor_start > 0 {
            let probe_frames = (0.020 * sr).ceil().max(1.0) as usize;
            let reader = ensure_planning_reader(&mut planning_reader, input, pts_offset_frames)?;
            let onset_db = measure_window_db_frames(reader, donor_start, probe_frames)?;
            if onset_db > ADAPTIVE_NON_SILENT_SEAM_DB {
                (xfade_n, true)
            } else {
                (0, false)
            }
        } else {
            (0, false)
        };
        let (fade_out_frames, fade_out_hann) = if idx + 1 < segments.len() {
            match boundary_fades.get(idx) {
                Some(bf) => ((bf.xfade_s * sr).round() as usize, bf.use_hann),
                None => (xfade_n, false),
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

    let mut recap_zones = detect_authorized_master_fill_zones_with_map(
        &segments,
        &seg_frames,
        total_frames as usize,
        valid_lo_frame,
        valid_hi_frame,
        map.donor_intro_end_master_s,
        sr,
        cfg,
        map.is_non_linear() || is_non_linear_active_segments(&segments, cfg),
        Some(map),
    );
    if !recap_zones.is_empty() {
        if let Some(ref source) = cfg.master_recap_source {
            let reader = ensure_planning_reader(&mut planning_reader, input, pts_offset_frames)?;
            let _ = refine_all_master_fill_zones_sorted_by_donor(
                &mut recap_zones,
                source,
                reader,
                &mut seg_frames,
                total_frames as usize,
                valid_lo_frame,
                valid_hi_frame,
                sr,
                cfg,
                track_id,
            );
        }
    }
    let skip_smooth_boundaries: Vec<usize> = recap_zones
        .iter()
        .filter_map(|z| z.boundary_idx)
        .collect();

    let gap_descs = if cfg.smooth_gaps && segments.len() >= 2 {
        let total_donor_for_gaps = donor_est_frames.unwrap_or(u64::MAX) as usize;
        build_gap_descriptors(
            &segments,
            total_donor_for_gaps,
            sr,
            xfade_s,
            cfg,
            track_id,
            &skip_smooth_boundaries,
        )
    } else {
        Vec::new()
    };

    let stable_spans = compute_stable_dub_spans(
        &seg_frames,
        &recap_zones,
        &gap_descs,
        valid_lo_frame,
        valid_hi_frame,
        total_frames,
        donor_safe_end_frame,
    );

    // Check if any boundary will need RMS fallback before spawning a planning reader.
    let silences_only = select_parallel_opus_split_points(
        target_blocks,
        total_frames,
        &stable_spans,
        master_silences,
        None,
    )?;
    let chosen = match silences_only {
        Some((k, cuts, reasons)) if reasons.iter().all(|&r| r == "silence") && k == target_blocks => {
            Some((k, cuts, reasons))
        }
        _ => {
            let reader = ensure_planning_reader(&mut planning_reader, input, pts_offset_frames)?;
            select_parallel_opus_split_points(
                target_blocks,
                total_frames,
                &stable_spans,
                master_silences,
                Some(reader),
            )?
        }
    };

    // Always close the planning reader before launching parallel workers so no
    // extra FFmpeg decoder process lingers in RAM.
    if let Some(reader) = planning_reader.take() {
        let _ = reader.close(true);
    }

    let Some((_k_actual, split_packets, split_reasons)) = chosen else {
        return Ok(Err(
            "no clean stable split points found within ±45s windows".into(),
        ));
    };

    let block_ranges = compute_parallel_opus_block_ranges(&split_packets, total_frames);
    if let Err(reason) =
        verify_zones_isolated_in_blocks(&block_ranges, &seg_frames, &recap_zones, &gap_descs)
    {
        return Ok(Err(reason));
    }

    Ok(Ok(ParallelOpusTimelinePlan {
        total_frames,
        valid_lo_frame,
        valid_hi_frame,
        seg_frames,
        recap_zones,
        gap_descs,
        effective_cuts_master_s,
        xfade_n,
        split_packets,
        block_ranges,
        split_reasons,
        pts_offset_frames,
    }))
}

/// Render an exact global Master frame sub-range `[range_start .. range_end)` of
/// `plan` directly into `writer` with `-threads 1` decoding and zero PCM files on disk.
#[allow(clippy::too_many_arguments)]
fn render_parallel_opus_block_range<S: PcmBlockSink>(
    input: &ParallelOpusDonorInput,
    plan: &ParallelOpusTimelinePlan,
    range_start: u64,
    range_end: u64,
    cfg: &SpliceConfig,
    workspace: &Path,
    mut writer: S,
) -> Result<(f64, Vec<MasterFilledInterval>)> {
    let sr = f64::from(OPUS_PARALLEL_SAMPLE_RATE);
    let channels = input.channels() as usize;
    let track_id = input.donor_index();
    let range_start_i64 = range_start as i64;
    let range_end_i64 = range_end as i64;

    // Determine the exact donor frame needed at the first active segment overlapping
    // `[range_start .. range_end)` so every worker (including block 0 on reordered
    // openings or opening recaps) spawns directly at its target donor frame.
    let initial_donor_frame: u64 = {
        let mut found = 0u64;
        for seg in &plan.seg_frames {
            let eff_lo = seg.m_start.max(plan.valid_lo_frame);
            let eff_hi = seg.m_end.min(plan.valid_hi_frame);
            if eff_hi > eff_lo && eff_hi > range_start_i64 && eff_lo < range_end_i64 {
                let first_m = range_start_i64.max(eff_lo);
                let d = seg.donor_start + (first_m - seg.m_start);
                found = d.max(0) as u64;
                break;
            }
        }
        found
    };

    let mut donor_reader = match input {
        ParallelOpusDonorInput::CachedMka(track) => {
            let spec = DonorPipeSpec {
                source_path: track.source_path.clone(),
                stream_index: track.stream_index,
                sample_rate: track.sample_rate,
                channels: track.channels,
                pcm_format: DubPcmFormat::S16Le,
                audio_filter: None,
                threads: Some(1),
            };
            let win_bytes = if plan.seg_frames.len() <= 1 {
                MIN_DONOR_WINDOW_BYTES
            } else {
                OPUS_PARALLEL_WORKER_WINDOW_BYTES
            };
            WorkerDonorReader::Windowed(WindowedDonorPipe::spawn_at_frame(
                &spec,
                win_bytes,
                initial_donor_frame,
                Some(plan.pts_offset_frames),
            )?)
        }
        ParallelOpusDonorInput::ExtractedWav { wav_path, .. } => {
            WorkerDonorReader::Wav(WavStreamReader::open(wav_path)?)
        }
    };

    // Filter recap zones and gap descriptors strictly contained inside `[range_start .. range_end)`.
    let mut recap_zones: Vec<MasterRecapZone> = plan
        .recap_zones
        .iter()
        .copied()
        .filter(|z| {
            z.zone_start_frame() >= range_start_i64 && z.zone_end_frame() <= range_end_i64
        })
        .collect();
    let mut gap_descs: Vec<GapDescriptor> = plan
        .gap_descs
        .iter()
        .cloned()
        .filter(|d| {
            d.zone_start_frame >= range_start_i64
                && d.zone_start_frame + d.zone_n as i64 <= range_end_i64
        })
        .collect();

    let mut active_patches: Vec<GapPatch> = Vec::new();
    let mut block_out: Vec<f32> = Vec::new();
    let mut donor_buf: Vec<f32> = Vec::new();

    let mut cur = range_start_i64;
    let mut master_recap_filled_s = 0.0_f64;
    let mut master_filled_intervals: Vec<MasterFilledInterval> = Vec::new();

    let render_res: Result<()> = (|| {
        while cur < range_end_i64 {
            // 1. Authorized Master-fill zone (`recap` / `extra`) starting at `cur`.
            if let Some(z_idx) = recap_zones
                .iter()
                .position(|z| !z.handled && cur == z.zone_start_frame())
            {
                recap_zones[z_idx].handled = true;
                let zone = recap_zones[z_idx];
                if let Some(ref source) = cfg.master_recap_source {
                    if let Some(filled_s) = try_stream_master_recap_zone_with_threads(
                        source,
                        &zone,
                        &mut donor_reader,
                        &mut writer,
                        &plan.seg_frames,
                        sr,
                        channels,
                        track_id,
                        Some(1),
                    )? {
                        master_recap_filled_s += filled_s;
                        master_filled_intervals.push(zone.to_filled_interval(sr, filled_s));
                        let end_f = zone.zone_end_frame();
                        active_patches.retain(|p| p.zone_end_frame() > end_f);
                        cur = end_f;
                        continue;
                    }
                }
            }

            // 2. Fast contiguous span paths (pure silence or unity-gain raw s16le passthrough).
            let has_patch_at_cursor = active_patches
                .iter()
                .any(|p| p.zone_start_frame <= cur && p.zone_end_frame() > cur)
                || gap_descs
                    .iter()
                    .any(|d| !d.prepared && d.zone_start_frame <= cur);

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
                        recap_zones
                            .iter()
                            .filter(|z| !z.handled)
                            .map(|z| z.zone_start_frame()),
                    )
                    .filter(|&z| z > cur)
                    .min();

                let mut single_seg: Option<(usize, SegFrames)> = None;
                let mut overlap_count = 0usize;
                for (seg_idx, &seg) in plan.seg_frames.iter().enumerate() {
                    let eff_lo = seg.m_start.max(plan.valid_lo_frame);
                    let eff_hi = seg.m_end.min(plan.valid_hi_frame);
                    if eff_hi <= eff_lo || cur < eff_lo || cur >= eff_hi {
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
                    let mut silence_end = range_end_i64;
                    if let Some(z) = next_patch_start {
                        silence_end = silence_end.min(z);
                    }
                    for &seg in &plan.seg_frames {
                        let eff_lo = seg.m_start.max(plan.valid_lo_frame);
                        let eff_hi = seg.m_end.min(plan.valid_hi_frame);
                        if eff_hi > eff_lo && eff_lo > cur {
                            silence_end = silence_end.min(eff_lo);
                        }
                    }
                    if silence_end > cur {
                        let span_len = (silence_end - cur) as usize;
                        writer.write_silence_frames(span_len)?;
                        active_patches.retain(|p| p.zone_end_frame() > silence_end);
                        cur = silence_end;
                        continue;
                    }
                } else if overlap_count == 1 {
                    let (seg_idx, seg) = single_seg.unwrap();
                    let first_i = (cur - seg.m_start) as usize;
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
                        let fade_end = range_end_i64
                            .min(plan.valid_hi_frame)
                            .min(seg.m_end)
                            .min(seg.m_start + seg.fade_in_frames as i64);
                        if fade_end > cur {
                            single_fade_in_rem = Some((fade_end - cur) as usize);
                        }
                    } else if !in_fade_in && !in_fade_out && src_start >= 0 {
                        let eof_reached = donor_reader.eof_reached_at(src_start as u64);
                        if !eof_reached {
                            let mut raw_end = range_end_i64
                                .min(plan.valid_hi_frame)
                                .min(seg.m_end)
                                .min(seg.m_start + fade_out_start_i as i64);
                            if let Some(z) = next_patch_start {
                                raw_end = raw_end.min(z);
                            }
                            for (other_idx, &other) in plan.seg_frames.iter().enumerate() {
                                if other_idx == seg_idx {
                                    continue;
                                }
                                let eff_lo = other.m_start.max(plan.valid_lo_frame);
                                let eff_hi = other.m_end.min(plan.valid_hi_frame);
                                if eff_hi > eff_lo && eff_lo > cur {
                                    raw_end = raw_end.min(eff_lo);
                                }
                            }
                            if raw_end > cur {
                                let span_len = (raw_end - cur) as usize;
                                // Advance retention floor conservatively: only retain what's needed
                                // for upcoming gap descriptors/recap zones in this block.
                                let retain_floor = compute_worker_safe_retain_frame(
                                    &plan.seg_frames,
                                    &gap_descs,
                                    &recap_zones,
                                    raw_end,
                                    plan.valid_hi_frame,
                                );
                                let got = donor_reader.copy_raw_frames_to(
                                    src_start as u64,
                                    span_len,
                                    retain_floor,
                                    &mut writer,
                                )?;
                                if got > 0 {
                                    let new_end = cur + got as i64;
                                    active_patches.retain(|p| p.zone_end_frame() > new_end);
                                    cur = new_end;
                                    continue;
                                }
                            }
                        } else if seg_idx + 1 == plan.seg_frames.len()
                            && cfg.fill_extended_scenes
                            && cfg.master_recap_source.is_some()
                        {
                            // Rule 3b (post-EOF tail inside final block).
                            let mut tail_end =
                                range_end_i64.min(plan.valid_hi_frame).min(seg.m_end);
                            if let Some(z) = next_patch_start {
                                tail_end = tail_end.min(z);
                            }
                            if tail_end > cur {
                                if let Some(ref source) = cfg.master_recap_source {
                                    if let Some(filled_s) =
                                        try_stream_post_eof_master_tail_with_threads(
                                            source,
                                            cur,
                                            tail_end,
                                            donor_reader.sample_rate(),
                                            channels,
                                            cfg,
                                            &mut writer,
                                            track_id,
                                            Some(1),
                                        )?
                                    {
                                        master_recap_filled_s += filled_s;
                                        master_filled_intervals.push(MasterFilledInterval {
                                            kind: "tail".to_string(),
                                            start_s: cur as f64 / sr,
                                            end_s: tail_end as f64 / sr,
                                            duration_s: filled_s,
                                            gain_db: None,
                                            left_xfade_ms: None,
                                            right_xfade_ms: None,
                                        });
                                        active_patches.retain(|p| p.zone_end_frame() > tail_end);
                                        cur = tail_end;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 3. General `f32` block path (fades, segment crossfade overlaps, or `--smooth-gaps`).
            let mut block_len = STREAM_BLOCK_FRAMES.min((range_end_i64 - cur) as usize);
            if let Some(fade_rem) = single_fade_in_rem {
                block_len = block_len.min(fade_rem);
            }
            if let Some(z_start) = recap_zones
                .iter()
                .filter(|z| !z.handled && z.zone_start_frame() > cur)
                .map(|z| z.zone_start_frame())
                .min()
            {
                block_len = block_len.min((z_start - cur) as usize);
            }
            let block_end = cur + block_len as i64;

            for desc in &mut gap_descs {
                if !desc.prepared && desc.zone_start_frame < block_end {
                    desc.prepared = true;
                    if let Some(patch) = prepare_gap_patch(
                        desc,
                        &mut donor_reader,
                        plan.xfade_n,
                        cfg,
                        workspace,
                        track_id,
                    )? {
                        if patch.zone_end_frame() > cur {
                            active_patches.push(patch);
                        }
                    }
                }
            }
            if active_patches.len() > 1 {
                active_patches.sort_by_key(|p| p.boundary_idx);
            }

            let block_samples = block_len * channels;
            block_out.resize(block_samples, 0.0_f32);
            block_out.fill(0.0_f32);

            for &seg in &plan.seg_frames {
                if seg.m_end <= cur || seg.m_start >= block_end {
                    continue;
                }
                let ov_lo = seg.m_start.max(cur).max(plan.valid_lo_frame);
                let ov_hi = seg.m_end.min(block_end).min(plan.valid_hi_frame);
                if ov_hi <= ov_lo {
                    continue;
                }

                let count = (ov_hi - ov_lo) as usize;
                let first_i = (ov_lo - seg.m_start) as usize;
                let src_start = seg.donor_start + first_i as i64;
                donor_reader.read_frames_into(src_start, count, &mut donor_buf)?;

                let block_offset = (ov_lo - cur) as usize;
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

            for patch in &active_patches {
                patch.apply_to_block(cur, block_end, channels, &mut block_out);
            }
            active_patches.retain(|p| p.zone_end_frame() > block_end);

            writer.write_samples(&block_out)?;
            cur = block_end;
            let retain_floor = compute_worker_safe_retain_frame(
                &plan.seg_frames,
                &gap_descs,
                &recap_zones,
                cur,
                plan.valid_hi_frame,
            );
            donor_reader.set_min_retain_frame(retain_floor);
        }
        writer.finalize()?;
        Ok(())
    })();

    match render_res {
        Ok(()) => {
            let _ = donor_reader.close(true);
            Ok((master_recap_filled_s, master_filled_intervals))
        }
        Err(e) => {
            let _ = donor_reader.close(true);
            Err(e)
        }
    }
}

fn compute_worker_safe_retain_frame(
    seg_frames: &[SegFrames],
    gap_descs: &[GapDescriptor],
    recap_zones: &[MasterRecapZone],
    cursor_m_frame: i64,
    valid_hi_frame: i64,
) -> u64 {
    let mut min_frame: Option<u64> = None;
    let mut consider = |f: i64| {
        let u = f.max(0) as u64;
        min_frame = Some(match min_frame {
            Some(cur) => cur.min(u),
            None => u,
        });
    };

    // Restrict retention to segments/gaps/zones within +2.0 s of `cursor_m_frame`
    // so distant future reordered segments at lower donor frames never pin the ring
    // buffer (`WindowedDonorPipe` performs a sample-accurate backward re-seek instead).
    let horizon_m_frame = cursor_m_frame.saturating_add(2 * OPUS_PARALLEL_SAMPLE_RATE as i64);

    for &sf in seg_frames {
        let eff_hi = sf.m_end.min(valid_hi_frame);
        if eff_hi <= cursor_m_frame || sf.m_start > horizon_m_frame {
            continue;
        }
        let eff_m = cursor_m_frame.max(sf.m_start);
        consider(sf.donor_start + (eff_m - sf.m_start));
    }
    for d in gap_descs {
        if !d.prepared && d.zone_start_frame <= horizon_m_frame {
            consider(d.pre_donor_lo as i64);
            consider(d.post_donor_lo as i64);
        }
    }
    for z in recap_zones {
        if !z.handled && z.zone_start_frame() <= horizon_m_frame {
            if z.left_cf_frames > 0 {
                if let Some(left_idx) = z.left_seg_idx {
                    if let Some(&left_seg) = seg_frames.get(left_idx) {
                        consider(
                            left_seg.donor_start + (z.zone_start_frame() - left_seg.m_start),
                        );
                    }
                }
            }
            if z.right_cf_frames > 0 {
                if let Some(right_idx) = z.right_seg_idx {
                    if let Some(&right_seg) = seg_frames.get(right_idx) {
                        consider(right_seg.donor_start + (z.gap_end_frame - right_seg.m_start));
                    }
                }
            }
        }
    }
    min_frame.unwrap_or(u64::MAX)
}

/// Run the full parallel block-wise `libopus` encode + RFC 7845 Ogg Opus stitch
/// stage for `[6-7/7]`, writing `<workspace>/dub_stitched_<track>.opus` with zero
/// raw PCM files on disk, `K` concurrent Rust worker threads (`-threads 1` on both
/// decoder and `libopus` encoder), and atomic `0%..82%` monotonic progress.
#[allow(clippy::too_many_arguments)]
pub fn encode_dub_parallel_opus_stitched(
    input: &ParallelOpusDonorInput,
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    workspace: &Path,
    cfg: &SpliceConfig,
    bitrate_kbps: Option<u32>,
    opus_complexity: u8,
    target_blocks: usize,
    total_frames: u64,
    progress: &ParallelOpusProgress<'_>,
) -> Result<ParallelOpusOutcome> {
    if cfg.crossfade_ms != clamp_crossfade_ms(cfg) {
        tracing::warn!(
            requested = cfg.crossfade_ms,
            applied = clamp_crossfade_ms(cfg),
            "crossfade_ms clamped to allowed range [1, 50]"
        );
    }

    let plan = match build_parallel_opus_timeline_plan(
        input,
        map,
        master_silences,
        cfg,
        target_blocks,
        total_frames,
    )? {
        Ok(p) => p,
        Err(reason) => return Ok(ParallelOpusOutcome::Fallback { reason }),
    };

    let k_blocks = plan.block_ranges.len();
    let track_id = input.donor_index();
    let channels = input.channels();
    let sample_rate = input.sample_rate();

    let chunk_paths: Vec<PathBuf> = (0..k_blocks)
        .map(|k| workspace.join(format!("opus_chunk_{track_id}_{k}.opus")))
        .collect();
    let stitched_path = workspace.join(format!("dub_stitched_{track_id}.opus"));

    // RAII guard: remove chunk files on early error/panic.
    struct ChunkCleanupGuard<'a>(&'a [PathBuf]);
    impl Drop for ChunkCleanupGuard<'_> {
        fn drop(&mut self) {
            for p in self.0 {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    let _chunk_cleanup = ChunkCleanupGuard(&chunk_paths);

    let split_s_summary: Vec<String> = plan
        .split_packets
        .iter()
        .zip(plan.split_reasons.iter())
        .map(|(&p, &why)| {
            format!(
                "{:.2}s(p={p},{why})",
                (p * OPUS_PARALLEL_FRAME_SAMPLES) as f64 / f64::from(OPUS_PARALLEL_SAMPLE_RATE)
            )
        })
        .collect();
    tracing::info!(
        track = track_id,
        blocks = k_blocks,
        channels,
        sample_rate,
        total_frames,
        pts_offset_frames = plan.pts_offset_frames,
        splits = %split_s_summary.join(", "),
        "starting parallel block-wise libopus [6-7/7] encode"
    );

    let total_worker_frames: u64 = plan
        .block_ranges
        .iter()
        .map(|&(s, e)| e.saturating_sub(s))
        .sum();
    progress.set_total_worker_frames(total_worker_frames);

    // Spawn `K` parallel worker threads (1 decoder `-threads 1` + 1 libopus `-threads 1` per block).
    let worker_results: Vec<Result<(f64, Vec<MasterFilledInterval>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..k_blocks)
            .map(|k| {
                let (b_start, b_end) = plan.block_ranges[k];
                let chunk_path = &chunk_paths[k];
                let plan_ref = &plan;
                scope.spawn(move || -> Result<(f64, Vec<MasterFilledInterval>)> {
                    let encoder = PipeAudioEncoder::spawn_opus_chunk(
                        sample_rate,
                        channels,
                        bitrate_kbps,
                        opus_complexity,
                        chunk_path,
                    )?;
                    let sink = ParallelChunkProgressSink {
                        inner: encoder,
                        channels: channels as usize,
                        progress,
                    };
                    render_parallel_opus_block_range(
                        input,
                        plan_ref,
                        b_start,
                        b_end,
                        cfg,
                        workspace,
                        sink,
                    )
                })
            })
            .collect();

        handles
            .into_iter()
            .enumerate()
            .map(|(k, h)| {
                h.join().unwrap_or_else(|_| {
                    Err(DubsyncError::FfmpegFailed {
                        stderr: format!("parallel Opus worker thread #{k} panicked"),
                    })
                })
            })
            .collect()
    });

    let mut total_recap_filled_s = 0.0_f64;
    let mut all_filled_intervals: Vec<MasterFilledInterval> = Vec::new();
    for res in worker_results {
        let (filled_s, intervals) = res?;
        total_recap_filled_s += filled_s;
        all_filled_intervals.extend(intervals);
    }

    // Stitch the `K` Ogg Opus chunks into `dub_stitched_<track>.opus` and immediately
    // delete each chunk file.
    let stitch_stats = ogg_opus::stitch_opus_chunks(
        &chunk_paths,
        &plan.split_packets,
        OPUS_PARALLEL_PREROLL_PACKETS,
        plan.total_frames,
        &stitched_path,
    )?;

    tracing::info!(
        track = track_id,
        blocks = k_blocks,
        pre_skip = stitch_stats.pre_skip,
        kept_packets = stitch_stats.kept_packets,
        cum_audio_samples = stitch_stats.cum_audio_samples,
        final_granule = stitch_stats.final_granule,
        stitched = %stitched_path.display(),
        "stitched parallel Ogg Opus chunks cleanly"
    );

    Ok(ParallelOpusOutcome::Stitched {
        stitched_opus_path: stitched_path,
        synced_meta: SyncedDub {
            donor_index: track_id,
            wav: PathBuf::new(),
            pre_encoded: true,
            effective_cuts_master_s: plan.effective_cuts_master_s,
            master_recap_filled_s: total_recap_filled_s,
            master_filled_intervals: all_filled_intervals,
        },
        blocks_used: k_blocks,
        stitch_stats,
    })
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            fill_extended_scenes: false,
            reordered_scenes: false,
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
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
            donor_intro_end_master_s: None,
            suppressed_jumps: 0,
            diagnostics: Default::default(),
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
        cfg.fill_extended_scenes = true;
        cfg.fill_recap_from_master = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path.clone(),
            master_anchor_track: 0,
            master_channels: None,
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

        // 2. Recap region [0.5s .. 5.5s] carries level-matched Master audio (zero phase/sample error).
        let r0 = (0.5 * sr as f64) as usize;
        let r1 = (5.5 * sr as f64) as usize;
        let mut dot = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for i in r0 * channels..r1 * channels {
            dot += f64::from(out[i]) * f64::from(master_pcm[i]);
            ref_sq += f64::from(master_pcm[i]) * f64::from(master_pcm[i]);
        }
        let fitted_gain = (dot / ref_sq.max(1e-12)) as f32;
        assert!(
            fitted_gain > 0.50 && fitted_gain < 1.50,
            "recap fitted gain should stay near unity when levels are close, got {fitted_gain:.3}"
        );
        let mut max_recap_err = 0.0_f32;
        for i in r0 * channels..r1 * channels {
            max_recap_err = max_recap_err.max((out[i] - master_pcm[i] * fitted_gain).abs());
        }
        assert!(
            max_recap_err < 0.005,
            "recap [0.5..5.5s] must match level-matched master audio, max_err={max_recap_err}, gain={fitted_gain:.3}"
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
            master_channels: None,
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
            master_channels: None,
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

        // 2. Mid-episode confirmed extra scene (t = 600 s, Delta_master - Delta_donor = 8.0 s >= 2.0 s):
        //    Rule 3a authorizes Master audio fill; whereas a short gap (< 2.0 s) stays silence.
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
        // Default (`fill_extended_scenes = false`) must NOT authorize mid-episode extra fill!
        assert!(
            detect_initial_master_recap_zone(
                &mid_segs,
                &mid_seg_frames,
                (1200.0 * sr as f64) as usize,
                0,
                (1200.0 * sr as f64) as i64,
                sr as f64,
                &cfg,
            )
            .is_none(),
            "mid-episode 8.0s gap must stay silence/gap-fill by default (fill_extended_scenes = false)"
        );

        // Opt-in (`--fill-extended-scenes`): Rule 3a authorizes the 8.0s extra scene.
        cfg.fill_extended_scenes = true;
        let mid_zone = detect_initial_master_recap_zone(
            &mid_segs,
            &mid_seg_frames,
            (1200.0 * sr as f64) as usize,
            0,
            (1200.0 * sr as f64) as i64,
            sr as f64,
            &cfg,
        )
        .expect("confirmed mid-episode 8.0s extra scene must be authorized when fill_extended_scenes = true");
        assert_eq!(mid_zone.reason, "extended_scene_gap");
        assert!(
            ((mid_zone.gap_end_frame - mid_zone.gap_start_frame) as f64 / sr as f64 - 8.0).abs()
                < 0.05
        );

        // Short mid-episode gap (< 2.0 s) must NEVER trigger master fill (stays silence).
        let short_mid_segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 599.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 600.2,
                master_end_s: 1200.0,
                donor_offset_s: -1.2,
            },
        ];
        let short_mid_frames = vec![
            SegFrames {
                m_start: 0,
                m_end: (599.0 * sr as f64) as i64,
                donor_start: 0,
                seg_len: (599.0 * sr as f64) as usize,
                fade_in_frames: 0,
                fade_out_frames: 160,
                fade_in_hann: false,
                fade_out_hann: false,
            },
            SegFrames {
                m_start: (600.2 * sr as f64) as i64,
                m_end: (1200.0 * sr as f64) as i64,
                donor_start: (599.0 * sr as f64) as i64,
                seg_len: (599.8 * sr as f64) as usize,
                fade_in_frames: 160,
                fade_out_frames: 0,
                fade_in_hann: false,
                fade_out_hann: false,
            },
        ];
        assert!(
            detect_initial_master_recap_zone(
                &short_mid_segs,
                &short_mid_frames,
                (1200.0 * sr as f64) as usize,
                0,
                (1200.0 * sr as f64) as i64,
                sr as f64,
                &cfg,
            )
            .is_none(),
            "short mid-episode gap (1.2s < 2.0s) must stay silence"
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

        // Recap gap [4.2..9.8s] carries level-matched master audio!
        let g0 = (4.2 * sr as f64) as usize;
        let g1 = (9.8 * sr as f64) as usize;
        let mut dot = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for i in g0 * channels..g1 * channels {
            dot += f64::from(out_b[i]) * f64::from(master_pcm[i]);
            ref_sq += f64::from(master_pcm[i]) * f64::from(master_pcm[i]);
        }
        let fitted_gain = (dot / ref_sq.max(1e-12)) as f32;
        assert!(
            fitted_gain > 0.40 && fitted_gain < 1.50,
            "Case B fitted gain must match dub RMS cleanly, got {fitted_gain:.3}"
        );
        let mut max_gap_err = 0.0_f32;
        for i in g0 * channels..g1 * channels {
            max_gap_err = max_gap_err.max((out_b[i] - master_pcm[i] * fitted_gain).abs());
        }
        assert!(
            max_gap_err < 0.005,
            "Case B recap gap [4.2..9.8s] must match level-matched master audio, max_err={max_gap_err}, gain={fitted_gain:.3}"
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
            map.donor_intro_end_master_s,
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
            None,
            None,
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
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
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
            master_channels: None,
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

    /// Capturing `PcmBlockSink` mirroring `PipeAudioEncoder` (`F32Le` mode) so tests
    /// can prove 0-bit / `max_abs_diff == 0` parity on the exact raw `f32le` stream
    /// delivered to AC3/EAC3/AAC/FLAC encoders.
    struct CapturingF32Sink {
        out: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
        channels: usize,
    }

    impl CapturingF32Sink {
        fn new(channels: usize) -> (Self, std::sync::Arc<std::sync::Mutex<Vec<f32>>>) {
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

    impl PcmBlockSink for CapturingF32Sink {
        fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            for c in bytes.chunks_exact(4) {
                guard.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(())
        }

        fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            for c in bytes.chunks_exact(2) {
                guard.push(i16::from_le_bytes([c[0], c[1]]) as f32 * S16_TO_F32_SCALE);
            }
            Ok(())
        }

        fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            guard.extend_from_slice(samples);
            Ok(())
        }

        fn write_silence_frames(&mut self, frame_count: usize) -> Result<()> {
            let mut guard = self.out.lock().unwrap();
            let new_len = guard.len() + frame_count * self.channels;
            guard.resize(new_len, 0.0_f32);
            Ok(())
        }

        fn finalize(self) -> Result<()> {
            Ok(())
        }
    }

    /// Compare disk `apply_to_dubs` (`RawS16Le` OR `RawF32Le`) vs. multi-segment
    /// streaming `apply_to_dubs_multi_segment_pipe_with_pcm` (`.mka -> WindowedDonorPipe`)
    /// on the exact same donor audio, proving:
    /// 1. `output_stream.len() == output_disk.len()`
    /// 2. `max_abs_diff == 0.0` AND bit-identical `f32::to_bits()` for every sample
    /// 3. Bit-identical `effective_cuts_master_s` and `master_recap_filled_s`
    /// 4. Bit-identical raw PCM (`s16le` for Opus OR `f32le` for AC3/EAC3/AAC/FLAC)
    ///    delivered directly to `PipeAudioEncoder` (`CapturingS16Sink` / `CapturingF32Sink`).
    #[allow(clippy::too_many_arguments)]
    fn assert_multi_segment_pipe_matches_disk_bit_exact(
        label: &str,
        donor_disk_wav: &Path,
        donor_mka: &Path,
        sr: u32,
        channels: u16,
        pcm_format: DubPcmFormat,
        map: &OffsetMap,
        master_silences: &[SilenceInterval],
        cfg: &SpliceConfig,
    ) {
        let dir = tempfile::tempdir().expect("tempdir");
        let disk_dir = dir.path().join("disk");
        let pipe_dir = dir.path().join("pipe");
        std::fs::create_dir_all(&disk_dir).unwrap();
        std::fs::create_dir_all(&pipe_dir).unwrap();

        let mut cfg_wav = cfg.clone();
        cfg_wav.direct_encode = None;

        // 1. Disk reference via `apply_to_dubs`.
        let disk_synced = apply_to_dubs(
            &[ExtractedDub {
                donor_index: 1,
                wav: donor_disk_wav.to_path_buf(),
            }],
            map,
            master_silences,
            &disk_dir,
            &cfg_wav,
            &NullReporter,
        )
        .unwrap_or_else(|e| panic!("{label}: disk apply_to_dubs failed: {e}"));

        // 2. Multi-segment streaming via `.mka -> WindowedDonorPipe`.
        let pipe_synced = apply_to_dubs_multi_segment_pipe_with_pcm(
            &[DirectPipeDubTrack {
                donor_index: 1,
                source_path: donor_mka.to_path_buf(),
                stream_index: 0,
                sample_rate: sr,
                channels,
                remove_source_after: false,
            }],
            map,
            master_silences,
            &pipe_dir,
            &cfg_wav,
            pcm_format,
            None,
            false,
            Some(2),
            &NullReporter,
        )
        .unwrap_or_else(|e| panic!("{label}: multi-segment pipe apply failed: {e}"));

        assert_eq!(disk_synced.len(), 1);
        assert_eq!(pipe_synced.len(), 1);
        assert_eq!(
            pipe_synced[0].effective_cuts_master_s.len(),
            disk_synced[0].effective_cuts_master_s.len(),
            "{label}: effective_cuts_master_s count mismatch"
        );
        for (b, (&p_cut, &d_cut)) in pipe_synced[0]
            .effective_cuts_master_s
            .iter()
            .zip(disk_synced[0].effective_cuts_master_s.iter())
            .enumerate()
        {
            assert_eq!(
                p_cut.to_bits(),
                d_cut.to_bits(),
                "{label}: boundary {b} effective cut mismatch (pipe={p_cut} vs disk={d_cut})"
            );
        }
        assert_eq!(
            pipe_synced[0].master_recap_filled_s.to_bits(),
            disk_synced[0].master_recap_filled_s.to_bits(),
            "{label}: master_recap_filled_s mismatch (pipe={} vs disk={})",
            pipe_synced[0].master_recap_filled_s,
            disk_synced[0].master_recap_filled_s
        );

        let disk_pcm = crate::audio::wav::read_interleaved_f32(&disk_synced[0].wav)
            .expect("read disk output");
        let pipe_pcm = crate::audio::wav::read_interleaved_f32(&pipe_synced[0].wav)
            .expect("read pipe output");
        assert_eq!(
            pipe_pcm.samples.len(),
            disk_pcm.samples.len(),
            "{label}: output length mismatch (pipe={} vs disk={})",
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
                "{label}: f32 bit mismatch at sample {i} (frame {}) (pipe={p} vs disk={d})",
                i / channels as usize
            );
        }
        assert_eq!(max_abs_diff, 0.0, "{label}: max_abs_diff must be 0");

        // 3. Also prove 0-bit parity on the exact raw PCM stream delivered to `PipeAudioEncoder`
        //    (`s16le` for Opus, `f32le` for AC3/EAC3/AAC/FLAC).
        let xfade_s = crossfade_s(cfg);
        let radius = cfg.snap_radius_s as f64;
        let silence_min_s = cfg.silence_min_ms as f32 / 1000.0;
        let master_decisions = master_snap_per_boundary(map, master_silences, radius);

        let mut disk_reader = WavStreamReader::open(donor_disk_wav).expect("open disk wav");
        let mut disk_segments = build_segments(map);
        let local_ranges = collect_dub_silence_ranges(
            map,
            &disk_segments,
            &master_decisions,
            radius,
            silence_min_s as f64,
        );
        let dub_silences = if local_ranges.is_empty() {
            Vec::new()
        } else {
            vad::detect_silence_in_ranges(
                &mut disk_reader,
                &local_ranges,
                cfg.silence_db,
                silence_min_s,
            )
            .expect("disk vad")
        };
        let strategies = classify_strategies_for_dub(
            map,
            &disk_segments,
            &master_decisions,
            master_silences,
            &dub_silences,
            &mut disk_reader,
            None,
            &cfg_wav,
            1,
        )
        .expect("disk classify");
        let boundary_fades =
            compute_boundary_fades(&disk_segments, &strategies, &mut disk_reader, xfade_s, &cfg_wav)
                .expect("disk fades");
        apply_segment_geometry_with_fades(&mut disk_segments, &strategies, &boundary_fades, xfade_s);

        let plan = assess_multi_segment_streaming(
            map,
            master_silences,
            sr,
            channels,
            pcm_format,
            &cfg_wav,
        );
        assert!(plan.can_stream, "{label}: expected streamable plan: {plan:?}");
        let raw_pipe = DonorDubPipe::spawn(donor_mka, 0, sr, channels, pcm_format, None, Some(2))
            .expect("spawn raw DonorDubPipe");
        let mut win_pipe = WindowedDonorPipe::new(raw_pipe, plan.window_bytes);
        let scout = LazyScoutPipe {
            source_path: donor_mka.to_path_buf(),
            stream_index: 0,
            sample_rate: sr,
            channels,
            pcm_format,
            audio_filter: None,
            fps_seek_spec: None,
            decode_threads: Some(2),
            cached_pts_offset: None,
            pipe: None,
        };

        match pcm_format {
            DubPcmFormat::S16Le => {
                assert!(disk_reader.is_raw_s16le());
                let (disk_sink, disk_s16) = CapturingS16Sink::new(channels as usize);
                render_and_fill_streaming_to_sink_with_fades(
                    &mut disk_reader,
                    disk_sink,
                    &disk_segments,
                    &boundary_fades,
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
                render_multi_segment_from_windowed_pipe(
                    &mut win_pipe,
                    scout,
                    pipe_sink,
                    map,
                    master_silences,
                    master_decisions,
                    None,
                    xfade_s,
                    &cfg_wav,
                    &pipe_dir,
                    1,
                )
                .expect("pipe s16 sink render");
                let allow_early = !win_pipe.hit_eof();
                win_pipe.close(allow_early).expect("close win pipe");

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
            DubPcmFormat::F32Le => {
                assert!(disk_reader.is_raw_f32le());
                let (disk_sink, disk_f32) = CapturingF32Sink::new(channels as usize);
                render_and_fill_streaming_to_sink_with_fades(
                    &mut disk_reader,
                    disk_sink,
                    &disk_segments,
                    &boundary_fades,
                    map.master_duration_s as f64,
                    map.valid_master_start_s as f64,
                    map.valid_master_end_s as f64,
                    xfade_s,
                    &cfg_wav,
                    &disk_dir,
                    1,
                )
                .expect("disk f32 sink render");

                let (pipe_sink, pipe_f32) = CapturingF32Sink::new(channels as usize);
                render_multi_segment_from_windowed_pipe(
                    &mut win_pipe,
                    scout,
                    pipe_sink,
                    map,
                    master_silences,
                    master_decisions,
                    None,
                    xfade_s,
                    &cfg_wav,
                    &pipe_dir,
                    1,
                )
                .expect("pipe f32 sink render");
                let allow_early = !win_pipe.hit_eof();
                win_pipe.close(allow_early).expect("close win pipe");

                let d_f32 = disk_f32.lock().unwrap();
                let p_f32 = pipe_f32.lock().unwrap();
                assert_eq!(
                    p_f32.len(),
                    d_f32.len(),
                    "{label}: raw f32le sample count mismatch (pipe={} vs disk={})",
                    p_f32.len(),
                    d_f32.len()
                );
                for (i, (&a, &b)) in p_f32.iter().zip(d_f32.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label}: raw f32le bit mismatch at sample {i} (pipe={a} vs disk={b})"
                    );
                }
            }
        }
    }

    fn has_ffmpeg_for_tests() -> bool {
        crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// Build a rich multi-segment donor audio buffer containing broadband ambient
    /// texture (high ZCR so `--smooth-gaps` stretches it rather than classifying as
    /// speech!), distinct per-channel harmonic cues, and configurable silence pockets.
    fn synthesize_ambient_with_silences(
        sr: u32,
        channels: u16,
        duration_s: f64,
        silent_windows_s: &[(f64, f64)],
    ) -> Vec<f32> {
        let frames = (duration_s * sr as f64).round() as usize;
        let ch = channels as usize;
        let mut out = Vec::with_capacity(frames * ch);
        let mut rng: u64 = 0x517c_c1b7_2722_0a95;
        for f in 0..frames {
            let t = f as f64 / sr as f64;
            let is_silent = silent_windows_s
                .iter()
                .any(|&(lo, hi)| t >= lo && t < hi);
            for c in 0..ch {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let white = ((rng >> 33) as f32 / (u32::MAX as f32) - 0.5) * 2.0;
                let v = if is_silent {
                    0.0_f32
                } else {
                    let tone = (2.0 * std::f64::consts::PI * (310.0 + 55.0 * c as f64) * t).sin()
                        as f32;
                    // ~ -28 dBFS ambient noise + subtle tone (high ZCR -> Verdict::Ambient).
                    white * 0.045 + tone * 0.015
                };
                out.push(v);
            }
        }
        out
    }

    fn mux_wav_to_mka_and_extract_both_formats(
        dir: &Path,
        tag: &str,
        src_f32_wav: &Path,
        codec_args: &[&str],
    ) -> (PathBuf, PathBuf, PathBuf) {
        let mka = dir.join(format!("{tag}.mka"));
        let status = crate::binpath::ffmpeg_command()
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(src_f32_wav)
            .args(codec_args)
            .args(["-f", "matroska"])
            .arg(&mka)
            .output()
            .expect("mux mka");
        assert!(
            status.status.success(),
            "mux {tag}.mka failed: {}",
            String::from_utf8_lossy(&status.stderr)
        );
        let wav_s16 = dir.join(format!("{tag}_s16.wav"));
        let wav_f32 = dir.join(format!("{tag}_f32.wav"));
        crate::ffmpeg::extract_dub_with_options(&mka, 0, &wav_s16, Some(2), DubPcmFormat::S16Le)
            .expect("extract s16le ref");
        crate::ffmpeg::extract_dub_with_options(&mka, 0, &wav_f32, Some(2), DubPcmFormat::F32Le)
            .expect("extract f32le ref");
        (mka, wav_s16, wav_f32)
    }

    /// Scenario 1: 4 segments (3 commercial cuts: positive jumps in donor + `--crossfade-ms 10`),
    /// exercising both silent seams (10 ms sin) and active seams (adaptive 35 ms Hann) across
    /// `RawS16Le` (Opus) and `F32Le` (AC3/EAC3/AAC/FLAC).
    #[test]
    fn multi_segment_commercial_cuts_bit_exact_s16le_and_f32le() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping commercial-cut parity test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        // 16.0 s donor with silence pockets at [2.8..3.3s] and [10.0..10.6s] (active at boundary #1).
        let samples = synthesize_ambient_with_silences(
            sr,
            channels,
            16.0,
            &[(2.8, 3.3), (10.0, 10.6)],
        );
        let src_wav = dir.path().join("src_comm.wav");
        wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
            .expect("write src");

        let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
            dir.path(),
            "comm_ac3",
            &src_wav,
            &["-c:a", "ac3", "-b:a", "192k"],
        );

        // 4 segments: 3 commercial cuts (+1.8s, +2.4s, +0.9s).
        let map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 3.0, donor_offset_s: 0.0 },
                Segment { master_start_s: 3.0, master_end_s: 6.0, donor_offset_s: 1.8 },
                Segment { master_start_s: 6.0, master_end_s: 8.5, donor_offset_s: 4.2 },
                Segment { master_start_s: 8.5, master_end_s: 10.5, donor_offset_s: 5.1 },
            ],
            master_duration_s: 10.5,
            anchor_count: 40,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 10.5,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let master_silences = vec![
            SilenceInterval { start_s: 2.7, end_s: 3.3 },
            SilenceInterval { start_s: 8.3, end_s: 8.7 },
        ];
        let mut cfg = test_splice_cfg();
        cfg.crossfade_ms = 10;
        cfg.snap_radius_s = 2.0;

        assert_multi_segment_pipe_matches_disk_bit_exact(
            "commercial_cuts_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &master_silences,
            &cfg,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "commercial_cuts_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &master_silences,
            &cfg,
        );
    }

    /// Scenario 2: 3 segments with extended scenes in Master (`delta < 0`), testing BOTH
    /// `--smooth-gaps true` (`margin=0.6`, `max_ratio=1.1`, `silence_fade_ms=30`) AND
    /// `--smooth-gaps false`, bit-exact in `RawS16Le` and `F32Le`.
    #[test]
    fn multi_segment_extended_scenes_smooth_gaps_true_and_false_bit_exact() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping extended-scene parity test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let samples = synthesize_ambient_with_silences(sr, channels, 12.0, &[]);
        let src_wav = dir.path().join("src_ext.wav");
        wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
            .expect("write src");

        let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
            dir.path(),
            "ext_eac3",
            &src_wav,
            &["-c:a", "eac3", "-b:a", "256k"],
        );

        // 3 segments with two extended scenes in master (delta = -1.0s and -0.8s).
        let map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 4.0, donor_offset_s: 0.0 },
                Segment { master_start_s: 4.0, master_end_s: 8.5, donor_offset_s: -1.0 },
                Segment { master_start_s: 8.5, master_end_s: 12.5, donor_offset_s: -1.8 },
            ],
            master_duration_s: 12.5,
            anchor_count: 30,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 12.5,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let master_silences = vec![
            SilenceInterval { start_s: 3.2, end_s: 4.8 },
            SilenceInterval { start_s: 7.9, end_s: 9.2 },
        ];

        // 2a: --smooth-gaps true with exact requested flags.
        let mut cfg_smooth = test_splice_cfg();
        cfg_smooth.smooth_gaps = true;
        cfg_smooth.gap_fill_margin_s = 0.6;
        cfg_smooth.gap_fill_max_ratio = 1.1;
        cfg_smooth.gap_fill_silence_fade_ms = 30;
        cfg_smooth.snap_radius_s = 2.0;

        assert_multi_segment_pipe_matches_disk_bit_exact(
            "extended_smooth_true_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &master_silences,
            &cfg_smooth,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "extended_smooth_true_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &master_silences,
            &cfg_smooth,
        );

        // 2b: --smooth-gaps false.
        let mut cfg_nosmooth = cfg_smooth.clone();
        cfg_nosmooth.smooth_gaps = false;
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "extended_smooth_false_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &master_silences,
            &cfg_nosmooth,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "extended_smooth_false_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &master_silences,
            &cfg_nosmooth,
        );
    }

    /// Scenario 3: `per-dub fallback` silence snap resolved Just-In-Time (zero master
    /// silences -> forces BOTH positive-delta dub cut search AND negative-delta dub
    /// silence snap JIT), plus verifying wide-radius 5.1 lazy scout pipe parity!
    #[test]
    fn multi_segment_per_dub_fallback_jit_silence_snap_bit_exact() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping per-dub fallback parity test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 6u16; // 5.1 surround to also exercise wider RAM math & scout path
        // Place genuine deep silence pockets in the donor dub away from raw segment
        // boundaries so JIT per-dub fallback must discover and snap into them!
        let samples = synthesize_ambient_with_silences(
            sr,
            channels,
            16.0,
            &[(3.4, 4.9), (9.2, 10.2)],
        );
        let src_wav = dir.path().join("src_fallback_51.wav");
        wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
            .expect("write src");

        let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
            dir.path(),
            "fallback_51_ac3",
            &src_wav,
            &["-c:a", "ac3", "-b:a", "384k"],
        );

        // Boundary 0: delta = +1.0s at m=4.0 (donor silence [3.4..4.9s] snaps cut!).
        // Boundary 1: delta = -1.2s at m=8.8 (donor mid_off = +0.4 -> 9.2s inside silence [9.2..10.2s]!).
        let map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 4.0, donor_offset_s: 0.0 },
                Segment { master_start_s: 4.0, master_end_s: 8.8, donor_offset_s: 1.0 },
                Segment { master_start_s: 8.8, master_end_s: 13.0, donor_offset_s: -0.2 },
            ],
            master_duration_s: 13.0,
            anchor_count: 35,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 13.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let empty_master_silences: Vec<SilenceInterval> = Vec::new();
        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 3.0;
        cfg.smooth_gaps = true;
        cfg.gap_fill_margin_s = 0.5;

        assert_multi_segment_pipe_matches_disk_bit_exact(
            "per_dub_fallback_51_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &empty_master_silences,
            &cfg,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "per_dub_fallback_51_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &empty_master_silences,
            &cfg,
        );

        // Also force wide `snap_radius_s = 30.0` on 5.1 F32Le so `LazyScoutPipe` activates
        // (`assess_multi_segment_streaming` keeps `main_pipe <= 12 MiB` + `512 KiB` scout),
        // proving bit-exact parity through the lazy scout path too!
        let mut cfg_wide = cfg.clone();
        cfg_wide.snap_radius_s = 30.0;
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "per_dub_fallback_51_wide_scout_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &empty_master_silences,
            &cfg_wide,
        );
    }

    /// Scenario 4: Initial exclusive Master recap (`offset <= -5.0s` with
    /// `--fill-recap-from-master true`, 30 ms Hann crossfade into Segment 0) combined
    /// with multiple subsequent segments + `--keep-tail` `true` and `false`!
    #[test]
    fn multi_segment_recap_fill_and_keep_tail_true_false_bit_exact() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping recap+multi-segment parity test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;

        let donor_samples = synthesize_ambient_with_silences(sr, channels, 10.0, &[(4.8, 5.4)]);
        let src_donor = dir.path().join("src_recap_donor.wav");
        wav::write_interleaved_f32(&src_donor, &donor_samples, &float_spec(channels, sr))
            .expect("write donor");
        let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
            dir.path(),
            "recap_multi_ac3",
            &src_donor,
            &["-c:a", "ac3", "-b:a", "192k"],
        );

        // Master audio for `--fill-recap-from-master true` (18 s).
        let master_frames = (18.0 * sr as f64) as usize;
        let mut master_i16 = Vec::with_capacity(master_frames * channels as usize);
        for f in 0..master_frames {
            let t = f as f64 / sr as f64;
            for c in 0..channels as usize {
                let freq = 420.0 + 60.0 * c as f64;
                let v = ((2.0 * std::f64::consts::PI * freq * t).sin() * 11_000.0).round() as i16;
                master_i16.push(v);
            }
        }
        let master_wav = dir.path().join("master_recap.wav");
        write_s16le_wav_file(&master_wav, sr, channels, &master_i16);

        // Case A recap (`off0 = -5.5s <= -5.0s`) + 3 segments (commercial cut + extended scene)
        // + tail-out region `[13.5..15.5s]` where donor ends inside tail-out when keep_tail=true!
        let map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 9.0, donor_offset_s: -5.5 },
                Segment { master_start_s: 9.0, master_end_s: 11.5, donor_offset_s: -4.2 },
                Segment { master_start_s: 11.5, master_end_s: 13.5, donor_offset_s: -5.0 },
            ],
            master_duration_s: 15.5,
            anchor_count: 45,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 5.5,
            valid_master_end_s: 13.5,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let master_silences = vec![
            SilenceInterval { start_s: 11.0, end_s: 12.1 },
        ];

        let mut cfg_tail_false = test_splice_cfg();
        cfg_tail_false.fill_recap_from_master = true;
        cfg_tail_false.master_recap_source = Some(MasterRecapSource {
            master_file: master_wav.clone(),
            master_anchor_track: 0,
            master_channels: None,
        });
        cfg_tail_false.smooth_gaps = true;
        cfg_tail_false.gap_fill_margin_s = 0.5;
        cfg_tail_false.snap_radius_s = 1.5;
        cfg_tail_false.keep_tail = false;

        assert_multi_segment_pipe_matches_disk_bit_exact(
            "recap_multi_keep_tail_false_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &master_silences,
            &cfg_tail_false,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "recap_multi_keep_tail_false_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &master_silences,
            &cfg_tail_false,
        );

        let mut cfg_tail_true = cfg_tail_false.clone();
        cfg_tail_true.keep_tail = true;
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "recap_multi_keep_tail_true_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &master_silences,
            &cfg_tail_true,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "recap_multi_keep_tail_true_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &master_silences,
            &cfg_tail_true,
        );
    }

    /// Scenario 5: Real FFmpeg validation across AAC, AC3, EAC3, and Opus streams
    /// remuxed via `-c:a copy` into `.mka` in a multi-segment flow (0 samples drift,
    /// 0 bytes of `.wav`/`.raw` created in `$TMPDIR`, immediate `.mka` deletion)
    /// PLUS automatic safe fallback when an `OffsetMap` has a reverse jump > 16 MiB.
    #[test]
    fn multi_segment_real_ffmpeg_codecs_aac_ac3_eac3_opus_and_reverse_jump_fallback() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping real-codec multi-segment test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        let samples = synthesize_ambient_with_silences(sr, channels, 10.0, &[(2.9, 3.2)]);
        let src_wav = dir.path().join("src_codecs.wav");
        wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
            .expect("write src");

        let map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 3.0, donor_offset_s: 0.0 },
                Segment { master_start_s: 3.0, master_end_s: 6.0, donor_offset_s: 1.2 },
                Segment { master_start_s: 6.0, master_end_s: 9.0, donor_offset_s: 0.4 },
            ],
            master_duration_s: 9.0,
            anchor_count: 30,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 9.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let master_silences = vec![
            SilenceInterval { start_s: 5.5, end_s: 6.5 },
        ];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = true;
        cfg.gap_fill_margin_s = 0.5;
        cfg.snap_radius_s = 1.5;

        let codec_cases: &[(&str, &[&str], DubCodec, DubPcmFormat)] = &[
            ("aac", &["-c:a", "aac", "-b:a", "192k"], DubCodec::Aac, DubPcmFormat::F32Le),
            ("ac3", &["-c:a", "ac3", "-b:a", "192k"], DubCodec::Ac3, DubPcmFormat::F32Le),
            ("eac3", &["-c:a", "eac3", "-b:a", "256k"], DubCodec::Eac3, DubPcmFormat::F32Le),
            ("opus", &["-c:a", "libopus", "-b:a", "128k"], DubCodec::Opus, DubPcmFormat::S16Le),
        ];

        for &(label, enc_args, out_codec, pcm_fmt) in codec_cases {
            // 1. Mux multi-stream donor MKV (video + anchor + codec dub), then run the real
            //    production single-pass `-c:a copy` into `$TMPDIR/donor_dub_2.mka`.
            let donor_mkv = dir.path().join(format!("donor_{label}.mkv"));
            let mux = crate::binpath::ffmpeg_command()
                .args([
                    "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=24:duration=10.0",
                    "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:duration=10.0",
                    "-i",
                ])
                .arg(&src_wav)
                .args([
                    "-map", "0:v", "-map", "1:a", "-map", "2:a",
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a:0", "ac3", "-b:a:0", "128k",
                ])
                .args(enc_args.iter().map(|s| match *s {
                    "-c:a" => "-c:a:1",
                    "-b:a" => "-b:a:1",
                    other => other,
                }))
                .arg(&donor_mkv)
                .output()
                .expect("mux donor mkv");
            assert!(
                mux.status.success(),
                "{label}: mux donor mkv failed: {}",
                String::from_utf8_lossy(&mux.stderr)
            );

            let copied_mka = dir.path().join(format!("donor_dub_{label}.mka"));
            crate::ffmpeg::extract_donor_single_pass_pipe_copy_mka(
                &donor_mkv,
                1,
                16_000,
                &[crate::ffmpeg::DonorDubOutput {
                    stream_index: 2,
                    out_path: &copied_mka,
                }],
                Some(2),
                Some(10.0),
                None,
                None,
            )
            .unwrap_or_else(|e| panic!("{label}: single-pass .mka copy failed: {e}"));

            let ref_disk_wav = dir.path().join(format!("ref_{label}.wav"));
            crate::ffmpeg::extract_dub_with_options(&donor_mkv, 2, &ref_disk_wav, Some(2), pcm_fmt)
                .unwrap_or_else(|e| panic!("{label}: direct disk wav extract failed: {e}"));

            // Bit-exact parity against direct MKV -> disk WAV extraction!
            assert_multi_segment_pipe_matches_disk_bit_exact(
                &format!("real_codec_{label}"),
                &ref_disk_wav,
                &copied_mka,
                sr,
                channels,
                pcm_fmt,
                &map,
                &master_silences,
                &cfg,
            );

            // Also verify direct pipe encoding (`PipeAudioEncoder`) creates ZERO `.wav`/`.raw`
            // files in `work_dir` and immediately deletes the disposable `.mka` cache!
            let work_dir = dir.path().join(format!("direct_enc_{label}"));
            std::fs::create_dir_all(&work_dir).unwrap();
            let disp_mka = work_dir.join(format!("donor_dub_2_{label}.mka"));
            std::fs::copy(&copied_mka, &disp_mka).unwrap();
            let mut cfg_enc = cfg.clone();
            cfg_enc.smooth_gaps = false; // zero rubberband temp wavs to check strict 0-byte .wav/.raw
            cfg_enc.direct_encode = Some(DirectEncodeConfig {
                codec: out_codec,
                bitrate_override_kbps: None,
                opus_complexity: 0,
                audio_filter: None,
            });
            let synced = apply_to_dubs_multi_segment_pipe(
                &[DirectPipeDubTrack {
                    donor_index: 2,
                    source_path: disp_mka.clone(),
                    stream_index: 0,
                    sample_rate: sr,
                    channels,
                    remove_source_after: true,
                }],
                &map,
                &master_silences,
                &work_dir,
                &cfg_enc,
                None,
                false,
                Some(2),
                &NullReporter,
            )
            .unwrap_or_else(|e| panic!("{label}: direct pipe multi-segment encode failed: {e}"));
            assert_eq!(synced.len(), 1);
            assert!(synced[0].pre_encoded);
            assert!(synced[0].wav.exists());
            assert!(
                !disp_mka.exists(),
                "{label}: .mka cache must be deleted immediately after encoding"
            );
            for entry in std::fs::read_dir(&work_dir).unwrap() {
                let p = entry.unwrap().path();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                assert!(
                    ext != "wav" && ext != "raw",
                    "{label}: unexpected temporary PCM file in work_dir: {}",
                    p.display()
                );
            }
        }

        // 2. Verify that a Director's Cut reverse scene jump ALWAYS streams directly via
        //    `.mka` re-seek with a strict `< 2 MiB` ring buffer and ZERO `.wav` disk fallback!
        let reverse_map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 100.0, donor_offset_s: 300.0 },
                Segment { master_start_s: 100.0, master_end_s: 120.0, donor_offset_s: 290.0 },
                Segment { master_start_s: 120.0, master_end_s: 300.0, donor_offset_s: 200.0 },
            ],
            master_duration_s: 300.0,
            anchor_count: 50,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 300.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let plan = assess_multi_segment_streaming(
            &reverse_map,
            &[],
            48_000,
            6,
            DubPcmFormat::F32Le,
            &cfg,
        );
        assert!(
            plan.can_stream,
            "Director's Cut backward jump must stream directly via .mka re-seek, got {plan:?}"
        );
        assert!(
            plan.window_bytes <= MAX_RESEEK_DONOR_WINDOW_BYTES,
            "re-seekable ring buffer ({}) must stay <= 8 MiB ceiling",
            plan.window_bytes
        );
        if plan.uses_lazy_scout {
            assert!(
                plan.window_bytes + SCOUT_PIPE_WINDOW_BYTES <= MAX_RESEEK_DONOR_WINDOW_BYTES,
                "main ({}) + scout ({}) must stay <= 8 MiB ceiling",
                plan.window_bytes,
                SCOUT_PIPE_WINDOW_BYTES
            );
        }
        assert!(plan.fallback_reason.is_none());

        // Exercise a real backward jump on an actual `.mka` file: seg 0 reads donor [6..10s],
        // seg 1 jumps backward to donor [1..5s], verifying zero `.wav` files and clean completion!
        let back_mka = dir.path().join("reverse_jump_donor.mka");
        let st = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&src_wav)
            .args(["-c:a", "libopus", "-b:a", "128k", "-f", "matroska"])
            .arg(&back_mka)
            .status()
            .expect("encode reverse jump mka");
        assert!(st.success());
        let back_work = dir.path().join("reverse_work");
        std::fs::create_dir_all(&back_work).unwrap();
        let back_map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 4.0, donor_offset_s: 6.0 },
                Segment { master_start_s: 4.0, master_end_s: 8.0, donor_offset_s: -3.0 },
            ],
            master_duration_s: 8.0,
            anchor_count: 20,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 8.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let mut back_cfg = cfg.clone();
        back_cfg.fill_recap_from_master = false;
        back_cfg.direct_encode = Some(DirectEncodeConfig {
            codec: crate::cli::DubCodec::Opus,
            bitrate_override_kbps: Some(128),
            opus_complexity: 0,
            audio_filter: None,
        });
        let back_synced = apply_to_dubs_multi_segment_pipe_with_pcm(
            &[DirectPipeDubTrack {
                donor_index: 2,
                source_path: back_mka,
                stream_index: 0,
                sample_rate: sr,
                channels,
                remove_source_after: false,
            }],
            &back_map,
            &[],
            &back_work,
            &back_cfg,
            DubPcmFormat::S16Le,
            None,
            false,
            Some(2),
            &NullReporter,
        )
        .expect("backward jump on .mka must succeed via direct re-seek without .wav fallback");
        assert_eq!(back_synced.len(), 1);
        assert!(back_synced[0].wav.exists());
        for entry in std::fs::read_dir(&back_work).unwrap() {
            let p = entry.unwrap().path();
            assert_ne!(
                p.extension().and_then(|e| e.to_str()),
                Some("wav"),
                "zero .wav files may be created during multi-segment re-seek: {}",
                p.display()
            );
        }
    }

    /// Part 2 strict dubbing-priority lock + all 3 objective master-fill rules:
    /// 1. Continuous same-offset segment (even with silent/action/low-corr middle)
    ///    keeps 100% dubbing untouched (0.0 s master fill).
    /// 2. Rule 1 (`donor_time < 0`) + Rule 2 (incompatible donor opening intro `<= 30 s`
    ///    with positive evidence vs `None` preserving dubbing from `donor_time = 0`).
    /// 3. Rule 3b (post-EOF tail overrun `>= 2.0 s` fills from master; `< 2.0 s` stays silence).
    #[test]
    fn strict_dubbing_priority_and_three_objective_master_fill_rules() {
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

        // Distinct 500 Hz master audio (14 s).
        let master_dur_s = 14.0_f64;
        let master_frames = (master_dur_s * sr as f64).round() as usize;
        let mut master_pcm = Vec::with_capacity(master_frames * channels);
        for f in 0..master_frames {
            let t = f as f32 / sr as f32;
            master_pcm.push((2.0 * std::f32::consts::PI * 500.0 * t).sin() * 0.5);
            master_pcm.push((2.0 * std::f32::consts::PI * 550.0 * t).cos() * 0.4);
        }
        let master_path = dir.path().join("master_rules.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &float_spec(channels as u16, sr))
            .expect("write master wav");

        // Distinct 180 Hz donor dub (10 s, with a quiet/uncorrelated middle [4..7s]).
        let donor_dur_s = 10.0_f64;
        let donor_frames = (donor_dur_s * sr as f64).round() as usize;
        let mut donor_pcm = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            let amp = if (4.0..7.0).contains(&t) { 0.02 } else { 0.35 };
            donor_pcm.push((2.0 * std::f32::consts::PI * 180.0 * t).sin() * amp);
            donor_pcm.push((2.0 * std::f32::consts::PI * 210.0 * t).cos() * amp);
        }

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.fill_extended_scenes = true;
        cfg.fill_recap_from_master = true;
        cfg.keep_tail = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path,
            master_anchor_track: 0,
            master_channels: None,
        });

        // A. Continuous segment (offset 0.0s, duration 10.0s <= donor 10.0s):
        //    ZERO master audio fill; 100% dubbing untouched (including quiet [4..7s]!).
        let seg_cont = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 10.0,
            donor_offset_s: 0.0,
        }];
        let (out_cont, filled_cont) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &seg_cont,
            10.0,
            0.0,
            10.0,
            0.010,
            &cfg,
        );
        assert_eq!(filled_cont, 0.0, "continuous segment must NEVER replace dubbing");
        let mid_start = 5 * sr as usize * channels;
        let mid_end = 6 * sr as usize * channels;
        let max_diff: f32 = out_cont[mid_start..mid_end]
            .iter()
            .zip(donor_pcm[mid_start..mid_end].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "dubbing in quiet/low-corr middle must remain bit-identical");

        // B. Rule 3b: post-EOF overrun of 4.0 s (`master=14.0s`, `donor=10.0s`, `offset=0.0s`):
        //    MUST fill `[10.0..14.0s]` with master audio (`filled >= 3.9 s`) while keeping `[0..10s]` dubbing!
        let seg_eof = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 14.0,
            donor_offset_s: 0.0,
        }];
        let (out_eof, filled_eof) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &seg_eof,
            14.0,
            0.0,
            10.0,
            0.010,
            &cfg,
        );
        assert!(
            filled_eof >= 3.9,
            "4.0s post-EOF tail overrun must fill from master (got {filled_eof:.3}s)"
        );
        let slice_rms = |s: &[f32]| -> f32 {
            let ms = s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / s.len().max(1) as f64;
            ms.sqrt() as f32
        };
        let tail_rms = slice_rms(&out_eof[11 * sr as usize * channels..13 * sr as usize * channels]);
        assert!(
            tail_rms > 0.20,
            "post-EOF tail [11..13s] must carry original master audio (rms={tail_rms:.4})"
        );

        // C. Post-EOF overrun < 2.0 s (`master=11.0s`, `donor=10.0s`): MUST stay pure silence!
        let seg_short_eof = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 11.0,
            donor_offset_s: 0.0,
        }];
        let (out_short_eof, filled_short_eof) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &seg_short_eof,
            11.0,
            0.0,
            10.0,
            0.010,
            &cfg,
        );
        assert_eq!(filled_short_eof, 0.0, "post-EOF overrun < 2.0s must NOT fill from master");
        let short_tail_rms =
            slice_rms(&out_short_eof[(10.2 * sr as f64) as usize * channels..]);
        assert!(short_tail_rms < 1e-6, "short post-EOF tail must remain silence");

        // D. Rule 2: donor intro border (`offset = -3.0s`, `donor_intro_end_master_s = Some(5.5)`):
        //    zone extends from 0..5.5s with reason `donor_prestart_and_incompatible_intro`;
        //    with `None`, zone stops at `3.0s` (`donor_time = 0`) preserving dubbing!
        let seg_intro = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 12.0,
            donor_offset_s: -3.0,
        }];
        let sf_intro = vec![SegFrames {
            m_start: 0,
            m_end: (12.0 * sr as f64) as i64,
            donor_start: (-3.0 * sr as f64) as i64,
            seg_len: (12.0 * sr as f64) as usize,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fade_in_hann: false,
            fade_out_hann: false,
        }];
        let z_with_intro = detect_opening_master_fill_zone(
            &seg_intro,
            &sf_intro,
            (12.0 * sr as f64) as usize,
            (5.5 * sr as f64) as i64,
            Some(5.5),
            sr as f64,
            &cfg,
        )
        .expect("opening with incompatible donor intro must authorize master fill");
        assert_eq!(z_with_intro.reason, "donor_pre_start+donor_intro_incompatible");
        assert!(
            (z_with_intro.gap_end_frame as f64 / sr as f64 - 5.5).abs() < 0.02,
            "incompatible intro must extend fill to 5.5s"
        );

        let z_no_intro = detect_opening_master_fill_zone(
            &seg_intro,
            &sf_intro,
            (12.0 * sr as f64) as usize,
            (5.5 * sr as f64) as i64,
            None,
            sr as f64,
            &cfg,
        )
        .expect("pre-start alone must still authorize 0..3.0s");
        assert_eq!(z_no_intro.reason, "donor_pre_start");
        assert!(
            (z_no_intro.gap_end_frame as f64 / sr as f64 - 3.0).abs() < 0.02,
            "without Rule 2 evidence, fill must stop at donor_time=0 (3.0s) to preserve dubbing"
        );
    }

    /// Valley snapping unit test:
    /// 1. `Master -> Dub`: moves boundary past decaying recap tail into natural RMS
    ///    valley while keeping the full 200 ms equal-power crossfade strictly BEFORE
    ///    donor dub active speech onset (`>= speech_db`).
    /// 2. Immediate dub speech protection: never pushes past dubbed speech onset and
    ///    clamps crossfade to available margin before speech.
    /// 3. `Dub -> Master`: moves boundary past decaying outgoing dub into local valley
    ///    strictly before incoming master extra-scene speech onset.
    #[test]
    fn valley_snapping_respects_dub_speech_onset_and_finds_natural_valley() {
        let win_start = 210.875_f64;
        let step_s = VALLEY_STEP_S;
        let n = 200usize; // 3.0 s window
        let t_cand = 211.375_f64;
        let speech_db = -34.0_f32;

        // 1. Peaky-like decay: master decays from -26 dB at 211.0s to -56 dB at 212.0s;
        //    donor dub is silent (-100 dB) until active onset (-22 dB) at 212.22s.
        let mut master_db = vec![-56.0_f32; n];
        let mut dub_db = vec![-100.0_f32; n];
        for i in 0..n {
            let t = win_start + i as f64 * step_s;
            if t < 211.98 {
                let frac = ((t - 210.875) / (211.98 - 210.875)).clamp(0.0, 1.0) as f32;
                master_db[i] = -26.0 - 30.0 * frac;
            } else {
                master_db[i] = -56.0;
            }
            if t >= 212.22 {
                dub_db[i] = -22.0;
            }
        }
        let res = find_transition_valley(
            win_start,
            step_s,
            &master_db,
            &dub_db,
            t_cand,
            win_start,
            win_start + (n - 1) as f64 * step_s,
            speech_db,
            0.200,
            0.010,
            true,
        );
        assert!(
            res.snapped_s > t_cand + 0.45 && res.snapped_s <= 212.02,
            "expected valley snap into ~211.95..212.01s, got {:.3}s",
            res.snapped_s
        );
        assert!(
            res.effective_xfade_s >= 0.195,
            "expected ~200ms equal-power xfade before dub onset, got {:.1}ms",
            res.effective_xfade_s * 1000.0
        );
        assert!(
            res.snapped_s + res.effective_xfade_s <= res.incoming_onset_s - VALLEY_ONSET_GUARD_S + 1e-6,
            "crossfade end ({:.3}s) must finish strictly before dub speech onset ({:.3}s)",
            res.snapped_s + res.effective_xfade_s,
            res.incoming_onset_s
        );
        assert!(
            res.valley_outgoing_db <= -50.0,
            "valley master energy should be <= -50 dB, got {:.1} dB",
            res.valley_outgoing_db
        );

        // 2. Immediate dubbed speech at `t_cand + 0.060s`: must NOT push into speech and
        //    must clamp crossfade strictly below the onset guard.
        let mut dub_early = vec![-100.0_f32; n];
        for i in 0..n {
            let t = win_start + i as f64 * step_s;
            if t >= t_cand + 0.060 {
                dub_early[i] = -20.0;
            }
        }
        let res_early = find_transition_valley(
            win_start,
            step_s,
            &master_db,
            &dub_early,
            t_cand,
            t_cand, // e.g. donor_t == 0 floor
            win_start + (n - 1) as f64 * step_s,
            speech_db,
            0.200,
            0.010,
            true,
        );
        assert!(
            res_early.snapped_s <= t_cand + 0.050,
            "must not cross into early dubbed speech, got {:.3}s",
            res_early.snapped_s
        );
        assert!(
            res_early.snapped_s + res_early.effective_xfade_s
                <= res_early.incoming_onset_s - VALLEY_ONSET_GUARD_S + 0.011,
            "early speech crossfade must stay within free margin before dub onset"
        );

        // 3. `Dub -> Master` direction (`xfade_extends_forward = false`):
        //    outgoing dub decays to -56 dB by `t_cand + 0.45s`, incoming master speech
        //    starts at `t_cand + 0.70s` -> snaps into valley before master speech with 200ms xfade.
        let t_exit = 500.0_f64;
        let exit_win = t_exit - 0.5;
        let mut out_dub_db = vec![-56.0_f32; n];
        let mut in_master_db = vec![-100.0_f32; n];
        for i in 0..n {
            let t = exit_win + i as f64 * step_s;
            if t < t_exit + 0.45 {
                let frac = ((t - exit_win) / (t_exit + 0.45 - exit_win)).clamp(0.0, 1.0) as f32;
                out_dub_db[i] = -24.0 - 32.0 * frac;
            }
            if t >= t_exit + 0.70 {
                in_master_db[i] = -22.0;
            }
        }
        let res_exit = find_transition_valley(
            exit_win,
            step_s,
            &out_dub_db,
            &in_master_db,
            t_exit,
            exit_win,
            exit_win + (n - 1) as f64 * step_s,
            speech_db,
            0.200,
            0.010,
            false,
        );
        assert!(
            res_exit.snapped_s >= t_exit + 0.40 && res_exit.snapped_s < t_exit + 0.69,
            "Dub -> Master must snap into post-decay valley before master speech, got {:.3}s",
            res_exit.snapped_s
        );
        assert!((res_exit.effective_xfade_s - 0.200).abs() < 1e-6);
    }

    /// Real audio test verifying:
    /// - Valley snapping on a decaying master recap tail + silent donor pre-ambience
    ///   shifts the boundary smoothly before dubbed speech onset on BOTH WAV and `DonorDubPipe`
    ///   paths and updates `MasterFilledInterval` accordingly.
    /// - Dedicated 200 ms **equal-power** (`cos`/`sin`) crossfade maintains constant RMS
    ///   energy at its center (no -3 dB Hann dip) while keeping `--crossfade-ms` (`10 ms`)
    ///   untouched for normal `Dub <-> Dub` splices.
    #[test]
    fn master_dub_200ms_equal_power_crossfade_and_valley_snap_end_to_end() {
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

        // 1. Constant-energy equal-power check on two orthogonal/uncorrelated signals
        //    (400 Hz master vs 630 Hz dub, both amp 0.40) across a 200 ms Master -> Dub transition
        //    when donor has ambient noise (-45 dB, below speech_db = -34 dB) for 1.0 s.
        let master_dur_s = 10.0_f64;
        let master_frames = (master_dur_s * sr as f64) as usize;
        let mut master_pcm = Vec::with_capacity(master_frames * channels);
        for f in 0..master_frames {
            let t = f as f64 / sr as f64;
            // Master recap [0..5.0s] at -14 dB, decays smoothly 5.0..5.55s down to -55 dB
            // ambience, then stays low until 6.1s.
            let amp = if t < 5.0 {
                0.35
            } else if t < 5.55 {
                let u = (t - 5.0) / 0.55;
                0.35 * (1.0 - u) + 0.002 * u
            } else {
                0.002
            } as f32;
            master_pcm.push((2.0 * std::f64::consts::PI * 400.0 * t).sin() as f32 * amp);
            master_pcm.push((2.0 * std::f64::consts::PI * 450.0 * t).cos() as f32 * amp);
        }
        let master_path = dir.path().join("master_valley.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &float_spec(channels as u16, sr))
            .expect("write master wav");

        // Donor (offset = -5.0 s): donor [0..0.90 s] (= master [5.0..5.90 s]) is quiet
        // room tone (-50 dB), then dubbed speech starts at donor 0.90 s (= master 5.90 s, -12 dB).
        let donor_frames = 5 * sr as usize;
        let mut donor_pcm = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f64 / sr as f64;
            let amp = if t < 0.90 { 0.003 } else { 0.35 } as f32;
            donor_pcm.push((2.0 * std::f64::consts::PI * 630.0 * t).sin() as f32 * amp);
            donor_pcm.push((2.0 * std::f64::consts::PI * 710.0 * t).cos() as f32 * amp);
        }
        let donor_path = dir.path().join("donor_valley.wav");
        wav::write_interleaved_f32(&donor_path, &donor_pcm, &float_spec(channels as u16, sr))
            .expect("write donor wav");

        // Verify `compute_interleaved_max_ch_rms_db` matches expected levels on stereo.
        let env = compute_interleaved_max_ch_rms_db(&donor_pcm, channels, sr as f64, 0.015, 0.030);
        assert!(env[10] < -45.0 && *env.last().unwrap() > -20.0);

        let mut cfg = test_splice_cfg();
        cfg.crossfade_ms = 10; // Normal Dub <-> Dub stays 10 ms!
        cfg.speech_db = -34.0;
        cfg.fill_extended_scenes = true;
        cfg.fill_recap_from_master = true;
        cfg.smooth_gaps = false;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path.clone(),
            master_anchor_track: 0,
            master_channels: None,
        });
        assert!((crossfade_s(&cfg) - 0.010).abs() < 1e-9);
        assert!((master_fill_xfade_s(&cfg) - MASTER_XFADE_AMBIENT_TARGET_S).abs() < 1e-9);

        let seg = AdjSegment {
            master_start_s: 0.0,
            master_end_s: master_dur_s,
            donor_offset_s: -5.0,
        };
        let mut reader = WavStreamReader::open(&donor_path).expect("open donor");
        let out_wav = dir.path().join("out_wav.wav");
        let writer = WavStreamWriter::create(
            &out_wav,
            float_spec(channels as u16, sr),
            master_frames as u64,
        )
        .expect("create out");
        let (filled_wav, intervals_wav) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut reader,
            writer,
            &[seg],
            &[],
            master_dur_s,
            5.0,
            master_dur_s,
            None,
            0.010,
            &cfg,
            dir.path(),
            1,
        )
        .expect("wav render");
        assert_eq!(intervals_wav.len(), 1);
        assert_eq!(intervals_wav[0].kind, "recap");
        // Must have snapped forward past the 5.0..5.55s master decay tail and strictly before
        // the 5.90s dubbed speech onset (leaving room for the 200ms equal-power crossfade)!
        assert!(
            filled_wav >= 5.40 && filled_wav <= 5.72,
            "expected valley-snapped recap end in [5.40..5.72s], got {filled_wav:.3}s"
        );
        assert!((intervals_wav[0].end_s - filled_wav).abs() < 1e-3);

        // Run the exact same case through `DonorDubPipe` and verify identical valley snap!
        let mut pipe = DonorDubPipe::spawn(
            &donor_path,
            0,
            sr,
            channels as u16,
            DubPcmFormat::S16Le,
            None,
            Some(2),
        )
        .expect("spawn pipe");
        let out_pipe = dir.path().join("out_pipe.wav");
        let writer_p = WavStreamWriter::create(
            &out_pipe,
            float_spec(channels as u16, sr),
            master_frames as u64,
        )
        .expect("create out pipe");
        let (filled_pipe, intervals_pipe) = render_single_segment_from_donor_pipe(
            &mut pipe,
            writer_p,
            seg,
            master_dur_s,
            5.0,
            master_dur_s,
            None,
            0.010,
            &cfg,
            1,
        )
        .expect("pipe render");
        pipe.close(true).expect("close pipe");
        assert_eq!(intervals_pipe.len(), 1);
        assert!(
            (filled_pipe - filled_wav).abs() < 0.03,
            "DonorDubPipe ({filled_pipe:.3}s) and WAV ({filled_wav:.3}s) must snap to the same valley"
        );

        // 2. Verify equal-power (`cos`/`sin`) midpoint energy conservation directly:
        //    two equal-RMS uncorrelated tones (-40 dB, below speech_db so full 200 ms xfade runs)
        //    must retain ~100% power at the center of the 200 ms crossfade (0 dB dip, NOT -3 dB!).
        let amp_amb = 0.01_f32; // -40 dBFS (< -34 dBFS speech_db -> full 200 ms xfade!)
        let mut m_amb = Vec::with_capacity(master_frames * channels);
        let mut d_amb = Vec::with_capacity(donor_frames * channels);
        for f in 0..master_frames {
            let t = f as f64 / sr as f64;
            let v = (2.0 * std::f64::consts::PI * 310.0 * t).sin() as f32 * amp_amb;
            m_amb.push(v);
            m_amb.push(v);
        }
        for f in 0..donor_frames {
            let t = f as f64 / sr as f64;
            let v = (2.0 * std::f64::consts::PI * 527.0 * t).sin() as f32 * amp_amb;
            d_amb.push(v);
            d_amb.push(v);
        }
        let m_amb_path = dir.path().join("m_amb.wav");
        let d_amb_path = dir.path().join("d_amb.wav");
        wav::write_interleaved_f32(&m_amb_path, &m_amb, &float_spec(channels as u16, sr)).unwrap();
        wav::write_interleaved_f32(&d_amb_path, &d_amb, &float_spec(channels as u16, sr)).unwrap();
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: m_amb_path,
            master_anchor_track: 0,
            master_channels: None,
        });
        let mut r_amb = WavStreamReader::open(&d_amb_path).unwrap();
        let out_amb = dir.path().join("out_amb.wav");
        let w_amb = WavStreamWriter::create(
            &out_amb,
            float_spec(channels as u16, sr),
            master_frames as u64,
        )
        .unwrap();
        let (filled_amb, _) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut r_amb,
            w_amb,
            &[seg],
            &[],
            master_dur_s,
            5.0,
            master_dur_s,
            None,
            0.010,
            &cfg,
            dir.path(),
            1,
        )
        .unwrap();
        let rendered = wav::read_interleaved_f32(&out_amb).unwrap().samples;
        let cf_start = (filled_amb * sr as f64).round() as usize;
        let cf_len = (master_fill_xfade_s(&cfg) * sr as f64).round() as usize;
        // Center 40 ms slice of the adaptive equal-power crossfade:
        let mid_lo = (cf_start + cf_len / 2 - 320) * channels;
        let mid_hi = (cf_start + cf_len / 2 + 320) * channels;
        let mid_rms = (rendered[mid_lo..mid_hi]
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / (mid_hi - mid_lo) as f64)
            .sqrt();
        let expected_rms = (amp_amb as f64) / std::f64::consts::SQRT_2; // sine RMS = amp / sqrt(2)
        // Equal-power ratio = ~1.00 (within ±12%); Hann/linear would drop to 0.707 (-3 dB)!
        assert!(
            mid_rms > expected_rms * 0.88 && mid_rms < expected_rms * 1.12,
            "equal-power 200ms crossfade must preserve center RMS (got {mid_rms:.5}, expected {expected_rms:.5}, ratio {:.3})",
            mid_rms / expected_rms
        );
    }

    #[test]
    fn parallel_opus_eligibility_sizing_and_block_ranges() {
        // 1. Ineligible cases: fps_filter, duration < 120s, non-Opus codec, --no-fused-mux, non-48kHz.
        assert!(matches!(
            check_parallel_opus_eligibility(DubCodec::Opus, 48_000, false, Some("atempo=1.0416"), 300.0, 8),
            ParallelOpusEligibility::Ineligible { .. }
        ));
        assert!(matches!(
            check_parallel_opus_eligibility(DubCodec::Opus, 48_000, false, None, 119.9, 8),
            ParallelOpusEligibility::Ineligible { .. }
        ));
        for codec in [DubCodec::Eac3, DubCodec::Ac3, DubCodec::Aac, DubCodec::Flac] {
            assert!(matches!(
                check_parallel_opus_eligibility(codec, 48_000, false, None, 300.0, 8),
                ParallelOpusEligibility::Ineligible { .. }
            ));
        }
        assert!(matches!(
            check_parallel_opus_eligibility(DubCodec::Opus, 48_000, true, None, 300.0, 8),
            ParallelOpusEligibility::Ineligible { .. }
        ));
        assert!(matches!(
            check_parallel_opus_eligibility(DubCodec::Opus, 44_100, false, None, 300.0, 8),
            ParallelOpusEligibility::Ineligible { .. }
        ));

        // 2. Worker count sizing `K = clamp(avail / 2, 2, 4)`, capped at 3 for 120..240s.
        assert_eq!(
            check_parallel_opus_eligibility(DubCodec::Opus, 48_000, false, None, 120.0, 8),
            ParallelOpusEligibility::Eligible {
                target_blocks: 3,
                total_frames: 5_760_000,
            }
        );
        assert_eq!(
            check_parallel_opus_eligibility(DubCodec::Opus, 48_000, false, None, 239.0, 8),
            ParallelOpusEligibility::Eligible {
                target_blocks: 3,
                total_frames: 239 * 48_000,
            }
        );
        assert_eq!(
            check_parallel_opus_eligibility(DubCodec::Opus, 48_000, false, None, 240.0, 8),
            ParallelOpusEligibility::Eligible {
                target_blocks: 4,
                total_frames: 11_520_000,
            }
        );
        assert_eq!(choose_parallel_opus_blocks(2, 15_000_000), 2);
        assert_eq!(choose_parallel_opus_blocks(4, 15_000_000), 2);
        assert_eq!(choose_parallel_opus_blocks(6, 15_000_000), 3);
        assert_eq!(choose_parallel_opus_blocks(8, 15_000_000), 4);
        assert_eq!(choose_parallel_opus_blocks(16, 15_000_000), 4);

        // 3. Exact block frame windows with W = 10 preroll and +1 lookahead packet.
        let n_total = 11_520_123u64;
        let splits = [3000u64, 6000, 9000];
        let ranges = compute_parallel_opus_block_ranges(&splits, n_total);
        assert_eq!(
            ranges,
            vec![
                (0, 960 * 3001),
                (960 * 2990, 960 * 6001),
                (960 * 5990, 960 * 9001),
                (960 * 8990, n_total),
            ]
        );
    }

    #[test]
    fn parallel_opus_e2e_4blocks_vs_single_stream_stereo_and_51_side() {
        use std::io::Write;
        use std::process::Stdio;

        if crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| !o.status.success())
            .unwrap_or(true)
        {
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        // ~240.00256 s (non-960-multiple N_total, f32-exact with OffsetMap.master_duration_s)
        // triggers K = 4 AND proves exact EOF DiscardPadding / granule_position = pre_skip + N_total!
        let dur_s_f32: f32 = 240.00256_f32;
        let dur_s: f64 = f64::from(dur_s_f32);
        let n_total: u64 = (dur_s * sr as f64).round() as u64;
        assert_ne!(n_total % 960, 0, "n_total should be non-960-multiple to test EOF DiscardPadding");
        // Place clean 1.0 s silence intervals centered at 60 s, 120 s, 180 s (ideal K=4 cuts).
        let silence_windows_s: [(f64, f64); 3] = [
            (59.5, 60.5),
            (119.5, 120.5),
            (179.5, 180.5),
        ];
        let master_silences: Vec<SilenceInterval> = silence_windows_s
            .iter()
            .map(|&(s, e)| SilenceInterval {
                start_s: s as f32,
                end_s: e as f32,
            })
            .collect();

        // Build a tiny 241 s 1fps black video master MKV (~60 KiB) once for both tests.
        let master_mkv = dir.path().join("master_240s.mkv");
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
                "color=c=black:s=64x64:r=1:d=241",
                "-c:v",
                "mpeg4",
                "-q:v",
                "31",
                "-f",
                "matroska",
            ])
            .arg(&master_mkv)
            .status()
            .expect("create tiny master mkv");
        assert!(st_master.success());

        // Helper: stream synthetic speech/FM-chirp + silence intervals directly into a donor `.mka`.
        let generate_donor_mka = |mka_path: &Path, channels: u16, layout: &str, codec_args: &[&str]| {
            let mut child = crate::binpath::ffmpeg_command()
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "s16le",
                    "-ar",
                    "48000",
                    "-ch_layout",
                    layout,
                    "-i",
                    "pipe:0",
                ])
                .args(codec_args)
                .args(["-f", "matroska"])
                .arg(mka_path)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn donor mka writer");
            let mut stdin = std::io::BufWriter::with_capacity(256 * 1024, child.stdin.take().unwrap());
            let ch = channels as usize;
            let chunk_frames = 8192usize;
            let mut raw = vec![0u8; chunk_frames * ch * 2];
            let mut frame: u64 = 0;
            while frame < n_total {
                let take = (n_total - frame).min(chunk_frames as u64) as usize;
                let mut pos = 0usize;
                for i in 0..take {
                    let g = frame + i as u64;
                    let t = g as f64 / sr as f64;
                    // Smooth fade into/out of each 1.0 s silence window so edges don't click.
                    let mut env = 1.0_f64;
                    for &(s0, s1) in &silence_windows_s {
                        if t >= s0 && t <= s1 {
                            env = 0.0;
                            break;
                        } else if t > s0 - 0.05 && t < s0 {
                            env = (s0 - t) / 0.05;
                        } else if t > s1 && t < s1 + 0.05 {
                            env = (t - s1) / 0.05;
                        }
                    }
                    // Non-periodic FM speech-like chirp: sharp autocorrelation peak at lag 0.
                    let fm = 260.0 * t + 45.0 * (2.0 * std::f64::consts::PI * 1.7 * t).sin()
                        + 18.0 * (2.0 * std::f64::consts::PI * 0.37 * t).cos();
                    for c in 0..ch {
                        let val = if env == 0.0 {
                            0.0
                        } else {
                            let c_mult = 1.0 + 0.13 * (c as f64);
                            let sig = 0.35 * (2.0 * std::f64::consts::PI * fm * c_mult).sin()
                                + 0.18 * (2.0 * std::f64::consts::PI * (fm * 2.31 + 70.0 * t)).cos();
                            sig * env
                        };
                        let sample_i16 = (val.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                        let b = sample_i16.to_le_bytes();
                        raw[pos] = b[0];
                        raw[pos + 1] = b[1];
                        pos += 2;
                    }
                }
                stdin.write_all(&raw[..pos]).expect("write donor pcm");
                frame += take as u64;
            }
            drop(stdin);
            let out = child.wait_with_output().expect("wait donor mka");
            assert!(
                out.status.success(),
                "donor mka encode failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };

        // Helper: decode MKV audio track 0 to raw s16le mono-averaged f32 + exact total frames + peak in windows.
        let decode_mkv_audio_stats = |mkv_path: &Path, expected_ch: usize| -> (u64, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut child = crate::binpath::ffmpeg_command()
                .args([
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                ])
                .arg(mkv_path)
                .args(["-map", "0:a:0", "-f", "s16le", "pipe:1"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn mkv decode");
            let mut stdout = std::io::BufReader::with_capacity(256 * 1024, child.stdout.take().unwrap());
            let frame_bytes = expected_ch * 2;
            let mut buf = vec![0u8; 64 * 1024 - (64 * 1024 % frame_bytes)];
            let mut carry = 0usize;
            let mut total_frames = 0u64;

            // Capture 1-second mono slices at start (5s), mid1 (90s), mid2 (150s), end (234s)
            // plus max abs amplitude in ±50 ms around the 3 silence cut junctions (60s, 120s, 180s).
            let mut start_win = Vec::with_capacity(48_000);
            let mut mid1_win = Vec::with_capacity(48_000);
            let mut mid2_win = Vec::with_capacity(48_000);
            let mut end_win = Vec::with_capacity(48_000);
            let mut junction_peaks = vec![0.0_f32; 3];
            let junction_centers: [u64; 3] = [60 * 48_000, 120 * 48_000, 180 * 48_000];
            let junction_half: u64 = 2400; // ±50 ms

            loop {
                let n = std::io::Read::read(&mut stdout, &mut buf[carry..]).expect("read pcm");
                if n == 0 {
                    break;
                }
                let avail = carry + n;
                let usable = avail - (avail % frame_bytes);
                for f_bytes in buf[..usable].chunks_exact(frame_bytes) {
                    let f_idx = total_frames;
                    let mut mono = 0.0_f32;
                    let mut max_abs = 0.0_f32;
                    for c_bytes in f_bytes.chunks_exact(2) {
                        let s = i16::from_le_bytes([c_bytes[0], c_bytes[1]]) as f32 * S16_TO_F32_SCALE;
                        mono += s;
                        let a = s.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    mono /= expected_ch as f32;

                    if (5 * 48_000..6 * 48_000).contains(&f_idx) {
                        start_win.push(mono);
                    } else if (90 * 48_000..91 * 48_000).contains(&f_idx) {
                        mid1_win.push(mono);
                    } else if (150 * 48_000..151 * 48_000).contains(&f_idx) {
                        mid2_win.push(mono);
                    } else if (234 * 48_000..235 * 48_000).contains(&f_idx) {
                        end_win.push(mono);
                    }
                    for (j, &center) in junction_centers.iter().enumerate() {
                        if f_idx >= center - junction_half && f_idx <= center + junction_half {
                            if max_abs > junction_peaks[j] {
                                junction_peaks[j] = max_abs;
                            }
                        }
                    }
                    total_frames += 1;
                }
                carry = avail - usable;
                if carry > 0 {
                    buf.copy_within(usable..avail, 0);
                }
            }
            assert_eq!(carry, 0, "decoded PCM byte stream must be frame-aligned");
            let st = child.wait().expect("wait decode");
            assert!(st.success());
            (total_frames, start_win, mid1_win, mid2_win, end_win, junction_peaks)
        };

        let xcorr_best_lag = |a: &[f32], b: &[f32]| -> (isize, f64) {
            assert_eq!(a.len(), b.len());
            let margin = 64usize;
            let len = a.len() - 2 * margin;
            let mut best_lag = 0isize;
            let mut best_corr = f64::NEG_INFINITY;
            for lag in -(margin as isize)..=(margin as isize) {
                let mut dot = 0.0_f64;
                let mut na = 0.0_f64;
                let mut nb = 0.0_f64;
                for i in 0..len {
                    let av = a[margin + i] as f64;
                    let bv = b[(margin as isize + i as isize + lag) as usize] as f64;
                    dot += av * bv;
                    na += av * av;
                    nb += bv * bv;
                }
                let corr = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                if corr > best_corr {
                    best_corr = corr;
                    best_lag = lag;
                }
            }
            (best_lag, best_corr)
        };

        let map = OffsetMap {
            segments: vec![Segment {
                master_start_s: 0.0,
                master_end_s: dur_s as f32,
                donor_offset_s: 0.0,
            }],
            master_duration_s: dur_s as f32,
            valid_master_start_s: 0.0,
            valid_master_end_s: dur_s as f32,
            anchor_count: 100,
            rejected_count: 0,
            suppressed_jumps: 0,
            donor_intro_end_master_s: None,
            boundary_guards: Vec::new(),
            diagnostics: Default::default(),
        };

        let test_cases: [(&str, u16, &str, Vec<&str>, u32); 2] = [
            ("stereo", 2, "stereo", vec!["-c:a", "aac", "-b:a", "128k"], 128),
            ("surround51", 6, "5.1(side)", vec!["-c:a", "eac3", "-b:a", "256k"], 256),
        ];

        for (label, channels, input_layout, donor_enc_args, opus_kbps) in test_cases {
            let donor_mka = dir.path().join(format!("donor_{label}.mka"));
            generate_donor_mka(&donor_mka, channels, input_layout, &donor_enc_args);

            let splice_cfg = SpliceConfig {
                silence_db: -45.0,
                silence_min_ms: 200,
                snap_radius_s: 30.0,
                crossfade_ms: 10,
                smooth_gaps: false,
                fill_recap_from_master: false,
                fill_extended_scenes: false,
                reordered_scenes: false,
                master_recap_source: None,
                gap_fill_margin_s: 1.0,
                speech_db: -25.0,
                gap_fill_max_ratio: 1.2,
                gap_fill_silence_fade_ms: 100,
                keep_tail: true,
                master_anchor_wav: None,
                master_anchor_windows: Vec::new(),
                direct_encode: Some(DirectEncodeConfig {
                    codec: DubCodec::Opus,
                    bitrate_override_kbps: Some(opus_kbps),
                    opus_complexity: 0,
                    audio_filter: None,
                }),
            };

            let track = DirectPipeDubTrack {
                donor_index: 1,
                source_path: donor_mka.clone(),
                stream_index: 0,
                sample_rate: sr,
                channels,
                remove_source_after: false,
            };

            // 1. Single-stream fused libopus reference MKV.
            let single_mkv = dir.path().join(format!("single_{label}.mkv"));
            let single_cfg = crate::ffmpeg::FusedMuxConfig {
                master_file: master_mkv.clone(),
                master_anchor_track: None,
                master_anchor_lang: None,
                donor_index: 1,
                dub_language: Some("por".into()),
                dub_title: Some(format!("Single {label}")),
                output_file: single_mkv.clone(),
                dub_codec: DubCodec::Opus,
                bitrate_kbps: Some(opus_kbps),
                opus_complexity: 0,
                audio_filter: None,
                keep_master_subs: false,
                donor_synced_subs: Vec::new(),
            };
            let single_enc =
                crate::ffmpeg::PipeFusedMuxEncoder::spawn(&single_cfg, sr, channels).unwrap();
            apply_to_dub_direct_pipe_to_sink(
                &track,
                &map,
                &splice_cfg,
                DubPcmFormat::S16Le,
                None,
                false,
                Some(2),
                single_enc,
            )
            .expect("single-stream fused encode");

            // 2. Parallel 4-block libopus + Ogg Opus stitch + MKV remux.
            let parallel_mkv = dir.path().join(format!("parallel_{label}.mkv"));
            let parallel_cfg = crate::ffmpeg::FusedMuxConfig {
                output_file: parallel_mkv.clone(),
                dub_title: Some(format!("Parallel {label}")),
                ..single_cfg
            };
            let progress = ParallelOpusProgress::new(n_total, &NullReporter);
            let outcome = encode_dub_parallel_opus_stitched(
                &ParallelOpusDonorInput::CachedMka(track),
                &map,
                &master_silences,
                dir.path(),
                &splice_cfg,
                Some(opus_kbps),
                0,
                4,
                n_total,
                &progress,
            )
            .expect("parallel opus encode");

            let (stitched_path, blocks_used) = match outcome {
                ParallelOpusOutcome::Stitched {
                    stitched_opus_path,
                    blocks_used,
                    ..
                } => (stitched_opus_path, blocks_used),
                ParallelOpusOutcome::Fallback { reason } => {
                    panic!("{label}: unexpected fallback from parallel Opus: {reason}");
                }
            };
            assert_eq!(blocks_used, 4, "{label}: expected 4 parallel Opus blocks");
            // Verify all chunk files were deleted immediately after stitching.
            for k in 0..4 {
                assert!(
                    !dir.path().join(format!("opus_chunk_1_{k}.opus")).exists(),
                    "{label}: opus_chunk_1_{k}.opus should be deleted after stitch"
                );
            }

            crate::ffmpeg::remux_fused_preencoded_dub(
                &parallel_cfg,
                &stitched_path,
                Some(dur_s),
                &|f| progress.update_remux_fraction(f),
            )
            .expect("remux parallel stitched opus");
            let _ = std::fs::remove_file(&stitched_path);

            // 3. Validate ffprobe stream metadata (`codec_name=opus`, `channels=2` / `channels=6`).
            let streams = crate::ffprobe::list_audio_streams(&parallel_mkv).unwrap();
            assert_eq!(streams.len(), 1);
            assert_eq!(streams[0].codec_name, "opus", "{label}: codec_name must be opus");
            assert_eq!(
                streams[0].channels,
                u32::from(channels),
                "{label}: channels must be preserved"
            );

            // 4. Decode both MKVs to PCM and validate exact frame count, 0-sample lag, and clean junctions.
            let (s_frames, s_start, s_mid1, s_mid2, s_end, _) =
                decode_mkv_audio_stats(&single_mkv, channels as usize);
            let (p_frames, p_start, p_mid1, p_mid2, p_end, p_peaks) =
                decode_mkv_audio_stats(&parallel_mkv, channels as usize);

            assert_eq!(
                p_frames, n_total,
                "{label}: parallel MKV decoded frames ({p_frames}) must match N_total ({n_total}) with 0 sample diff"
            );
            assert_eq!(
                s_frames, n_total,
                "{label}: single MKV decoded frames ({s_frames}) must match N_total ({n_total})"
            );

            for (pos_label, a, b) in [
                ("start (5s)", &p_start, &s_start),
                ("mid1 (90s)", &p_mid1, &s_mid1),
                ("mid2 (150s)", &p_mid2, &s_mid2),
                ("end (234s)", &p_end, &s_end),
            ] {
                let (lag, corr) = xcorr_best_lag(a, b);
                assert_eq!(
                    lag, 0,
                    "{label} {pos_label}: expected 0-sample lag (0.000 ms drift), got lag={lag} (corr={corr:.4})"
                );
                assert!(
                    corr > 0.95,
                    "{label} {pos_label}: expected high waveform correlation (>0.95), got {corr:.4}"
                );
            }

            for (j, &peak) in p_peaks.iter().enumerate() {
                assert!(
                    peak < 0.002,
                    "{label}: spurious click/spike detected at silence junction #{j}: peak={peak:.6}"
                );
            }
        }
    }

    /// Regression test 1 — Jericho S01E01 Act 1 -> Act 2 scenario:
    /// `correlation_window_s = 25`, `snap_radius_s = 10`, `silence_db = -35`, `speech_db = -34`.
    /// - Loud Act 1 (`0..624.0s`)
    /// - Master commercial silence `4.87s` (`624.0..628.87s`, `delta_s = -4.0s` cut in Donor)
    /// - Quiet Act 2 opening with low foley (`628.87..635.8s`, ~`-42 dB`, below `--speech-db` and `--silence-db`)
    /// - Loud Act 2 dialogue (`635.8s+`)
    ///
    /// Starting from a lagged coarse boundary at `635.75s`, verifies that both `refined_s`
    /// and the final master-silence splice land inside the real commercial break
    /// `[624.0..628.87s]` (`master_silence_used = true`) without invading `629..636s`.
    #[test]
    fn jericho_wide_window_quiet_act2_opening_refines_and_snaps_into_real_commercial_silence() {
        use crate::report::{OffsetMapReport, RunSummary};
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 2_000u32;
        let total_s = 680.0_f32;
        let act1_end_s = 624.0_f32;
        let sil_end_s = 628.87_f32; // 4.87 s real commercial silence
        let quiet_end_s = 635.8_f32; // ~6.93 s quiet Act 2 opening (~ -42 dB)
        let delta_s = -4.0_f32;
        let lagged_coarse_s = 635.75_f32;

        let n_master = (total_s * sr as f32).round() as usize;
        let act1_end = (act1_end_s * sr as f32).round() as usize;
        let sil_end = (sil_end_s * sr as f32).round() as usize;
        let quiet_end = (quiet_end_s * sr as f32).round() as usize;
        let delta_samps = ((-delta_s) * sr as f32).round() as usize;

        let mut rng = StdRng::seed_from_u64(0x1E21_C401);
        // Uniform[-1, 1] has RMS = 1/sqrt(3) ≈ 0.5774:
        // -20 dBFS -> amp ≈ 0.173; -42 dBFS -> amp ≈ 0.0138.
        let loud_amp = 0.18_f32;
        let quiet_foley_amp = 0.0138_f32; // ~ -42 dBFS RMS

        let mut master = vec![0.0_f32; n_master];
        for (i, slot) in master.iter_mut().enumerate() {
            if i < act1_end {
                *slot = rng.gen_range(-1.0_f32..1.0) * loud_amp;
            } else if i < sil_end {
                *slot = 0.0; // real 4.87 s black-screen commercial silence
            } else if i < quiet_end {
                *slot = rng.gen_range(-1.0_f32..1.0) * quiet_foley_amp;
            } else {
                *slot = rng.gen_range(-1.0_f32..1.0) * loud_amp;
            }
        }

        // Donor cuts 4.0s out of the commercial silence (keeping 0.87s black screen),
        // so Act 2 starts at donor t = 624.87s (offset_b = -4.0s).
        let donor_len = n_master - delta_samps;
        let mut donor = vec![0.0_f32; donor_len];
        for i in 0..act1_end {
            donor[i] = master[i] * 0.90;
        }
        for i in sil_end..n_master {
            donor[i - delta_samps] = master[i] * 0.90;
        }

        // Test BOTH: (a) continuous -42 dB foley where VAD(-35 dB) merges [624.0..635.8s],
        // and (b) Jericho's exact measured master silence [623.973..628.843s] (when footsteps
        // at 628.84s rose above -35 dB).
        let vad_silences = vad::detect_silence_mono(&master, sr, -35.0, 0.30);
        let measured_silences = vec![SilenceInterval {
            start_s: 623.973,
            end_s: 628.843,
        }];

        for (label, master_silences) in [
            ("continuous_quiet_foley_merged_vad", &vad_silences),
            ("measured_jericho_silence", &measured_silences),
        ] {
            let mut map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: lagged_coarse_s,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: lagged_coarse_s,
                        master_end_s: total_s,
                        donor_offset_s: delta_s,
                    },
                ],
                master_duration_s: total_s,
                anchor_count: 50,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: total_s,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
            };
            map.set_correlation_window_s(25.0);

            let traces = map.refine_transitions_with_context(
                &master,
                &donor,
                sr,
                25.0 * 0.25,
                1.0,
                -35.0,
                master_silences,
            );
            assert_eq!(traces.len(), 1);

            let refined_s = map.segments[0].master_end_s;
            assert!(
                (act1_end_s..=sil_end_s).contains(&refined_s),
                "[{label}] refined_s={refined_s:.3}s must fall inside real silence [{act1_end_s}..{sil_end_s}] (not 629..636s)"
            );
            if let Some((_, Some(fb))) = map.transition_zone(0) {
                assert!(
                    fb <= 630.5,
                    "[{label}] quiet foley must pull first_b near ~629s, got {fb:.3}s"
                );
            }

            let (snap_s, width_s) = best_master_silence_for_boundary(&map, 0, master_silences, 10.0)
                .unwrap_or_else(|| panic!("[{label}] expected master-anchor silence snap"));
            assert!(
                (624.0..=628.87).contains(&snap_s),
                "[{label}] snap_s={snap_s:.3}s must sit inside [624.0..628.87s]"
            );
            assert!(
                snap_s - 2.0 >= 623.90 && snap_s + 2.0 <= 629.05,
                "[{label}] 4.0s gap [{:.3}..{:.3}] must stay inside real silence without invading 629..636s",
                snap_s - 2.0,
                snap_s + 2.0
            );
            assert!(width_s >= 4.80, "[{label}] expected full silence width >= 4.80s, got {width_s:.3}s");

            let summary = RunSummary {
                master_duration_s: total_s,
                master_fps: 23.976,
                donor_fps: Some(23.976),
                fps_stretch_ratio: None,
                pal_pitch_applied: false,
                auto_fps_disabled: false,
                forced_fps_ratio: None,
                anchor_only_validation: false,
                total_anchors: 50,
                kept_anchors: 50,
                rejected_anchors: 0,
                rejected_breakdown: Default::default(),
                rejected_windows: Vec::new(),
                suppressed_jumps: Vec::new(),
                segments: 2,
                reordered_segments: 0,
                low_confidence_pct: 0.0,
                max_jump_s: Some(delta_s),
                max_jump_at_master_s: Some(refined_s),
                master_snap_count: 1,
                fallback_required_count: 0,
                fallback_boundaries_master_s: Vec::new(),
                total_silence_inserted_s: delta_s.abs(),
                master_recap_filled_s: None,
                master_filled_intervals: Vec::new(),
                master_file: None,
                donor_file: None,
                master_anchor_track: None,
                donor_anchor_track: None,
                donor_dub_tracks: None,
                output_file: PathBuf::from("/tmp/jericho_out.mkv"),
                elapsed_s: 1.0,
            };
            let report = OffsetMapReport::build(summary, &map, master_silences, 10.0);
            assert!(
                report.boundaries[0].master_silence_used,
                "[{label}] report must record master_silence_used = true"
            );
        }
    }

    /// Regression test 2 — Non-truncation of partially intersecting silence at `snap_radius` edge
    /// + wide-window commercial-break rescue (strict against short false snaps).
    #[test]
    fn master_silence_edge_is_never_truncated_at_snap_radius_and_rescues_wide_window_break() {
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 635.75,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 635.75,
                    master_end_s: 1200.0,
                    donor_offset_s: -4.003,
                },
            ],
            master_duration_s: 1200.0,
            anchor_count: 60,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 1200.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        map.set_correlation_window_s(25.0);

        // Silence [623.97, 628.84] (width 4.87s) starts 1.78s BEFORE boundary - 10.0 = 625.75s,
        // leaving only 3.09s inside the radius — must retain its FULL 4.87s width and accommodate |delta| = 4.003s.
        let silences = vec![SilenceInterval {
            start_s: 623.97,
            end_s: 628.84,
        }];
        let (snap_s, width_s) = best_master_silence_for_boundary(&map, 0, &silences, 10.0)
            .expect("partially overlapping commercial silence must NOT be truncated or rejected");
        assert!(
            (width_s - 4.87).abs() < 0.01,
            "expected full 4.87s silence width preserved, got {width_s:.3}s"
        );
        assert!(
            (snap_s - 626.405).abs() < 0.01,
            "expected snap centered at full silence midpoint 626.405s, got {snap_s:.3}s"
        );

        // Even if boundary lagged completely past ±10.0 (e.g. 640.0s, 11.16s past end=628.84s),
        // expanded wide-window rescue (±max(10, 0.65*25 + 4.003) = ±20.253s) rescues the 4.87s break.
        map.segments[0].master_end_s = 640.0;
        map.segments[1].master_start_s = 640.0;
        let (rescued_s, rescued_w) = best_master_silence_for_boundary(&map, 0, &silences, 10.0)
            .expect("wide-window commercial-break rescue should recover [623.97..628.84]");
        assert!((rescued_w - 4.87).abs() < 0.01);
        assert!((rescued_s - 626.405).abs() < 0.01);

        // Strictness check: a short 1.3s pause outside ±10s must NOT be rescued for |delta| = 1.2s
        // because rescue requires duration >= max(1.5, 0.75 * |delta|).
        map.segments[1].donor_offset_s = -1.2;
        let short_outside = vec![SilenceInterval {
            start_s: 627.0,
            end_s: 628.3, // width 1.3s < 1.5s floor, outside [630.0..650.0]
        }];
        assert!(
            best_master_silence_for_boundary(&map, 0, &short_outside, 10.0).is_none(),
            "short 1.3s silence outside snap_radius must remain rejected by rescue floor"
        );
    }

    /// Regression test 3 — Dark Winds S01E04 scenario:
    /// Transition where the Master black screen holds continuous `-28 dB` room ambience
    /// (no silence `< -35 dB` in Master). Verifies that:
    /// 1. `best_master_silence_for_boundary` returns `None` (`per-dub fallback`).
    /// 2. `InDubSilence` stays inside the transition zone `[last_a - 1.5 .. first_b + 1.0]`
    ///    instead of jumping to a quieter dialogue pause inside confirmed Act 2 (`> first_b + 1.0`).
    /// 3. `RunSummary::human_lines()` shows `[MM:SS.d]` on `Splices:` when fallback > 0
    ///    and stays identical (no brackets) when fallback == 0.
    #[test]
    fn dark_winds_continuous_ambience_keeps_per_dub_fallback_in_zone_and_logs_summary_timecode() {
        use crate::report::RunSummary;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 1_000u32;
        let spec = float_spec(1, sr);
        let boundary_s = 1630.9_f32; // 27:10.9
        let delta_s = -2.5_f32;
        let total_s = 1645.0_f32;

        // Build a compact master slice? For 1645s at 1 kHz mono f32, buffer is only 6.5 MB.
        // Master has -20 dB dialogue and -28 dB continuous ambience across the black screen
        // [1629.5..1632.3] -> ZERO intervals below -35 dB!
        let master_frames = (total_s * sr as f32) as usize;
        let mut rng = StdRng::seed_from_u64(0xDA2C_0104);
        let mut master = vec![0.0_f32; master_frames];
        let black_lo = (1629.5 * sr as f32) as usize;
        let black_hi = (1632.3 * sr as f32) as usize;
        for (i, slot) in master.iter_mut().enumerate() {
            let amp = if (black_lo..black_hi).contains(&i) {
                0.070_f32 // ~ -28 dBFS RMS (> -35 dB silence_db!)
            } else {
                0.18_f32 // ~ -20 dBFS RMS
            };
            *slot = rng.gen_range(-1.0_f32..1.0) * amp;
        }
        let master_silences = vad::detect_silence_mono(&master, sr, -35.0, 0.30);
        assert!(
            master_silences.is_empty(),
            "continuous -28 dB ambience must produce zero < -35 dB master silences"
        );

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: boundary_s,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: boundary_s,
                    master_end_s: total_s,
                    donor_offset_s: delta_s,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 80,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        map.set_correlation_window_s(25.0);
        // Confirmed transition zone [last_a = 1629.5, first_b = 1631.5] -> tz_hi = 1632.5s.
        map.set_transition_zone(0, Some(1629.5), Some(1631.5));

        assert!(
            best_master_silence_for_boundary(&map, 0, &master_silences, 10.0).is_none(),
            "Dark Winds transition with no < -35 dB silence must fall back to per-dub"
        );

        // Build donor dub WAV:
        // - Valid quiet dub pause inside the transition zone around t_cut = 1630.8s
        //   (d_splice = t_cut - 1.25 = 1629.55s, rms ~ -44 dB < silence_db = -35 dB)
        // - An even deeper digital-silence dialogue pause inside confirmed Act 2 at
        //   t_cut = 1633.2s (> first_b + 1.0 = 1632.5s, d_splice = 1631.95s, rms = 0.0)
        // Guard must pick the transition-zone pause (<= 1632.5s), NOT 1633.2s!
        let donor_frames = ((total_s + 2.0) * sr as f32) as usize;
        let mut dub = vec![0.0_f32; donor_frames];
        let tz_pause_lo = ((1630.8 - 1.25 - 0.15) * sr as f32) as usize;
        let tz_pause_hi = ((1630.8 - 1.25 + 0.15) * sr as f32) as usize;
        let late_pause_lo = ((1633.2 - 1.25 - 0.20) * sr as f32) as usize;
        let late_pause_hi = ((1633.2 - 1.25 + 0.20) * sr as f32) as usize;
        let late_next_lo = ((1633.2 - 2.5 - 0.10) * sr as f32) as usize;
        let late_next_hi = ((1633.2 - 2.5 + 0.10) * sr as f32) as usize;
        for (i, slot) in dub.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            if (late_pause_lo..late_pause_hi).contains(&i)
                || (late_next_lo..late_next_hi).contains(&i)
            {
                *slot = 0.0; // digital silence inside confirmed Act 2 (> first_b + 1.0s)
            } else if (tz_pause_lo..tz_pause_hi).contains(&i) {
                *slot = (2.0 * std::f32::consts::PI * 120.0 * t).sin() * 0.008; // -45 dB valid dub pause in zone
            } else {
                *slot = (2.0 * std::f32::consts::PI * 240.0 * t).sin() * 0.20;
            }
        }
        let dub_path = dir.path().join("dark_winds_dub.wav");
        wav::write_interleaved_f32(&dub_path, &dub, &spec).unwrap();

        let mut cfg = test_splice_cfg();
        cfg.silence_db = -35.0;
        cfg.speech_db = -34.0;
        cfg.snap_radius_s = 10.0;
        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master_silences, 10.0);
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

        match strategies[0] {
            SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => {
                assert!((gap_s - 2.5).abs() < 1e-6);
                assert!(
                    (1628.0..=1632.5).contains(&snap_master_s),
                    "per-dub fallback must stay in transition zone [1628.0..1632.5], got {snap_master_s:.3}s"
                );
            }
            other => panic!("expected InDubSilence per-dub fallback, got {other:?}"),
        }

        // Verify concise summary formatting with [MM:SS.d] when fallback > 0 and unchanged when 0.
        let mut summary = RunSummary {
            master_duration_s: total_s,
            master_fps: 23.976,
            donor_fps: Some(23.976),
            fps_stretch_ratio: None,
            pal_pitch_applied: false,
            auto_fps_disabled: false,
            forced_fps_ratio: None,
            anchor_only_validation: false,
            total_anchors: 80,
            kept_anchors: 80,
            rejected_anchors: 0,
            rejected_breakdown: Default::default(),
            rejected_windows: Vec::new(),
            suppressed_jumps: Vec::new(),
            segments: 5,
            reordered_segments: 0,
            low_confidence_pct: 0.0,
            max_jump_s: Some(delta_s),
            max_jump_at_master_s: Some(boundary_s),
            master_snap_count: 3,
            fallback_required_count: 1,
            fallback_boundaries_master_s: vec![boundary_s],
            total_silence_inserted_s: 2.5,
            master_recap_filled_s: None,
            master_filled_intervals: Vec::new(),
            master_file: None,
            donor_file: None,
            master_anchor_track: None,
            donor_anchor_track: None,
            donor_dub_tracks: None,
            output_file: PathBuf::from("/tmp/dark_winds.mkv"),
            elapsed_s: 1.0,
        };
        let lines_with_fb = summary.human_lines();
        assert!(
            lines_with_fb
                .iter()
                .any(|l| l == "Splices: 3 into master silence, 1 need per-dub fallback [27:10.9]"),
            "expected [27:10.9] in summary Splices line, got {lines_with_fb:#?}"
        );

        summary.master_snap_count = 4;
        summary.fallback_required_count = 0;
        summary.fallback_boundaries_master_s.clear();
        let lines_no_fb = summary.human_lines();
        assert!(
            lines_no_fb
                .iter()
                .any(|l| l == "Splices: 4 into master silence, 0 need per-dub fallback"),
            "expected unchanged Splices line without brackets when fallback == 0, got {lines_no_fb:#?}"
        );
    }

    /// Test 1 & Test 2 for `--fill-extended-scenes`:
    /// 1. **Default (`fill_extended_scenes = false`)**:
    ///    - Large mid-episode negative jump (`delta_s = -4.0s`) leaves dub silence / gap-fill
    ///      (0.0s of `extra`, NO Master English audio injected in the middle, `MasterRecapPipe`
    ///      not used for the interior gap) and counts the full `4.0s` in `Total silence inserted`.
    ///    - An opening `recap` (`6.0s` at `t = 0`) in the SAME pipeline continues filling from
    ///      the Master (`kind == "recap"`) while the mid-episode `delta_s = -4.0s` stays silence.
    ///    - Without opening recap, `Master audio filled: 0.000s` and `Total silence inserted: 4.800s`.
    /// 2. **Opt-in (`fill_extended_scenes = true`)**:
    ///    - The exact same mid-episode negative jump (`delta_s = -4.0s`) fills from the Master
    ///      as `[extra ...]` matching Master audio, with `Total silence inserted == 0.0s`.
    #[test]
    fn fill_extended_scenes_default_off_preserves_opening_recap_and_opt_in_fills_extra() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping fill_extended_scenes test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let channels = 2usize;

        // Distinct 500 Hz Master audio (22 s total).
        let master_dur_s = 22.0_f64;
        let master_frames = (master_dur_s * sr as f64).round() as usize;
        let mut master_pcm = Vec::with_capacity(master_frames * channels);
        for f in 0..master_frames {
            let t = f as f32 / sr as f32;
            master_pcm.push((2.0 * std::f32::consts::PI * 500.0 * t).sin() * 0.45);
            master_pcm.push((2.0 * std::f32::consts::PI * 550.0 * t).cos() * 0.40);
        }
        let master_path = dir.path().join("master_ext_test.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &float_spec(channels as u16, sr))
            .expect("write master wav");

        // Distinct 190 Hz Donor dub audio (16 s).
        let donor_dur_s = 16.0_f64;
        let donor_frames = (donor_dur_s * sr as f64).round() as usize;
        let mut donor_pcm = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor_pcm.push((2.0 * std::f32::consts::PI * 190.0 * t).sin() * 0.30);
            donor_pcm.push((2.0 * std::f32::consts::PI * 220.0 * t).cos() * 0.25);
        }
        let donor_path = dir.path().join("donor_ext_test.wav");
        wav::write_interleaved_f32(&donor_path, &donor_pcm, &float_spec(channels as u16, sr))
            .expect("write donor wav");

        // Timeline:
        // - Opening recap [0.0..6.0s] (donor starts at master 6.0s -> off_0 = -6.0s)
        // - Act 1 dubbed [6.0..12.0s] (off_0 = -6.0s)
        // - Mid-episode negative gap [12.0..16.0s] (delta_s = -4.0s -> off_1 = -10.0s)
        // - Act 2 dubbed [16.0..22.0s] (off_1 = -10.0s)
        let segs_recap_and_mid = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 12.0,
                donor_offset_s: -6.0,
            },
            AdjSegment {
                master_start_s: 16.0,
                master_end_s: master_dur_s,
                donor_offset_s: -10.0,
            },
        ];

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.fill_recap_from_master = true;
        cfg.fill_extended_scenes = false; // default!
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path.clone(),
            master_anchor_track: 0,
            master_channels: None,
        });

        // 1A. Default (`fill_extended_scenes = false`) with opening recap + 4.0s mid-episode gap:
        let out_default_wav = dir.path().join("out_default.wav");
        let mut reader = WavStreamReader::open(&donor_path).expect("open donor");
        let writer = WavStreamWriter::create(
            &out_default_wav,
            float_spec(channels as u16, sr),
            master_frames as u64,
        )
        .expect("create out_default");
        let (filled_def, intervals_def) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut reader,
            writer,
            &segs_recap_and_mid,
            &[],
            master_dur_s,
            6.0,
            master_dur_s,
            None,
            0.010,
            &cfg,
            dir.path(),
            1,
        )
        .expect("render default");

        // Without `--fill-extended-scenes`, default mode (`fill_recap_from_master = true`)
        // fills ONLY the opening `recap` (`0..6.0s`) and keeps the mid-episode 4.0s gap
        // as clean dub silence (zero `extra` fill).
        assert_eq!(
            intervals_def.len(),
            1,
            "default fill_extended_scenes=false must produce ONLY the opening recap interval, got {intervals_def:?}"
        );
        assert_eq!(intervals_def[0].kind, "recap");
        assert!(
            (filled_def - 6.0).abs() < 0.25,
            "expected ~6.0s opening recap filled in default mode, got {filled_def}"
        );

        let pcm_def = wav::read_interleaved_f32(&out_default_wav).expect("read out_default");
        let rms_range = |samples: &[f32], t0: f64, t1: f64| -> f32 {
            let f0 = (t0 * sr as f64) as usize * channels;
            let f1 = (t1 * sr as f64) as usize * channels;
            let s = &samples[f0..f1];
            (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / s.len().max(1) as f64).sqrt()
                as f32
        };
        assert!(
            rms_range(&pcm_def.samples, 1.0, 5.0) > 0.10,
            "default mode (fill_recap_from_master=true) must fill opening recap [1..5s] from Master"
        );
        assert!(
            rms_range(&pcm_def.samples, 12.5, 15.5) < 1e-6,
            "default fill_extended_scenes=false must keep mid-episode gap [12.5..15.5s] silent, not English Master audio"
        );

        // Verify RunSummary reports ~6.0s Master audio filled (recap only) and 4.0s Total silence
        // inserted (the mid-episode gap only).
        let map_recap_and_mid = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 14.0,
                    donor_offset_s: -6.0,
                },
                Segment {
                    master_start_s: 14.0,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: -10.0,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 6.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let run_cfg = crate::cli::RunConfig {
            master_file: master_path.clone(),
            donor_file: donor_path.clone(),
            master_anchor_track: 0,
            donor_anchor_track: 0,
            donor_dub_tracks: vec![0],
            output_file: dir.path().join("out.mkv"),
            keep_temp: false,
            keep_tail: false,
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            threads: None,
            silence_db: -35.0,
            silence_min_ms: 300,
            anchor_rate: 16_000,
            correlation_window_s: 25.0,
            max_drift_s: 60.0,
            max_segment_jump_s: 10.0,
            snap_radius_s: 10.0,
            crossfade_ms: 10,
            smooth_gaps: false,
            fill_recap_from_master: true,
            fill_extended_scenes: false,
            reordered_scenes: false,
            gap_fill_margin_s: 1.0,
            speech_db: -34.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            pal_pitch_correction: true,
            keep_pitch: false,
            anchor_only_validation: false,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 0,
            fps_mode: crate::cli::FpsMode::Auto,
            keep_master_subs: true,
            include_donor_forced_subs: true,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
        };
        let fps = crate::FpsInfo {
            master_fps: 23.976,
            donor_fps: Some(23.976),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
        };
        let summary_def = crate::build_run_summary(
            &run_cfg,
            &fps,
            &map_recap_and_mid,
            &[],
            filled_def,
            intervals_def,
            std::time::Instant::now(),
        );
        assert!(
            (summary_def.total_silence_inserted_s - 4.0).abs() < 0.05,
            "expected Total silence inserted = 4.0s (mid-episode gap only, recap filled), got {:.3}s",
            summary_def.total_silence_inserted_s
        );
        assert!(summary_def.master_recap_filled_s.is_some_and(|v| (v - 6.0).abs() < 0.25));
        let lines_def = summary_def.human_lines();
        assert!(
            lines_def.iter().any(|l| l == "Total silence inserted: 4.000s"),
            "expected Total silence inserted: 4.000s in {lines_def:?}"
        );
        assert!(
            lines_def.iter().any(|l| l.contains("[recap ") && !l.contains("extra")),
            "expected recap-only Master-fill annotation without extra in {lines_def:?}"
        );

        // 1B. Default (`fill_extended_scenes = false`) with NO opening recap + 4.8s mid-episode gap:
        let segs_mid_only = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 8.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 12.8,
                master_end_s: 20.0,
                donor_offset_s: -4.8,
            },
        ];
        let out_mid_only_wav = dir.path().join("out_mid_only.wav");
        let mut reader_mid = WavStreamReader::open(&donor_path).expect("open donor");
        let writer_mid = WavStreamWriter::create(
            &out_mid_only_wav,
            float_spec(channels as u16, sr),
            (20.0 * sr as f64) as u64,
        )
        .expect("create out_mid_only");
        let (filled_mid_only, intervals_mid_only) =
            render_and_fill_streaming_to_sink_with_fades_and_intro(
                &mut reader_mid,
                writer_mid,
                &segs_mid_only,
                &[],
                20.0,
                0.0,
                20.0,
                None,
                0.010,
                &cfg,
                dir.path(),
                1,
            )
            .expect("render mid_only default");
        assert_eq!(filled_mid_only, 0.0);
        assert!(intervals_mid_only.is_empty());

        let map_mid_only = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 10.4,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 10.4,
                    master_end_s: 20.0,
                    donor_offset_s: -4.8,
                },
            ],
            master_duration_s: 20.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 20.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let summary_mid_only = crate::build_run_summary(
            &run_cfg,
            &fps,
            &map_mid_only,
            &[],
            filled_mid_only,
            intervals_mid_only,
            std::time::Instant::now(),
        );
        let lines_mid_only = summary_mid_only.human_lines();
        assert!(
            lines_mid_only.iter().any(|l| l == "Total silence inserted: 4.800s"),
            "expected Total silence inserted: 4.800s in {lines_mid_only:?}"
        );
        assert!(
            lines_mid_only.iter().any(|l| l == "Master audio filled: 0.000s"),
            "expected Master audio filled: 0.000s in {lines_mid_only:?}"
        );

        // 2. Opt-in (`fill_extended_scenes = true`): same mid-episode 4.0s gap fills as `extra`!
        let mut cfg_opt_in = cfg.clone();
        cfg_opt_in.fill_extended_scenes = true;
        let out_opt_in_wav = dir.path().join("out_opt_in.wav");
        let mut reader_opt = WavStreamReader::open(&donor_path).expect("open donor");
        let writer_opt = WavStreamWriter::create(
            &out_opt_in_wav,
            float_spec(channels as u16, sr),
            master_frames as u64,
        )
        .expect("create out_opt_in");
        let (filled_opt, intervals_opt) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut reader_opt,
            writer_opt,
            &segs_recap_and_mid,
            &[],
            master_dur_s,
            6.0,
            master_dur_s,
            None,
            0.010,
            &cfg_opt_in,
            dir.path(),
            1,
        )
        .expect("render opt-in");

        assert_eq!(
            intervals_opt.len(),
            2,
            "opt-in must fill both opening recap and mid-episode extra, got {intervals_opt:?}"
        );
        assert_eq!(intervals_opt[0].kind, "recap");
        assert_eq!(intervals_opt[1].kind, "extra");
        assert!(
            (filled_opt - 10.0).abs() < 0.25,
            "expected ~10.0s total Master audio filled (6s recap + 4s extra), got {filled_opt:.3}s"
        );
        let pcm_opt = wav::read_interleaved_f32(&out_opt_in_wav).expect("read out_opt_in");
        assert!(
            rms_range(&pcm_opt.samples, 12.5, 15.5) > 0.15,
            "opt-in fill_extended_scenes=true must inject level-matched Master audio into [12.5..15.5s]"
        );

        let mut run_cfg_opt = run_cfg;
        run_cfg_opt.fill_extended_scenes = true;
        let summary_opt = crate::build_run_summary(
            &run_cfg_opt,
            &fps,
            &map_recap_and_mid,
            &[],
            filled_opt,
            intervals_opt,
            std::time::Instant::now(),
        );
        assert!(
            summary_opt.total_silence_inserted_s < 0.25,
            "opt-in extra fill must clear silence inserted, got {:.3}s",
            summary_opt.total_silence_inserted_s
        );
        let lines_opt = summary_opt.human_lines();
        assert!(
            lines_opt.iter().any(|l| l.contains("[recap ") && l.contains("extra ")),
            "expected both recap and extra in {lines_opt:?}"
        );
    }

    /// Test 3 — Parallel Opus block planner with 5 segments and multiple 4s–5s silence /
    /// `rubberband` splices (Jericho S01E01 topology, default `fill_extended_scenes = false`):
    /// Verifies zero `extra` Master-fill zones (no `MasterRecapPipe`), clean `K = 4` split
    /// selection, and strict isolation of every cut `p_k` (including its preroll/lookahead
    /// ±500 ms neighborhood) from all 4 silence and `--smooth-gaps` (`rubberband`) windows.
    #[test]
    fn parallel_opus_split_points_stay_isolated_across_five_segments_with_4s_5s_gaps() {
        let sr = f64::from(OPUS_PARALLEL_SAMPLE_RATE); // 48_000 Hz
        let total_s = 2400.0_f64; // 40 min episode (5 acts)
        let total_frames = (total_s * sr).round() as u64;
        let xfade_s = 0.010_f64;
        let xfade_n = (xfade_s * sr).round() as usize;

        // 5 segments separated by 4 negative-delta commercial breaks of 4.0s, 4.5s, 4.8s, 4.2s
        // placed right near 1/4, 1/2, 3/4 block targets (600s, 1200s, 1800s) to stress isolation!
        let segments = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 598.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 602.0, // 4.0 s gap right on 600s (1/4 mark!)
                master_end_s: 1197.75,
                donor_offset_s: -4.0,
            },
            AdjSegment {
                master_start_s: 1202.25, // 4.5 s gap right on 1200s (1/2 mark!)
                master_end_s: 1797.6,
                donor_offset_s: -8.5,
            },
            AdjSegment {
                master_start_s: 1802.4, // 4.8 s gap right on 1800s (3/4 mark!)
                master_end_s: 2097.9,
                donor_offset_s: -13.3,
            },
            AdjSegment {
                master_start_s: 2102.1, // 4.2 s gap
                master_end_s: total_s,
                donor_offset_s: -17.5,
            },
        ];

        let seg_frames: Vec<SegFrames> = segments
            .iter()
            .enumerate()
            .map(|(idx, seg)| {
                let m_start = (seg.master_start_s * sr).round() as i64;
                let m_end = (seg.master_end_s * sr).round() as i64;
                let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr).round() as i64;
                SegFrames {
                    m_start,
                    m_end,
                    donor_start,
                    seg_len: (m_end - m_start) as usize,
                    fade_in_frames: if idx > 0 { xfade_n } else { 0 },
                    fade_out_frames: if idx + 1 < segments.len() { xfade_n } else { 0 },
                    fade_in_hann: false,
                    fade_out_hann: false,
                }
            })
            .collect();

        // Offer master silences BOTH inside the 4s-5s commercial gaps (must NOT be picked as p_k!)
        // and inside stable dialogue pauses 12s away from each break (valid p_k candidates!).
        let master_silences = vec![
            SilenceInterval { start_s: 598.0, end_s: 602.0 },
            SilenceInterval { start_s: 615.0, end_s: 616.0 },
            SilenceInterval { start_s: 1197.75, end_s: 1202.25 },
            SilenceInterval { start_s: 1216.0, end_s: 1217.0 },
            SilenceInterval { start_s: 1797.6, end_s: 1802.4 },
            SilenceInterval { start_s: 1815.0, end_s: 1816.0 },
            SilenceInterval { start_s: 2097.9, end_s: 2102.1 },
        ];

        for smooth_gaps in [true, false] {
            let mut cfg = test_splice_cfg();
            cfg.smooth_gaps = smooth_gaps;
            cfg.fill_recap_from_master = true;
            cfg.fill_extended_scenes = false; // default: zero `extra`!
            cfg.gap_fill_margin_s = 1.0;
            cfg.gap_fill_max_ratio = 1.2;
            cfg.master_recap_source = Some(MasterRecapSource {
                master_file: PathBuf::from("/tmp/dummy_master.mkv"),
                master_anchor_track: 0,
                master_channels: None,
            });

            // 1. Default `fill_extended_scenes = false` produces ZERO Master fill zones
            //    (no `extra`, no unnecessary `MasterRecapPipe`).
            let recap_zones = detect_authorized_master_fill_zones(
                &segments,
                &seg_frames,
                total_frames as usize,
                0,
                total_frames as i64,
                None,
                sr,
                &cfg,
            );
            assert!(
                recap_zones.is_empty(),
                "smooth_gaps={smooth_gaps}: default fill_extended_scenes=false must yield 0 recap_zones, got {:?}",
                recap_zones
            );

            // 2. When `smooth_gaps = true`, all 4 commercial breaks get `GapDescriptor`s.
            let gap_descs = if smooth_gaps {
                build_gap_descriptors(&segments, usize::MAX, sr, xfade_s, &cfg, 1, &[])
            } else {
                Vec::new()
            };
            assert_eq!(gap_descs.len(), if smooth_gaps { 4 } else { 0 });

            // 3. Planner selects K = 4 blocks cleanly with every p_k isolated from every
            //    4s-5s silence / rubberband splice zone!
            let stable_spans = compute_stable_dub_spans(
                &seg_frames,
                &recap_zones,
                &gap_descs,
                0,
                total_frames as i64,
                total_frames,
                None,
            );
            let (k_actual, splits, reasons) = select_parallel_opus_split_points(
                4,
                total_frames,
                &stable_spans,
                &master_silences,
                None,
            )
            .expect("split planning ok")
            .expect("must find 3 clean split points for K=4 blocks");
            assert_eq!(k_actual, 4);
            assert_eq!(splits.len(), 3);
            assert!(reasons.iter().all(|&r| r == "silence"));

            let block_ranges = compute_parallel_opus_block_ranges(&splits, total_frames);
            verify_zones_isolated_in_blocks(&block_ranges, &seg_frames, &recap_zones, &gap_descs)
                .unwrap_or_else(|e| {
                    panic!("smooth_gaps={smooth_gaps}: block isolation failed: {e}")
                });

            // Explicitly verify NO split neighborhood touches any of the 4s-5s gaps or gap_descs.
            for &p in &splits {
                let neigh_lo =
                    OPUS_PARALLEL_FRAME_SAMPLES * (p - OPUS_PARALLEL_PREROLL_PACKETS)
                        - OPUS_PARALLEL_CUT_MARGIN_FRAMES;
                let neigh_hi =
                    OPUS_PARALLEL_FRAME_SAMPLES * (p + 2) + OPUS_PARALLEL_CUT_MARGIN_FRAMES;
                for pair in seg_frames.windows(2) {
                    let g_lo = (pair[0].m_end - pair[0].fade_out_frames as i64) as u64;
                    let g_hi = (pair[1].m_start + pair[1].fade_in_frames as i64) as u64;
                    assert!(
                        neigh_hi <= g_lo || neigh_lo >= g_hi,
                        "smooth_gaps={smooth_gaps}: split p={p} neighborhood [{neigh_lo}..{neigh_hi}) overlaps splice/gap [{g_lo}..{g_hi})"
                    );
                }
                for d in &gap_descs {
                    let d_lo = d.zone_start_frame as u64;
                    let d_hi = (d.zone_start_frame + d.zone_n as i64) as u64;
                    assert!(
                        neigh_hi <= d_lo || neigh_lo >= d_hi,
                        "smooth_gaps={smooth_gaps}: split p={p} neighborhood [{neigh_lo}..{neigh_hi}) overlaps rubberband zone [{d_lo}..{d_hi})"
                    );
                }
            }
        }
    }

    /// Section 5 Test 1 — Dual-Edge Seam Lock + Speech Guard:
    /// Extended scene (`L = 12 s` at Master `[35.0 .. 47.0 s]`) inserted in the middle of a
    /// continuous-music scene with active dubbed speech near the seam, `snap_radius_s = 15.0`,
    /// and a false 13 s silence `9 s` ahead (`[56.0 .. 69.0 s]`):
    /// - Dual-Edge Seam Lock pins `[t_in, t_out]` within `< 50 ms` of `(35.0, 47.0)`.
    /// - Speech Guard rejects the distant silence `9 s` ahead (never crossing active speech)
    ///   and keeps the final splice cut within `< 50 ms` of the real seam.
    #[test]
    fn dual_edge_seam_lock_and_speech_guard_block_distant_silence_pull() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 8_000u32;
        let t_in_true = 35.0_f64;
        let extra_len = 12.0_f64;
        let t_out_true = t_in_true + extra_len; // 47.0 s
        let master_dur_s = 82.0_f64;

        // Deterministic broadband music + speech bursts near the seam.
        let mut rng = 0xCAFE_BABE_9988_7766_u64;
        let mut next_n = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 32) as i32) as f32 / (i32::MAX as f32)
        };
        let n_a = (t_in_true * sr as f64) as usize;
        let n_ext = (extra_len * sr as f64) as usize;
        let n_b = ((master_dur_s - t_out_true) * sr as f64) as usize;

        // Continuous background music (-28 dBFS) + active speech (-14 dBFS) in [31..34.8s]
        // and [47.2..55.5s], followed by a false 13 s silence 9 s ahead [56.0..69.0s].
        let mut seg_a = Vec::with_capacity(n_a);
        for f in 0..n_a {
            let t = f as f64 / sr as f64;
            let amp = if t >= 31.0 && t <= 34.80 { 0.25 } else { 0.05 };
            seg_a.push(next_n() * amp);
        }
        let seg_ext: Vec<f32> = (0..n_ext).map(|_| next_n() * 0.16).collect();
        let mut seg_b = Vec::with_capacity(n_b);
        for f in 0..n_b {
            let t_master = t_out_true + f as f64 / sr as f64;
            let amp = if t_master >= 56.0 && t_master <= 69.0 {
                0.0 // false 13 s silence 9 s ahead of t_out!
            } else if t_master >= 47.20 && t_master <= 55.50 {
                0.25 // active speech between seam and distant silence
            } else {
                0.05 // continuous music across seam
            };
            seg_b.push(next_n() * amp);
        }

        let mut master_mono = Vec::with_capacity(n_a + n_ext + n_b);
        master_mono.extend_from_slice(&seg_a);
        master_mono.extend_from_slice(&seg_ext);
        master_mono.extend_from_slice(&seg_b);

        let mut donor_mono = Vec::with_capacity(n_a + n_b);
        donor_mono.extend_from_slice(&seg_a);
        donor_mono.extend_from_slice(&seg_b);

        // Stereo dub WAV mirrors donor speech/music layout (active speech right before & after seam,
        // quiet 40 ms gap on continuous music right at the true seam t_donor = 35.0 s).
        let mut dub_stereo = Vec::with_capacity(donor_mono.len() * 2);
        for &s in &donor_mono {
            dub_stereo.push(s);
            dub_stereo.push(s);
        }
        let dub_path = dir.path().join("dub_dual_edge.wav");
        wav::write_interleaved_f32(&dub_path, &dub_stereo, &float_spec(2, sr)).unwrap();

        let master_silences = vec![SilenceInterval {
            start_s: 56.0,
            end_s: 69.0,
        }];

        // Coarse boundary intentionally shifted +4 s toward the false silence.
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: (t_in_true + extra_len * 0.5 + 4.0) as f32,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: (t_in_true + extra_len * 0.5 + 4.0) as f32,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: -(extra_len as f32),
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };

        map.refine_transitions_with_options(
            &master_mono,
            &donor_mono,
            sr,
            5.0,
            1.0,
            -35.0,
            -34.0,
            &master_silences,
            true,
        );

        let (de_in, de_out) = map
            .dual_edge_seam(0)
            .expect("Dual-Edge Seam Lock must trigger on 12 s extended scene");
        assert!(
            (f64::from(de_in) - t_in_true).abs() < 0.050
                && (f64::from(de_out) - t_out_true).abs() < 0.050,
            "Dual-Edge seam must lock within 50 ms of ({t_in_true:.3}, {t_out_true:.3}), got ({de_in:.3}, {de_out:.3})"
        );
        assert!(
            !map.dual_edge_seam_in_master_silence(0),
            "continuous-music seam must not be flagged as act-break silence"
        );

        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = true;
        cfg.snap_radius_s = 15.0; // reaches all the way to the false silence 9 s ahead!
        cfg.speech_db = -34.0;
        cfg.silence_db = -35.0;

        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master_silences, 15.0);
        assert!(
            master_decisions[0].is_none(),
            "Speech Guard must block distant false silence [56..69s] from pulling Dual-Edge seam"
        );

        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
        // Also test Speech Guard even if a synthetic distant master_decision were passed in!
        let forced_distant = vec![Some(MasterSnap {
            snap_master_s: 62.5,
            gap_s: extra_len,
            silence_width_s: 13.0,
        })];
        let strategies = classify_strategies_for_dub(
            &map,
            &segs,
            &forced_distant,
            &master_silences,
            &[],
            &mut dub_reader,
            None,
            &cfg,
            1,
        )
        .expect("classify strategies ok");

        let (cut_center, gap_s) = match strategies[0] {
            SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => (snap_master_s, gap_s),
            SpliceStrategy::AtBoundary { gap_s } => (segs[0].master_end_s, gap_s),
            SpliceStrategy::InMasterSilence { snap_master_s, .. } => {
                panic!("Speech Guard failed: jumped to distant InMasterSilence at {snap_master_s:.3}s")
            }
        };
        let cut_in = cut_center - 0.5 * gap_s;
        let cut_out = cut_center + 0.5 * gap_s;
        assert!(
            (cut_in - t_in_true).abs() < 0.050 && (cut_out - t_out_true).abs() < 0.050,
            "final guarded cut [{cut_in:.3}..{cut_out:.3}] must stay within < 50 ms of true seam [{t_in_true:.3}..{t_out_true:.3}]"
        );
    }

    /// Section 5 Test 2 — Speech-Gated RMS Matching + Anti-Clip Soft-Knee Limiter +
    /// Noise-Floor Guard + 5.1 -> 2.0 Balanced Downmix:
    /// 1. Master `-26 dBFS` vs Dub `-17 dBFS` computes `+9.0 dB` gain; boosted peaks
    ///    exceeding `-3.0 dBFS` are smoothly soft-limited below `-1.0 dBFS` (zero `i16` clip).
    /// 2. Near-silent Master stretch (`< -50 dBFS` room tone) receives `0.0 dB` (no hiss boost).
    /// 3. `build_master_recap_pipe_args_with_layout` configures balanced ITU `FC * 0.707`
    ///    downmix when Master is `5.1` (`6ch`) and output dub is `2.0`.
    #[test]
    fn speech_gated_rms_matching_anti_clip_noise_guard_and_51_downmix() {
        let sr = 16_000.0_f64;
        let channels = 2usize;
        let n_frames = (3.0 * sr) as usize;

        let make_stereo_sine_db = |target_rms_db: f32, freq_hz: f64| -> Vec<f32> {
            // Sine peak = rms * sqrt(2).
            let rms_lin = 10.0_f64.powf(f64::from(target_rms_db) / 20.0);
            let peak = (rms_lin * std::f64::consts::SQRT_2) as f32;
            let mut out = Vec::with_capacity(n_frames * channels);
            for f in 0..n_frames {
                let t = f as f64 / sr;
                let v = (2.0 * std::f64::consts::PI * freq_hz * t).sin() as f32 * peak;
                out.push(v);
                out.push(v);
            }
            out
        };

        // 1. Master -26 dBFS vs Dub -17 dBFS -> ~+9.0 dB gain (clamped cleanly at +9.0 dB).
        let master_quiet_pcm = make_stereo_sine_db(-26.0, 600.0);
        let dub_loud_pcm = make_stereo_sine_db(-17.0, 600.0);
        let mut m_acc = SpeechGatedRmsAcc::new(channels, sr);
        m_acc.push_interleaved_f32(&master_quiet_pcm);
        let mut d_acc = SpeechGatedRmsAcc::new(channels, sr);
        d_acc.push_interleaved_f32(&dub_loud_pcm);
        let m_stats = m_acc.finish();
        let d_stats = d_acc.finish();
        assert!((m_stats.rms_db - (-26.0)).abs() < 0.35, "got {:.2}", m_stats.rms_db);
        assert!((d_stats.rms_db - (-17.0)).abs() < 0.35, "got {:.2}", d_stats.rms_db);
        let gain_db = compute_master_fill_gain_db(m_stats, d_stats);
        assert!(
            (gain_db - 9.0).abs() < 0.35,
            "expected ~+9.0 dB gain for -26 vs -17 dBFS, got {gain_db:+.2} dB"
        );

        // Apply gain + soft-knee limiter to a mix containing normal speech + a loud transient (0.45 * 2.82 = 1.27):
        let gain_lin = 10.0_f32.powf(gain_db / 20.0);
        let mut buf = vec![0.05_f32, -0.10, 0.45, -0.55, 0.90, -0.95];
        apply_gain_and_soft_knee_limiter(&mut buf, gain_lin);
        // Normal low-level samples below -3 dBFS remain strictly linear.
        assert!((buf[0] - 0.05 * gain_lin).abs() < 1e-5);
        assert!((buf[1] - (-0.10 * gain_lin)).abs() < 1e-5);
        // High boosted peaks are smoothly limited strictly below -1.0 dBFS (never clipping i16!).
        for &v in &buf[2..] {
            assert!(
                v.abs() < MASTER_LIMITER_CEILING + 1e-6 && v.abs() > MASTER_LIMITER_KNEE,
                "boosted peak must be soft-limited into (-3 dBFS .. -1 dBFS], got {v:.5}"
            );
        }

        // 2. Noise-Floor Guard: near-silent Master stretch (< -50 dBFS) gets 0.0 dB (no hiss boost!).
        let master_room_tone = make_stereo_sine_db(-52.0, 500.0);
        let mut noise_acc = SpeechGatedRmsAcc::new(channels, sr);
        noise_acc.push_interleaved_f32(&master_room_tone);
        let noise_stats = noise_acc.finish();
        assert!(noise_stats.active_s < MASTER_RMS_MIN_ACTIVE_S);
        let noise_gain_db = compute_master_fill_gain_db(noise_stats, d_stats);
        assert_eq!(
            noise_gain_db, 0.0,
            "near-silent < -50 dBFS master stretch must never receive positive noise boost"
        );

        // 3. Balanced 5.1 -> 2.0 downmix check in `MasterRecapPipe` arguments.
        let args_51_to_20 = crate::ffmpeg::build_master_recap_pipe_args_with_layout(
            Path::new("master.mkv"),
            1,
            120.0,
            15.0,
            48_000,
            2,
            Some(1),
            Some(6),
        );
        let args_str: Vec<String> = args_51_to_20
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args_str
                .iter()
                .any(|s| s == crate::ffmpeg::MASTER_51_TO_20_DOWNMIX_FILTER),
            "5.1 Master -> 2.0 Dub must select dialogue-preserving ITU FC*0.707 pan downmix: {args_str:?}"
        );
        let args_20_to_20 = crate::ffmpeg::build_master_recap_pipe_args_with_layout(
            Path::new("master.mkv"),
            1,
            120.0,
            15.0,
            48_000,
            2,
            Some(1),
            Some(2),
        );
        assert!(
            args_20_to_20
                .iter()
                .any(|s| s.to_string_lossy() == "aresample=rematrix_maxval=1.0"),
            "2.0 -> 2.0 must keep standard aresample filter"
        );
    }

    /// Section 5 Test 3 — Adaptive Equal-Power Crossfade + RunSummary formatting:
    /// 1. Equal-power weights conserve total energy (`cos^2(u*pi/2) + sin^2(u*pi/2) == 1.0`).
    /// 2. Continuous ambience/music without nearby vocal transient widens to `90..130 ms` (~`110 ms`).
    /// 3. Edge next to a vocal attack (`< 70 ms` margin) dynamically contracts to `18..35 ms` (~`25 ms`).
    /// 4. `RunSummary::human_lines()` prints `extra` with `MM:SS.mmm..MM:SS.mmm` only (gain/xfade stay in JSON).
    #[test]
    fn adaptive_equal_power_crossfade_constant_energy_ambient_vs_vocal_transient() {
        // 1. Constant-energy law across every frame of the crossfade.
        let n = 110usize;
        for k in 0..n {
            let u = (k as f32 + 0.5) / n as f32;
            let angle = u * std::f32::consts::FRAC_PI_2;
            let power = angle.cos().powi(2) + angle.sin().powi(2);
            assert!(
                (power - 1.0).abs() < 1e-6,
                "equal-power sum must equal 1.0 at k={k}, got {power}"
            );
        }

        // 2. Continuous background ambience (-40 dBFS, no speech within 500 ms) -> ~110 ms (90..130 ms).
        let step_s = VALLEY_STEP_S; // 15 ms
        let ambient_env = vec![-40.0_f32; 40]; // 600 ms
        let amb_margin =
            measure_speech_transient_margin_s(&ambient_env, 10.0, step_s, 10.0, -34.0, true);
        let amb_xfade_s = select_adaptive_master_xfade_s(amb_margin, 0.50);
        assert!(
            amb_xfade_s >= 0.090 && amb_xfade_s <= 0.130,
            "continuous background ambience must pick 90..130 ms xfade, got {:.1} ms",
            amb_xfade_s * 1000.0
        );

        // Continuous steady orchestral score (-26 dBFS, flat, no vocal burst) -> also 90..130 ms!
        let steady_music_env = vec![-26.0_f32; 40];
        let music_margin =
            measure_speech_transient_margin_s(&steady_music_env, 10.0, step_s, 10.0, -34.0, true);
        let music_xfade_s = select_adaptive_master_xfade_s(music_margin, 0.50);
        assert!(
            music_xfade_s >= 0.090 && music_xfade_s <= 0.130,
            "steady background music without vocal transient must pick 90..130 ms xfade, got {:.1} ms",
            music_xfade_s * 1000.0
        );

        // 3. Vocal transient 30 ms after seam (< 70 ms margin) -> contracts to 18..35 ms (~22 ms).
        let mut speech_attack_env = vec![-42.0_f32; 40];
        for v in &mut speech_attack_env[2..] {
            *v = -16.0; // sharp vocal onset at 2 * 15 ms = 30 ms!
        }
        let speech_margin =
            measure_speech_transient_margin_s(&speech_attack_env, 10.0, step_s, 10.0, -34.0, true);
        assert!(speech_margin < 0.070, "expected margin < 70 ms, got {speech_margin:.3}s");
        let speech_xfade_s = select_adaptive_master_xfade_s(speech_margin, 0.50);
        assert!(
            speech_xfade_s >= 0.018 && speech_xfade_s <= 0.035,
            "edge next to vocal attack must contract to 18..35 ms, got {:.1} ms",
            speech_xfade_s * 1000.0
        );

        // 4. Verify `MasterFilledInterval` preserves dB gain + in/out xfade ms for JSON,
        //    while `RunSummary::human_lines()` prints only `kind start..end`.
        let zone = MasterRecapZone {
            gap_start_frame: (754.5 * 48_000.0) as i64,
            gap_end_frame: (782.9 * 48_000.0) as i64,
            boundary_idx: Some(0),
            left_cf_frames: (0.110 * 48_000.0) as usize,
            right_cf_frames: (0.025 * 48_000.0) as usize,
            left_seg_idx: Some(0),
            right_seg_idx: Some(1),
            gain_db: 4.2,
            reason: "extended_scene_gap",
            handled: true,
        };
        let iv = zone.to_filled_interval(48_000.0, 28.4);
        assert_eq!(iv.gain_db, Some(4.2));
        assert_eq!(iv.left_xfade_ms, Some(110.0));
        assert_eq!(iv.right_xfade_ms, Some(25.0));
        let summary = crate::report::RunSummary {
            master_duration_s: 3600.0,
            master_fps: 25.0,
            donor_fps: Some(25.0),
            fps_stretch_ratio: None,
            pal_pitch_applied: false,
            auto_fps_disabled: false,
            forced_fps_ratio: None,
            anchor_only_validation: false,
            total_anchors: 100,
            kept_anchors: 100,
            rejected_anchors: 0,
            rejected_breakdown: Default::default(),
            rejected_windows: Vec::new(),
            suppressed_jumps: Vec::new(),
            segments: 2,
            reordered_segments: 0,
            low_confidence_pct: 0.0,
            max_jump_s: Some(-28.4),
            max_jump_at_master_s: Some(768.7),
            master_snap_count: 0,
            fallback_required_count: 1,
            fallback_boundaries_master_s: vec![768.7],
            total_silence_inserted_s: 0.0,
            master_recap_filled_s: Some(28.4),
            master_filled_intervals: vec![iv],
            master_file: None,
            donor_file: None,
            master_anchor_track: None,
            donor_anchor_track: None,
            donor_dub_tracks: None,
            output_file: PathBuf::from("out.mkv"),
            elapsed_s: 12.0,
        };
        let lines = summary.human_lines();
        assert!(
            lines.iter().any(|l| {
                l == "Master audio filled: 28.400s [extra 12:34.500..13:02.900]"
            }),
            "expected concise extra summary without gain/xfade in {lines:?}"
        );
    }

    fn write_f32_mono_wav(path: &Path, sr: u32, samples: &[f32]) {
        let pcm_i16: Vec<i16> = samples
            .iter()
            .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        write_s16le_wav_file(path, sr, 1, &pcm_i16);
    }

    /// Generate speech-like modulated broadband audio (syllable bursts across
    /// 150..1800 Hz + transient consonants) with zero-mean signed PRNG for
    /// realistic Stage-A 8-band spectral NCC + Stage-B GCC-PHAT matching.
    fn synth_speech_like(len_samps: usize, sr: u32, seed: u64, amp: f32) -> Vec<f32> {
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = vec![0.0_f32; len_samps];
        let mut lp1 = 0.0_f32;
        let mut lp2 = 0.0_f32;
        let mut hp = 0.0_f32;
        let mut prev_x = 0.0_f32;
        let sr_f = sr as f32;
        for (i, slot) in out.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let white = ((rng >> 32) as i32) as f32 / (i32::MAX as f32);
            // Irregular seed-dependent syllable-rate envelope (1.7..5.9 Hz modulation)
            let t = i as f32 / sr_f;
            let f1 = 1.7 + ((seed % 19) as f32) * 0.13;
            let f2 = 3.1 + ((seed % 23) as f32) * 0.12;
            let mod_env = 0.50
                + 0.32 * (std::f32::consts::TAU * f1 * t + (seed as f32 * 0.13)).sin()
                + 0.28 * (std::f32::consts::TAU * f2 * t + (seed as f32 * 0.29)).cos();
            let gate = if mod_env > 0.20 { mod_env } else { 0.04 };
            // Bandpass ~150..2200 Hz via 1-pole HP + 2-pole LP
            hp = 0.92 * (hp + white - prev_x);
            prev_x = white;
            lp1 += 0.35 * (hp - lp1);
            lp2 += 0.35 * (lp1 - lp2);
            // Add distinct time-varying formant tone so spectral sub-bands have rich contrast
            let f_formant = 320.0 + 480.0 * (0.5 + 0.5 * (std::f32::consts::TAU * 0.61 * t + seed as f32).sin());
            let voiced = 0.22 * (std::f32::consts::TAU * f_formant * t).sin();
            *slot = amp * gate * (lp2 * 2.2 + voiced);
        }
        out
    }

    /// Monotonic read-order auditor wrapping an in-memory PCM buffer to verify that
    /// `refine_all_master_fill_zones_sorted_by_donor` scans out-of-order reordered
    /// Donor neighbor windows in ONE strictly monotonic ascending Donor pass (`O(1)` RAM).
    struct MonotonicAuditPcmSource {
        pcm: Vec<f32>,
        channels: usize,
        sample_rate: u32,
        last_read_start: i64,
        backward_seeks: usize,
        read_starts: Vec<i64>,
    }

    impl PcmFrameSource for MonotonicAuditPcmSource {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }
        fn channels(&self) -> usize {
            self.channels
        }
        fn known_total_frames(&self) -> Option<u64> {
            Some((self.pcm.len() / self.channels) as u64)
        }
        fn read_frames_into(
            &mut self,
            start_frame: i64,
            frame_count: usize,
            dst: &mut Vec<f32>,
        ) -> Result<()> {
            if start_frame < self.last_read_start {
                self.backward_seeks += 1;
            }
            self.last_read_start = start_frame;
            self.read_starts.push(start_frame);
            let total = frame_count * self.channels;
            dst.clear();
            dst.resize(total, 0.0);
            let n_frames = self.pcm.len() / self.channels;
            for f in 0..frame_count {
                let src_f = start_frame + f as i64;
                if src_f >= 0 && (src_f as usize) < n_frames {
                    let s0 = src_f as usize * self.channels;
                    let d0 = f * self.channels;
                    dst[d0..d0 + self.channels].copy_from_slice(&self.pcm[s0..s0 + self.channels]);
                }
            }
            Ok(())
        }
    }

    /// Test 1 (Section 4):
    /// Full swap of scenes `> 120 s` apart under `max_drift_s = 60` + out-of-order RMS
    /// neighbor windows:
    /// - `--allow-reordered-scenes` (`fill_extended_scenes = false`) fills real `W_gap`
    ///   with silence (`0.0 s` extra Master fill).
    /// - `--fill-extended-scenes` (`fill_extended_scenes = true`) fills English Master
    ///   audio ONLY in real `W_gap`, performs ZERO false English fill on direct backward
    ///   re-seek cut (`W_gap < 0.20 s`), runs `refine_all_master_fill_zones_sorted_by_donor`
    ///   in strictly monotonic Donor order (0 backward seeks), and verifies sample-accurate
    ///   backward re-seek rendering on `.mka`/WAV.
    #[test]
    fn non_linear_reordered_swap_120s_rms_sorted_and_backward_seek() {
        let sr = 4_000u32;
        let s = sr as usize;

        // Build 4 distinct scenes:
        //   A: 40 s  (Donor 0..40)
        //   B: 50 s  (Donor 40..90)
        //   C: 80 s  (Donor 90..170)
        //   D: 30 s  (Donor 170..200) -> > 120 s ahead of Master t=40!
        // Exclusive Master-only scene E: 12 s (not in Donor!)
        let scene_a = synth_speech_like(40 * s, sr, 101, 0.25);
        let scene_b = synth_speech_like(50 * s, sr, 202, 0.25);
        let scene_c = synth_speech_like(80 * s, sr, 303, 0.25);
        let scene_d = synth_speech_like(30 * s, sr, 404, 0.25);
        let scene_e_only = synth_speech_like(12 * s, sr, 505, 0.25);

        // Donor order: [A (0..40), B (40..90), C (90..170), D (170..200)] (200 s)
        let mut donor = Vec::with_capacity(200 * s);
        donor.extend_from_slice(&scene_a);
        donor.extend_from_slice(&scene_b);
        donor.extend_from_slice(&scene_c);
        donor.extend_from_slice(&scene_d);

        // Master order:
        //   0..40   : A (off = 0)
        //   40..70  : D (off = +130s -> > 120s swap, DIRECT cut at t=40, W_gap = 0!)
        //   70..82  : E (12 s exclusive Master gap W_gap = 12s!)
        //   82..132 : B (off = -42s -> BACKWARD jump from Donor 200 to Donor 40!)
        //   132..212: C (off = -42s -> continuous with B)
        let mut master = Vec::with_capacity(212 * s);
        master.extend_from_slice(&scene_a);
        master.extend_from_slice(&scene_d);
        master.extend_from_slice(&scene_e_only);
        master.extend_from_slice(&scene_b);
        master.extend_from_slice(&scene_c);

        let (raw, silent) = crate::correlation::correlate_sliding_with_options(
            &master,
            &donor,
            sr,
            20.0,
            10.0,
            60.0, // max_drift_s = 60s (< 130s swap!)
            true,
            &|_| {},
        );
        let outcome = crate::correlation::build_hybrid_non_linear_map(
            &master,
            &donor,
            &raw,
            &silent,
            crate::correlation::GlobalMapConfig {
                sample_rate: sr,
                frame_rate: 25.0,
                correlation_window_s: 20.0,
                max_drift_s: 60.0,
                max_segment_jump_s: 15.0,
                min_confidence: 6.0,
                silence_db: -40.0,
                speech_db: -30.0,
                donor_scale_ratio: 1.0,
                allow_extended_scenes: true,
            },
        )
        .expect("hybrid global mapper must succeed on >120s reordered swap");

        let mut map = outcome.map;
        let _traces = map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            5.0,
            1.0,
            -40.0,
            -30.0,
            &[],
            true,
        );
        map.diagnostics.reordered_scenes =
            crate::correlation::detect_reordered_scenes(&map.segments, 1.0);

        // Must rescue the +130 s reordered scene D around Master [40..70] <- Donor [170..200].
        assert!(
            map.segments
                .iter()
                .any(|seg| (seg.donor_offset_s - 130.0).abs() < 0.25),
            "expected rescued +130s reordered scene D, got {:?}",
            map.segments
        );
        assert!(
            !map.reordered_scenes().is_empty(),
            "reordered scene D must be recorded in reordered_scenes"
        );
        // Must have a direct cut (W_gap < 0.20s) between A (off ~0) and D (off ~+130)
        // AND a real gap (~12s) between D (off ~+130) and B+C (off ~-42).
        let idx_d = map
            .segments
            .iter()
            .position(|seg| (seg.donor_offset_s - 130.0).abs() < 0.25)
            .unwrap();
        assert!(idx_d >= 1 && idx_d + 1 < map.segments.len());
        let direct_gap_s =
            (map.segments[idx_d].master_start_s - map.segments[idx_d - 1].master_end_s).max(0.0);
        let real_gap_s =
            (map.segments[idx_d + 1].master_start_s - map.segments[idx_d].master_end_s).max(0.0);
        assert!(
            direct_gap_s < 0.20,
            "direct swap cut A->D must have W_gap < 0.20s (got {direct_gap_s:.3}s)"
        );
        assert!(
            (real_gap_s - 12.0).abs() < 1.5,
            "real exclusive gap E between D and B must be ~12.0s (got {real_gap_s:.3}s)"
        );

        // Build SegFrames and verify routing under both `--allow-reordered-scenes` and `--fill-extended-scenes`:
        let sr_f = f64::from(sr);
        let total_frames = master.len();
        let adj_segs: Vec<AdjSegment> = map
            .segments
            .iter()
            .map(|seg| AdjSegment {
                master_start_s: f64::from(seg.master_start_s),
                master_end_s: f64::from(seg.master_end_s),
                donor_offset_s: f64::from(seg.donor_offset_s),
            })
            .collect();
        let mut seg_frames: Vec<SegFrames> = adj_segs
            .iter()
            .map(|seg| {
                let m_start = (seg.master_start_s * sr_f).round() as i64;
                let m_end = (seg.master_end_s * sr_f).round() as i64;
                let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr_f).round() as i64;
                SegFrames {
                    m_start,
                    m_end,
                    donor_start,
                    seg_len: (m_end - m_start).max(0) as usize,
                    fade_in_frames: 80,
                    fade_out_frames: 80,
                    fade_in_hann: false,
                    fade_out_hann: false,
                }
            })
            .collect();

        // Write a tiny WAV for `master_recap_source` so zone detection is authorized.
        let dir = tempfile::tempdir().unwrap();
        let master_wav = dir.path().join("master_swap.wav");
        write_f32_mono_wav(&master_wav, sr, &master);
        let mut cfg = test_splice_cfg();
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_wav.clone(),
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        cfg.reordered_scenes = true;
        cfg.fill_extended_scenes = false;

        // Mode A: `--allow-reordered-scenes` alone -> 0 mid-episode `extra` zones!
        let zones_reordered_only = detect_authorized_master_fill_zones_with_mode(
            &adj_segs,
            &seg_frames,
            total_frames,
            0,
            total_frames as i64,
            None,
            sr_f,
            &cfg,
            true,
        );
        assert!(
            zones_reordered_only.iter().all(|z| z.boundary_idx.is_none()),
            "--allow-reordered-scenes alone must not authorize mid-episode extra fill, got {:?}",
            zones_reordered_only
        );

        // Mode B: `--fill-extended-scenes` -> authorizes ONLY the real ~12s gap E,
        // NEVER the direct swap cut A->D (`W_gap < 0.20s`)!
        cfg.fill_extended_scenes = true;
        let mut zones_ext = detect_authorized_master_fill_zones_with_mode(
            &adj_segs,
            &seg_frames,
            total_frames,
            0,
            total_frames as i64,
            None,
            sr_f,
            &cfg,
            true,
        );
        let extra_zones: Vec<&MasterRecapZone> = zones_ext
            .iter()
            .filter(|z| z.boundary_idx.is_some())
            .collect();
        assert_eq!(
            extra_zones.len(),
            1,
            "expected exactly 1 extra zone (real 12s gap E, zero on direct swap A->D), got {:?}",
            extra_zones
        );
        let z_dur_s = (extra_zones[0].gap_end_frame - extra_zones[0].gap_start_frame) as f64 / sr_f;
        assert!(
            (z_dur_s - 12.0).abs() < 1.5,
            "authorized extra zone must cover real 12s gap E (got {z_dur_s:.2}s)"
        );

        // Verify non-monotonic RMS pre-scan (`refine_all_master_fill_zones_sorted_by_donor`):
        // Here zone E's left edge is at Donor ~200s (scene D) and right edge is at Donor ~40s (scene B)!
        // Sorting by `donor_read_lo` must scan Donor ~40s BEFORE Donor ~200s with 0 backward seeks!
        let mut audit_src = MonotonicAuditPcmSource {
            pcm: donor.clone(),
            channels: 1,
            sample_rate: sr,
            last_read_start: -1,
            backward_seeks: 0,
            read_starts: Vec::new(),
        };
        refine_all_master_fill_zones_sorted_by_donor(
            &mut zones_ext,
            cfg.master_recap_source.as_ref().unwrap(),
            &mut audit_src,
            &mut seg_frames,
            total_frames,
            0,
            total_frames as i64,
            sr_f,
            &cfg,
            1,
        )
        .expect("donor-sorted batch RMS refinement must succeed");
        assert_eq!(
            audit_src.backward_seeks, 0,
            "donor-sorted batch RMS pre-scan must perform ZERO backward seeks (reads: {:?})",
            audit_src.read_starts
        );
        assert!(
            audit_src.read_starts.len() >= 2,
            "expected both out-of-order neighbor windows (Donor ~40s and ~200s) to be scanned"
        );

        // Verify sample-accurate backward re-seek rendering via WavStreamReader:
        // Master [40..70] reads Donor [170..200], then Master [82..132] seeks BACKWARD to Donor [40..90]!
        let donor_wav = dir.path().join("donor_swap.wav");
        write_f32_mono_wav(&donor_wav, sr, &donor);
        let out_wav = dir.path().join("out_swap.wav");
        let mut reader = WavStreamReader::open(&donor_wav).unwrap();
        let writer = WavStreamWriter::create(&out_wav, reader.spec(), master.len() as u64).unwrap();
        let cfg_sil = SpliceConfig {
            fill_extended_scenes: false,
            smooth_gaps: false,
            ..cfg.clone()
        };
        let _ = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut reader,
            writer,
            &adj_segs,
            &vec![BoundaryFade::symmetric_sin(0.025); adj_segs.len() - 1],
            master.len() as f64 / sr_f,
            0.0,
            master.len() as f64 / sr_f,
            None,
            0.025,
            &cfg_sil,
            dir.path(),
            1,
        )
        .unwrap();
        let mut out_reader = WavStreamReader::open(&out_wav).unwrap();
        let mut rendered = Vec::new();
        out_reader
            .read_frames_into(0, out_reader.frames(), &mut rendered)
            .unwrap();
        // Sample inside reordered scene D (Master 50..60 == Donor 180..190) AND
        // inside backward-sought scene B (Master 95..105 == Donor 53..63) must match bit-cleanly!
        let corr_d = {
            let a = &rendered[50 * s..60 * s];
            let b = &donor[180 * s..190 * s];
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            let na: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-9)
        };
        let corr_b = {
            let a = &rendered[95 * s..105 * s];
            let b = &donor[53 * s..63 * s];
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            let na: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-9)
        };
        assert!(corr_d > 0.99, "reordered scene D must render sample-accurately (corr={corr_d:.4})");
        assert!(corr_b > 0.99, "backward-sought scene B must render sample-accurately (corr={corr_b:.4})");
    }

    /// Test 2 (Section 4):
    /// Offset `> max_drift_s` (`-75 s .. -135 s` under `max_drift_s = 60`) + short `11 s`
    /// dubbed block + Same-Offset Bridge Healing across a quiet internal gap + collapsed
    /// micro-segment resilience (`seg_frames.len() < segments.len()`) in
    /// `detect_authorized_master_fill_zones` + exclusive Master tail (`"tail"`).
    #[test]
    fn global_scan_large_offset_short_blocks_bridge_healing_micro_collapse_and_tail() {
        let sr = 4_000u32;
        let s = sr as usize;

        // Opening exclusive Master recap: 75 s (so first matched offset is -75s > max_drift_s=60!)
        let recap_75s = synth_speech_like(75 * s, sr, 601, 0.25);
        // Short 11 s dubbed block at Master 75..86 <- Donor 0..11 (offset = -75s)
        let block_short_11s = synth_speech_like(11 * s, sr, 602, 0.25);
        // 14 s quiet ambient bridge (same offset -75s, low room tone -> Bridge Healing merges!)
        let quiet_bridge_14s = vec![0.0005_f32; 14 * s];
        // Continuation 30 s at Master 100..130 <- Donor 25..55 (same offset = -75s)
        let block_cont_30s = synth_speech_like(30 * s, sr, 603, 0.25);
        // 60 s exclusive Master extended scene at Master 130..190 (so next offset is -135s!)
        let extra_60s = synth_speech_like(60 * s, sr, 604, 0.25);
        // Final dubbed scene 25 s at Master 190..215 <- Donor 55..80 (offset = -135s)
        let block_final_25s = synth_speech_like(25 * s, sr, 605, 0.25);
        // Exclusive Master tail 20 s at Master 215..235 (missing from Donor!)
        let tail_20s = synth_speech_like(20 * s, sr, 606, 0.25);

        let mut donor = Vec::with_capacity(80 * s);
        donor.extend_from_slice(&block_short_11s);
        donor.extend_from_slice(&quiet_bridge_14s);
        donor.extend_from_slice(&block_cont_30s);
        donor.extend_from_slice(&block_final_25s);

        let mut master = Vec::with_capacity(235 * s);
        master.extend_from_slice(&recap_75s);
        master.extend_from_slice(&block_short_11s);
        master.extend_from_slice(&quiet_bridge_14s);
        master.extend_from_slice(&block_cont_30s);
        master.extend_from_slice(&extra_60s);
        master.extend_from_slice(&block_final_25s);
        master.extend_from_slice(&tail_20s);

        let (raw, silent) = crate::correlation::correlate_sliding_with_options(
            &master,
            &donor,
            sr,
            25.0,
            12.5,
            60.0, // max_drift_s = 60s (< |-75s| and |-135s|!)
            true,
            &|_| {},
        );
        let outcome = crate::correlation::build_hybrid_non_linear_map(
            &master,
            &donor,
            &raw,
            &silent,
            crate::correlation::GlobalMapConfig {
                sample_rate: sr,
                frame_rate: 25.0,
                correlation_window_s: 25.0,
                max_drift_s: 60.0,
                max_segment_jump_s: 15.0,
                min_confidence: 6.0,
                silence_db: -40.0,
                speech_db: -30.0,
                donor_scale_ratio: 1.0,
                allow_extended_scenes: true,
            },
        )
        .expect("full global scan must recover -75s and -135s beyond max_drift_s=60");

        assert!(
            outcome.used_full_global_scan,
            "expected Full Global Scan when initial offset -75s exceeds max_drift_s=60"
        );
        let mut map = outcome.map;
        let _ = map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            5.0,
            1.0,
            -40.0,
            -30.0,
            &[],
            true,
        );

        // Same-Offset Bridge Healing must have merged the 11 s short block + 14 s quiet bridge + 30 s continuation
        // into ONE continuous segment spanning ~75..130s at offset -75s!
        let seg_m75 = map
            .segments
            .iter()
            .find(|seg| (seg.donor_offset_s + 75.0).abs() < 0.30)
            .expect("expected -75s segment");
        assert!(
            seg_m75.master_start_s <= 76.5 && seg_m75.master_end_s >= 128.5,
            "Same-Offset Bridge Healing must span ~75..130s across the 11s block + 14s quiet gap, got {:?}",
            seg_m75
        );
        // Must also recover the -135s segment (~190..215s) and leave the 20s tail (215..235s) unmapped.
        let seg_m135 = map
            .segments
            .iter()
            .find(|seg| (seg.donor_offset_s + 135.0).abs() < 0.30)
            .expect("expected -135s segment");
        assert!(
            seg_m135.master_end_s <= 217.0,
            "exclusive 20s Master tail [215..235s] must remain unmapped, got {:?}",
            seg_m135
        );

        // Verify collapsed micro-segment resilience (`seg_frames.len() < segments.len()`) +
        // opening recap + mid-episode extra + exclusive Master tail!
        let sr_f = f64::from(sr);
        let dir = tempfile::tempdir().unwrap();
        let dummy_master = dir.path().join("m_tail.wav");
        write_f32_mono_wav(&dummy_master, sr, &master[..s]);
        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = true;
        cfg.reordered_scenes = true;
        cfg.keep_tail = false;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: dummy_master,
            master_anchor_track: 0,
            master_channels: Some(1),
        });

        // Inject a zero-length collapsed micro-segment in `adj_segs` so `seg_frames.len() < adj_segs.len()`!
        let adj_segs = vec![
            AdjSegment {
                master_start_s: 75.0,
                master_end_s: 130.0,
                donor_offset_s: -75.0,
            },
            AdjSegment {
                master_start_s: 130.0,
                master_end_s: 130.0, // collapsed micro-segment!
                donor_offset_s: -90.0,
            },
            AdjSegment {
                master_start_s: 190.0,
                master_end_s: 215.0,
                donor_offset_s: -135.0,
            },
        ];
        let seg_frames = vec![
            SegFrames {
                m_start: (75.0 * sr_f) as i64,
                m_end: (130.0 * sr_f) as i64,
                donor_start: 0,
                seg_len: (55.0 * sr_f) as usize,
                fade_in_frames: 80,
                fade_out_frames: 80,
                fade_in_hann: false,
                fade_out_hann: false,
            },
            SegFrames {
                m_start: (190.0 * sr_f) as i64,
                m_end: (215.0 * sr_f) as i64,
                donor_start: (55.0 * sr_f) as i64,
                seg_len: (25.0 * sr_f) as usize,
                fade_in_frames: 80,
                fade_out_frames: 80,
                fade_in_hann: false,
                fade_out_hann: false,
            },
        ];
        assert!(seg_frames.len() < adj_segs.len());

        let zones = detect_authorized_master_fill_zones_with_mode(
            &adj_segs,
            &seg_frames,
            master.len(),
            (75.0 * sr_f) as i64,
            (215.0 * sr_f) as i64,
            None,
            sr_f,
            &cfg,
            true,
        );
        let kinds: Vec<&str> = zones.iter().map(|z| z.interval_kind()).collect();
        assert_eq!(
            kinds,
            vec!["recap", "extra", "tail"],
            "expected opening recap, mid-episode extra (despite collapsed micro-segment), and exclusive Master tail; got {:?}",
            zones
        );
    }

    /// Test 3 (Section 4):
    /// Substituted scene with `delta_s > 0` and `W_gap > 0` (`-134 s -> -31 s`,
    /// `delta_s = +103 s`, with exclusive Master footage in between) + false-positive
    /// immunity against repetitive periodic end-credits music loops and random noise.
    #[test]
    fn substituted_scene_positive_delta_w_gap_and_credits_loop_fp_immunity() {
        let sr = 4_000u32;
        let s = sr as usize;

        // Donor layout (total 220 s):
        //   0..30   : Scene A (matches Master 134..164 -> offset = -134s)
        //   30..163 : Donor-only footage (133 s skipped in Master!)
        //   163..193: Scene B (matches Master 194..224 -> offset = -31s, delta_s = +103s!)
        //   193..220: Repetitive 1.5 s periodic music loop (end credits)
        let scene_a = synth_speech_like(30 * s, sr, 701, 0.25);
        let donor_only = synth_speech_like(133 * s, sr, 702, 0.22);
        let scene_b = synth_speech_like(30 * s, sr, 703, 0.25);

        // Pure periodic 1.5 s music loop (same 1.5 s bar repeated) for FP immunity test
        let bar_len = (1.5 * sr as f32) as usize;
        let bar: Vec<f32> = (0..bar_len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.18 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.14 * (std::f32::consts::TAU * 330.0 * t).sin()
                    + 0.10 * (std::f32::consts::TAU * 440.0 * t).sin()
            })
            .collect();
        let credits_loop: Vec<f32> = bar.iter().copied().cycle().take(27 * s).collect();

        let mut donor = Vec::with_capacity(220 * s);
        donor.extend_from_slice(&scene_a);
        donor.extend_from_slice(&donor_only);
        donor.extend_from_slice(&scene_b);
        donor.extend_from_slice(&credits_loop);

        // Master layout (total 254 s):
        //   0..134  : Master-only opening (134 s -> forces offset_0 = -134s)
        //   134..164: Scene A (offset = -134s)
        //   164..194: Substituted Master-only scene S (30 s exclusive Blu-ray footage!)
        //   194..224: Scene B (offset = -31s -> delta_s = +103s > 0, W_gap = 30s > 0!)
        //   224..254: Unrelated Master credits (white noise + different periodic chord loop)
        let master_open = synth_speech_like(134 * s, sr, 801, 0.22);
        let master_subst_30s = synth_speech_like(30 * s, sr, 802, 0.25);
        let mut master_credits_noise = vec![0.0_f32; 30 * s];
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        for (i, slot) in master_credits_noise.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let n = ((rng >> 32) as i32) as f32 / (i32::MAX as f32);
            let t = i as f32 / sr as f32;
            *slot = 0.08 * n + 0.12 * (std::f32::consts::TAU * 220.0 * t).sin();
        }

        let mut master = Vec::with_capacity(254 * s);
        master.extend_from_slice(&master_open);
        master.extend_from_slice(&scene_a);
        master.extend_from_slice(&master_subst_30s);
        master.extend_from_slice(&scene_b);
        master.extend_from_slice(&master_credits_noise);

        let (raw, silent) = crate::correlation::correlate_sliding_with_options(
            &master,
            &donor,
            sr,
            25.0,
            12.5,
            60.0,
            true,
            &|_| {},
        );
        let outcome = crate::correlation::build_hybrid_non_linear_map(
            &master,
            &donor,
            &raw,
            &silent,
            crate::correlation::GlobalMapConfig {
                sample_rate: sr,
                frame_rate: 25.0,
                correlation_window_s: 25.0,
                max_drift_s: 60.0,
                max_segment_jump_s: 15.0,
                min_confidence: 6.0,
                silence_db: -40.0,
                speech_db: -30.0,
                donor_scale_ratio: 1.0,
                allow_extended_scenes: true,
            },
        )
        .expect("global mapper must recover substituted scene pair (-134s -> -31s)");

        let mut map = outcome.map;
        let _ = map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            5.0,
            1.0,
            -40.0,
            -30.0,
            &[],
            true,
        );

        // Must find exactly the two real segments (-134s and -31s) and ZERO false positives
        // inside the opening, substituted scene, or periodic noise/credits loop!
        assert_eq!(
            map.segments.len(),
            2,
            "expected exactly 2 true segments (-134s and -31s) with zero false positives in substituted scene or credits loop, got {:?}",
            map.segments
        );
        assert!(
            (map.segments[0].donor_offset_s + 134.0).abs() < 0.25
                && (map.segments[1].donor_offset_s + 31.0).abs() < 0.25,
            "expected offsets -134s and -31s, got {:?}",
            map.segments
        );
        let delta_s = map.segments[1].donor_offset_s - map.segments[0].donor_offset_s;
        let w_gap = (map.segments[1].master_start_s - map.segments[0].master_end_s).max(0.0);
        assert!(delta_s > 90.0, "expected positive delta_s (+103s), got {delta_s:+.2}s");
        assert!(
            (w_gap - 30.0).abs() < 1.5,
            "expected real W_gap ~30s inside substituted scene despite delta_s > 0, got {w_gap:.2}s"
        );

        // Confirm `detect_authorized_master_fill_zones` authorizes `extra` for this
        // positive-delta substituted scene gap when `fill_extended_scenes = true`!
        let sr_f = f64::from(sr);
        let dir = tempfile::tempdir().unwrap();
        let dummy_master = dir.path().join("m_subst.wav");
        write_f32_mono_wav(&dummy_master, sr, &master[..s]);
        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = true;
        cfg.reordered_scenes = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: dummy_master,
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let adj_segs: Vec<AdjSegment> = map
            .segments
            .iter()
            .map(|seg| AdjSegment {
                master_start_s: f64::from(seg.master_start_s),
                master_end_s: f64::from(seg.master_end_s),
                donor_offset_s: f64::from(seg.donor_offset_s),
            })
            .collect();
        let seg_frames: Vec<SegFrames> = adj_segs
            .iter()
            .map(|seg| {
                let m_start = (seg.master_start_s * sr_f).round() as i64;
                let m_end = (seg.master_end_s * sr_f).round() as i64;
                let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr_f).round() as i64;
                SegFrames {
                    m_start,
                    m_end,
                    donor_start,
                    seg_len: (m_end - m_start).max(0) as usize,
                    fade_in_frames: 80,
                    fade_out_frames: 80,
                    fade_in_hann: false,
                    fade_out_hann: false,
                }
            })
            .collect();

        let zones = detect_authorized_master_fill_zones_with_mode(
            &adj_segs,
            &seg_frames,
            master.len(),
            seg_frames[0].m_start,
            seg_frames[1].m_end,
            None,
            sr_f,
            &cfg,
            true,
        );
        let extra = zones
            .iter()
            .find(|z| z.interval_kind() == "extra")
            .expect("substituted scene with delta_s > 0 and W_gap = 30s must authorize `extra`");
        let extra_dur_s = (extra.gap_end_frame - extra.gap_start_frame) as f64 / sr_f;
        assert!(
            (extra_dur_s - 30.0).abs() < 1.5,
            "authorized extra duration must match W_gap ~30s (got {extra_dur_s:.2}s)"
        );
    }

    /// Standard-mode Jericho `10:34` regression:
    /// - `-4.0s` commercial cut across a `4.8s` black-screen Master silence (`44.0..48.8s`)
    /// - Post-cut active soundtrack (`48.8..80.0s`) has phase-decorrelated waveform between
    ///   Master (5.1->mono) and Donor (2.0), keeping waveform corr < 0.25 while 10ms envelope
    ///   correlation remains high (> 0.85)
    /// - Initial coarse boundary sits `> 10s` late (`58.0s`) right over the active soundtrack
    /// - Even with `fill_extended_scenes = false`, Dual-Edge Seam Lock pins the black screen,
    ///   and `apply_to_dubs` absorbs `-4.0s` inside `[44.0..48.8s]` with zero mute hole over
    ///   the soundtrack near `54..62s`.
    #[test]
    fn standard_mode_jericho_dual_edge_pins_black_screen_without_music_mute() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 8_000u32;
        let sr_f = f64::from(sr);
        let t_in_true = 44.0_f64;
        let master_sil_len = 4.8_f64;
        let t_out_true = t_in_true + master_sil_len; // 48.8 s
        let donor_pause_len = 0.8_f64; // delta_s = -4.0 s
        let post_len = 32.0_f64;
        let master_dur_s = t_out_true + post_len;

        let pre_audio = synth_speech_like((t_in_true * sr_f) as usize, sr, 9101, 0.25);

        // Phase-shifted 5.1->mono vs 2.0 soundtrack sharing the same rich 10ms temporal envelope.
        let n_post = (post_len * sr_f) as usize;
        let mut rng_a = 0x1122_3344_5566_7788_u64;
        let mut rng_b = 0x99AA_BBCC_DDEE_FF00_u64;
        let next_u = |state: &mut u64| -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*state >> 32) as i32) as f32 / (i32::MAX as f32)
        };
        let mut post_master = Vec::with_capacity(n_post);
        let mut post_donor = Vec::with_capacity(n_post);
        for i in 0..n_post {
            let t = i as f32 / sr as f32;
            let env = (0.18
                + 0.42 * (0.5 + 0.5 * (std::f32::consts::TAU * 2.3 * t).sin())
                + 0.40 * (0.5 + 0.5 * (std::f32::consts::TAU * 4.7 * t + 0.9).cos()))
                * if ((t * 2.8) as usize) % 3 == 0 { 1.0 } else { 0.45 };
            let shared_low = 0.14 * (std::f32::consts::TAU * 110.0 * t).sin();
            let na = next_u(&mut rng_a);
            let nb = next_u(&mut rng_b);
            post_master.push(0.24 * env * (shared_low + 0.86 * na));
            post_donor.push(0.24 * env * (shared_low + 0.86 * nb));
        }

        let mut master = Vec::with_capacity((master_dur_s * sr_f) as usize);
        master.extend_from_slice(&pre_audio);
        master.extend(std::iter::repeat_n(0.0_f32, (master_sil_len * sr_f) as usize));
        master.extend_from_slice(&post_master);

        let mut donor = Vec::with_capacity(((t_in_true + donor_pause_len + post_len) * sr_f) as usize);
        donor.extend_from_slice(&pre_audio);
        donor.extend(std::iter::repeat_n(0.0_f32, (donor_pause_len * sr_f) as usize));
        donor.extend_from_slice(&post_donor);

        let mut dub_stereo = Vec::with_capacity(donor.len() * 2);
        for &s in &donor {
            dub_stereo.push(s);
            dub_stereo.push(s);
        }
        let dub_path = dir.path().join("jericho_dub.wav");
        wav::write_interleaved_f32(&dub_path, &dub_stereo, &float_spec(2, sr)).unwrap();

        let master_silences = vec![SilenceInterval {
            start_s: t_in_true as f32,
            end_s: t_out_true as f32,
        }];

        use crate::correlation::BoundaryAnchorGuard;
        // Coarse boundary deliberately shifted > 10 s late (58.0 s, inside soundtrack!).
        let coarse_cut = 58.0_f32;
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: coarse_cut,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: coarse_cut,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: -4.0,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 8,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 33.0,
                prev_anchor_window_s: 25.0,
                next_anchor_start_s: 58.0,
                next_anchor_window_s: 25.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };

        map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            12.5,
            1.0,
            -45.0,
            -28.0,
            &master_silences,
            false, // standard mode!
        );

        assert!(
            map.is_seam_locked(0),
            "standard mode must confirm Dual-Edge Seam Lock via waveform+envelope"
        );
        assert!(
            map.dual_edge_seam_in_master_silence(0),
            "Dual-Edge seam must land inside Master black-screen silence [44.0..48.8s]"
        );
        let (de_in, de_out) = map.dual_edge_seam(0).expect("seam coordinates present");
        assert!(
            de_in >= 43.8 && de_out <= 49.0,
            "pinned seam [{de_in:.3}..{de_out:.3}] must stay inside [43.8..49.0s]"
        );

        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = false;
        cfg.snap_radius_s = 15.0;
        cfg.silence_db = -45.0;
        cfg.speech_db = -28.0;
        cfg.smooth_gaps = true;

        let synced = apply_to_dubs(&dubs, &map, &master_silences, dir.path(), &cfg, &NullReporter)
            .expect("apply_to_dubs ok");
        let rendered = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let pcm = &rendered.samples;

        let window_rms_db = |t0: f64, t1: f64| -> f64 {
            let f0 = ((t0 * sr_f) as usize).min(rendered.frames());
            let f1 = ((t1 * sr_f) as usize).min(rendered.frames());
            let mut sum = 0.0_f64;
            let mut n = 0usize;
            for f in f0..f1 {
                let s = f64::from(pcm[f * 2]);
                sum += s * s;
                n += 1;
            }
            let rms = (sum / n.max(1) as f64).sqrt().max(1e-9);
            20.0 * rms.log10()
        };

        let black_screen_db = window_rms_db(44.8, 47.8);
        assert!(
            black_screen_db < -45.0,
            "-4.0s gap must sit inside black screen [44.8..47.8s], got {black_screen_db:.1} dBFS"
        );
        for t in (54..62).step_by(1) {
            let seg_db = window_rms_db(t as f64, t as f64 + 0.5);
            assert!(
                seg_db > -30.0,
                "active soundtrack at {t}.0..{t}.5s must NOT be muted (got {seg_db:.1} dBFS)"
            );
        }
    }

    /// Positive-delta Dual-Edge Seam Lock (`delta_s > +0.15s`) + Speech Guard unlock when
    /// `seam_locked == false`.
    #[test]
    fn positive_delta_dual_edge_seam_lock_and_unlocked_speech_guard_fallback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 8_000u32;
        let sr_f = f64::from(sr);
        let t_cut_true = 35.0_f64;
        let donor_extra_s = 5.0_f64;

        let part_a = synth_speech_like((t_cut_true * sr_f) as usize, sr, 9201, 0.25);
        let donor_extra = synth_speech_like((donor_extra_s * sr_f) as usize, sr, 9203, 0.22);
        // Active speech right after cut [35.0..43.0], followed by a distant false silence [43.0..49.0].
        let mut part_b = synth_speech_like((45.0 * sr_f) as usize, sr, 9202, 0.25);
        let sil_f0 = (8.0 * sr_f) as usize;
        let sil_f1 = (14.0 * sr_f) as usize;
        part_b[sil_f0..sil_f1].fill(0.0);

        let mut master = Vec::new();
        master.extend_from_slice(&part_a);
        master.extend_from_slice(&part_b);

        let mut donor = Vec::new();
        donor.extend_from_slice(&part_a);
        donor.extend_from_slice(&donor_extra);
        donor.extend_from_slice(&part_b);

        let mut dub_stereo = Vec::with_capacity(donor.len() * 2);
        for &s in &donor {
            dub_stereo.push(s);
            dub_stereo.push(s);
        }
        let dub_path = dir.path().join("pos_dual_edge.wav");
        wav::write_interleaved_f32(&dub_path, &dub_stereo, &float_spec(2, sr)).unwrap();

        let master_silences = vec![SilenceInterval {
            start_s: 43.0,
            end_s: 49.0,
        }];

        use crate::correlation::BoundaryAnchorGuard;
        let coarse_cut = 46.5_f32;
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: coarse_cut,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: coarse_cut,
                    master_end_s: 80.0,
                    donor_offset_s: donor_extra_s as f32,
                },
            ],
            master_duration_s: 80.0,
            anchor_count: 8,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 80.0,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 21.5,
                prev_anchor_window_s: 25.0,
                next_anchor_start_s: 46.5,
                next_anchor_window_s: 25.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };

        map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            12.5,
            1.0,
            -45.0,
            -28.0,
            &master_silences,
            false,
        );

        assert!(
            map.is_seam_locked(0),
            "positive-delta Dual-Edge Seam Lock must confirm in standard mode"
        );
        let (de_cut, _) = map.dual_edge_seam(0).expect("positive-delta seam present");
        assert!(
            (f64::from(de_cut) - t_cut_true).abs() < 0.050,
            "positive-delta seam must lock within 50ms of {t_cut_true:.3}, got {de_cut:.3}"
        );

        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = false;
        cfg.snap_radius_s = 15.0;
        cfg.silence_db = -45.0;
        cfg.speech_db = -28.0;

        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master_silences, 15.0);
        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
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
        .expect("classify strategies ok");

        let chosen_cut = match strategies[0] {
            SpliceStrategy::InMasterSilence { snap_master_s, .. }
            | SpliceStrategy::InDubSilence { snap_master_s, .. } => snap_master_s,
            SpliceStrategy::AtBoundary { .. } => segs[0].master_end_s,
        };
        assert!(
            (chosen_cut - f64::from(de_cut)).abs() <= 0.255,
            "positive-delta Speech Guard must stay within +-250ms of locked seam {de_cut:.3}, got {chosen_cut:.3}"
        );

        // Part 2: When seam_locked == false (coarse boundary only, wide 25s anchors),
        // Speech Guard unlocks and lets snap_radius_s = 15.0 reach the real act-break silence.
        let unlocked_map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 58.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 58.0,
                    master_end_s: 80.0,
                    donor_offset_s: -4.0,
                },
            ],
            master_duration_s: 80.0,
            anchor_count: 8,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 80.0,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 33.0,
                prev_anchor_window_s: 25.0,
                next_anchor_start_s: 58.0,
                next_anchor_window_s: 25.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        assert!(!unlocked_map.is_seam_locked(0));
        let unlocked_snaps = master_snap_per_boundary(
            &unlocked_map,
            &[SilenceInterval {
                start_s: 44.0,
                end_s: 48.8,
            }],
            15.0,
        );
        let snap = unlocked_snaps[0]
            .as_ref()
            .expect("unlocked coarse boundary with wide 25s anchors must reach [44.0..48.8s] silence");
        assert!(
            snap.snap_master_s >= 44.0 && snap.snap_master_s <= 48.8,
            "unlocked snap must fall inside [44.0..48.8s], got {:.3}",
            snap.snap_master_s
        );
    }

    /// Reordered scene anti-ping-pong test (`23:38..25:27` pattern):
    /// - Reordered scene (`offset ~ -120s`) separated from episode main timeline
    /// - Internal `1.2s` quiet pause + `0.40s` micro-shift bridged by Same-Offset Bridge Healing
    /// - Short `4.5s` dubbed sub-shot at adjacent offset `-112s` rescued by `±25s` local search
    /// - Truncated outer edges grown outward toward true scene endpoints
    #[test]
    fn reordered_scene_local_rescue_outward_grow_and_anti_ping_pong_bridge() {
        let sr = 4_000u32;
        let s = sr as usize;

        // Donor layout (120s):
        //   0..42    : Scene part 1 (matches Master 120..162, offset = -120.0s)
        //   42..42.8 : Quiet room-tone pause (0.8s, Master has 1.2s -> micro-shift -0.40s)
        //   42.8..75 : Scene part 2 (matches Master 163.2..195.0, offset = -120.4s)
        //   75..83   : Donor-only 8s beat
        //   83..89.5 : Short 6.5s dubbed sub-shot (below 7.5s global block filter, matches Master 195.5..202.0, offset = -112.5s)
        //   89.5..93 : Donor-only 3.5s
        //   93..120  : Scene part 3 (matches Master 202.0..229.0, offset = -109.0s)
        let part1 = synth_speech_like(42 * s, sr, 9301, 0.24);
        let pause_d = vec![0.0_f32; (0.8 * sr as f64) as usize];
        let part2 = synth_speech_like((32.2 * sr as f64) as usize, sr, 9302, 0.24);
        let donor_skip1 = synth_speech_like(8 * s, sr, 9303, 0.22);
        let subshot_6_5s = synth_speech_like((6.5 * sr as f64) as usize, sr, 9304, 0.25);
        let donor_skip2 = vec![0.0_f32; (3.5 * sr as f64) as usize];
        let part3 = synth_speech_like(27 * s, sr, 9305, 0.24);

        let mut donor = Vec::new();
        donor.extend_from_slice(&part1);
        donor.extend_from_slice(&pause_d);
        donor.extend_from_slice(&part2);
        donor.extend_from_slice(&donor_skip1);
        donor.extend_from_slice(&subshot_6_5s);
        donor.extend_from_slice(&donor_skip2);
        donor.extend_from_slice(&part3);

        let master_intro = synth_speech_like(120 * s, sr, 9401, 0.22);
        let master_outro = synth_speech_like(33 * s, sr, 9402, 0.22);

        let mut master = Vec::new();
        master.extend_from_slice(&master_intro);
        master.extend_from_slice(&part1); // 120.0..162.0
        master.extend(std::iter::repeat_n(0.0_f32, (1.2 * sr as f64) as usize)); // 162.0..163.2
        master.extend_from_slice(&part2[..(31.8 * sr as f64) as usize]); // 163.2..195.0 (-120.4s)
        master.extend(std::iter::repeat_n(0.0_f32, (0.5 * sr as f64) as usize)); // 195.0..195.5
        master.extend_from_slice(&subshot_6_5s); // 195.5..202.0 (Donor 83.0..89.5 -> -112.5s)
        master.extend_from_slice(&part3); // 202.0..229.0 (Donor 93.0..120.0 -> -109.0s)
        master.extend_from_slice(&master_outro);

        let (raw, silent) = crate::correlation::correlate_sliding_with_options(
            &master,
            &donor,
            sr,
            25.0,
            12.5,
            60.0,
            true,
            &|_| {},
        );
        let outcome = crate::correlation::build_hybrid_non_linear_map(
            &master,
            &donor,
            &raw,
            &silent,
            crate::correlation::GlobalMapConfig {
                sample_rate: sr,
                frame_rate: 25.0,
                correlation_window_s: 25.0,
                max_drift_s: 60.0,
                max_segment_jump_s: 15.0,
                min_confidence: 6.0,
                silence_db: -40.0,
                speech_db: -30.0,
                donor_scale_ratio: 1.0,
                allow_extended_scenes: true,
            },
        )
        .expect("non-linear global mapper recovers reordered scene");

        let mut map = outcome.map;
        let _ = map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            5.0,
            1.0,
            -40.0,
            -30.0,
            &[],
            true,
        );

        let rescued_subshot = map.segments.iter().any(|seg| {
            seg.master_start_s < 199.0
                && seg.master_end_s > 196.5
                && (seg.donor_offset_s - (-112.5)).abs() < 0.8
        });
        assert!(
            rescued_subshot,
            "local ±25s gap rescue must recover the 4.5s sub-shot around -112.5s; segments={:?}",
            map.segments
        );

        let first_seg = map.segments.first().unwrap();
        let last_seg = map.segments.last().unwrap();
        assert!(
            first_seg.master_start_s <= 121.0 && last_seg.master_end_s >= 226.0,
            "outward edge growing must recover scene edges near [120..227s], got [{:.2}..{:.2}]",
            first_seg.master_start_s,
            last_seg.master_end_s
        );

        let dir = tempfile::tempdir().unwrap();
        let dummy_master = dir.path().join("m_reordered.wav");
        write_f32_mono_wav(&dummy_master, sr, &master[..s]);
        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = true;
        cfg.reordered_scenes = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: dummy_master,
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let adj_segs: Vec<AdjSegment> = map
            .segments
            .iter()
            .map(|seg| AdjSegment {
                master_start_s: f64::from(seg.master_start_s),
                master_end_s: f64::from(seg.master_end_s),
                donor_offset_s: f64::from(seg.donor_offset_s),
            })
            .collect();
        let sr_f = f64::from(sr);
        let seg_frames: Vec<SegFrames> = adj_segs
            .iter()
            .map(|seg| {
                let m_start = (seg.master_start_s * sr_f).round() as i64;
                let m_end = (seg.master_end_s * sr_f).round() as i64;
                let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr_f).round() as i64;
                SegFrames {
                    m_start,
                    m_end,
                    donor_start,
                    seg_len: (m_end - m_start).max(0) as usize,
                    fade_in_frames: 40,
                    fade_out_frames: 40,
                    fade_in_hann: false,
                    fade_out_hann: false,
                }
            })
            .collect();
        let zones = detect_authorized_master_fill_zones_with_mode(
            &adj_segs,
            &seg_frames,
            master.len(),
            seg_frames[0].m_start,
            seg_frames.last().unwrap().m_end,
            None,
            sr_f,
            &cfg,
            true,
        );
        let bogus_extra: Vec<_> = zones
            .iter()
            .filter(|z| {
                z.interval_kind() == "extra"
                    && z.gap_start_frame >= (121.0 * sr_f) as i64
                    && z.gap_end_frame <= (226.0 * sr_f) as i64
                    && (z.gap_end_frame - z.gap_start_frame) as f64 / sr_f >= 1.0
            })
            .collect();
        assert!(
            bogus_extra.is_empty(),
            "anti-ping-pong bridge + rescue must avoid spurious >= 1s interior extra holes, got {:?}",
            bogus_extra
        );
    }

    /// Jericho S01E01 `17:06` regression with `--correlation-window-s 25`:
    /// - True `-4.76 s` commercial cut sits inside a `7.74 s` Master black screen
    ///   (`[40.0..47.74 s]`, with `2.98 s` Donor silence + quiet fade-in inside the screen)
    /// - Active dialogue/music resumes immediately after (`[47.74..120.0 s]`), including
    ///   active audio `13 s` later (`[53..58 s]`)
    /// - Initial `coarse_s` lags `34 s` late (`74.0 s`, well beyond `±25 s`!)
    /// - Expanded Dual-Edge Seam Lock (`[-max(2.2*W, 45s), +max(1.5*W, 30s)]`) + standard-mode
    ///   `inside_p85_db` silence gate MUST pin the real black screen (`in_master_silence = true`,
    ///   `seam_locked = true`), reject any active-audio interior candidate, and render 0 mute
    ///   holes over `[50..62 s]`.
    /// - Part 2 also verifies that when `!fill_extended_scenes` encounters an active-audio
    ///   interior with no black screen, `dual_edge_seam_lock` refuses `seam_locked = true`,
    ///   allowing `applier.rs` unlocked fallback (`max(snap_radius_s, 2.0 * W)`) to reach a
    ///   distant qualifying act-break silence cleanly.
    #[test]
    fn jericho_17_06_wide_lag_expanded_seam_lock_and_standard_silence_gate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 8_000u32;
        let sr_f = f64::from(sr);
        let t_sil_start = 40.0_f64;
        let master_sil_len = 7.74_f64; // wider than |delta_s| + 2.0s!
        let t_sil_end = t_sil_start + master_sil_len; // 47.74 s
        let delta_abs = 4.76_f64;
        let donor_sil_len = master_sil_len - delta_abs; // 2.98 s
        let post_len = 72.26_f64; // total Master = 120.0 s
        let master_dur_s = t_sil_end + post_len;

        let pre_audio = synth_speech_like((t_sil_start * sr_f) as usize, sr, 9501, 0.25);
        let post_audio = synth_speech_like((post_len * sr_f) as usize, sr, 9502, 0.25);

        let mut master = Vec::with_capacity((master_dur_s * sr_f) as usize);
        master.extend_from_slice(&pre_audio);
        master.extend(std::iter::repeat_n(0.0_f32, (master_sil_len * sr_f) as usize));
        master.extend_from_slice(&post_audio);

        let mut donor = Vec::with_capacity(((t_sil_start + donor_sil_len + post_len) * sr_f) as usize);
        donor.extend_from_slice(&pre_audio);
        donor.extend(std::iter::repeat_n(0.0_f32, (donor_sil_len * sr_f) as usize));
        donor.extend_from_slice(&post_audio);

        let mut dub_stereo = Vec::with_capacity(donor.len() * 2);
        for &s in &donor {
            dub_stereo.push(s);
            dub_stereo.push(s);
        }
        let dub_path = dir.path().join("jericho_1706_dub.wav");
        wav::write_interleaved_f32(&dub_path, &dub_stereo, &float_spec(2, sr)).unwrap();

        let master_silences = vec![SilenceInterval {
            start_s: t_sil_start as f32,
            end_s: t_sil_end as f32,
        }];

        // Coarse boundary lagged +34 s after the real 40.0 s cut (outside ±25 s!).
        use crate::correlation::BoundaryAnchorGuard;
        let coarse_cut = 74.0_f32;
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: coarse_cut,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: coarse_cut,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: -(delta_abs as f32),
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 25.0,
                prev_anchor_window_s: 25.0,
                next_anchor_start_s: 74.0,
                next_anchor_window_s: 25.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map.diagnostics.correlation_window_s = 25.0;

        map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            12.5,
            1.0,
            -35.0,
            -34.0,
            &master_silences,
            false, // standard mode!
        );

        assert!(
            map.is_seam_locked(0),
            "expanded Dual-Edge Seam Lock must pin the real 7.74s black screen despite +34s coarse lag"
        );
        assert!(
            map.dual_edge_seam_in_master_silence(0),
            "pinned seam must report in_master_silence = true"
        );
        let (de_in, de_out) = map.dual_edge_seam(0).expect("seam coordinates present");
        assert!(
            de_in >= (t_sil_start as f32) - 0.1 && de_out <= (t_sil_end as f32) + 0.1,
            "seam [{de_in:.3}..{de_out:.3}] must sit inside black screen [{t_sil_start:.2}..{t_sil_end:.2}]"
        );

        let master_decisions = master_snap_per_boundary(&map, &master_silences, 15.0);
        let snap = master_decisions[0]
            .as_ref()
            .expect("Jericho 17:06 boundary must snap into Master silence (0 fallback)");
        assert!(
            snap.snap_master_s >= t_sil_start && snap.snap_master_s <= t_sil_end,
            "master snap {:.3}s must sit inside black screen [{t_sil_start:.2}..{t_sil_end:.2}]",
            snap.snap_master_s
        );

        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = false;
        cfg.snap_radius_s = 15.0;
        cfg.silence_db = -35.0;
        cfg.speech_db = -34.0;
        cfg.smooth_gaps = true;
        cfg.gap_fill_margin_s = 0.6;
        cfg.gap_fill_max_ratio = 1.1;
        cfg.gap_fill_silence_fade_ms = 30;

        let synced = apply_to_dubs(&dubs, &map, &master_silences, dir.path(), &cfg, &NullReporter)
            .expect("apply_to_dubs ok");
        let rendered = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let pcm = &rendered.samples;
        let win_db = |t0: f64, t1: f64| -> f64 {
            let f0 = ((t0 * sr_f) as usize).min(rendered.frames());
            let f1 = ((t1 * sr_f) as usize).min(rendered.frames());
            let mut sum = 0.0_f64;
            for f in f0..f1 {
                let v = f64::from(pcm[f * 2]);
                sum += v * v;
            }
            20.0 * (sum / (f1 - f0).max(1) as f64).sqrt().max(1e-9).log10()
        };
        // Active scene 13 s later ([51..60 s]) must NOT be muted!
        for t in 51..60 {
            let db = win_db(t as f64, t as f64 + 0.5);
            assert!(
                db > -30.0,
                "active audio at {t}.0..{t}.5s must not be muted (got {db:.1} dBFS)"
            );
        }

        // Part 2: Standard mode (`fill_extended_scenes = false`) must PROHIBIT `seam_locked = true`
        // when the interior `[t_in, t_out]` contains active Master audio (no silence), and
        // `resolve_master_snap_for_boundary` must search up to `max(snap_radius_s, 2.0 * W)`.
        let active_ins = synth_speech_like((delta_abs * sr_f) as usize, sr, 9503, 0.25);
        let mut master_active = Vec::new();
        master_active.extend_from_slice(&pre_audio);
        master_active.extend_from_slice(&active_ins);
        master_active.extend_from_slice(&post_audio);
        let mut donor_active = Vec::new();
        donor_active.extend_from_slice(&pre_audio);
        donor_active.extend_from_slice(&post_audio);

        let mut map_active = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 74.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 74.0,
                    master_end_s: (master_active.len() as f64 / sr_f) as f32,
                    donor_offset_s: -(delta_abs as f32),
                },
            ],
            master_duration_s: (master_active.len() as f64 / sr_f) as f32,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: (master_active.len() as f64 / sr_f) as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 25.0,
                prev_anchor_window_s: 25.0,
                next_anchor_start_s: 74.0,
                next_anchor_window_s: 25.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_active.diagnostics.correlation_window_s = 25.0;
        map_active.refine_transitions_with_options(
            &master_active,
            &donor_active,
            sr,
            12.5,
            1.0,
            -35.0,
            -34.0,
            &[],
            false,
        );
        assert!(
            !map_active.is_seam_locked(0),
            "standard mode must prohibit seam_locked = true when interior contains active audio"
        );
        // With seam_locked == false and W = 25s, unlocked snap searches up to 2.0 * W = 50s!
        let mut map_unlocked = map_active;
        map_unlocked.segments[0].master_end_s = 78.0;
        map_unlocked.segments[1].master_start_s = 78.0;
        let far_silences = vec![SilenceInterval {
            start_s: 36.0,
            end_s: 43.0, // 35..42 s away from 78.0 s (> snap_radius_s=15s, <= 2*W=50s!)
        }];
        let unlocked_snap = master_snap_per_boundary(&map_unlocked, &far_silences, 15.0);
        assert!(
            unlocked_snap[0].is_some(),
            "unlocked boundary with W=25s must search up to 2*W=50s to rescue a 7s silence 38s away"
        );
    }

    /// Drummer `50:30` anti-chatter + Non-Linear Positive Dual-Edge Lock + Monotonic Rescue:
    /// 1. Non-linear positive-delta cut (`delta_s = +5.2 s`) with initial 1.2 s gap is closed
    ///    to `W_gap == 0` via `dual_edge_seam_lock_positive` (eliminating false 0.9..2 s `extra`).
    /// 2. `< 2.0 s` non-speech continuous-donor pause (`delta_s = -1.5 s`, steady ambient room tone)
    ///    never emits an English `extra` block (`detect_authorized_master_fill_zones_with_map`).
    /// 3. `rescue_local_neighborhood_gaps` rejects short (`< 6.0 s`) backwards-jumping Donor
    ///    islands AND envelope-only weak matches, while still accepting genuinely sustained
    ///    (`>= 6.0 s`, `>= 3` coherent GCC-PHAT sub-windows) reordered scenes.
    /// 4. Speech-oriented anti-chatter absorbs a fragile short PT island / fragmented micro-cluster
    ///    squeezed between two active-speech English `extra` blocks, while preserving PT segments
    ///    flanked by pure ambient/non-speech extras (like `04:28..05:18`).
    #[test]
    fn drummer_50_30_nonlinear_positive_dual_edge_monotonic_rescue_and_speech_anti_chatter() {
        let sr = 8_000u32;
        let s = sr as usize;

        // --- Part 1: Non-linear positive-delta cut (+5.2s Donor extra, continuous Master) ---
        let seg1_a = synth_speech_like(18 * s, sr, 9601, 0.24);
        let donor_extra_5s = synth_speech_like((5.2 * sr as f64) as usize, sr, 9602, 0.22);
        let seg1_b = synth_speech_like(18 * s, sr, 9603, 0.24);
        let mut master_pos = Vec::new();
        master_pos.extend_from_slice(&seg1_a);
        master_pos.extend_from_slice(&seg1_b);
        let mut donor_pos = Vec::new();
        donor_pos.extend_from_slice(&seg1_a);
        donor_pos.extend_from_slice(&donor_extra_5s);
        donor_pos.extend_from_slice(&seg1_b);

        let mut map_pos = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 17.4, // artificial 1.1s gap across continuous Master!
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 18.5,
                    master_end_s: 36.0,
                    donor_offset_s: 5.2,
                },
            ],
            master_duration_s: 36.0,
            anchor_count: 8,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 36.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_pos.diagnostics.non_linear_active_intervals = true;
        map_pos.refine_transitions_with_options(
            &master_pos,
            &donor_pos,
            sr,
            5.0,
            1.0,
            -35.0,
            -34.0,
            &[],
            true,
        );
        let pos_gap =
            (map_pos.segments[1].master_start_s - map_pos.segments[0].master_end_s).max(0.0);
        assert!(
            pos_gap < 0.05 && (map_pos.segments[0].master_end_s - 18.0).abs() < 0.10,
            "non-linear dual_edge_seam_lock_positive must close 1.1s positive-delta gap to W_gap=0 at ~18.0s, got end={:.3}, start={:.3}",
            map_pos.segments[0].master_end_s,
            map_pos.segments[1].master_start_s
        );

        // --- Part 2: < 2.0s steady ambient pause (-1.5s) must NOT emit English `extra` ---
        let mut rng_amb = 0x55AA_33CC_1122_7788_u64;
        let mut next_amb = || -> f32 {
            rng_amb = rng_amb
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng_amb >> 32) as i32) as f32 / (i32::MAX as f32)) * 0.045 // steady ~-31 dBFS ambience, no vocal modulation
        };
        let amb_pause: Vec<f32> = (0..(1.5 * sr as f64) as usize).map(|_| next_amb()).collect();
        let mut master_pause = Vec::new();
        master_pause.extend_from_slice(&seg1_a);
        master_pause.extend_from_slice(&amb_pause);
        master_pause.extend_from_slice(&seg1_b);
        let mut donor_pause = Vec::new();
        donor_pause.extend_from_slice(&seg1_a);
        donor_pause.extend_from_slice(&seg1_b);
        let mut map_pause = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 17.8,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 19.7,
                    master_end_s: 37.5,
                    donor_offset_s: -1.5,
                },
            ],
            master_duration_s: 37.5,
            anchor_count: 8,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 37.5,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_pause.diagnostics.non_linear_active_intervals = true;
        map_pause.refine_transitions_with_options(
            &master_pause,
            &donor_pause,
            sr,
            5.0,
            1.0,
            -35.0,
            -34.0,
            &[],
            true,
        );
        assert!(
            !map_pause.dual_edge_seam_has_active_speech(0),
            "1.5s steady room-tone pause must not be flagged as active speech"
        );
        let dir = tempfile::tempdir().unwrap();
        let dummy_wav = dir.path().join("m_pause.wav");
        write_f32_mono_wav(&dummy_wav, sr, &master_pause[..s]);
        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = true;
        cfg.reordered_scenes = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: dummy_wav,
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let adj_pause = build_segments(&map_pause);
        let sf_pause: Vec<SegFrames> = adj_pause
            .iter()
            .map(|seg| SegFrames {
                m_start: (seg.master_start_s * sr as f64).round() as i64,
                m_end: (seg.master_end_s * sr as f64).round() as i64,
                donor_start: ((seg.master_start_s + seg.donor_offset_s) * sr as f64).round() as i64,
                seg_len: ((seg.master_end_s - seg.master_start_s).max(0.0) * sr as f64).round()
                    as usize,
                fade_in_frames: 40,
                fade_out_frames: 40,
                fade_in_hann: false,
                fade_out_hann: false,
            })
            .collect();
        let pause_zones = detect_authorized_master_fill_zones_with_map(
            &adj_pause,
            &sf_pause,
            master_pause.len(),
            0,
            master_pause.len() as i64,
            None,
            f64::from(sr),
            &cfg,
            true,
            Some(&map_pause),
        );
        assert!(
            pause_zones.iter().all(|z| z.interval_kind() != "extra"),
            "1.5s non-speech pause must NOT emit an English `extra` block, got {:?}",
            pause_zones
        );

        // --- Part 3: Monotonic rescue blocks short backwards micro-islands (< 6s) while
        //     allowing sustained (>= 6.5s) genuine reordered scenes ---
        let d_scene_a = synth_speech_like(16 * s, sr, 9611, 0.25); // Donor 0..16
        let d_reord_sustained = synth_speech_like(7 * s, sr, 9612, 0.25); // Donor 16..23 (7s >= 6s!)
        let d_scene_b = synth_speech_like(16 * s, sr, 9613, 0.25); // Donor 23..39
        let mut donor_mono = Vec::new();
        donor_mono.extend_from_slice(&d_scene_a);
        donor_mono.extend_from_slice(&d_reord_sustained);
        donor_mono.extend_from_slice(&d_scene_b);

        // Master places:
        //   0..16   : d_scene_a (Donor 0..16)
        //   16..18.5: 2.5s backwards repeat of d_scene_a[6..8.5] (Donor 6..8.5 < 16 -> MUST REJECT!)
        //   18.5..24: unmatched 5.5s speech
        //   24..40  : d_scene_b (Donor 23..39)
        //   40..47  : 7.0s genuine reordered scene d_reord_sustained (Donor 16..23 -> >= 6s, MUST ACCEPT!)
        //   47..55  : trailing unmatched + anchor at 55..63 (Donor 31..39)
        let unmatched_5_5s = synth_speech_like((5.5 * sr as f64) as usize, sr, 9614, 0.24);
        let mut master_mono = Vec::new();
        master_mono.extend_from_slice(&d_scene_a); // 0..16
        master_mono.extend_from_slice(&d_scene_a[6 * s..(8.5 * sr as f64) as usize]); // 16..18.5 (short backwards!)
        master_mono.extend_from_slice(&unmatched_5_5s); // 18.5..24
        master_mono.extend_from_slice(&d_scene_b); // 24..40 (off = -1.0)
        master_mono.extend_from_slice(&d_reord_sustained); // 40..47 (Donor 16..23, off = -24.0, sustained 7s!)
        master_mono.extend_from_slice(&d_scene_b[8 * s..]); // 47..55 (Donor 31..39, off = -16.0)

        let rescue_cfg = crate::correlation::GlobalMapConfig {
            sample_rate: sr,
            frame_rate: 25.0,
            correlation_window_s: 25.0,
            max_drift_s: 60.0,
            max_segment_jump_s: 15.0,
            min_confidence: 6.0,
            silence_db: -35.0,
            speech_db: -34.0,
            donor_scale_ratio: 1.0,
            allow_extended_scenes: true,
        };
        let input_segs = vec![
            Segment {
                master_start_s: 0.0,
                master_end_s: 16.0,
                donor_offset_s: 0.0,
            },
            Segment {
                master_start_s: 24.0,
                master_end_s: 40.0,
                donor_offset_s: -1.0,
            },
            Segment {
                master_start_s: 47.0,
                master_end_s: 55.0,
                donor_offset_s: -16.0,
            },
        ];
        let (rescued_segs, _) = crate::correlation::global_map::rescue_local_neighborhood_gaps(
            &input_segs,
            &master_mono,
            &donor_mono,
            rescue_cfg,
        );
        // Short 2.5s backwards island in [16..24s] MUST be rejected!
        assert!(
            !rescued_segs
                .iter()
                .any(|seg| seg.master_start_s >= 15.5 && seg.master_end_s <= 24.5),
            "short 2.5s backwards-jumping Donor island in [16..24s] must be blocked, got {:?}",
            rescued_segs
        );
        // Sustained 7.0s reordered scene in [40..47s] (off = -24.0) MUST be accepted!
        assert!(
            rescued_segs.iter().any(|seg| {
                seg.master_start_s >= 39.5
                    && seg.master_end_s <= 47.5
                    && (seg.donor_offset_s - (-24.0)).abs() < 0.35
            }),
            "sustained 7.0s reordered scene (>= 6s, >= 3 GCC-PHAT sub-windows) must be rescued, got {:?}",
            rescued_segs
        );

        // --- Part 4: Speech-oriented anti-chatter absorbs fragile short PT island between
        //     two active-speech extras, while preserving PT next to pure ambient extras ---
        let lead_pt = synth_speech_like(12 * s, sr, 9621, 0.25); // 0..12
        let eng_sp1 = synth_speech_like(4 * s, sr, 9622, 0.25); // 12..16 (active English speech!)
        let bogus_pt_island = synth_speech_like(3 * s, sr, 9623, 0.24); // 16..19 (NOT in Donor -> unconfirmed!)
        let eng_sp2 = synth_speech_like(4 * s, sr, 9624, 0.25); // 19..23 (active English speech!)
        let mid_pt = synth_speech_like(12 * s, sr, 9625, 0.25); // 23..35
        let amb1: Vec<f32> = (0..4 * s).map(|_| next_amb()).collect(); // 35..39 (ambient, no speech!)
        let valid_short_pt = synth_speech_like(3 * s, sr, 9626, 0.25); // 39..42 (flanked by ambient!)
        let amb2: Vec<f32> = (0..4 * s).map(|_| next_amb()).collect(); // 42..46 (ambient, no speech!)
        let tail_pt = synth_speech_like(12 * s, sr, 9627, 0.25); // 46..58

        let mut master_ac = Vec::new();
        master_ac.extend_from_slice(&lead_pt);
        master_ac.extend_from_slice(&eng_sp1);
        master_ac.extend_from_slice(&bogus_pt_island);
        master_ac.extend_from_slice(&eng_sp2);
        master_ac.extend_from_slice(&mid_pt);
        master_ac.extend_from_slice(&amb1);
        master_ac.extend_from_slice(&valid_short_pt);
        master_ac.extend_from_slice(&amb2);
        master_ac.extend_from_slice(&tail_pt);

        let mut donor_ac = Vec::new();
        donor_ac.extend_from_slice(&lead_pt); // D 0..12 (off = 0)
        donor_ac.extend_from_slice(&mid_pt); // D 12..24 (off = -11)
        donor_ac.extend_from_slice(&valid_short_pt); // D 24..27 (off = -15)
        donor_ac.extend_from_slice(&tail_pt); // D 27..39 (off = -19)

        let mut map_ac = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 12.0,
                    donor_offset_s: 0.0,
                },
                // Bogus 3s PT island between two 4s English speech extras (wrong offset -> fails GCC-PHAT!)
                Segment {
                    master_start_s: 16.0,
                    master_end_s: 19.0,
                    donor_offset_s: -6.0,
                },
                Segment {
                    master_start_s: 23.0,
                    master_end_s: 35.0,
                    donor_offset_s: -11.0,
                },
                // Short 3s PT island flanked by two 4s PURE AMBIENT extras -> MUST BE PRESERVED!
                Segment {
                    master_start_s: 39.0,
                    master_end_s: 42.0,
                    donor_offset_s: -15.0,
                },
                Segment {
                    master_start_s: 46.0,
                    master_end_s: 58.0,
                    donor_offset_s: -19.0,
                },
            ],
            master_duration_s: 58.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 58.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_ac.diagnostics.non_linear_active_intervals = true;
        map_ac.refine_transitions_with_options(
            &master_ac,
            &donor_ac,
            sr,
            5.0,
            1.0,
            -35.0,
            -34.0,
            &[],
            true,
        );
        // Unconfirmed 3s PT island at [16..19s] between two English speech extras MUST be absorbed!
        assert!(
            !map_ac
                .segments
                .iter()
                .any(|seg| seg.master_start_s >= 14.0 && seg.master_end_s <= 21.0),
            "unconfirmed short PT island between two English speech extras must be absorbed, got {:?}",
            map_ac.segments
        );
        // Short 3s PT segment at [39..42s] flanked by ambient extras MUST be preserved!
        assert!(
            map_ac
                .segments
                .iter()
                .any(|seg| seg.master_start_s <= 40.0
                    && seg.master_end_s >= 41.0
                    && (seg.donor_offset_s - (-15.0)).abs() < 0.5),
            "short PT segment flanked by pure ambient/non-speech extras must be preserved, got {:?}",
            map_ac.segments
        );
    }

    /// Magicians S02E01 `33:49` regression with `--correlation-window-s 25 --snap-radius-s 8`:
    /// - Positive sub-second cut (`+0.543 s`) inside a short Master silence at `t = 29.05 s`
    ///   (offset-shifted replica of `2029.05 s`, `[28.85..29.25 s]`, `w = 0.40 s`; Donor has
    ///   `0.40 + 0.543 = 0.943 s` silence).
    /// - Wide decoy Master silence (`w = 1.62 s`) at `t = 75.67 s` (`[74.86..76.48 s]`, replica
    ///   of `2075.67 s`) where BOTH sides already belong to `off_b` (`d_pre < 0`).
    /// - Initial `coarse_s = 76.38 s` lags `~47.3 s` late right next to the decoy silence.
    /// - Verifies that:
    ///   1. `dual_edge_seam_lock_positive` reaches across the full transition zone
    ///      (`[-max(2.6*W, 60s), +max(1.5*W, 30s)]`), rejects `75.67 s` (`d_pre < 0`), and
    ///      pins `~29.05 s` with `seam_locked = true`, `in_master_silence = true`.
    ///   2. `applier.rs` with `--snap-radius-s 8` resolves `InMasterSilence` inside
    ///      `[28.85..29.25 s]` (`master_silence_used = true`) with zero dub fallback.
    ///   3. Even without `boundary_guards` (relying solely on `back_reach = max(2.6*W, 60s)`)
    ///      and for very small positive cuts (`+0.084 s`), the cut still locks cleanly.
    #[test]
    fn magicians_33_49_subsecond_positive_cut_wide_window_rejects_late_decoy_silence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 8_000u32;
        let sr_f = f64::from(sr);

        // Coordinates shifted by -2000.0 s to keep synthetic buffers small & fast:
        //   2029.05 s -> 29.05 s, 2075.67 s -> 75.67 s, 2076.38 s -> 76.38 s.
        let t_true_lo = 28.85_f64;
        let t_true_hi = 29.25_f64; // width = 0.40 s, center = 29.05 s
        let t_decoy_lo = 74.86_f64;
        let t_decoy_hi = 76.48_f64; // width = 1.62 s, center = 75.67 s
        let delta_s = 0.543_f64;
        let master_dur_s = 115.0_f64;

        let seg_a = synth_speech_like((t_true_lo * sr_f) as usize, sr, 9601, 0.25);
        let seg_b1 = synth_speech_like(((t_decoy_lo - t_true_hi) * sr_f) as usize, sr, 9602, 0.25);
        let seg_b2 = synth_speech_like(((master_dur_s - t_decoy_hi) * sr_f) as usize, sr, 9603, 0.25);

        let sil_true_m = vec![0.0_f32; ((t_true_hi - t_true_lo) * sr_f) as usize];
        let sil_true_d = vec![0.0_f32; (((t_true_hi - t_true_lo) + delta_s) * sr_f) as usize];
        let sil_decoy = vec![0.0_f32; ((t_decoy_hi - t_decoy_lo) * sr_f) as usize];

        let mut master = Vec::new();
        master.extend_from_slice(&seg_a);
        master.extend_from_slice(&sil_true_m);
        master.extend_from_slice(&seg_b1);
        master.extend_from_slice(&sil_decoy);
        master.extend_from_slice(&seg_b2);

        let mut donor = Vec::new();
        donor.extend_from_slice(&seg_a);
        donor.extend_from_slice(&sil_true_d);
        donor.extend_from_slice(&seg_b1);
        donor.extend_from_slice(&sil_decoy);
        donor.extend_from_slice(&seg_b2);

        let mut dub_stereo = Vec::with_capacity(donor.len() * 2);
        for &s in &donor {
            dub_stereo.push(s);
            dub_stereo.push(s);
        }
        let dub_path = dir.path().join("magicians_3349_dub.wav");
        wav::write_interleaved_f32(&dub_path, &dub_stereo, &float_spec(2, sr)).unwrap();

        let master_silences = vec![
            SilenceInterval {
                start_s: t_true_lo as f32,
                end_s: t_true_hi as f32,
            },
            SilenceInterval {
                start_s: t_decoy_lo as f32,
                end_s: t_decoy_hi as f32,
            },
        ];

        // Part 1: Coarse boundary lagged +47.33 s (76.38 s, right next to decoy 75.67 s)
        // with W = 25 s and rejected-anchor gap between prev=8.0 s and next=60.0 s.
        use crate::correlation::BoundaryAnchorGuard;
        let coarse_cut = 76.38_f32;
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: coarse_cut,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: coarse_cut,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 2,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 8.0,
                prev_anchor_window_s: 25.0,
                next_anchor_start_s: 60.0,
                next_anchor_window_s: 25.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map.diagnostics.correlation_window_s = 25.0;

        map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            12.5,
            1.0,
            -35.0,
            -34.0,
            &master_silences,
            false,
        );

        assert!(
            map.is_seam_locked(0),
            "sub-second positive Dual-Edge Seam Lock must confirm at real silence"
        );
        assert!(
            map.dual_edge_seam_in_master_silence(0),
            "locked cut must report in_master_silence = true"
        );
        let (de_cut, _) = map.dual_edge_seam(0).expect("positive-delta seam present");
        assert!(
            f64::from(de_cut) >= t_true_lo - 0.05 && f64::from(de_cut) <= t_true_hi + 0.05,
            "dual_edge_seam_lock_positive must reject 75.67s decoy and lock ~29.05s ([{t_true_lo:.2}..{t_true_hi:.2}]), got {de_cut:.3}"
        );

        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = false;
        cfg.snap_radius_s = 8.0; // exact user CLI flag --snap-radius-s 8
        cfg.silence_db = -35.0;
        cfg.speech_db = -34.0;
        cfg.smooth_gaps = true;
        cfg.gap_fill_margin_s = 0.6;
        cfg.gap_fill_max_ratio = 1.1;
        cfg.gap_fill_silence_fade_ms = 30;

        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master_silences, 8.0);
        let snap = master_decisions[0]
            .as_ref()
            .expect("applier must resolve master silence even with --snap-radius-s 8");
        assert!(
            snap.snap_master_s >= t_true_lo && snap.snap_master_s <= t_true_hi,
            "master snap {:.3}s must sit inside real silence [{t_true_lo:.2}..{t_true_hi:.2}]",
            snap.snap_master_s
        );

        let mut dub_reader = WavStreamReader::open(&dub_path).unwrap();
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
        .expect("classify strategies ok");
        match strategies[0] {
            SpliceStrategy::InMasterSilence { snap_master_s, .. } => {
                assert!(
                    snap_master_s >= t_true_lo && snap_master_s <= t_true_hi,
                    "InMasterSilence snap {:.3}s must sit inside [{t_true_lo:.2}..{t_true_hi:.2}]",
                    snap_master_s
                );
            }
            other => panic!(
                "expected InMasterSilence inside [{t_true_lo:.2}..{t_true_hi:.2}] (master_silence_used = true), got {:?}",
                other
            ),
        }

        // Part 2: Without boundary_guards at all, `back_reach = max(2.6 * W, 60 s) = 65 s`
        // must still reach from 76.38 s back to 29.05 s (-47.33 s) and reject 75.67 s.
        let mut map_no_guard = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: coarse_cut,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: coarse_cut,
                    master_end_s: master_dur_s as f32,
                    donor_offset_s: delta_s as f32,
                },
            ],
            master_duration_s: master_dur_s as f32,
            anchor_count: 10,
            rejected_count: 2,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s as f32,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_no_guard.diagnostics.correlation_window_s = 25.0;
        map_no_guard.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            12.5,
            1.0,
            -35.0,
            -34.0,
            &master_silences,
            false,
        );
        assert!(map_no_guard.is_seam_locked(0));
        let (de_cut_ng, _) = map_no_guard.dual_edge_seam(0).expect("unguarded seam present");
        assert!(
            f64::from(de_cut_ng) >= t_true_lo - 0.05 && f64::from(de_cut_ng) <= t_true_hi + 0.05,
            "unguarded W=25 back_reach must still lock ~29.05s from coarse 76.38s, got {de_cut_ng:.3}"
        );
    }

    /// Regression test for `--fill-extended-scenes` room-tone transitions (`46:46..46:48`):
    /// 1. Speech ends at `t=46.0s`, Master sustains `-40 dBFS` room tone until the scene cut
    ///    at `t=48.0s` (`delta_s = -2.0s`): verifies zero drop to digital silence (`-inf dBFS`)
    ///    across `[46.0..48.0s]` and that the transition respects `48.0s`.
    /// 2. Sub-second room-tone continuation (`delta_s = -0.52s`): Donor keeps matching Scene A
    ///    room tone across `46.0..47.48s` while Master holds `0.52s` extra room tone
    ///    `47.48..48.0s` before Scene B hits at `48.0s`. Dual-Edge Seam Lock must NOT cut
    ///    prematurely at `46.0s` (must lock `~47.48..48.00s`), and Master Ambience Bridge
    ///    (`kind == "ambience"`) must fill `[47.48..48.00s]` with conservative gain and zero
    ///    digital-silence dropout.
    /// 3. Scope isolation: standard mode (`fill_extended_scenes = false`) and deep black
    ///    screens (`<= -62 dBFS`) never trigger `ambient_bridge`.
    #[test]
    fn extended_scenes_room_tone_ambience_bridge_respects_scene_cut_and_avoids_digital_silence() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping ambience bridge test: ffmpeg not in PATH");
            return;
        }
        let sr = 16_000u32;
        let s = sr as usize;

        // Deterministic low-mid rich room-tone generator (~ -40 dBFS RMS).
        let synth_room_tone = |len: usize, seed: u64, amp: f32| -> Vec<f32> {
            let mut rng = seed ^ 0xA076_1D64_78BD_642F;
            let mut out = vec![0.0_f32; len];
            let mut lp = 0.0_f32;
            for slot in out.iter_mut() {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let w = ((rng >> 32) as i32) as f32 / (i32::MAX as f32);
                // Warm low-mid room tone (~ 120..400 Hz dominant, similar to indoor film tone)
                lp += 0.08 * (w - lp);
                *slot = lp * amp;
            }
            out
        };
        let min_50ms_db = |samples: &[f32], t0_s: f64, t1_s: f64| -> f64 {
            let win = (0.050 * sr as f64).round() as usize;
            let lo = (t0_s * sr as f64).round() as usize;
            let hi = ((t1_s * sr as f64).round() as usize).min(samples.len());
            let mut min_db = f64::INFINITY;
            let mut pos = lo;
            while pos + win <= hi {
                let msq = samples[pos..pos + win]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / win as f64;
                let db = mean_sq_to_db(msq, -120.0);
                if db < min_db {
                    min_db = db;
                }
                pos += win;
            }
            min_db
        };

        let dir = tempfile::tempdir().unwrap();

        // --- Part 1: Speech ends at 46.0s, Master holds -40 dBFS room tone to 48.0s (delta=-2.0s) ---
        let scene_a_speech = synth_speech_like(46 * s, sr, 4601, 0.22);
        let room_2s = synth_room_tone(2 * s, 4602, 0.052); // ~ -40 dBFS
        let scene_b_speech = synth_speech_like(16 * s, sr, 4603, 0.22);

        let mut master_1 = Vec::with_capacity(64 * s);
        master_1.extend_from_slice(&scene_a_speech); // 0..46.0
        master_1.extend_from_slice(&room_2s); // 46.0..48.0 (-40 dBFS room tone)
        master_1.extend_from_slice(&scene_b_speech); // 48.0..64.0

        let mut donor_1 = Vec::with_capacity(62 * s);
        donor_1.extend_from_slice(&scene_a_speech); // 0..46.0
        donor_1.extend_from_slice(&scene_b_speech); // 46.0..62.0 (off_b = -2.0)

        let sil_1 = vad::detect_silence_mono(&master_1, sr, -35.0, 0.12);
        assert!(
            sil_1.iter().any(|iv| iv.start_s <= 46.2 && iv.end_s >= 47.8),
            "master -40 dBFS room tone [46..48s] must register below --silence-db=-35, got {sil_1:?}"
        );

        let mut map_1 = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 45.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 45.0,
                    master_end_s: 64.0,
                    donor_offset_s: -2.0,
                },
            ],
            master_duration_s: 64.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 64.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_1.refine_transitions_with_options(
            &master_1,
            &donor_1,
            sr,
            10.0,
            1.0,
            -35.0,
            -34.0,
            &sil_1,
            true,
        );
        let (de1_in, de1_out) = map_1
            .dual_edge_seam(0)
            .expect("Dual-Edge Seam Lock must pin 46.0..48.0s room-tone seam");
        assert!(
            (f64::from(de1_in) - 46.0).abs() < 0.15 && (f64::from(de1_out) - 48.0).abs() < 0.15,
            "Part 1 seam must respect 46.0..48.0s scene cut, got ({de1_in:.3}, {de1_out:.3})"
        );
        assert!(
            !map_1.dual_edge_seam_in_master_silence(0),
            "-40 dBFS room tone must not be treated as a deep <=-62 dBFS black screen in --fill-extended-scenes"
        );

        let m1_path = dir.path().join("m1.wav");
        let d1_path = dir.path().join("d1.wav");
        let o1_path = dir.path().join("o1.wav");
        write_f32_mono_wav(&m1_path, sr, &master_1);
        write_f32_mono_wav(&d1_path, sr, &donor_1);
        let mut cfg_1 = test_splice_cfg();
        cfg_1.fill_extended_scenes = true;
        cfg_1.smooth_gaps = true;
        cfg_1.gap_fill_margin_s = 0.6;
        cfg_1.gap_fill_max_ratio = 1.1;
        cfg_1.gap_fill_silence_fade_ms = 30;
        cfg_1.silence_db = -35.0;
        cfg_1.speech_db = -34.0;
        cfg_1.master_recap_source = Some(MasterRecapSource {
            master_file: m1_path,
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let adj_1 = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: f64::from(de1_in),
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: f64::from(de1_out),
                master_end_s: 64.0,
                donor_offset_s: -2.0,
            },
        ];
        let mut r1 = WavStreamReader::open(&d1_path).unwrap();
        let w1 = WavStreamWriter::create(&o1_path, float_spec(1, sr), (64 * s) as u64).unwrap();
        let (filled_1, ivs_1) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut r1,
            w1,
            &adj_1,
            &[],
            64.0,
            0.0,
            64.0,
            None,
            0.010,
            &cfg_1,
            dir.path(),
            1,
        )
        .unwrap();
        assert!(filled_1 >= 1.85, "expected ~2.0s Master room tone filled, got {filled_1:.3}s ({ivs_1:?})");
        let out_1 = wav::read_interleaved_f32(&o1_path).unwrap();
        let min_db_1 = min_50ms_db(&out_1.samples, 46.0, 48.0);
        assert!(
            min_db_1 > -55.0,
            "Part 1 must have zero digital-silence dropout across [46.0..48.0s], got min 50ms = {min_db_1:.1} dBFS"
        );

        // --- Part 2: Exact 46:46..46:48 sub-second continuation (delta_s = -0.52s) ---
        // Speech ends at 46.0s; Donor keeps matching Scene A room tone across 46.0..47.48s;
        // Master holds 0.52s extra room tone 47.48..48.00s before Scene B hits at 48.00s.
        let shared_tail_n = (1.48 * sr as f64).round() as usize;
        let extra_tail_n = (0.52 * sr as f64).round() as usize;
        let shared_room = synth_room_tone(shared_tail_n, 4610, 0.052);
        let extra_room = synth_room_tone(extra_tail_n, 4611, 0.052);

        let mut master_2 = Vec::with_capacity(64 * s);
        master_2.extend_from_slice(&scene_a_speech); // 0..46.0
        master_2.extend_from_slice(&shared_room); // 46.0..47.48 (shared with Donor!)
        master_2.extend_from_slice(&extra_room); // 47.48..48.00 (0.52s Master extra)
        master_2.extend_from_slice(&scene_b_speech); // 48.00..64.00

        let mut donor_2 = Vec::with_capacity(64 * s);
        donor_2.extend_from_slice(&scene_a_speech); // 0..46.0
        donor_2.extend_from_slice(&shared_room); // 46.0..47.48 (still Scene A!)
        donor_2.extend_from_slice(&scene_b_speech); // 47.48..63.48 (off_b = -0.52)

        let sil_2 = vad::detect_silence_mono(&master_2, sr, -35.0, 0.12);
        let mut map_2 = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 45.5,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 45.5,
                    master_end_s: 64.0,
                    donor_offset_s: -0.52,
                },
            ],
            master_duration_s: 64.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 64.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map_2.refine_transitions_with_options(
            &master_2,
            &donor_2,
            sr,
            10.0,
            1.0,
            -35.0,
            -34.0,
            &sil_2,
            true,
        );
        let (de2_in, de2_out) = map_2
            .dual_edge_seam(0)
            .expect("Dual-Edge Seam Lock must pin sub-second 47.48..48.00s seam");
        assert!(
            de2_in >= 47.30 && (f64::from(de2_out) - 48.0).abs() < 0.15,
            "Part 2 must NOT cut prematurely at 46.0s while Donor matches Scene A; expected ~47.48..48.00s, got ({de2_in:.3}, {de2_out:.3})"
        );

        let m2_path = dir.path().join("m2.wav");
        let d2_path = dir.path().join("d2.wav");
        let o2_path = dir.path().join("o2.wav");
        write_f32_mono_wav(&m2_path, sr, &master_2);
        write_f32_mono_wav(&d2_path, sr, &donor_2);
        let mut cfg_2 = cfg_1.clone();
        cfg_2.master_recap_source = Some(MasterRecapSource {
            master_file: m2_path.clone(),
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let adj_2 = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: f64::from(de2_in),
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: f64::from(de2_out),
                master_end_s: 64.0,
                donor_offset_s: -0.52,
            },
        ];
        let mut r2 = WavStreamReader::open(&d2_path).unwrap();
        let w2 = WavStreamWriter::create(&o2_path, float_spec(1, sr), (64 * s) as u64).unwrap();
        let (filled_2, ivs_2) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut r2,
            w2,
            &adj_2,
            &[],
            64.0,
            0.0,
            64.0,
            None,
            0.010,
            &cfg_2,
            dir.path(),
            1,
        )
        .unwrap();
        assert!(
            ivs_2.iter().any(|iv| iv.kind == "ambience"),
            "sub-second -40 dBFS room-tone gap must emit an `ambience` bridge, got {ivs_2:?} (filled={filled_2:.3}s)"
        );
        let amb_gain = ivs_2
            .iter()
            .find(|iv| iv.kind == "ambience")
            .and_then(|iv| iv.gain_db)
            .unwrap_or(0.0);
        assert!(
            (AMBIENT_BRIDGE_GAIN_MIN_DB..=AMBIENT_BRIDGE_GAIN_MAX_DB).contains(&amb_gain),
            "ambient bridge gain {amb_gain:+.2} dB must stay within conservative bounds"
        );
        let out_2 = wav::read_interleaved_f32(&o2_path).unwrap();
        let min_db_2 = min_50ms_db(&out_2.samples, 45.8, 48.2);
        assert!(
            min_db_2 > -55.0,
            "Part 2 must have zero digital-silence dropout across [45.8..48.2s], got min 50ms = {min_db_2:.1} dBFS"
        );

        // --- Part 3: Standard mode (`fill_extended_scenes = false`) & deep black screen (`<= -62 dBFS`) ---
        let mut cfg_std = cfg_2.clone();
        cfg_std.fill_extended_scenes = false;
        let sf_2: Vec<SegFrames> = adj_2
            .iter()
            .map(|seg| SegFrames {
                m_start: (seg.master_start_s * sr as f64).round() as i64,
                m_end: (seg.master_end_s * sr as f64).round() as i64,
                donor_start: ((seg.master_start_s + seg.donor_offset_s) * sr as f64).round() as i64,
                seg_len: ((seg.master_end_s - seg.master_start_s).max(0.0) * sr as f64).round()
                    as usize,
                fade_in_frames: 40,
                fade_out_frames: 40,
                fade_in_hann: false,
                fade_out_hann: false,
            })
            .collect();
        let std_zones = detect_authorized_master_fill_zones_with_map(
            &adj_2,
            &sf_2,
            master_2.len(),
            0,
            master_2.len() as i64,
            None,
            f64::from(sr),
            &cfg_std,
            false,
            Some(&map_2),
        );
        assert!(
            std_zones.is_empty(),
            "standard mode (fill_extended_scenes=false) must emit zero ambience/extra zones, got {std_zones:?}"
        );

        // Deep black-screen Master (`-90 dBFS` digital silence inside [47.48..48.00s]) must stay silent!
        let mut master_black = master_2.clone();
        let b_lo = (47.48 * sr as f64).round() as usize;
        let b_hi = (48.00 * sr as f64).round() as usize;
        master_black[b_lo..b_hi].fill(0.0);
        let m_black_path = dir.path().join("m_black.wav");
        write_f32_mono_wav(&m_black_path, sr, &master_black);
        let mut cfg_black = cfg_2.clone();
        cfg_black.master_recap_source = Some(MasterRecapSource {
            master_file: m_black_path,
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let black_zones = detect_authorized_master_fill_zones_with_map(
            &adj_2,
            &sf_2,
            master_black.len(),
            0,
            master_black.len() as i64,
            None,
            f64::from(sr),
            &cfg_black,
            false,
            Some(&map_2),
        );
        assert!(
            black_zones.is_empty(),
            "deep digital black screen (<=-62 dBFS) must NOT trigger ambient_bridge, got {black_zones:?}"
        );
    }

    /// Regression test for the `~05:18 -> 05:22.33` transition into an `extra` block
    /// whose first active speech starts ~4 s after the dubbed segment ends:
    /// 1. Suppresses an unconfirmed short symmetric offset island (`off_a -> off_a + 0.75 -> off_a`)
    ///    in non-linear refinement so no spurious `0.75 s` digital-silence gap opens before `extra`.
    /// 2. Even when a real `0.75 s` ambient gap precedes or directly abuts an `extra` block
    ///    whose first speech begins ~4 s later, renders continuous audio with zero digital-silence
    ///    hole (`min 50ms RMS > -60 dBFS`) and cleanly fuses contiguous Master spans.
    #[test]
    fn extended_scenes_contiguous_ambient_lead_and_spurious_island_into_extra_has_no_mute_hole() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping contiguous extra lead-in test: ffmpeg not in PATH");
            return;
        }
        let sr = 16_000u32;
        let s = sr as usize;

        let synth_amb = |len: usize, seed: u64, amp: f32| -> Vec<f32> {
            let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
            let mut out = vec![0.0_f32; len];
            let mut lp = 0.0_f32;
            for slot in out.iter_mut() {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let w = ((rng >> 32) as i32) as f32 / (i32::MAX as f32);
                lp += 0.10 * (w - lp);
                *slot = lp * amp;
            }
            out
        };
        let min_50ms_db = |samples: &[f32], t0_s: f64, t1_s: f64| -> f64 {
            let win = (0.050 * sr as f64).round() as usize;
            let lo = (t0_s * sr as f64).round() as usize;
            let hi = ((t1_s * sr as f64).round() as usize).min(samples.len());
            let mut min_db = f64::INFINITY;
            let mut pos = lo;
            while pos + win <= hi {
                let msq = samples[pos..pos + win]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / win as f64;
                let db = mean_sq_to_db(msq, -120.0);
                if db < min_db {
                    min_db = db;
                }
                pos += win;
            }
            min_db
        };

        // --- Part 1: Spurious symmetric island before an `extra` block ---
        // Master [0..38s]:
        //   0.0..8.0s   : matched PT segment A (off = 0.0)
        //   8.0..12.75s : different SFX/fade (uncorrelated at +0.75)
        //   12.75..16.5s: matched PT segment C (off = 0.0)
        //   16.5..20.5s : 4.0s quiet ambient lead-in of extended scene (-42 dBFS)
        //   20.5..26.5s : 6.0s active speech of extended scene (-18 dBFS)
        //   26.5..38.0s : resumed matched PT segment D (off = -10.0)
        let seg_a = synth_speech_like(8 * s, sr, 5181, 0.22);
        let mid_m = synth_amb((4.75 * sr as f64).round() as usize, 5182, 0.06);
        let mid_d = synth_amb((4.75 * sr as f64).round() as usize, 5183, 0.06);
        let seg_c = synth_speech_like((3.75 * sr as f64).round() as usize, sr, 5184, 0.22);
        let extra_amb = synth_amb(4 * s, 5185, 0.042); // ~ -42 dBFS ambient lead-in
        let extra_speech = synth_speech_like(6 * s, sr, 5186, 0.22);
        let seg_d = synth_speech_like((11.5 * sr as f64).round() as usize, sr, 5187, 0.22);

        let mut master = Vec::new();
        master.extend_from_slice(&seg_a); // 0.00..8.00
        master.extend_from_slice(&mid_m); // 8.00..12.75
        master.extend_from_slice(&seg_c); // 12.75..16.50
        master.extend_from_slice(&extra_amb); // 16.50..20.50 (4s ambient lead-in)
        master.extend_from_slice(&extra_speech); // 20.50..26.50 (speech starts 4s into extra)
        master.extend_from_slice(&seg_d); // 26.50..38.00

        let mut donor = Vec::new();
        donor.extend_from_slice(&seg_a); // 0.00..8.00
        donor.extend_from_slice(&mid_d); // 8.00..12.75
        donor.extend_from_slice(&seg_c); // 12.75..16.50
        donor.extend_from_slice(&seg_d); // 16.50..28.00 (off_d = -10.0)

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 8.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 8.0,
                    master_end_s: 12.0,
                    donor_offset_s: 0.75, // spurious symmetric island (+0.75 -> -0.75)!
                },
                Segment {
                    master_start_s: 12.75,
                    master_end_s: 16.5,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 26.5,
                    master_end_s: 38.0,
                    donor_offset_s: -10.0,
                },
            ],
            master_duration_s: 38.0,
            anchor_count: 16,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 38.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: crate::correlation::AnchorDiagnostics::default(),
        };
        map.diagnostics.non_linear_active_intervals = true;
        let master_silences = vad::detect_silence_mono(&master, sr, -35.0, 0.12);
        map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            8.0,
            1.0,
            -35.0,
            -34.0,
            &master_silences,
            true,
        );
        assert!(
            !map.segments
                .iter()
                .any(|seg| (seg.donor_offset_s - 0.75).abs() < 0.25),
            "unconfirmed symmetric island (+0.75) must be suppressed before extra, got {:?}",
            map.segments
        );
        assert!(
            map.segments
                .iter()
                .any(|seg| seg.master_start_s <= 0.5 && seg.master_end_s >= 16.0 && seg.donor_offset_s.abs() < 0.25),
            "flanking A + C plateau must merge into one continuous dubbed segment up to extra entry, got {:?}",
            map.segments
        );

        // --- Part 2: Explicit 0.75s ambient gap before an `extra` block (speech 4s later) ---
        // Even if a real 0.75s negative-delta ambient gap exists at [12.00..12.75] followed by
        // a 3.75s dubbed tail [12.75..16.50] and extra [16.50..26.50] (speech starts at 20.50),
        // rendered output must maintain continuous acoustics across [11.5..21.5s] with ZERO mute hole.
        let dir = tempfile::tempdir().unwrap();
        let m_path = dir.path().join("m_lead.wav");
        let d_path = dir.path().join("d_lead.wav");
        let o_path = dir.path().join("o_lead.wav");
        write_f32_mono_wav(&m_path, sr, &master);
        write_f32_mono_wav(&d_path, sr, &donor);

        let mut cfg = test_splice_cfg();
        cfg.fill_extended_scenes = true;
        cfg.reordered_scenes = true;
        cfg.smooth_gaps = true;
        cfg.gap_fill_margin_s = 0.6;
        cfg.gap_fill_max_ratio = 1.1;
        cfg.gap_fill_silence_fade_ms = 30;
        cfg.silence_db = -35.0;
        cfg.speech_db = -34.0;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: m_path,
            master_anchor_track: 0,
            master_channels: Some(1),
        });

        let adj_split = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 12.0,
                donor_offset_s: 0.75,
            },
            AdjSegment {
                master_start_s: 12.75,
                master_end_s: 16.5,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 26.5,
                master_end_s: 38.0,
                donor_offset_s: -10.0,
            },
        ];
        let mut r_in = WavStreamReader::open(&d_path).unwrap();
        let w_out = WavStreamWriter::create(&o_path, float_spec(1, sr), master.len() as u64).unwrap();
        let (_filled, ivs) = render_and_fill_streaming_to_sink_with_fades_and_intro(
            &mut r_in,
            w_out,
            &adj_split,
            &[],
            38.0,
            0.0,
            38.0,
            None,
            0.010,
            &cfg,
            dir.path(),
            1,
        )
        .unwrap();
        assert!(
            ivs.iter().any(|iv| iv.kind == "ambience") && ivs.iter().any(|iv| iv.kind == "extra"),
            "expected both `ambience` bridge [12.0..12.75] and `extra` [16.5..26.5], got {ivs:?}"
        );
        let out_pcm = wav::read_interleaved_f32(&o_path).unwrap();
        let min_db = min_50ms_db(&out_pcm.samples, 11.5, 21.5);
        assert!(
            min_db > -60.0,
            "transition from dubbed segment through ambient bridge into extra (speech 4s later) must have zero mute hole, got min 50ms = {min_db:.1} dBFS"
        );

        // Also verify direct contiguous fusion (`ambient_bridge` directly touching `extra` with 0 gap between):
        let mut zones = vec![MasterRecapZone {
            gap_start_frame: 12 * s as i64,
            gap_end_frame: (12.75 * sr as f64) as i64,
            boundary_idx: Some(0),
            left_cf_frames: 400,
            right_cf_frames: 400,
            left_seg_idx: Some(0),
            right_seg_idx: Some(1),
            gain_db: 0.0,
            reason: "ambient_bridge",
            handled: false,
        }];
        let extra_z = MasterRecapZone {
            gap_start_frame: (12.75 * sr as f64) as i64,
            gap_end_frame: 22 * s as i64,
            boundary_idx: Some(1),
            left_cf_frames: 400,
            right_cf_frames: 400,
            left_seg_idx: Some(1),
            right_seg_idx: Some(2),
            gain_db: 0.0,
            reason: "extended_scene_gap",
            handled: false,
        };
        assert!(push_or_merge_master_fill_zone(&mut zones, extra_z));
        assert_eq!(zones.len(), 1, "contiguous ambient_bridge + extra must fuse into 1 continuous Master zone");
        assert_eq!(zones[0].gap_start_frame, 12 * s as i64);
        assert_eq!(zones[0].gap_end_frame, 22 * s as i64);
        assert_eq!(zones[0].interval_kind(), "extra");
    }

    /// Three-mode separation verification:
    /// 1. Default mode (`fill_recap_from_master = true`, `fill_extended_scenes = false`,
    ///    `reordered_scenes = false`): fills opening `recap` from Master, keeps post-EOF
    ///    `tail` silent (no Master tail injection), and keeps mid-episode `extra` OFF.
    /// 2. Default mode with recap opt-out (`--no-fill-recap` / `--fill-recap-from-master false`):
    ///    `Master audio filled: 0.000s` (both recap and tail stay silent).
    /// 3. `--fill-extended-scenes` alone (`reordered_scenes = false`): fills opening `recap`
    ///    AND post-EOF `tail` (plus mid-episode `extra`) while staying strictly monotonic.
    /// 4. `--fill-extended-scenes --no-fill-recap`: skips opening `recap`, fills post-EOF `tail`.
    #[test]
    fn three_modes_recap_default_opt_out_and_extended_tail() {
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
        let master_dur_s = 20.0_f64;
        let master_frames = (master_dur_s * sr as f64).round() as usize;
        let mut master_pcm = Vec::with_capacity(master_frames * channels);
        for f in 0..master_frames {
            let t = f as f32 / sr as f32;
            master_pcm.push((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.45);
            master_pcm.push((2.0 * std::f32::consts::PI * 554.0 * t).cos() * 0.40);
        }
        let master_path = dir.path().join("master_recap_tail.wav");
        wav::write_interleaved_f32(&master_path, &master_pcm, &float_spec(channels as u16, sr))
            .expect("write master wav");

        // Donor is 10.0 s long; mapped at offset = -6.0 s -> covers Master [6.0 .. 16.0 s],
        // leaving a 6.0 s opening recap [0..6s] AND a 4.0 s post-EOF tail [16..20s].
        let donor_frames = 10 * sr as usize;
        let mut donor_pcm = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor_pcm.push((2.0 * std::f32::consts::PI * 210.0 * t).sin() * 0.35);
            donor_pcm.push((2.0 * std::f32::consts::PI * 280.0 * t).cos() * 0.30);
        }
        let segs = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: master_dur_s,
            donor_offset_s: -6.0,
        }];

        let rms = |t0: f64, t1: f64, buf: &[f32]| -> f32 {
            let i0 = (t0 * sr as f64) as usize * channels;
            let i1 = (t1 * sr as f64) as usize * channels;
            let s = &buf[i0..i1];
            (s.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / s.len().max(1) as f64)
                .sqrt() as f32
        };

        // 1. Default mode: opening recap ON, post-EOF tail OFF, non-monotonic OFF.
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.keep_tail = true;
        cfg.fill_recap_from_master = true;
        cfg.fill_extended_scenes = false;
        cfg.reordered_scenes = false;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_path,
            master_anchor_track: 0,
            master_channels: None,
        });

        assert!(
            !is_non_linear_active_segments(&segs, &cfg),
            "default mode must remain strictly monotonic"
        );
        let (out_std, filled_std) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            6.0,
            master_dur_s,
            0.010,
            &cfg,
        );
        assert!(
            (5.5..=6.5).contains(&filled_std),
            "default mode must fill ONLY the ~6s opening recap (NOT the 4s post-EOF tail), got {filled_std:.3}s"
        );
        assert!(
            rms(1.0, 5.0, &out_std) > 0.15,
            "recap [1..5s] must be filled from Master in default mode"
        );
        assert!(
            rms(7.0, 15.0, &out_std) > 0.20,
            "dubbed episode body [7..15s] must remain intact"
        );
        assert!(
            rms(16.5, 19.5, &out_std) < 1e-6,
            "post-EOF tail [16.5..19.5s] must stay clean silence without --fill-extended-scenes"
        );

        // 2. Default mode with opt-out (`--no-fill-recap` / `--fill-recap-from-master false`):
        //    zero Master audio injected anywhere (`Master audio filled: 0.000s`).
        cfg.fill_recap_from_master = false;
        let (out_no_recap, filled_no_recap) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            6.0,
            master_dur_s,
            0.010,
            &cfg,
        );
        assert_eq!(
            filled_no_recap, 0.0,
            "--no-fill-recap in default mode must report Master audio filled == 0.0s, got {filled_no_recap:.3}s"
        );
        assert!(rms(1.0, 5.0, &out_no_recap) < 1e-6);
        assert!(rms(7.0, 15.0, &out_no_recap) > 0.20);
        assert!(rms(16.5, 19.5, &out_no_recap) < 1e-6);

        // 3. `--fill-extended-scenes` alone (monotonic): enables BOTH opening recap and post-EOF tail.
        cfg.fill_recap_from_master = true;
        cfg.fill_extended_scenes = true;
        cfg.reordered_scenes = false;
        assert!(
            !is_non_linear_active_segments(&segs, &cfg),
            "--fill-extended-scenes alone on a monotonic timeline must remain strictly monotonic"
        );
        let (out_ext, filled_ext) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            6.0,
            master_dur_s,
            0.010,
            &cfg,
        );
        assert!(
            filled_ext >= 9.5,
            "with --fill-extended-scenes both 6s recap + 4s tail must be filled, got {filled_ext:.3}s"
        );
        assert!(rms(1.0, 5.0, &out_ext) > 0.15);
        assert!(rms(16.5, 19.5, &out_ext) > 0.15);

        // 4. `--fill-extended-scenes --no-fill-recap`: skips opening recap, fills post-EOF tail.
        cfg.fill_recap_from_master = false;
        let (out_ext_no_recap, filled_ext_no_recap) = render_via_stream_with_recap_filled(
            &donor_pcm,
            channels as u16,
            sr,
            &segs,
            master_dur_s,
            6.0,
            master_dur_s,
            0.010,
            &cfg,
        );
        assert!(
            (3.5..=4.5).contains(&filled_ext_no_recap),
            "--fill-extended-scenes --no-fill-recap must fill ONLY the ~4s tail, got {filled_ext_no_recap:.3}s"
        );
        assert!(rms(1.0, 5.0, &out_ext_no_recap) < 1e-6);
        assert!(rms(16.5, 19.5, &out_ext_no_recap) > 0.15);
    }

    /// Reproduces The Little Drummer Girl `~17:34.335`: when the dubbed actor (`dub_pcm`)
    /// finishes speaking ~0.50 s after the English-anchor cut while the Master is in pause,
    /// `find_dub_speech_tail_extension_s` and `refine_all_master_fill_zones_sorted_by_donor`
    /// extend `zone.gap_start_frame` and `seg_frames[left_idx].m_end` into the post-syllable
    /// valley without truncating the final word — while leaving pure insertions (`ΔD = 0`)
    /// and Master-speaking edges untouched.
    #[test]
    fn dub_speech_tail_protection_extends_cut_into_post_syllable_valley_without_truncation() {
        let step_s = VALLEY_STEP_S; // 15 ms
        let lo_s = 9.50;
        let n = ((12.0 - lo_s) / step_s).round() as usize;
        let mut dub_db = vec![-52.0_f32; n];
        let mut master_db = vec![-46.0_f32; n];

        for i in 0..n {
            let t = lo_s + i as f64 * step_s;
            // PT-BR actor finishes word at 10.48 s (0.48 s past EN-anchor cut at 10.00 s),
            // including a realistic 45 ms voiceless plosive closure (/k/ in "austríaco")
            // at [10.18..10.225 s] that MUST NOT prematurely terminate the word!
            if (10.18..=10.225).contains(&t) {
                dub_db[i] = -48.0;
            } else if t <= 10.48 {
                dub_db[i] = -24.0;
            } else if t <= 10.54 {
                dub_db[i] = -36.0;
            } else {
                dub_db[i] = -52.0;
            }
            // Master is quiet room tone (-46 dB) from 10.00..11.20 s, then EN extra speaks.
            if t >= 11.20 {
                master_db[i] = -22.0;
            }
        }

        // 1. Direct helper: must extend 10.00 s cleanly into post-syllable valley [10.52..10.72 s].
        let ext = find_dub_speech_tail_extension_s(
            &dub_db, &master_db, lo_s, lo_s, step_s, 10.00, 1.20, -34.0,
        )
        .expect("active dub speech tail during Master pause must extend past 10.00s");
        assert!(
            (10.52..=10.75).contains(&ext),
            "expected post-syllable valley in [10.52..10.75s], got {ext:.3}s"
        );

        // 2. Negative control A: Master already speaking at 10.00 s -> must NOT extend!
        let mut master_busy = master_db.clone();
        for i in 0..n {
            let t = lo_s + i as f64 * step_s;
            if (9.95..=10.40).contains(&t) {
                master_busy[i] = -23.0;
            }
        }
        assert!(
            find_dub_speech_tail_extension_s(
                &dub_db,
                &master_busy,
                lo_s,
                lo_s,
                step_s,
                10.00,
                1.20,
                -34.0,
            )
            .is_none(),
            "must NOT extend dub tail when Master already has concurrent speech at cut"
        );

        // 3. Negative control B: pure Master insertion (`donor_headroom_s == 0.0`) -> cap == 0.0!
        let sr_f = 16_000.0;
        let left_sf = SegFrames {
            m_start: 0,
            m_end: (10.0 * sr_f) as i64,
            donor_start: 0,
            seg_len: (10.0 * sr_f) as usize,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fade_in_hann: false,
            fade_out_hann: false,
        };
        let right_pure_sf = SegFrames {
            m_start: (15.0 * sr_f) as i64,
            m_end: (25.0 * sr_f) as i64,
            donor_start: (10.0 * sr_f) as i64, // ΔD = 0!
            seg_len: (10.0 * sr_f) as usize,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fade_in_hann: false,
            fade_out_hann: false,
        };
        let zone = MasterRecapZone {
            gap_start_frame: (10.0 * sr_f) as i64,
            gap_end_frame: (15.0 * sr_f) as i64,
            boundary_idx: Some(0),
            left_cf_frames: 400,
            right_cf_frames: 400,
            left_seg_idx: Some(0),
            right_seg_idx: Some(1),
            gain_db: 0.0,
            reason: "extended_scene_gap",
            handled: false,
        };
        assert_eq!(
            compute_max_dub_speech_tail_ext_s(
                &zone,
                &left_sf,
                Some(&right_pure_sf),
                (25.0 * sr_f) as usize,
                (25.0 * sr_f) as i64,
                sr_f,
            ),
            0.0,
            "pure insertion (ΔD = 0) must cap tail extension at 0.0s to never duplicate right_seg"
        );

        // 4. End-to-end through `refine_all_master_fill_zones_sorted_by_donor` when Donor has
        //    headroom (ΔD = 8.0 s, like Drummer Girl 17:34.335): both `zone.gap_start_frame`
        //    and `seg_frames[0].m_end` must extend into [10.50..10.75 s]!
        if !std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return;
        }
        let sr = 16_000u32;
        let total_frames = (25 * sr) as usize;
        let mut master_pcm = vec![0.0_f32; total_frames];
        for (f, dst) in master_pcm.iter_mut().enumerate() {
            let t = f as f64 / sr_f;
            let amp = if (10.00..11.20).contains(&t) {
                0.005 // -46 dB room tone
            } else {
                0.15 // speech
            };
            *dst = (2.0 * std::f64::consts::PI * 370.0 * t).sin() as f32 * amp;
        }
        let dir = tempfile::tempdir().unwrap();
        let master_wav = dir.path().join("master_tail_guard.wav");
        write_f32_mono_wav(&master_wav, sr, &master_pcm);

        let donor_frames = (30 * sr) as usize;
        let mut donor_pcm = vec![0.0_f32; donor_frames];
        for (f, dst) in donor_pcm.iter_mut().enumerate() {
            let t = f as f64 / sr_f;
            let amp = if t <= 10.48 {
                0.12 // active PT-BR syllable past 10.00 s
            } else if t < 18.0 {
                0.0025 // -52 dB valley
            } else {
                0.12 // next segment audio at Donor 18..28s
            };
            *dst = (2.0 * std::f64::consts::PI * 290.0 * t).sin() as f32 * amp;
        }
        let mut seg_frames = vec![
            left_sf,
            SegFrames {
                m_start: (15.0 * sr_f) as i64,
                m_end: (25.0 * sr_f) as i64,
                donor_start: (18.0 * sr_f) as i64, // +8s donor headroom!
                seg_len: (10.0 * sr_f) as usize,
                fade_in_frames: 0,
                fade_out_frames: 0,
                fade_in_hann: false,
                fade_out_hann: false,
            },
        ];
        let mut zones = vec![zone];
        let mut cfg = test_splice_cfg();
        cfg.speech_db = -34.0;
        cfg.fill_extended_scenes = true;
        cfg.master_recap_source = Some(MasterRecapSource {
            master_file: master_wav,
            master_anchor_track: 0,
            master_channels: Some(1),
        });
        let mut src = MonotonicAuditPcmSource {
            pcm: donor_pcm,
            channels: 1,
            sample_rate: sr,
            last_read_start: -1,
            backward_seeks: 0,
            read_starts: Vec::new(),
        };
        refine_all_master_fill_zones_sorted_by_donor(
            &mut zones,
            cfg.master_recap_source.as_ref().unwrap(),
            &mut src,
            &mut seg_frames,
            total_frames,
            0,
            total_frames as i64,
            sr_f,
            &cfg,
            1,
        )
        .expect("refine_all_master_fill_zones_sorted_by_donor");
        let new_start_s = zones[0].gap_start_frame as f64 / sr_f;
        let new_seg_end_s = seg_frames[0].m_end as f64 / sr_f;
        assert!(
            (10.50..=10.75).contains(&new_start_s),
            "zone.gap_start_frame must extend past 10.48s word into valley, got {new_start_s:.3}s"
        );
        assert!(
            (new_seg_end_s - new_start_s).abs() < 1e-3,
            "left seg_frames.m_end ({new_seg_end_s:.3}s) must match extended zone.gap_start_frame ({new_start_s:.3}s)"
        );
        assert_eq!(
            src.backward_seeks, 0,
            "must preserve strictly monotonic donor scan"
        );
    }

    /// Synthesize loud broadband audio (~-15 dBFS, well above default `speech_db = -25 dBFS`)
    /// outside `silent_windows_s` and digital silence inside `silent_windows_s`.
    fn synthesize_loud_with_silences(
        sr: u32,
        channels: u16,
        duration_s: f64,
        silent_windows_s: &[(f64, f64)],
    ) -> Vec<f32> {
        let frames = (duration_s * sr as f64).round() as usize;
        let ch = channels as usize;
        let mut out = Vec::with_capacity(frames * ch);
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        for f in 0..frames {
            let t = f as f64 / sr as f64;
            let is_silent = silent_windows_s
                .iter()
                .any(|&(lo, hi)| t >= lo && t < hi);
            for c in 0..ch {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let white = ((rng >> 33) as f32 / (u32::MAX as f32) - 0.5) * 2.0;
                let v = if is_silent {
                    0.0_f32
                } else {
                    let tone = (2.0 * std::f64::consts::PI * (340.0 + 40.0 * c as f64) * t).sin()
                        as f32;
                    white * 0.22 + tone * 0.14
                };
                out.push(v);
            }
        }
        out
    }

    fn window_rms_db_interleaved(
        samples: &[f32],
        sr: u32,
        channels: usize,
        lo_s: f64,
        hi_s: f64,
    ) -> f64 {
        let total_frames = samples.len() / channels.max(1);
        let f0 = ((lo_s * sr as f64).round().max(0.0) as usize).min(total_frames);
        let f1 = ((hi_s * sr as f64).round().max(0.0) as usize).min(total_frames);
        if f1 <= f0 {
            return -120.0;
        }
        let slice = &samples[f0 * channels..f1 * channels];
        let msq = slice
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / slice.len().max(1) as f64;
        mean_sq_to_db(msq, -120.0)
    }

    /// Regression test for Bug #1: `delta > 0` (`gap_s == 0.0`) with forward snaps
    /// (`+0.245 s` and `+3.0 s`) in `render_multi_segment_from_windowed_pipe`.
    /// Previously `seg_frames[i].m_end` stayed frozen at `orig_segments[i].master_end_s`
    /// until `fade_trigger_m_frame(i)` (`snap - 50 ms`), causing `overlap_count == 0` to
    /// inject `snap - 50 ms - boundary` of artificial digital silence (~195 ms / ~2.95 s).
    #[test]
    fn multi_segment_forward_snap_positive_delta_no_artificial_silence_bit_exact() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping forward-snap positive-delta test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;

        // Case A: +0.245 s forward snap with delta = +0.142 s (exact geometry of the bug report).
        {
            let samples = synthesize_loud_with_silences(sr, channels, 12.0, &[(4.245, 4.420)]);
            let src_wav = dir.path().join("src_pos_245ms.wav");
            wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
                .expect("write src");
            let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
                dir.path(),
                "pos_245ms_flac",
                &src_wav,
                &["-c:a", "flac"],
            );

            let map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: 4.0,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: 4.0,
                        master_end_s: 10.0,
                        donor_offset_s: 0.142,
                    },
                ],
                master_duration_s: 10.0,
                anchor_count: 20,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: 10.0,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
            };
            let mut cfg = test_splice_cfg();
            cfg.crossfade_ms = 10;
            cfg.snap_radius_s = 2.0;

            assert_multi_segment_pipe_matches_disk_bit_exact(
                "fwd_snap_pos_245ms_s16le",
                &wav_s16,
                &mka,
                sr,
                channels,
                DubPcmFormat::S16Le,
                &map,
                &[],
                &cfg,
            );
            assert_multi_segment_pipe_matches_disk_bit_exact(
                "fwd_snap_pos_245ms_f32le",
                &wav_f32,
                &mka,
                sr,
                channels,
                DubPcmFormat::F32Le,
                &map,
                &[],
                &cfg,
            );

            // Explicitly assert the cut actually snapped forward by ~+245 ms and that
            // `[4.005 .. 4.190]` contains continuous active audio (no 195 ms mute hole).
            let out_dir = dir.path().join("verify_245ms");
            std::fs::create_dir_all(&out_dir).unwrap();
            let mut cfg_wav = cfg.clone();
            cfg_wav.direct_encode = None;
            let synced = apply_to_dubs_multi_segment_pipe_with_pcm(
                &[DirectPipeDubTrack {
                    donor_index: 1,
                    source_path: mka.clone(),
                    stream_index: 0,
                    sample_rate: sr,
                    channels,
                    remove_source_after: false,
                }],
                &map,
                &[],
                &out_dir,
                &cfg_wav,
                DubPcmFormat::F32Le,
                None,
                false,
                Some(2),
                &NullReporter,
            )
            .expect("verify 245ms pipe");
            let eff_cut = synced[0].effective_cuts_master_s[0];
            assert!(
                (4.20..=4.30).contains(&eff_cut),
                "expected forward snap around 4.245 s (+0.245 s), got {eff_cut:.4} s"
            );
            let out_pcm =
                crate::audio::wav::read_interleaved_f32(&synced[0].wav).expect("read out wav");
            let pre_trigger_rms_db =
                window_rms_db_interleaved(&out_pcm.samples, sr, channels as usize, 4.005, 4.190);
            assert!(
                pre_trigger_rms_db > -25.0,
                "interval [4.005..4.190s] must stay active audio, got {pre_trigger_rms_db:.1} dB"
            );
        }

        // Case B: +3.0 s forward snap with delta = +0.50 s (must not create ~2.95 s silence).
        {
            let samples = synthesize_loud_with_silences(sr, channels, 14.0, &[(7.00, 7.60)]);
            let src_wav = dir.path().join("src_pos_3s.wav");
            wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
                .expect("write src");
            let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
                dir.path(),
                "pos_3s_flac",
                &src_wav,
                &["-c:a", "flac"],
            );

            let map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: 4.0,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: 4.0,
                        master_end_s: 12.0,
                        donor_offset_s: 0.50,
                    },
                ],
                master_duration_s: 12.0,
                anchor_count: 24,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: 12.0,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
            };
            let mut cfg = test_splice_cfg();
            cfg.crossfade_ms = 10;
            cfg.snap_radius_s = 5.0;

            assert_multi_segment_pipe_matches_disk_bit_exact(
                "fwd_snap_pos_3s_s16le",
                &wav_s16,
                &mka,
                sr,
                channels,
                DubPcmFormat::S16Le,
                &map,
                &[],
                &cfg,
            );
            assert_multi_segment_pipe_matches_disk_bit_exact(
                "fwd_snap_pos_3s_f32le",
                &wav_f32,
                &mka,
                sr,
                channels,
                DubPcmFormat::F32Le,
                &map,
                &[],
                &cfg,
            );

            let out_dir = dir.path().join("verify_3s");
            std::fs::create_dir_all(&out_dir).unwrap();
            let mut cfg_wav = cfg.clone();
            cfg_wav.direct_encode = None;
            let synced = apply_to_dubs_multi_segment_pipe_with_pcm(
                &[DirectPipeDubTrack {
                    donor_index: 1,
                    source_path: mka,
                    stream_index: 0,
                    sample_rate: sr,
                    channels,
                    remove_source_after: false,
                }],
                &map,
                &[],
                &out_dir,
                &cfg_wav,
                DubPcmFormat::F32Le,
                None,
                false,
                Some(2),
                &NullReporter,
            )
            .expect("verify 3s pipe");
            let eff_cut = synced[0].effective_cuts_master_s[0];
            assert!(
                (6.90..=7.15).contains(&eff_cut),
                "expected forward snap around 7.00 s (+3.0 s), got {eff_cut:.4} s"
            );
            let out_pcm =
                crate::audio::wav::read_interleaved_f32(&synced[0].wav).expect("read out wav");
            let pre_trigger_rms_db =
                window_rms_db_interleaved(&out_pcm.samples, sr, channels as usize, 4.05, 6.85);
            assert!(
                pre_trigger_rms_db > -25.0,
                "interval [4.05..6.85s] must stay active audio, got {pre_trigger_rms_db:.1} dB"
            );
        }
    }

    /// Regression test for Bug #1: `delta < 0` (`gap_s > 0.0`) with a forward per-dub snap
    /// far past `orig_segments[0].master_end_s` and `smooth_gaps = false`, ensuring bit-exact
    /// parity between `render_multi_segment_from_windowed_pipe` and disk rendering.
    #[test]
    fn multi_segment_forward_snap_negative_delta_smooth_gaps_false_bit_exact() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping forward-snap negative-delta test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;
        // Loud continuous donor audio with a single deep silence pocket at donor [5.40..6.20s]:
        // for boundary 4.0s (off_a = 0.0, off_b = -0.60, mid_off = -0.30), master t_cut ~ 6.00s
        // (+2.0s forward!) places d_splice = 5.70s and d_next = 5.40s inside the silence pocket.
        let samples = synthesize_loud_with_silences(sr, channels, 13.0, &[(5.40, 6.20)]);
        let src_wav = dir.path().join("src_neg_fwd.wav");
        wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
            .expect("write src");
        let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
            dir.path(),
            "neg_fwd_flac",
            &src_wav,
            &["-c:a", "flac"],
        );

        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 4.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 4.0,
                    master_end_s: 12.0,
                    donor_offset_s: -0.60,
                },
            ],
            master_duration_s: 12.0,
            anchor_count: 24,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 12.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.crossfade_ms = 10;
        cfg.snap_radius_s = 3.0;

        assert_multi_segment_pipe_matches_disk_bit_exact(
            "fwd_snap_neg_delta_nosmooth_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &[],
            &cfg,
        );
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "fwd_snap_neg_delta_nosmooth_f32le",
            &wav_f32,
            &mka,
            sr,
            channels,
            DubPcmFormat::F32Le,
            &map,
            &[],
            &cfg,
        );

        let out_dir = dir.path().join("verify_neg_fwd");
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cfg_wav = cfg.clone();
        cfg_wav.direct_encode = None;
        let synced = apply_to_dubs_multi_segment_pipe_with_pcm(
            &[DirectPipeDubTrack {
                donor_index: 1,
                source_path: mka,
                stream_index: 0,
                sample_rate: sr,
                channels,
                remove_source_after: false,
            }],
            &map,
            &[],
            &out_dir,
            &cfg_wav,
            DubPcmFormat::F32Le,
            None,
            false,
            Some(2),
            &NullReporter,
        )
        .expect("verify neg fwd pipe");
        let eff_cut = synced[0].effective_cuts_master_s[0];
        assert!(
            eff_cut >= 5.5,
            "expected forward negative-delta snap >= 5.5 s, got {eff_cut:.4} s"
        );
        let out_pcm =
            crate::audio::wav::read_interleaved_f32(&synced[0].wav).expect("read out wav");
        let extended_seg0_rms_db =
            window_rms_db_interleaved(&out_pcm.samples, sr, channels as usize, 4.05, 5.10);
        assert!(
            extended_seg0_rms_db > -25.0,
            "extended seg #0 audio [4.05..5.10s] must stay active, got {extended_seg0_rms_db:.1} dB"
        );
    }

    /// Regression test for Bug #1 (short-segment cases):
    /// - Part A: `resolve_strategy_jit(1)` runs BEFORE `finalize_boundary_jit(0)` (so
    ///   `seg_frames[1]` is still `None`); `apply_finalized_boundary(0)` must invoke
    ///   `extend_provisional_seg_end_if_needed(1)` and initialize `seg_frames[1]` with
    ///   `m_end >= fade_trigger_m_frame(1)`, plus end-to-end 0-bit parity vs disk.
    /// - Part B: boundary 0 pushes `segments[1].master_start_s` past `orig_segments[1].master_end_s`
    ///   (provisionally collapsing `seg_frames[1] = None` in `apply_finalized_boundary(0)`),
    ///   and boundary 1 snaps forward so `extend_provisional_seg_end_if_needed(1)` must
    ///   materialize `seg_frames[1]` with 0-bit parity vs disk and zero artificial silence.
    #[test]
    fn multi_segment_short_segment_resolve_before_prev_finalize_bit_exact() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping short-segment forward-snap test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;

        // Part A: short seg #1 [4.00 .. 4.80s] (respecting `INTERIOR_SNAP_MIN_TIME_S = 0.5s`):
        // - Boundary 0 (off_a=0.0, off_b=+0.15) snaps forward to ~4.20s (donor silence [4.20..4.40s]).
        // - Boundary 1 (off_a=+0.15, off_b=+0.30) snaps forward to ~5.80s (donor silence [5.95..6.20s]).
        {
            let samples =
                synthesize_loud_with_silences(sr, channels, 12.0, &[(4.20, 4.40), (5.95, 6.20)]);
            let src_wav = dir.path().join("src_short_seg_a.wav");
            wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
                .expect("write src");
            let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
                dir.path(),
                "short_seg_a_flac",
                &src_wav,
                &["-c:a", "flac"],
            );

            let map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: 4.0,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: 4.0,
                        master_end_s: 4.80,
                        donor_offset_s: 0.15,
                    },
                    Segment {
                        master_start_s: 4.80,
                        master_end_s: 10.0,
                        donor_offset_s: 0.30,
                    },
                ],
                master_duration_s: 10.0,
                anchor_count: 25,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: 10.0,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
            };
            let mut cfg = test_splice_cfg();
            cfg.crossfade_ms = 10;
            cfg.snap_radius_s = 2.0;

            // Explicitly resolve boundary 1 BEFORE boundary 0 finalizes.
            {
                let xfade_s = crossfade_s(&cfg);
                let master_decisions =
                    master_snap_per_boundary(&map, &[], cfg.snap_radius_s as f64);
                let raw_pipe = DonorDubPipe::spawn(
                    &mka,
                    0,
                    sr,
                    channels,
                    DubPcmFormat::F32Le,
                    None,
                    Some(2),
                )
                .expect("spawn raw pipe");
                let mut main_pipe = WindowedDonorPipe::new(raw_pipe, RESEEK_DONOR_WINDOW_BYTES);
                let scout_pipe = LazyScoutPipe {
                    source_path: mka.clone(),
                    stream_index: 0,
                    sample_rate: sr,
                    channels,
                    pcm_format: DubPcmFormat::F32Le,
                    audio_filter: None,
                    fps_seek_spec: None,
                    decode_threads: Some(2),
                    cached_pts_offset: None,
                    pipe: None,
                };
                let mut state = MultiSegStreamState::new(
                    &map,
                    &[],
                    master_decisions,
                    None,
                    &cfg,
                    1,
                    xfade_s,
                    &mut main_pipe,
                    scout_pipe,
                )
                .expect("create MultiSegStreamState");

                assert!(state.seg_frames[1].is_none());
                state
                    .resolve_strategy_jit(1)
                    .expect("resolve boundary 1 before boundary 0 finalizes");
                assert!(
                    state.strategies[1].is_some(),
                    "boundary 1 strategy must be resolved"
                );
                assert!(
                    state.seg_frames[1].is_none(),
                    "seg_frames[1] must remain None until boundary 0 finalizes its m_start"
                );

                state
                    .finalize_boundary_jit(0, 0)
                    .expect("finalize boundary 0");
                let trig1 = state
                    .fade_trigger_m_frame(1)
                    .expect("boundary 1 fade trigger");
                let sf1 = state
                    .seg_frames[1]
                    .expect("seg_frames[1] must be constructed with extended provisional m_end");
                assert!(
                    sf1.m_end >= trig1,
                    "provisional seg_frames[1].m_end ({}) must reach fade_trigger_m_frame(1) ({trig1})",
                    sf1.m_end
                );
                assert_eq!(
                    sf1.seg_len,
                    (sf1.m_end - sf1.m_start) as usize,
                    "seg_len must match extended provisional span"
                );
                assert!(
                    (state.orig_segments[1].master_end_s - 4.80).abs() < 1e-6,
                    "orig_segments must remain unmodified"
                );
                state.scout_pipe.close();
                let _ = main_pipe.close(true);
            }

            assert_multi_segment_pipe_matches_disk_bit_exact(
                "short_seg_a_fwd_snap_s16le",
                &wav_s16,
                &mka,
                sr,
                channels,
                DubPcmFormat::S16Le,
                &map,
                &[],
                &cfg,
            );
            assert_multi_segment_pipe_matches_disk_bit_exact(
                "short_seg_a_fwd_snap_f32le",
                &wav_f32,
                &mka,
                sr,
                channels,
                DubPcmFormat::F32Le,
                &map,
                &[],
                &cfg,
            );

            let out_dir = dir.path().join("verify_short_seg_a");
            std::fs::create_dir_all(&out_dir).unwrap();
            let mut cfg_wav = cfg.clone();
            cfg_wav.direct_encode = None;
            let synced = apply_to_dubs_multi_segment_pipe_with_pcm(
                &[DirectPipeDubTrack {
                    donor_index: 1,
                    source_path: mka,
                    stream_index: 0,
                    sample_rate: sr,
                    channels,
                    remove_source_after: false,
                }],
                &map,
                &[],
                &out_dir,
                &cfg_wav,
                DubPcmFormat::F32Le,
                None,
                false,
                Some(2),
                &NullReporter,
            )
            .expect("verify short seg A pipe");
            assert!(
                synced[0].effective_cuts_master_s[0] >= 4.18,
                "boundary 0 should snap forward near 4.20 s, got {:.4} s",
                synced[0].effective_cuts_master_s[0]
            );
            assert!(
                synced[0].effective_cuts_master_s[1] >= 5.75,
                "boundary 1 should snap forward near 5.80 s, got {:.4} s",
                synced[0].effective_cuts_master_s[1]
            );
            let out_pcm =
                crate::audio::wav::read_interleaved_f32(&synced[0].wav).expect("read out wav");
            let seg1_rms_db =
                window_rms_db_interleaved(&out_pcm.samples, sr, channels as usize, 4.30, 5.70);
            assert!(
                seg1_rms_db > -25.0,
                "short seg #1 [4.30..5.70s] must contain active audio, got {seg1_rms_db:.1} dB"
            );
        }

        // Part B: provisionally collapsed short seg #1 [4.00 .. 4.55s]:
        // - Boundary 0 (delta=-1.20s, master silence [3.3..4.7s]) sets seg #1 master_start_s = 4.60s
        //   (> orig_segments[1].master_end_s = 4.55s), leaving `seg_frames[1] == None` after
        //   `apply_finalized_boundary(0)`.
        // - Boundary 1 (delta=+0.20s, off_a=-1.20, off_b=-1.00) snaps forward to ~5.40s
        //   (donor silence [4.20..4.45s]), so `extend_provisional_seg_end_if_needed(1)` must
        //   materialize `seg_frames[1]` across [4.60 .. ~5.35s] with 0-bit parity vs disk.
        {
            let samples = synthesize_loud_with_silences(sr, channels, 12.0, &[(4.20, 4.45)]);
            let src_wav = dir.path().join("src_short_seg_b.wav");
            wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
                .expect("write src");
            let (mka, wav_s16, wav_f32) = mux_wav_to_mka_and_extract_both_formats(
                dir.path(),
                "short_seg_b_flac",
                &src_wav,
                &["-c:a", "flac"],
            );

            let map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: 4.0,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: 4.0,
                        master_end_s: 4.55,
                        donor_offset_s: -1.20,
                    },
                    Segment {
                        master_start_s: 4.55,
                        master_end_s: 11.0,
                        donor_offset_s: -1.00,
                    },
                ],
                master_duration_s: 11.0,
                anchor_count: 25,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: 11.0,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
            };
            let master_silences = vec![SilenceInterval {
                start_s: 3.3,
                end_s: 4.7,
            }];
            let mut cfg = test_splice_cfg();
            cfg.smooth_gaps = false;
            cfg.crossfade_ms = 10;
            cfg.snap_radius_s = 2.0;

            assert_multi_segment_pipe_matches_disk_bit_exact(
                "short_seg_b_collapsed_fwd_snap_s16le",
                &wav_s16,
                &mka,
                sr,
                channels,
                DubPcmFormat::S16Le,
                &map,
                &master_silences,
                &cfg,
            );
            assert_multi_segment_pipe_matches_disk_bit_exact(
                "short_seg_b_collapsed_fwd_snap_f32le",
                &wav_f32,
                &mka,
                sr,
                channels,
                DubPcmFormat::F32Le,
                &map,
                &master_silences,
                &cfg,
            );

            let out_dir = dir.path().join("verify_short_seg_b");
            std::fs::create_dir_all(&out_dir).unwrap();
            let mut cfg_wav = cfg.clone();
            cfg_wav.direct_encode = None;
            let synced = apply_to_dubs_multi_segment_pipe_with_pcm(
                &[DirectPipeDubTrack {
                    donor_index: 1,
                    source_path: mka,
                    stream_index: 0,
                    sample_rate: sr,
                    channels,
                    remove_source_after: false,
                }],
                &map,
                &master_silences,
                &out_dir,
                &cfg_wav,
                DubPcmFormat::F32Le,
                None,
                false,
                Some(2),
                &NullReporter,
            )
            .expect("verify short seg B pipe");
            assert!(
                synced[0].effective_cuts_master_s[1] >= 5.35,
                "boundary 1 should snap forward near 5.40 s, got {:.4} s",
                synced[0].effective_cuts_master_s[1]
            );
            let out_pcm =
                crate::audio::wav::read_interleaved_f32(&synced[0].wav).expect("read out wav");
            let seg1_rms_db =
                window_rms_db_interleaved(&out_pcm.samples, sr, channels as usize, 4.65, 5.30);
            assert!(
                seg1_rms_db > -25.0,
                "resurrected short seg #1 [4.65..5.30s] must contain active audio, got {seg1_rms_db:.1} dB"
            );
        }
    }

    /// Passo 4 test (a): 5.1 `s16le` @ 48 kHz (`576 KB/s`) typical boundary search
    /// window (~6–8 s, ~3.5–4.5 MiB — previously > `1.25–1.5 MiB` so `fits_in_main`
    /// almost always failed) must now satisfy `fits_in_main == true` directly in
    /// `main_pipe` WITHOUT ever spawning `LazyScoutPipe`, while maintaining 0-bit
    /// parity against disk rendering and keeping RAM <= 7.14 MiB (13.0 s).
    #[test]
    fn fits_in_main_51_s16le_typical_boundary_never_spawns_scout_pipe() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping 5.1 fits_in_main test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 6u16; // 5.1 s16le = 576 KB/s

        // 15 s 5.1 donor with a silence pocket at donor [7.2 .. 7.7 s].
        let samples = synthesize_loud_with_silences(sr, channels, 15.0, &[(7.20, 7.70)]);
        let src_wav = dir.path().join("src_51_fits_main.wav");
        wav::write_interleaved_f32(&src_wav, &samples, &float_spec(channels, sr))
            .expect("write 5.1 wav");
        let (mka, wav_s16, _) = mux_wav_to_mka_and_extract_both_formats(
            dir.path(),
            "fits_main_51_ac3",
            &src_wav,
            &["-c:a", "ac3", "-b:a", "384k"],
        );

        // Positive-delta cut at master t = 7.0 s (`delta = +1.5 s`, `snap_radius_s = 3.0 s`).
        // Total search span in donor time: `2 * 3.0 + 1.5 + margin ≈ 8.0 s` (~4.4 MiB in 5.1 s16le).
        // Previously exceeded 1.5 MiB (`RESEEK_DONOR_WINDOW_BYTES`) and spawned `LazyScoutPipe`;
        // now fits comfortably inside the 7.14 MiB (13.0 s) 5.1 s16le main_pipe ceiling!
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 7.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 7.0,
                    master_end_s: 12.0,
                    donor_offset_s: 1.5,
                },
            ],
            master_duration_s: 12.0,
            anchor_count: 30,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 12.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 3.0;
        cfg.crossfade_ms = 20;

        let plan = assess_multi_segment_streaming(
            &map,
            &[],
            sr,
            channels,
            DubPcmFormat::S16Le,
            &cfg,
        );
        assert!(plan.can_stream);
        assert!(
            !plan.uses_lazy_scout,
            "typical ~8s boundary in 5.1 s16le must NOT require LazyScoutPipe: {plan:?}"
        );
        assert!(
            plan.window_bytes > 3 * 1024 * 1024 && plan.window_bytes <= 7_488_000,
            "5.1 s16le window ({} B) should cover ~8s search span within 7.14 MiB cap",
            plan.window_bytes
        );

        // Verify at runtime via `MultiSegStreamState` that `resolve_strategy_jit(0)` runs
        // directly on `main_pipe` (`fits_in_main == true`) without ever spawning `scout_pipe`!
        let xfade_s = crossfade_s(&cfg);
        let master_decisions = master_snap_per_boundary(&map, &[], cfg.snap_radius_s as f64);
        let raw_pipe = DonorDubPipe::spawn(&mka, 0, sr, channels, DubPcmFormat::S16Le, None, Some(2))
            .expect("spawn 5.1 main pipe");
        let mut main_pipe = WindowedDonorPipe::new(raw_pipe, plan.window_bytes);
        let scout_pipe = LazyScoutPipe {
            source_path: mka.clone(),
            stream_index: 0,
            sample_rate: sr,
            channels,
            pcm_format: DubPcmFormat::S16Le,
            audio_filter: None,
            fps_seek_spec: None,
            decode_threads: Some(2),
            cached_pts_offset: None,
            pipe: None,
        };
        let mut state = MultiSegStreamState::new(
            &map,
            &[],
            master_decisions,
            None,
            &cfg,
            1,
            xfade_s,
            &mut main_pipe,
            scout_pipe,
        )
        .expect("create state");
        let trig_m = state.strategy_trigger_m_frame(0).max(0);
        // Advance main_pipe retention floor to trigger point just like the render loop does.
        state.main_pipe.set_min_retain_frame(trig_m as u64);
        state
            .resolve_strategy_jit(0)
            .expect("resolve boundary 0 in main_pipe");
        assert!(state.strategies[0].is_some());
        assert!(
            !state.scout_pipe.is_spawned(),
            "fits_in_main == true must resolve 5.1 s16le boundary WITHOUT spawning LazyScoutPipe"
        );
        state.scout_pipe.close();
        let _ = main_pipe.close(true);

        // Also confirm 0-bit parity against disk reference for the full 5.1 s16le render.
        assert_multi_segment_pipe_matches_disk_bit_exact(
            "fits_in_main_51_s16le",
            &wav_s16,
            &mka,
            sr,
            channels,
            DubPcmFormat::S16Le,
            &map,
            &[],
            &cfg,
        );
    }

    /// Passo 4 test (c): Multi-segment episode with FPS stretch (`25.0 -> 23.976`,
    /// `audio_filter.is_some()`) where `fits_in_main == false` forces `LazyScoutPipe`
    /// to activate on both a positive-delta boundary and a negative-delta boundary
    /// (plus retroactive reseek):
    /// - `LazyScoutPipe` opens and re-seeks directly via `-ss` (NEVER `t = 0`);
    /// - Chosen boundary strategies/cuts and final rendered audio match the `t = 0`
    ///   disk FPS-stretched reference bit-for-bit (`max_s16_diff == 0`, zero clicks).
    #[test]
    fn multi_segment_fps_stretch_scout_fast_seek_parity_and_retroactive_no_t0() {
        if !has_ffmpeg_for_tests() {
            eprintln!("skipping FPS stretch scout parity test: ffmpeg not in PATH");
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let channels = 2u16;

        // 28 s original donor with clear silence pockets at original [11.5..12.1 s] and [17.0..17.6 s].
        // After PAL 25 -> Film 23.976 stretch (`ratio ≈ 1.04271`), these land near
        // stretched [11.99..12.62 s] and [17.73..18.35 s] (~29.2 s total stretched).
        let donor_orig = synthesize_loud_with_silences(
            sr,
            channels,
            28.0,
            &[(11.50, 12.10), (17.00, 17.60)],
        );
        let src_wav = dir.path().join("src_fps_scout.wav");
        wav::write_interleaved_f32(&src_wav, &donor_orig, &float_spec(channels, sr))
            .expect("write src wav");
        let mka = dir.path().join("donor_fps_scout.mka");
        let st = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
            ])
            .arg(&src_wav)
            .args(["-c:a", "ac3", "-b:a", "192k", "-f", "matroska"])
            .arg(&mka)
            .status()
            .expect("encode ac3 mka");
        assert!(st.success());

        let ratio = 25.0 / (24_000.0 / 1_001.0);
        let method = crate::ffmpeg::select_fps_adjust_method(ratio, false);
        let af = crate::ffmpeg::build_fps_audio_filter(sr, ratio, method, None);
        let fps_seek_spec = ScoutFpsSeekSpec::from_fps_ratio(sr, ratio, false);

        // Extract exact `t = 0` FPS-stretched s16le WAV as ground-truth reference.
        let ref_s16_wav = dir.path().join("ref_fps_stretched_s16.wav");
        let st2 = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
            ])
            .arg(&mka)
            .args(["-af", &af, "-acodec", "pcm_s16le", "-f", "wav"])
            .arg(&ref_s16_wav)
            .status()
            .expect("extract stretched ref wav");
        assert!(st2.success());

        // 3-segment map with:
        // - Boundary 0 at m = 12.2 s: positive delta (+2.0 s) snapping into stretched [11.99..12.62 s]
        // - Boundary 1 at m = 16.0 s: negative delta (-0.6 s) snapping into stretched [17.73..18.35 s]
        //   (at m = 16.0: donor_a = 18.0, donor_b = 17.4 — falls inside/near silence pocket!)
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 12.2,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 12.2,
                    master_end_s: 16.0,
                    donor_offset_s: 2.0,
                },
                Segment {
                    master_start_s: 16.0,
                    master_end_s: 21.0,
                    donor_offset_s: 1.4,
                },
            ],
            master_duration_s: 21.0,
            anchor_count: 40,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 21.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };

        let mut cfg = test_splice_cfg();
        cfg.snap_radius_s = 2.0;
        cfg.crossfade_ms = 20;
        let xfade_s = crossfade_s(&cfg);
        let master_decisions = master_snap_per_boundary(&map, &[], cfg.snap_radius_s as f64);

        // 1. Reference disk pipeline on exact `t = 0` stretched WAV.
        let disk_dir = dir.path().join("disk");
        let pipe_dir = dir.path().join("pipe");
        std::fs::create_dir_all(&disk_dir).unwrap();
        std::fs::create_dir_all(&pipe_dir).unwrap();
        let mut disk_reader = WavStreamReader::open(&ref_s16_wav).expect("open ref wav");
        let mut disk_segments = build_segments(&map);
        let dub_ranges = collect_dub_silence_ranges(
            &map,
            &disk_segments,
            &master_decisions,
            cfg.snap_radius_s as f64,
            cfg.silence_min_ms as f64 / 1000.0,
        );
        let dub_silences = vad::detect_silence_in_ranges(
            &mut disk_reader,
            &dub_ranges,
            cfg.silence_db,
            cfg.silence_min_ms as f32 / 1000.0,
        )
        .expect("disk vad");
        let disk_strategies = classify_strategies_for_dub(
            &map,
            &disk_segments,
            &master_decisions,
            &[],
            &dub_silences,
            &mut disk_reader,
            None,
            &cfg,
            1,
        )
        .expect("disk classify");
        let disk_cuts: Vec<f64> = disk_strategies
            .iter()
            .enumerate()
            .map(|(i, s)| match *s {
                SpliceStrategy::InMasterSilence { snap_master_s, .. }
                | SpliceStrategy::InDubSilence { snap_master_s, .. } => snap_master_s,
                SpliceStrategy::AtBoundary { .. } => disk_segments[i].master_end_s,
            })
            .collect();
        let disk_fades = compute_boundary_fades(
            &disk_segments,
            &disk_strategies,
            &mut disk_reader,
            xfade_s,
            &cfg,
        )
        .expect("disk fades");
        apply_segment_geometry_with_fades(&mut disk_segments, &disk_strategies, &disk_fades, xfade_s);
        let (disk_sink, disk_s16) = CapturingS16Sink::new(channels as usize);
        render_and_fill_streaming_to_sink_with_fades(
            &mut disk_reader,
            disk_sink,
            &disk_segments,
            &disk_fades,
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            xfade_s,
            &cfg,
            &disk_dir,
            1,
        )
        .expect("disk render");

        // 2. Streaming render with small `main_pipe` (`MIN_DONOR_WINDOW_BYTES` = 256 KiB = 1.37s)
        //    so `fits_in_main == false` FORCES `LazyScoutPipe` FPS fast-seek on BOTH boundaries!
        let raw_pipe = DonorDubPipe::spawn(
            &mka,
            0,
            sr,
            channels,
            DubPcmFormat::S16Le,
            Some(&af),
            Some(2),
        )
        .expect("spawn fps main pipe");
        let mut main_pipe = WindowedDonorPipe::new(raw_pipe, MIN_DONOR_WINDOW_BYTES);
        let scout_pipe = LazyScoutPipe {
            source_path: mka.clone(),
            stream_index: 0,
            sample_rate: sr,
            channels,
            pcm_format: DubPcmFormat::S16Le,
            audio_filter: Some(af.clone()),
            fps_seek_spec: Some(fps_seek_spec),
            decode_threads: Some(2),
            cached_pts_offset: None,
            pipe: None,
        };
        let (pipe_sink, pipe_s16) = CapturingS16Sink::new(channels as usize);
        let (pipe_cuts, _, _) = render_multi_segment_from_windowed_pipe(
            &mut main_pipe,
            scout_pipe,
            pipe_sink,
            &map,
            &[],
            master_decisions.clone(),
            None,
            xfade_s,
            &cfg,
            &pipe_dir,
            1,
        )
        .expect("pipe fps render");
        let allow_early = !main_pipe.hit_eof();
        main_pipe.close(allow_early).expect("close main pipe");

        // Verify boundary decisions match disk reference identically!
        assert_eq!(pipe_cuts.len(), disk_cuts.len());
        for (i, (&p, &d)) in pipe_cuts.iter().zip(disk_cuts.iter()).enumerate() {
            assert!(
                (p - d).abs() < 1e-6,
                "FPS scout boundary {i} cut mismatch: pipe={p:.6}s vs disk={d:.6}s"
            );
        }

        // Verify sample-exact rendered output (0 clicks, 0 drift, max_s16_diff == 0)!
        let d_s16 = disk_s16.lock().unwrap();
        let p_s16 = pipe_s16.lock().unwrap();
        assert_eq!(p_s16.len(), d_s16.len());
        let max_s16_diff = p_s16
            .iter()
            .zip(d_s16.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_s16_diff, 0,
            "rendered audio with FPS LazyScoutPipe fast-seek must remain bit-exact against disk"
        );

        // 3. Verify `LazyScoutPipe` directly: initial open at t = 18s uses `-ss` (not t = 0)
        //    and retroactive acquire_at(11s) ALSO uses `-ss` (NEVER rewinds to t = 0)!
        let mut scout_check = LazyScoutPipe {
            source_path: mka,
            stream_index: 0,
            sample_rate: sr,
            channels,
            pcm_format: DubPcmFormat::S16Le,
            audio_filter: Some(af),
            fps_seek_spec: Some(fps_seek_spec),
            decode_threads: Some(2),
            cached_pts_offset: None,
            pipe: None,
        };
        let f18 = (18.0 * sr as f64).round() as u64;
        let f11 = (11.0 * sr as f64).round() as u64;
        {
            let p = scout_check.acquire_at(f18).expect("acquire @18s");
            assert!(
                p.last_input_seek_ms().unwrap_or(0) > 12_000,
                "initial FPS scout open @18s must seek directly via -ss, got {:?}",
                p.last_input_seek_ms()
            );
            assert_eq!(p.reseek_count(), 0);
        }
        {
            let p = scout_check.acquire_at(f11).expect("retroactive acquire @11s");
            assert_eq!(p.reseek_count(), 1);
            assert!(
                p.last_input_seek_ms().unwrap_or(0) > 5_000,
                "retroactive FPS scout seek @11s must NOT return to t = 0, got {:?}",
                p.last_input_seek_ms()
            );
        }
        scout_check.close();
    }
}
