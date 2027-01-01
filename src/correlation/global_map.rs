//! Two-stage Global Non-Linear Scene Mapper, Reordered Scene Rescue, and
//! Same-Offset Bridge Healing (`[5/7]`).
//!
//! Activated exclusively when `--reordered-scenes` is enabled (standalone or
//! combined with `--fill-extended-scenes`):
//! - **Fast-Path**: when `>= 90%` of non-silent sliding windows match within
//!   `--max-drift-s`, preserves linear segments and runs global search only on
//!   orphan (`low-conf` / `outlier` / uncovered edge) spans.
//! - **Full Global Scan**: when `> 10%` of non-silent windows fail (e.g. initial
//!   or cumulative offset exceeds `--max-drift-s`), maps the full Master timeline
//!   against the entire Donor duration (`0 .. donor_dur`).
//!
//! ### Stage A (Global Spectral Candidates, `< 16 MiB` RAM)
//! Extracts 8 log-spaced vocal sub-band envelopes (`150..1800 Hz`, `20 ms` / `50 Hz`
//! hop, normalized by `~2.0 s` local sliding mean) from the in-memory mono anchor
//! buffers and evaluates multi-band normalized cross-correlation (NCC) across the
//! entire Donor duration via block-segmented overlap-save FFT (`B = 4096`).
//!
//! ### Stage B (Full-Rate GCC-PHAT Confirmation & Sub-Window Refinement)
//! Validates Stage-A candidates at the original anchor sample rate with local
//! `PhatEngine` (`±0.6 s` search) over `4.0 s` sub-windows at `2.0 s` hop,
//! requiring either neighbor coherence or `>= 3` agreeing `4.0 s` sub-windows
//! within `<= 0.20 s` for isolated/reordered blocks (blocking music/credits
//! false positives and yielding sub-ms lag accuracy).

use super::gcc_phat::{PhatEngine, PhatWorkspace};
use crate::audio::AnchorSample;
use super::offset_map::{
    AnchorDiagnostics, BuildError, OffsetMap, RejectedAnchorDiag, RejectedBreakdown,
    RejectedReason, ReorderedSceneDiag, Segment,
};
use super::sliding::AnchorPoint;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;
use std::sync::Arc;

/// Feature hop rate for Stage-A spectral envelopes (`20 ms` hop = `50 Hz`).
const FEAT_HOP_S: f32 = 0.020;
/// STFT frame duration for Stage-A spectral envelopes (`40 ms`).
const FEAT_WIN_S: f32 = 0.040;
/// Number of log-spaced vocal sub-bands in `150..1800 Hz`.
const NUM_BANDS: usize = 8;
/// Local mean normalization half-window in feature frames (`±50` frames = `2.02 s`).
const LOCAL_MEAN_HALF: usize = 50;
/// Stage-A query window length in seconds (`8.5 s`, within `8.0..10.0 s`).
const QUERY_WIN_S: f32 = 8.5;
/// Stage-A query hop in seconds (`2.5 s`, within `2.5..4.0 s`).
const QUERY_HOP_S: f32 = 2.5;
/// Block-segmented overlap-save FFT size (power of 2, `4096` frames ≈ `81.9 s`).
const BLOCK_FFT_LEN: usize = 4096;
/// Minimum Master query RMS (dBFS) to attempt global matching.
const QUERY_SILENCE_FLOOR_DB: f32 = -52.0;
/// Minimum spacing between distinct Stage-A candidate peaks (seconds).
const PEAK_MIN_SEPARATION_S: f32 = 8.0;
/// Number of top Stage-A candidate peaks evaluated in Stage B per query window.
const TOP_K_CANDIDATES: usize = 4;
/// Stage-B local GCC-PHAT search radius around each Stage-A candidate (`±0.6 s`).
const STAGE_B_SEARCH_RADIUS_S: f32 = 0.6;
/// Stage-B sub-window duration (`4.0 s`) and hop (`2.0 s`).
const SUBWIN_DUR_S: f32 = 4.0;
const SUBWIN_HOP_S: f32 = 2.0;
/// Maximum offset spread among agreeing sub-windows / clustered windows (`0.20 s`).
const SUBWIN_AGREE_TOL_S: f32 = 0.20;
/// Maximum offset difference for Same-Offset Bridge Healing (`0.50 s`).
const BRIDGE_MAX_OFFSET_DIFF_S: f32 = 0.50;
/// Maximum offset difference to collapse two bridged segments into one (`0.18 s`).
/// Differences in `(0.18 s, 0.50 s]` close the Master gap in Portuguese with a direct
/// cut while preserving each segment's exact offset (avoiding lip-sync drift).
const BRIDGE_MERGE_OFFSET_DIFF_S: f32 = 0.18;
/// Maximum gap duration for Same-Offset Bridge Healing (`90.0 s`).
const BRIDGE_MAX_GAP_S: f32 = 90.0;
/// Short same-offset gaps (`< 2.5 s`) are unconditionally bridged in Portuguese.
const BRIDGE_UNCONDITIONAL_GAP_S: f32 = 2.5;
/// Minimum sustained divergent active speech duration (`2.5 s`) required to reject a bridge.
const BRIDGE_DIVERGENT_MIN_S: f32 = 2.5;
/// Local neighborhood gap rescue parameters (`±25 s` primary, expanding to `±60 s`
/// for short/medium gaps `< 15 s` when the primary band finds no GCC-PHAT lock).
const LOCAL_RESCUE_RADIUS_S: f32 = 25.0;
const LOCAL_RESCUE_EXTENDED_RADIUS_S: f32 = 60.0;
const LOCAL_RESCUE_EXTENDED_MAX_GAP_S: f32 = 15.0;
const LOCAL_RESCUE_WIN_S: f32 = 2.0;
const LOCAL_RESCUE_MIN_GAP_S: f32 = 2.0;
const LOCAL_RESCUE_TARGET_SR: u32 = 4_000;
/// Minimum duration (s) and coherent GCC-PHAT sub-window count required before
/// `rescue_local_neighborhood_gaps` may emit a non-monotonic (reordered) scene.
const LOCAL_RESCUE_REORDERED_MIN_DUR_S: f32 = 6.0;
const LOCAL_RESCUE_REORDERED_MIN_SUBWINS: usize = 3;
const LOCAL_RESCUE_REORDERED_AGREE_TOL_S: f32 = 0.18;
/// Tolerance (s) for strict Donor monotonicity in local gap rescue.
const LOCAL_RESCUE_MONO_TOL_S: f32 = 0.35;
/// Pure Master insertion threshold: when flanking Donor timestamps advance by
/// `<= 1.5 s` (`d_next - d_prev <= 1.5 s`), the gap is a pure Master-only insertion
/// and must remain one unified `extra` block without sub-shot searching.
const PURE_INSERTION_MAX_DONOR_GAP_S: f32 = 1.5;
/// Hybrid monotonic gap parameters (`ΔD > 1.5 s`, `ΔM > 4.0 s`): restricted local
/// search over `[d_prev - 2.0 .. d_next + 2.0]` with `3.5 s` fine sub-windows (`1.0 s` hop).
const HYBRID_GAP_MIN_MASTER_S: f32 = 4.0;
const HYBRID_GAP_MAX_MASTER_S: f32 = 65.0;
const HYBRID_GAP_MAX_OFFSET_SPAN_S: f32 = 35.0;
const HYBRID_GAP_WIN_S: f32 = 3.5;
const HYBRID_GAP_HOP_S: f32 = 1.0;
const HYBRID_GAP_DONOR_MARGIN_S: f32 = 2.0;
/// Short positive-delta dead-gap rescue (`1.5..4.0 s` gap inside `> 2.0 s` unused Donor).
const SHORT_POS_GAP_MIN_S: f32 = 1.5;
const SHORT_POS_GAP_WIN_S: f32 = 1.5;
const SHORT_POS_GAP_HOP_S: f32 = 0.5;
/// Minimum matched block duration (`8.0 s`) after clustering.
const MIN_BLOCK_DUR_S: f32 = 7.5;
/// Threshold for Hybrid Fast-Path vs Full Global Scan (`90%` non-silent match rate).
pub const HYBRID_FAST_PATH_MATCH_RATE: f32 = 0.90;

/// Configuration for the hybrid global non-linear mapper.
#[derive(Debug, Clone, Copy)]
pub struct GlobalMapConfig {
    pub sample_rate: u32,
    pub frame_rate: f32,
    pub correlation_window_s: f32,
    pub max_drift_s: f32,
    pub max_segment_jump_s: f32,
    pub min_confidence: f32,
    pub silence_db: f32,
    pub speech_db: f32,
    pub donor_scale_ratio: f64,
    pub allow_extended_scenes: bool,
}

/// Output of the hybrid global mapping stage.
#[derive(Debug)]
pub struct GlobalMapOutcome {
    pub map: OffsetMap,
    pub used_full_global_scan: bool,
    pub orphan_blocks_rescued: usize,
    pub bridges_healed: usize,
    pub sliding_match_rate: f32,
}

/// Compact 8-band vocal log-spectral envelope representation (`50 Hz`).
struct SpectralEnvelope {
    bands: [Vec<f32>; NUM_BANDS],
    frame_rms_db: Vec<f32>,
    n_frames: usize,
    feat_sr: f32,
}

/// Precomputed overlap-save donor FFT blocks + precomputed `1 / sqrt(E_d)` per valid window.
struct DonorSearchIndex {
    block_specs: Vec<[Vec<Complex<f32>>; NUM_BANDS]>,
    inv_sqrt_ed: Vec<f64>,
    n_donor_frames: usize,
    step: usize,
    q_frames: usize,
    feat_sr: f32,
}

#[derive(Debug, Clone, Copy)]
struct StageACandidate {
    offset_s: f32,
    ncc: f32,
}

#[derive(Debug, Clone, Copy)]
struct StageBMatch {
    master_start_s: f32,
    master_end_s: f32,
    offset_s: f32,
    confidence: f32,
    subwin_hits: usize,
    ncc: f32,
}

#[derive(Debug, Clone)]
struct CandidateCluster {
    master_start_s: f32,
    master_end_s: f32,
    offset_s: f32,
    weight_sum: f32,
    window_count: usize,
    max_confidence: f32,
    subwin_confirmed: usize,
}

/// Compute the fraction of non-silent sliding windows that matched with
/// confidence `>= min_confidence`.
pub fn sliding_non_silent_match_rate(
    raw: &[AnchorPoint],
    silent_flags: &[bool],
    min_confidence: f32,
) -> (f32, usize, usize) {
    let mut non_silent = 0usize;
    let mut matched = 0usize;
    for (idx, a) in raw.iter().enumerate() {
        let is_silent = silent_flags.get(idx).copied().unwrap_or(false);
        if is_silent {
            continue;
        }
        non_silent += 1;
        if a.confidence >= min_confidence {
            matched += 1;
        }
    }
    if non_silent == 0 {
        return (0.0, 0, 0);
    }
    (matched as f32 / non_silent as f32, matched, non_silent)
}

/// Build an [`OffsetMap`] using the hybrid non-linear global strategy:
/// 1. Check whether the standard sliding correlation (`raw`) already achieved
///    `>= 90%` match rate across non-silent windows and produced a valid map.
/// 2. **Fast-Path** (`>= 90%`): keep the linear map and run global 2-stage search
///    only on orphan spans (`low-conf` / `outlier` / uncovered edges >= 8 s),
///    splicing rescued blocks cleanly into the timeline.
/// 3. **Full Global Scan** (`< 90%` or `NoUsableAnchors`): map the entire Master
///    timeline against `0 .. donor_dur` via Stage A + Stage B, then apply
///    Same-Offset Bridge Healing and weighted-LIS reordered-scene detection.
pub fn build_hybrid_non_linear_map<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    raw_sliding: &[AnchorPoint],
    silent_flags: &[bool],
    cfg: GlobalMapConfig,
) -> std::result::Result<GlobalMapOutcome, BuildError> {
    let master_dur_s = master.len() as f32 / cfg.sample_rate as f32;
    let (match_rate, matched_cnt, non_silent_cnt) =
        sliding_non_silent_match_rate(raw_sliding, silent_flags, cfg.min_confidence);

    // Try standard linear build first so Fast-Path can preserve exact linear segments.
    // Pass `monotonic_mode = false` so the monotonic multi-segment round-trip excursion
    // guard stays strictly scoped to non-reordered modes.
    let linear_attempt = OffsetMap::build_with_mode(
        raw_sliding,
        silent_flags,
        cfg.frame_rate,
        master_dur_s,
        cfg.correlation_window_s,
        cfg.min_confidence,
        cfg.max_segment_jump_s,
        cfg.allow_extended_scenes,
        false,
    );

    // Check effective coverage of linear map (accounting for outlier rejection too).
    let linear_effective_rate = match &linear_attempt {
        Ok(map) if non_silent_cnt > 0 => {
            (map.anchor_count as f32 / non_silent_cnt as f32).min(match_rate)
        }
        _ => 0.0,
    };

    if linear_effective_rate >= HYBRID_FAST_PATH_MATCH_RATE {
        if let Ok(mut map) = linear_attempt {
            let orphan_spans = find_orphan_master_spans(
                &map,
                raw_sliding,
                silent_flags,
                cfg.correlation_window_s,
                master_dur_s,
            );
            if orphan_spans.is_empty() {
                tracing::info!(
                    sliding_match_pct = format!("{:.1}%", linear_effective_rate * 100.0),
                    matched = matched_cnt,
                    non_silent = non_silent_cnt,
                    "global non-linear fast-path: >= 90% matched and zero orphan spans — keeping linear map"
                );
                return Ok(GlobalMapOutcome {
                    map,
                    used_full_global_scan: false,
                    orphan_blocks_rescued: 0,
                    bridges_healed: 0,
                    sliding_match_rate: linear_effective_rate,
                });
            }

            tracing::info!(
                sliding_match_pct = format!("{:.1}%", linear_effective_rate * 100.0),
                orphan_spans = orphan_spans.len(),
                "global non-linear fast-path: scanning orphan spans globally"
            );

            let rescued_clusters = run_two_stage_global_search(
                master,
                donor,
                &orphan_spans,
                cfg,
            );

            if rescued_clusters.is_empty() {
                return Ok(GlobalMapOutcome {
                    map,
                    used_full_global_scan: false,
                    orphan_blocks_rescued: 0,
                    bridges_healed: 0,
                    sliding_match_rate: linear_effective_rate,
                });
            }

            let (spliced_segments, orphan_rescued) =
                splice_rescued_clusters_into_linear(&map.segments, &rescued_clusters, master_dur_s);
            if orphan_rescued == 0 {
                return Ok(GlobalMapOutcome {
                    map,
                    used_full_global_scan: false,
                    orphan_blocks_rescued: 0,
                    bridges_healed: 0,
                    sliding_match_rate: linear_effective_rate,
                });
            }

            let (filtered_spliced, _) =
                filter_spurious_distant_reordered_segments(&spliced_segments, master, donor, cfg);
            let (deduped_spliced, _) = deduplicate_and_prune_reordered_segments(
                &filtered_spliced,
                master,
                donor,
                cfg.sample_rate,
                cfg.donor_scale_ratio,
                master_dur_s,
            );
            let (rescued_gap_segs, local_rescued) =
                rescue_local_neighborhood_gaps(&deduped_spliced, master, donor, cfg);
            let (healed_segments, bridges_healed) = heal_same_offset_bridges(
                &rescued_gap_segs,
                master,
                donor,
                cfg.sample_rate,
                cfg.donor_scale_ratio,
                cfg.silence_db,
                cfg.speech_db,
            );
            let (healed_segments, _) = if local_rescued > 0 || bridges_healed > 0 {
                deduplicate_and_prune_reordered_segments(
                    &healed_segments,
                    master,
                    donor,
                    cfg.sample_rate,
                    cfg.donor_scale_ratio,
                    master_dur_s,
                )
            } else {
                (healed_segments, ReorderedCleanupStats::default())
            };
            let reordered = detect_reordered_scenes(&healed_segments, cfg.donor_scale_ratio);
            map.segments = healed_segments;
            map.boundary_guards.clear();
            map.diagnostics.non_linear_active_intervals = true;
            map.diagnostics.reordered_scenes = reordered;
            if let Some(first) = map.segments.first() {
                map.valid_master_start_s = first.master_start_s;
            }
            if let Some(last) = map.segments.last() {
                map.valid_master_end_s = last.master_end_s;
            }

            return Ok(GlobalMapOutcome {
                map,
                used_full_global_scan: false,
                orphan_blocks_rescued: orphan_rescued + local_rescued,
                bridges_healed,
                sliding_match_rate: linear_effective_rate,
            });
        }
    }

    // Full Global Scan: > 10% of non-silent windows failed (or linear build failed).
    tracing::info!(
        sliding_match_pct = format!("{:.1}%", linear_effective_rate * 100.0),
        matched = matched_cnt,
        non_silent = non_silent_cnt,
        master_dur_s = format!("{:.1}", master_dur_s),
        donor_dur_s = format!("{:.1}", donor.len() as f32 / cfg.sample_rate as f32),
        "global non-linear full scan activated (< 90% sliding match rate)"
    );

    let full_span = vec![(0.0_f32, master_dur_s)];
    let clusters = run_two_stage_global_search(master, donor, &full_span, cfg);

    if clusters.is_empty() {
        // Fall back to linear result if it existed; otherwise surface NoUsableAnchors.
        if let Ok(map) = linear_attempt {
            return Ok(GlobalMapOutcome {
                map,
                used_full_global_scan: true,
                orphan_blocks_rescued: 0,
                bridges_healed: 0,
                sliding_match_rate: linear_effective_rate,
            });
        }
        return Err(BuildError::NoUsableAnchors {
            total: raw_sliding.len(),
            min_confidence: cfg.min_confidence,
        });
    }

    let raw_segments: Vec<Segment> = clusters
        .iter()
        .map(|c| Segment {
            master_start_s: c.master_start_s.clamp(0.0, master_dur_s),
            master_end_s: c.master_end_s.clamp(0.0, master_dur_s),
            donor_offset_s: c.offset_s,
        })
        .collect();

    let (filtered_segments, _) =
        filter_spurious_distant_reordered_segments(&raw_segments, master, donor, cfg);

    let (deduped_segments, _) = deduplicate_and_prune_reordered_segments(
        &filtered_segments,
        master,
        donor,
        cfg.sample_rate,
        cfg.donor_scale_ratio,
        master_dur_s,
    );

    let (gap_rescued_segments, local_rescued) =
        rescue_local_neighborhood_gaps(&deduped_segments, master, donor, cfg);

    let (healed_segments, bridges_healed) = heal_same_offset_bridges(
        &gap_rescued_segments,
        master,
        donor,
        cfg.sample_rate,
        cfg.donor_scale_ratio,
        cfg.silence_db,
        cfg.speech_db,
    );
    let (healed_segments, _) = if local_rescued > 0 || bridges_healed > 0 {
        deduplicate_and_prune_reordered_segments(
            &healed_segments,
            master,
            donor,
            cfg.sample_rate,
            cfg.donor_scale_ratio,
            master_dur_s,
        )
    } else {
        (healed_segments, ReorderedCleanupStats::default())
    };

    let reordered = detect_reordered_scenes(&healed_segments, cfg.donor_scale_ratio);
    let valid_start = healed_segments
        .first()
        .map(|s| s.master_start_s)
        .unwrap_or(0.0);
    let valid_end = healed_segments
        .last()
        .map(|s| s.master_end_s)
        .unwrap_or(master_dur_s);

    let total_query_windows = ((master_dur_s - QUERY_WIN_S).max(0.0) / QUERY_HOP_S).floor() as usize + 1;
    let kept_windows: usize = clusters.iter().map(|c| c.window_count).sum();
    let kept_capped = kept_windows.min(total_query_windows.max(kept_windows));
    let rejected_cnt = total_query_windows.saturating_sub(kept_capped);

    // Build concise rejected diagnostics for uncovered gaps > QUERY_WIN_S.
    let mut rejected_windows = Vec::new();
    let mut prev_end = 0.0_f32;
    for seg in &healed_segments {
        if seg.master_start_s - prev_end >= QUERY_WIN_S {
            let mid = 0.5 * (prev_end + seg.master_start_s);
            rejected_windows.push(RejectedAnchorDiag {
                master_s: mid,
                reason: RejectedReason::LowConf,
                measured_offset_s: None,
            });
        }
        prev_end = seg.master_end_s;
    }
    if master_dur_s - prev_end >= QUERY_WIN_S {
        rejected_windows.push(RejectedAnchorDiag {
            master_s: 0.5 * (prev_end + master_dur_s),
            reason: RejectedReason::LowConf,
            measured_offset_s: None,
        });
    }

    let mut diagnostics = AnchorDiagnostics::default();
    diagnostics.rejected_breakdown = RejectedBreakdown {
        silent: 0,
        low_conf: rejected_cnt,
        outlier: 0,
    };
    diagnostics.rejected_windows = rejected_windows;
    diagnostics.correlation_window_s = cfg.correlation_window_s;
    diagnostics.reordered_scenes = reordered;
    diagnostics.non_linear_active_intervals = true;

    let map = OffsetMap {
        segments: healed_segments,
        master_duration_s: master_dur_s,
        anchor_count: kept_capped.max(1),
        rejected_count: rejected_cnt,
        suppressed_jumps: 0,
        valid_master_start_s: valid_start,
        valid_master_end_s: valid_end,
        boundary_guards: Vec::new(),
        donor_intro_end_master_s: None,
        diagnostics,
    };

    tracing::info!(
        segments = map.segments.len(),
        reordered = map.diagnostics.reordered_scenes.len(),
        local_rescued,
        bridges_healed,
        valid_start_s = format!("{:.1}", valid_start),
        valid_end_s = format!("{:.1}", valid_end),
        "global non-linear full scan complete"
    );

    Ok(GlobalMapOutcome {
        map,
        used_full_global_scan: true,
        orphan_blocks_rescued: clusters.len() + local_rescued,
        bridges_healed,
        sliding_match_rate: linear_effective_rate,
    })
}

/// Extract 8-band log-spectral vocal envelopes (`150..1800 Hz`, `20 ms` hop,
/// `40 ms` Hann window, normalized by `~2.0 s` local boxcar mean).
fn extract_spectral_envelope<S: AnchorSample>(
    samples: &[S],
    sample_rate: u32,
    time_scale: f64,
) -> SpectralEnvelope {
    let sr = sample_rate as f64;
    let hop_s = f64::from(FEAT_HOP_S);
    let win_len = ((f64::from(FEAT_WIN_S) * sr).round() as usize).max(64);
    let n_fft = win_len.next_power_of_two();
    let inv_scale = 1.0 / time_scale.max(0.5);
    let total_logical_dur_s = (samples.len() as f64 / sr) * time_scale.max(0.5);
    let n_frames = if total_logical_dur_s >= f64::from(FEAT_WIN_S) {
        ((total_logical_dur_s - f64::from(FEAT_WIN_S)) / hop_s).floor() as usize + 1
    } else {
        0
    };

    let mut bands: [Vec<f32>; NUM_BANDS] = std::array::from_fn(|_| vec![0.0_f32; n_frames]);
    let mut frame_rms_db = vec![-120.0_f32; n_frames];
    if n_frames == 0 {
        return SpectralEnvelope {
            bands,
            frame_rms_db,
            n_frames: 0,
            feat_sr: 1.0 / FEAT_HOP_S,
        };
    }

    // 8 log-spaced vocal sub-band edges spanning 150..1800 Hz.
    let f_min = 150.0_f64;
    let f_max = 1800.0_f64.min(sr * 0.48);
    let bin_hz = sr / n_fft as f64;
    let max_bin = n_fft / 2;
    let mut band_bins = [(0usize, 0usize); NUM_BANDS];
    for b in 0..NUM_BANDS {
        let f0 = f_min * (f_max / f_min).powf(b as f64 / NUM_BANDS as f64);
        let f1 = f_min * (f_max / f_min).powf((b + 1) as f64 / NUM_BANDS as f64);
        let lo = ((f0 / bin_hz).floor() as usize).clamp(1, max_bin);
        let hi = ((f1 / bin_hz).ceil() as usize).clamp(lo + 1, max_bin + 1);
        band_bins[b] = (lo, hi);
    }

    let hann: Vec<f32> = (0..win_len)
        .map(|i| {
            let phase = std::f32::consts::TAU * i as f32 / win_len as f32;
            0.5 - 0.5 * phase.cos()
        })
        .collect();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n_fft);

    // Determine the exact leading count of valid frames whose window fits inside `samples`
    // (preserving the exact `break` boundary of the sequential loop).
    let mut valid_frames = n_frames;
    for f_idx in (0..n_frames).rev() {
        let start_f = (f_idx as f64 * hop_s * inv_scale * sr).round() as usize;
        if start_f + win_len <= samples.len() {
            valid_frames = f_idx + 1;
            break;
        }
        valid_frames = f_idx;
    }

    const ENV_CHUNK_FRAMES: usize = 512;
    let chunk_starts: Vec<usize> = (0..valid_frames).step_by(ENV_CHUNK_FRAMES).collect();
    let chunk_results: Vec<(usize, [Vec<f32>; NUM_BANDS], Vec<f32>)> = chunk_starts
        .par_iter()
        .map_init(
            || {
                (
                    vec![0.0_f32; n_fft],
                    r2c.make_output_vec(),
                    r2c.make_scratch_vec(),
                )
            },
            |(time_buf, spec_buf, scratch), &c_start| {
                let c_end = (c_start + ENV_CHUNK_FRAMES).min(valid_frames);
                let c_len = c_end - c_start;
                let mut local_bands: [Vec<f32>; NUM_BANDS] =
                    std::array::from_fn(|_| vec![0.0_f32; c_len]);
                let mut local_rms = vec![-120.0_f32; c_len];
                for local_i in 0..c_len {
                    let f_idx = c_start + local_i;
                    let start_f = (f_idx as f64 * hop_s * inv_scale * sr).round() as usize;
                    let slice = &samples[start_f..start_f + win_len];
                    let mut sq_sum = 0.0_f64;
                    for i in 0..win_len {
                        let s = slice[i].to_f32();
                        sq_sum += f64::from(s) * f64::from(s);
                        time_buf[i] = s * hann[i];
                    }
                    time_buf[win_len..n_fft].fill(0.0);
                    let rms = (sq_sum / win_len as f64).sqrt();
                    local_rms[local_i] = if rms > 1e-6 {
                        20.0 * (rms as f32).log10()
                    } else {
                        -120.0
                    };

                    let _ = r2c.process_with_scratch(time_buf, spec_buf, scratch);
                    for (b, &(lo, hi)) in band_bins.iter().enumerate() {
                        let mut pow_sum = 0.0_f32;
                        for c in &spec_buf[lo..hi] {
                            pow_sum += c.re * c.re + c.im * c.im;
                        }
                        let mean_pow = pow_sum / (hi - lo) as f32;
                        local_bands[b][local_i] = (mean_pow + 1e-9_f32).ln();
                    }
                }
                (c_start, local_bands, local_rms)
            },
        )
        .collect();

    for (c_start, local_bands, local_rms) in chunk_results {
        let c_len = local_rms.len();
        frame_rms_db[c_start..c_start + c_len].copy_from_slice(&local_rms);
        for b in 0..NUM_BANDS {
            bands[b][c_start..c_start + c_len].copy_from_slice(&local_bands[b]);
        }
    }

    // Subtract centered ~2.0 s local boxcar mean per band in O(N) via prefix sums.
    let mut prefix = vec![0.0_f64; n_frames + 1];
    for band in &mut bands {
        prefix[0] = 0.0;
        for i in 0..n_frames {
            prefix[i + 1] = prefix[i] + f64::from(band[i]);
        }
        for i in 0..n_frames {
            let lo = i.saturating_sub(LOCAL_MEAN_HALF);
            let hi = (i + LOCAL_MEAN_HALF + 1).min(n_frames);
            let local_mean = (prefix[hi] - prefix[lo]) / (hi - lo) as f64;
            band[i] -= local_mean as f32;
        }
    }

    SpectralEnvelope {
        bands,
        frame_rms_db,
        n_frames,
        feat_sr: 1.0 / FEAT_HOP_S,
    }
}

/// Build the block-segmented overlap-save FFT index over the Donor spectral
/// envelope, consuming `donor_env` immediately so total RAM stays `< 16 MiB`.
fn build_donor_search_index(donor_env: SpectralEnvelope, q_frames: usize) -> DonorSearchIndex {
    let n_donor = donor_env.n_frames;
    let step = BLOCK_FFT_LEN.saturating_sub(q_frames.saturating_sub(1)).max(1);

    // Precompute per-frame total squared energy prefix sum across all 8 bands.
    let mut energy_prefix = vec![0.0_f64; n_donor + 1];
    for i in 0..n_donor {
        let mut sq = 0.0_f64;
        for b in 0..NUM_BANDS {
            let v = f64::from(donor_env.bands[b][i]);
            sq += v * v;
        }
        energy_prefix[i + 1] = energy_prefix[i] + sq;
    }

    // Precompute `1 / sqrt(E_d)` once per valid donor window so Stage A inner loops
    // avoid per-query square roots and divisions; drop temporary `energy_prefix` right away.
    let valid_positions = n_donor.saturating_sub(q_frames.saturating_sub(1));
    let mut inv_sqrt_ed = vec![0.0_f64; if n_donor >= q_frames { valid_positions } else { 0 }];
    if n_donor >= q_frames {
        for j in 0..valid_positions {
            let e_d = energy_prefix[j + q_frames] - energy_prefix[j];
            if e_d > 1e-4 {
                inv_sqrt_ed[j] = 1.0 / e_d.sqrt();
            }
        }
    }
    drop(energy_prefix);

    let n_blocks = if n_donor >= q_frames {
        valid_positions.div_ceil(step)
    } else {
        0
    };

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(BLOCK_FFT_LEN);
    let mut time_buf = vec![0.0_f32; BLOCK_FFT_LEN];
    let mut scratch = r2c.make_scratch_vec();

    let mut block_specs = Vec::with_capacity(n_blocks);
    for blk in 0..n_blocks {
        let j0 = blk * step;
        let copy_len = BLOCK_FFT_LEN.min(n_donor.saturating_sub(j0));
        let specs: [Vec<Complex<f32>>; NUM_BANDS] = std::array::from_fn(|b| {
            time_buf[..copy_len].copy_from_slice(&donor_env.bands[b][j0..j0 + copy_len]);
            time_buf[copy_len..BLOCK_FFT_LEN].fill(0.0);
            let mut out = r2c.make_output_vec();
            let _ = r2c.process_with_scratch(&mut time_buf, &mut out, &mut scratch);
            out
        });
        block_specs.push(specs);
    }

    DonorSearchIndex {
        block_specs,
        inv_sqrt_ed,
        n_donor_frames: n_donor,
        step,
        q_frames,
        feat_sr: donor_env.feat_sr,
    }
}

/// Evaluate one Master query window across the entire Donor timeline using the
/// overlap-save FFT index, returning up to `TOP_K_CANDIDATES` distinct peaks.
#[allow(clippy::too_many_arguments)]
fn query_donor_index(
    master_env: &SpectralEnvelope,
    donor_idx: &DonorSearchIndex,
    q_start: usize,
    r2c: &Arc<dyn realfft::RealToComplex<f32>>,
    c2r: &Arc<dyn realfft::ComplexToReal<f32>>,
    scratch_fwd: &mut [Complex<f32>],
    scratch_inv: &mut [Complex<f32>],
    time_buf: &mut [f32],
    acc_spec: &mut [Complex<f32>],
    q_specs: &mut [Vec<Complex<f32>>; NUM_BANDS],
    ncc_buf: &mut Vec<f32>,
    bin_peaks: &mut Vec<(usize, f32)>,
    chosen: &mut Vec<(usize, f32)>,
) -> Vec<StageACandidate> {
    let q_frames = donor_idx.q_frames;
    if q_start + q_frames > master_env.n_frames || donor_idx.n_donor_frames < q_frames {
        return Vec::new();
    }

    // Skip silent / near-silent query windows.
    let mut active_frames = 0usize;
    let mut max_db = -120.0_f32;
    for &db in &master_env.frame_rms_db[q_start..q_start + q_frames] {
        if db > max_db {
            max_db = db;
        }
        if db >= QUERY_SILENCE_FLOOR_DB {
            active_frames += 1;
        }
    }
    if max_db < QUERY_SILENCE_FLOOR_DB || active_frames < (q_frames / 10).max(5) {
        return Vec::new();
    }

    // Compute per-band query spectra and total query energy.
    let mut e_q = 0.0_f64;
    for b in 0..NUM_BANDS {
        let src = &master_env.bands[b][q_start..q_start + q_frames];
        // Remove residual window mean for exact zero-mean NCC.
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / q_frames as f64;
        for i in 0..q_frames {
            let v = src[i] - mean as f32;
            time_buf[i] = v;
            e_q += f64::from(v) * f64::from(v);
        }
        time_buf[q_frames..BLOCK_FFT_LEN].fill(0.0);
        let _ = r2c.process_with_scratch(time_buf, &mut q_specs[b], scratch_fwd);
    }
    if e_q < 1e-6 {
        return Vec::new();
    }

    let valid_positions = donor_idx.n_donor_frames - q_frames + 1;
    ncc_buf.clear();
    ncc_buf.resize(valid_positions, 0.0);
    let inv_scale_q = (1.0_f64 / BLOCK_FFT_LEN as f64) / e_q.sqrt();
    let spec_len = BLOCK_FFT_LEN / 2 + 1;

    let mut sum_ncc = 0.0_f64;
    let mut sum_ncc_sq = 0.0_f64;
    let mut valid_count = 0usize;

    for (blk_idx, d_blk) in donor_idx.block_specs.iter().enumerate() {
        acc_spec.fill(Complex::new(0.0, 0.0));
        for b in 0..NUM_BANDS {
            let d_s = &d_blk[b];
            let q_s = &q_specs[b];
            for k in 0..spec_len {
                // D * conj(Q)
                acc_spec[k] += d_s[k] * q_s[k].conj();
            }
        }
        // Force real DC & Nyquist for realfft c2r invariant.
        acc_spec[0].im = 0.0;
        acc_spec[spec_len - 1].im = 0.0;
        let _ = c2r.process_with_scratch(acc_spec, time_buf, scratch_inv);

        let j0 = blk_idx * donor_idx.step;
        let out_len = donor_idx.step.min(valid_positions.saturating_sub(j0));
        let inv_ed_slice = &donor_idx.inv_sqrt_ed[j0..j0 + out_len];
        let ncc_out = &mut ncc_buf[j0..j0 + out_len];
        for k in 0..out_len {
            let inv_ed = inv_ed_slice[k];
            if inv_ed > 0.0 {
                let ncc = (f64::from(time_buf[k]) * inv_scale_q * inv_ed).clamp(-1.0, 1.0) as f32;
                ncc_out[k] = ncc;
                sum_ncc += f64::from(ncc);
                sum_ncc_sq += f64::from(ncc) * f64::from(ncc);
                valid_count += 1;
            }
        }
    }

    if valid_count < 16 {
        return Vec::new();
    }
    let mean_ncc = sum_ncc / valid_count as f64;
    let var_ncc = (sum_ncc_sq / valid_count as f64 - mean_ncc * mean_ncc).max(1e-8);
    let std_ncc = var_ncc.sqrt();

    let min_sep_frames = (PEAK_MIN_SEPARATION_S * donor_idx.feat_sr).round() as usize;
    let master_start_s = q_start as f32 / master_env.feat_sr;

    // Extract top-K peaks via coarse 1-second bin scan + local refinement (reusing worker Vecs).
    let bin_w = (donor_idx.feat_sr as usize).max(1);
    bin_peaks.clear();
    let mut pos = 0usize;
    while pos < valid_positions {
        let end = (pos + bin_w).min(valid_positions);
        let mut best_i = pos;
        let mut best_v = ncc_buf[pos];
        for i in (pos + 1)..end {
            if ncc_buf[i] > best_v {
                best_v = ncc_buf[i];
                best_i = i;
            }
        }
        if best_v >= 0.16 {
            bin_peaks.push((best_i, best_v));
        }
        pos = end;
    }
    bin_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));

    chosen.clear();
    for &(idx, val) in bin_peaks.iter() {
        if chosen
            .iter()
            .any(|&(c_idx, _)| c_idx.abs_diff(idx) < min_sep_frames)
        {
            continue;
        }
        let z = ((f64::from(val) - mean_ncc) / std_ncc) as f32;
        if z < 3.8 && val < 0.28 {
            break;
        }
        chosen.push((idx, val));
        if chosen.len() >= TOP_K_CANDIDATES {
            break;
        }
    }

    // Anti-loop guard: if all 4 distinct peaks are nearly tied (repetitive music/credits
    // loop where 4+ unrelated offsets have >= 90% of the top peak's NCC), drop weak loops.
    if chosen.len() >= 4 && chosen[0].1 < 0.45 && chosen[3].1 >= chosen[0].1 * 0.92 {
        return Vec::new();
    }

    chosen
        .iter()
        .map(|&(j, ncc)| {
            let donor_start_s = j as f32 / donor_idx.feat_sr;
            StageACandidate {
                offset_s: donor_start_s - master_start_s,
                ncc,
            }
        })
        .collect()
}

/// Stage B: validate a Stage-A candidate at the original anchor sample rate
/// using bounded local GCC-PHAT (`±0.6 s`) on both the full query window and
/// overlapping `4.0 s` sub-windows (`2.0 s` hop).
///
/// Shares a single `ws_full` across both full-window and sub-window PHAT plans
/// and reuses `ws_full`'s prepared master spectrum across `TOP_K_CANDIDATES`
/// via `master_spec_valid` (invalidated only if sub-window PHAT runs).
#[allow(clippy::too_many_arguments)]
fn validate_candidate_stage_b<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    master_start_s: f32,
    win_dur_s: f32,
    cand: StageACandidate,
    phat_full: &PhatEngine,
    ws_full: &mut PhatWorkspace,
    master_spec_valid: &mut bool,
    phat_sub: &PhatEngine,
    donor_buf_full: &mut Vec<f32>,
    donor_buf_sub: &mut Vec<f32>,
) -> Option<StageBMatch> {
    let sr = sample_rate as f64;
    let m_len = (f64::from(win_dur_s) * sr).round() as usize;
    let m_idx = (f64::from(master_start_s) * sr).round() as usize;
    if m_len < 512 || m_idx + m_len > master.len() {
        return None;
    }

    // 1. Full query window local PHAT (±0.6 s around candidate offset), reusing
    //    the prepared master R2C spectrum across all candidates for this query.
    let full_res = local_phat_at_offset_with_cached_master(
        master,
        donor,
        sample_rate,
        donor_scale_ratio,
        master_start_s,
        win_dur_s,
        cand.offset_s,
        STAGE_B_SEARCH_RADIUS_S,
        phat_full,
        ws_full,
        master_spec_valid,
        donor_buf_full,
    );

    let (seed_offset_s, full_conf, full_psr) = match full_res {
        Some((off, conf, psr)) if conf >= 5.2 && psr >= 1.25 => (off, conf, psr),
        _ => return None,
    };

    // 2. Sub-window verification (`4.0 s` windows at `2.0 s` hop across the query window),
    //    reusing `ws_full` directly (invalidating the full-window cached master spectrum).
    *master_spec_valid = false;
    let mut sub_hits: Vec<(f32, f32)> = Vec::new();
    let mut sub_off = 0.0_f32;
    while sub_off + SUBWIN_DUR_S <= win_dur_s + 0.05 {
        let sub_m_start = master_start_s + sub_off;
        if let Some((off, conf, psr)) = local_phat_at_offset(
            master,
            donor,
            sample_rate,
            donor_scale_ratio,
            sub_m_start,
            SUBWIN_DUR_S,
            seed_offset_s,
            0.35,
            phat_sub,
            ws_full,
            donor_buf_sub,
        ) {
            if conf >= 5.5 && psr >= 1.25 {
                sub_hits.push((off, conf));
            }
        }
        sub_off += SUBWIN_HOP_S;
    }

    // Find the largest agreeing subset of sub-windows within SUBWIN_AGREE_TOL_S.
    let mut best_group_offsets: Vec<f32> = Vec::new();
    let mut best_group_conf = 0.0_f32;
    for &(anchor_off, _) in &sub_hits {
        let mut grp = Vec::new();
        let mut max_c = 0.0_f32;
        for &(o, c) in &sub_hits {
            if (o - anchor_off).abs() <= SUBWIN_AGREE_TOL_S {
                grp.push(o);
                if c > max_c {
                    max_c = c;
                }
            }
        }
        if grp.len() > best_group_offsets.len()
            || (grp.len() == best_group_offsets.len() && max_c > best_group_conf)
        {
            best_group_offsets = grp;
            best_group_conf = max_c;
        }
    }

    // Acceptance rule for a single query window:
    // Require agreeing 4.0 s sub-windows (no zero-subwindow bypass!) AND strong PSR.
    let confirmed = if best_group_offsets.len() >= 2 && best_group_conf >= 6.0 && full_psr >= 1.30 {
        true
    } else if !best_group_offsets.is_empty() && full_conf >= 8.5 && full_psr >= 1.50 {
        let med = median_f32(&mut best_group_offsets.clone());
        (med - seed_offset_s).abs() <= SUBWIN_AGREE_TOL_S
    } else {
        false
    };

    if !confirmed {
        return None;
    }

    let final_offset_s = if !best_group_offsets.is_empty() {
        median_f32(&mut best_group_offsets)
    } else {
        seed_offset_s
    };

    // Envelope correlation verification: blocks tonal hum / periodic chord false positives
    // whose whitened PHAT spectrum spikes even though the temporal amplitude envelope disagrees.
    let env_corr = window_10ms_env_corr(
        master,
        donor,
        sample_rate,
        donor_scale_ratio,
        master_start_s,
        win_dur_s,
        final_offset_s,
    );
    if env_corr < 0.22 && !(full_conf >= 14.0 && full_psr >= 2.0 && best_group_offsets.len() >= 2) {
        return None;
    }

    let effective_conf = full_conf.max(best_group_conf);

    Some(StageBMatch {
        master_start_s,
        master_end_s: master_start_s + win_dur_s,
        offset_s: final_offset_s,
        confidence: effective_conf,
        subwin_hits: best_group_offsets.len(),
        ncc: cand.ncc,
    })
}

/// Like [`local_phat_at_offset`], but caches the forward R2C master spectrum
/// inside `ws` across multiple Stage-A candidates for the same query window.
#[allow(clippy::too_many_arguments)]
fn local_phat_at_offset_with_cached_master<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    master_start_s: f32,
    win_dur_s: f32,
    approx_offset_s: f32,
    search_radius_s: f32,
    engine: &PhatEngine,
    ws: &mut PhatWorkspace,
    master_spec_valid: &mut bool,
    donor_scratch: &mut Vec<f32>,
) -> Option<(f32, f32, f32)> {
    let sr = sample_rate as f64;
    let win_len = (f64::from(win_dur_s) * sr).round() as usize;
    let m_idx = (f64::from(master_start_s) * sr).round() as usize;
    if win_len < 512 || m_idx + win_len > master.len() {
        return None;
    }
    let m_slice = &master[m_idx..m_idx + win_len];

    if !*master_spec_valid {
        let m_sq: f64 = m_slice
            .iter()
            .map(|&s| {
                let v = f64::from(s.to_f32());
                v * v
            })
            .sum();
        if (m_sq / win_len as f64).sqrt() < 1e-4 {
            return None;
        }
    }

    let donor_logical_dur_s = (donor.len() as f64 / sr) * donor_scale_ratio.max(0.5);
    let donor_nominal_s = f64::from(master_start_s) + f64::from(approx_offset_s);
    let search_lo_s = (donor_nominal_s - f64::from(search_radius_s)).max(0.0);
    let search_hi_s = (donor_nominal_s + f64::from(win_dur_s) + f64::from(search_radius_s))
        .min(donor_logical_dur_s);
    let search_len = ((search_hi_s - search_lo_s) * sr).floor().max(0.0) as usize;
    if search_len < win_len {
        return None;
    }

    let res = if (donor_scale_ratio - 1.0).abs() < 1e-5 {
        let d_idx = (search_lo_s * sr).round().max(0.0) as usize;
        let max_len = donor.len().saturating_sub(d_idx).min(search_len);
        if max_len < win_len {
            return None;
        }
        let d_slice = &donor[d_idx..d_idx + max_len];
        let d_sq: f64 = d_slice
            .iter()
            .map(|&s| {
                let v = f64::from(s.to_f32());
                v * v
            })
            .sum();
        if (d_sq / d_slice.len() as f64).sqrt() < 1e-4 {
            return None;
        }
        if !*master_spec_valid {
            engine.prepare_master_in_workspace(m_slice, ws);
            *master_spec_valid = true;
        }
        engine.locate_with_prepared_master(win_len, d_slice, ws)
    } else {
        let inv_ratio = 1.0 / donor_scale_ratio;
        let start_phys = search_lo_s * inv_ratio * sr;
        let end_phys = (search_lo_s + search_len as f64 / sr) * inv_ratio * sr;
        if start_phys < 0.0 || end_phys >= (donor.len() as f64 - 1.0) {
            return None;
        }
        donor_scratch.clear();
        donor_scratch.reserve(search_len);
        for i in 0..search_len {
            let pos = start_phys + (i as f64) * inv_ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            donor_scratch
                .push(donor[idx].to_f32() * (1.0 - frac) + donor[idx + 1].to_f32() * frac);
        }
        let d_slice = donor_scratch.as_slice();
        let d_sq: f64 = d_slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        if (d_sq / d_slice.len() as f64).sqrt() < 1e-4 {
            return None;
        }
        if !*master_spec_valid {
            engine.prepare_master_in_workspace(m_slice, ws);
            *master_spec_valid = true;
        }
        engine.locate_with_prepared_master(win_len, d_slice, ws)
    };
    if !res.confidence.is_finite() {
        return None;
    }
    let matched_donor_s = search_lo_s + f64::from(res.donor_offset_exact) / sr;
    let refined_offset_s = (matched_donor_s - f64::from(master_start_s)) as f32;
    if matched_donor_s < -0.5
        || matched_donor_s + f64::from(win_dur_s) * 0.5 > donor_logical_dur_s + 0.5
    {
        return None;
    }
    Some((refined_offset_s, res.confidence, res.peak_to_second_ratio))
}

/// Evaluate local GCC-PHAT centered at `approx_offset_s` with bounded lag
/// search `±search_radius_s`. Handles `donor_scale_ratio != 1.0` cleanly via
/// linear interpolation when needed.
#[allow(clippy::too_many_arguments)]
fn local_phat_at_offset<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    master_start_s: f32,
    win_dur_s: f32,
    approx_offset_s: f32,
    search_radius_s: f32,
    engine: &PhatEngine,
    ws: &mut PhatWorkspace,
    donor_scratch: &mut Vec<f32>,
) -> Option<(f32, f32, f32)> {
    let sr = sample_rate as f64;
    let win_len = (f64::from(win_dur_s) * sr).round() as usize;
    let m_idx = (f64::from(master_start_s) * sr).round() as usize;
    if win_len < 512 || m_idx + win_len > master.len() {
        return None;
    }
    let m_slice = &master[m_idx..m_idx + win_len];

    // Check Master energy so pure silence never produces spurious PHAT peaks.
    let m_sq: f64 = m_slice
        .iter()
        .map(|&s| {
            let v = f64::from(s.to_f32());
            v * v
        })
        .sum();
    if (m_sq / win_len as f64).sqrt() < 1e-4 {
        return None;
    }

    let donor_logical_dur_s = (donor.len() as f64 / sr) * donor_scale_ratio.max(0.5);
    let donor_nominal_s = f64::from(master_start_s) + f64::from(approx_offset_s);
    let search_lo_s = (donor_nominal_s - f64::from(search_radius_s)).max(0.0);
    let search_hi_s =
        (donor_nominal_s + f64::from(win_dur_s) + f64::from(search_radius_s)).min(donor_logical_dur_s);
    let search_len = ((search_hi_s - search_lo_s) * sr).floor().max(0.0) as usize;
    if search_len < win_len {
        return None;
    }

    // Extract donor search window `[search_lo_s .. search_hi_s]` (length `>= win_len`).
    let res = if (donor_scale_ratio - 1.0).abs() < 1e-5 {
        let d_idx = (search_lo_s * sr).round().max(0.0) as usize;
        let max_len = donor.len().saturating_sub(d_idx).min(search_len);
        if max_len < win_len {
            return None;
        }
        let d_slice = &donor[d_idx..d_idx + max_len];
        let d_sq: f64 = d_slice
            .iter()
            .map(|&s| {
                let v = f64::from(s.to_f32());
                v * v
            })
            .sum();
        if (d_sq / d_slice.len() as f64).sqrt() < 1e-4 {
            return None;
        }
        engine.locate(m_slice, d_slice, ws)
    } else {
        let inv_ratio = 1.0 / donor_scale_ratio;
        let start_phys = search_lo_s * inv_ratio * sr;
        let end_phys = (search_lo_s + search_len as f64 / sr) * inv_ratio * sr;
        if start_phys < 0.0 || end_phys >= (donor.len() as f64 - 1.0) {
            return None;
        }
        donor_scratch.clear();
        donor_scratch.reserve(search_len);
        for i in 0..search_len {
            let pos = start_phys + (i as f64) * inv_ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            donor_scratch
                .push(donor[idx].to_f32() * (1.0 - frac) + donor[idx + 1].to_f32() * frac);
        }
        let d_slice = donor_scratch.as_slice();
        let d_sq: f64 = d_slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        if (d_sq / d_slice.len() as f64).sqrt() < 1e-4 {
            return None;
        }
        engine.locate(m_slice, d_slice, ws)
    };
    if !res.confidence.is_finite() {
        return None;
    }
    let matched_donor_s = search_lo_s + f64::from(res.donor_offset_exact) / sr;
    let refined_offset_s = (matched_donor_s - f64::from(master_start_s)) as f32;
    if matched_donor_s < -0.5
        || matched_donor_s + f64::from(win_dur_s) * 0.5 > donor_logical_dur_s + 0.5
    {
        return None;
    }
    Some((refined_offset_s, res.confidence, res.peak_to_second_ratio))
}

/// Compute 10 ms RMS envelope Pearson correlation between `master[master_start_s..+win_dur_s]`
/// and `donor` at `offset_s` (guards against tonal hum / periodic chord PHAT false positives).
fn window_10ms_env_corr<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    master_start_s: f32,
    win_dur_s: f32,
    offset_s: f32,
) -> f32 {
    let sr = f64::from(sample_rate);
    let win_len = (f64::from(win_dur_s) * sr).round() as usize;
    let m_idx = (f64::from(master_start_s) * sr).round() as usize;
    let hop = (0.010 * sr).round().max(16.0) as usize;
    let nb = win_len / hop;
    if nb < 10 || m_idx + win_len > master.len() || donor.len() < 2 {
        return 0.0;
    }
    let off_samps = f64::from(offset_s) * sr;
    let mut m_env = Vec::with_capacity(nb);
    let mut d_env = Vec::with_capacity(nb);
    let step = (sample_rate / 4_000).max(1) as usize;

    if (donor_scale_ratio - 1.0).abs() < 1e-9 {
        let base_pos = m_idx as f64 + off_samps;
        if base_pos < 0.0 {
            return 0.0;
        }
        let d_base = base_pos as usize;
        let last_off = (nb - 1) * hop + ((hop - 1) / step) * step;
        if d_base + last_off + 1 >= donor.len() {
            return 0.0;
        }
        let frac = base_pos - d_base as f64;
        let one_m_frac = 1.0 - frac;
        let exact_int = frac < 1e-9;
        for b in 0..nb {
            let m0 = m_idx + b * hop;
            let d0 = d_base + b * hop;
            let mut ms = 0.0_f64;
            let mut ds = 0.0_f64;
            let mut cnt = 0usize;
            let mut j = 0usize;
            if exact_int {
                while j < hop {
                    let a = f64::from(master[m0 + j].to_f32());
                    let dv = f64::from(donor[d0 + j].to_f32());
                    ms += a * a;
                    ds += dv * dv;
                    cnt += 1;
                    j += step;
                }
            } else {
                while j < hop {
                    let a = f64::from(master[m0 + j].to_f32());
                    let dv = f64::from(donor[d0 + j].to_f32()) * one_m_frac
                        + f64::from(donor[d0 + j + 1].to_f32()) * frac;
                    ms += a * a;
                    ds += dv * dv;
                    cnt += 1;
                    j += step;
                }
            }
            m_env.push((ms / cnt.max(1) as f64).sqrt() as f32);
            d_env.push((ds / cnt.max(1) as f64).sqrt() as f32);
        }
        return pearson_corr(&m_env, &d_env);
    }

    let inv_ratio = 1.0 / donor_scale_ratio.max(0.5);
    for b in 0..nb {
        let s0 = m_idx + b * hop;
        let mut ms = 0.0_f64;
        let mut ds = 0.0_f64;
        let mut cnt = 0usize;
        let mut j = 0usize;
        while j < hop {
            let a = f64::from(master[s0 + j].to_f32());
            ms += a * a;
            let d_pos = ((s0 + j) as f64 + off_samps) * inv_ratio;
            if d_pos < 0.0 || (d_pos as usize) + 1 >= donor.len() {
                return 0.0;
            }
            let d_i = d_pos as usize;
            let frac = d_pos - d_i as f64;
            let dv = f64::from(donor[d_i].to_f32()) * (1.0 - frac)
                + f64::from(donor[d_i + 1].to_f32()) * frac;
            ds += dv * dv;
            cnt += 1;
            j += step;
        }
        m_env.push((ms / cnt.max(1) as f64).sqrt() as f32);
        d_env.push((ds / cnt.max(1) as f64).sqrt() as f32);
    }
    pearson_corr(&m_env, &d_env)
}

/// Run the full 2-stage global search (Stage A spectral NCC + Stage B local
/// GCC-PHAT confirmation + clustering + isolated-block anti-FP gate) over the
/// requested Master spans `query_spans`.
fn run_two_stage_global_search<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    query_spans: &[(f32, f32)],
    cfg: GlobalMapConfig,
) -> Vec<CandidateCluster> {
    let (master_env, donor_env) = rayon::join(
        || extract_spectral_envelope(master, cfg.sample_rate, 1.0),
        || extract_spectral_envelope(donor, cfg.sample_rate, cfg.donor_scale_ratio),
    );
    let q_frames = (QUERY_WIN_S * master_env.feat_sr).round() as usize;
    let hop_frames = (QUERY_HOP_S * master_env.feat_sr).round().max(1.0) as usize;

    if master_env.n_frames < q_frames || donor_env.n_frames < q_frames {
        return Vec::new();
    }

    // Consume `donor_env` right here so its 8-band Vecs are freed immediately
    // after `block_specs` is built (< 16 MiB total RAM).
    let donor_idx = build_donor_search_index(donor_env, q_frames);

    // Collect all query frame start indices inside the requested Master spans.
    let mut query_starts: Vec<usize> = Vec::new();
    for &(span_start_s, span_end_s) in query_spans {
        if span_end_s - span_start_s < QUERY_WIN_S * 0.85 {
            continue;
        }
        let f_lo = (span_start_s.max(0.0) * master_env.feat_sr).floor() as usize;
        let f_hi = (span_end_s * master_env.feat_sr)
            .ceil()
            .min(master_env.n_frames as f32) as usize;
        let mut f = f_lo;
        while f + q_frames <= f_hi {
            query_starts.push(f);
            f += hop_frames;
        }
        // Include final aligned window touching span_end_s if missed by hop.
        if f_hi >= q_frames {
            let last_f = f_hi - q_frames;
            if last_f >= f_lo
                && query_starts
                    .last()
                    .is_none_or(|&prev| last_f.saturating_sub(prev) >= hop_frames / 2)
            {
                query_starts.push(last_f);
            }
        }
    }
    query_starts.sort_unstable();
    query_starts.dedup();
    if query_starts.is_empty() {
        return Vec::new();
    }

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(BLOCK_FFT_LEN);
    let c2r = planner.plan_fft_inverse(BLOCK_FFT_LEN);
    let full_win_samples = (f64::from(QUERY_WIN_S) * f64::from(cfg.sample_rate)).round() as usize;
    let full_donor_samples =
        full_win_samples + 2 * (f64::from(STAGE_B_SEARCH_RADIUS_S) * f64::from(cfg.sample_rate)).ceil() as usize + 64;
    let sub_win_samples = (f64::from(SUBWIN_DUR_S) * f64::from(cfg.sample_rate)).round() as usize;
    let sub_donor_samples =
        sub_win_samples + 2 * (0.35 * f64::from(cfg.sample_rate)).ceil() as usize + 64;
    let phat_full_shared = PhatEngine::new(full_win_samples, full_donor_samples, cfg.sample_rate);
    let phat_sub_shared = PhatEngine::new(sub_win_samples, sub_donor_samples, cfg.sample_rate);

    let ws_fft_len = phat_full_shared.fft_len().max(phat_sub_shared.fft_len());
    let ws_spec_len = phat_full_shared
        .spectrum_len()
        .max(phat_sub_shared.spectrum_len());
    let ws_scratch_len = phat_full_shared
        .scratch_len()
        .max(phat_sub_shared.scratch_len());

    struct StageWorkerState {
        scratch_fwd: Vec<Complex<f32>>,
        scratch_inv: Vec<Complex<f32>>,
        time_buf: Vec<f32>,
        acc_spec: Vec<Complex<f32>>,
        q_specs: [Vec<Complex<f32>>; NUM_BANDS],
        ncc_buf: Vec<f32>,
        bin_peaks: Vec<(usize, f32)>,
        chosen: Vec<(usize, f32)>,
        ws_full: PhatWorkspace,
        donor_buf_full: Vec<f32>,
        donor_buf_sub: Vec<f32>,
    }

    // Parallelize across all active Rayon workers (respecting `RAYON_NUM_THREADS`),
    // sharing a single `ws_full` workspace for both full-window and sub-window PHAT
    // and reusing per-worker scratch vectors across queries.
    let mut all_matches: Vec<StageBMatch> = query_starts
        .par_iter()
        .map_init(
            || StageWorkerState {
                scratch_fwd: r2c.make_scratch_vec(),
                scratch_inv: c2r.make_scratch_vec(),
                time_buf: vec![0.0_f32; BLOCK_FFT_LEN],
                acc_spec: vec![Complex::new(0.0, 0.0); BLOCK_FFT_LEN / 2 + 1],
                q_specs: std::array::from_fn(|_| r2c.make_output_vec()),
                ncc_buf: Vec::new(),
                bin_peaks: Vec::new(),
                chosen: Vec::with_capacity(TOP_K_CANDIDATES),
                ws_full: PhatWorkspace::new(ws_fft_len, ws_spec_len, ws_scratch_len),
                donor_buf_full: Vec::new(),
                donor_buf_sub: Vec::new(),
            },
            |st, &q_start| {
                let cands = query_donor_index(
                    &master_env,
                    &donor_idx,
                    q_start,
                    &r2c,
                    &c2r,
                    &mut st.scratch_fwd,
                    &mut st.scratch_inv,
                    &mut st.time_buf,
                    &mut st.acc_spec,
                    &mut st.q_specs,
                    &mut st.ncc_buf,
                    &mut st.bin_peaks,
                    &mut st.chosen,
                );
                let master_start_s = q_start as f32 / master_env.feat_sr;
                let mut master_spec_valid = false;
                let mut best_match: Option<StageBMatch> = None;
                for cand in cands {
                    if let Some(m) = validate_candidate_stage_b(
                        master,
                        donor,
                        cfg.sample_rate,
                        cfg.donor_scale_ratio,
                        master_start_s,
                        QUERY_WIN_S,
                        cand,
                        &phat_full_shared,
                        &mut st.ws_full,
                        &mut master_spec_valid,
                        &phat_sub_shared,
                        &mut st.donor_buf_full,
                        &mut st.donor_buf_sub,
                    ) {
                        let replace = best_match.is_none_or(|prev| {
                            m.subwin_hits > prev.subwin_hits
                                || (m.subwin_hits == prev.subwin_hits
                                    && m.confidence > prev.confidence)
                        });
                        if replace {
                            best_match = Some(m);
                        }
                        // Early exit when we already hit an unmistakable match.
                        if m.confidence >= 14.0 && m.subwin_hits >= 3 {
                            break;
                        }
                    }
                }
                best_match
            },
        )
        .filter_map(|m| m)
        .collect();

    all_matches.sort_by(|a, b| a.master_start_s.total_cmp(&b.master_start_s));

    if all_matches.is_empty() {
        return Vec::new();
    }

    cluster_and_validate_matches(&all_matches, master, donor, cfg)
}

/// Group Stage-B verified windows into coherent non-overlapping clusters,
/// enforcing the anti-false-positive gate (`>= 2` agreeing query windows OR
/// `>= 3` agreeing `4.0 s` sub-windows within `<= 0.20 s` for isolated blocks).
fn cluster_and_validate_matches<S: AnchorSample>(
    matches: &[StageBMatch],
    master: &[S],
    donor: &[S],
    cfg: GlobalMapConfig,
) -> Vec<CandidateCluster> {
    // 1. Cluster consecutive compatible matches (allowing up to 1 missed hop = 2*QUERY_HOP_S).
    let max_hop_gap_s = QUERY_HOP_S * 2.5 + QUERY_WIN_S * 0.25;
    let mut raw_clusters: Vec<Vec<StageBMatch>> = Vec::new();

    for &m in matches {
        // Prefer attaching to the most recent cluster whose offset matches within 0.25s
        // and whose end is within max_hop_gap_s.
        let mut attached = false;
        for cl in raw_clusters.iter_mut().rev() {
            let last = cl.last().unwrap();
            if m.master_start_s - last.master_end_s > max_hop_gap_s {
                break;
            }
            let cl_med = cluster_median_offset(cl);
            if (m.offset_s - cl_med).abs() <= 0.25 {
                cl.push(m);
                attached = true;
                break;
            }
        }
        if !attached {
            raw_clusters.push(vec![m]);
        }
    }

    // 2. Apply anti-false-positive gate & compute robust median offsets.
    let sr = f64::from(cfg.sample_rate);
    let sub_win_samples = (f64::from(SUBWIN_DUR_S) * sr).round() as usize;
    let sub_donor_samples = sub_win_samples + 2 * (0.35 * sr).ceil() as usize + 64;
    let phat_sub = PhatEngine::new(sub_win_samples, sub_donor_samples, cfg.sample_rate);
    let mut ws_sub = phat_sub.make_workspace();
    let mut donor_buf = Vec::new();

    let mut validated: Vec<CandidateCluster> = Vec::new();
    for cl in raw_clusters {
        let mut offsets: Vec<f32> = cl.iter().map(|m| m.offset_s).collect();
        let med_off = median_f32(&mut offsets);
        let m_start = cl.first().unwrap().master_start_s;
        let m_end = cl.last().unwrap().master_end_s;
        let max_conf = cl
            .iter()
            .map(|m| m.confidence)
            .fold(0.0_f32, f32::max);
        let max_ncc = cl.iter().map(|m| m.ncc).fold(0.0_f32, f32::max);
        let weight_sum: f32 = cl
            .iter()
            .map(|m| m.confidence * (m.subwin_hits.max(1) as f32))
            .sum();

        // Dense 4s sub-window verification for short / isolated blocks (< 3 query windows).
        let subwin_confirmed = if cl.len() >= 3 {
            cl.iter().map(|m| m.subwin_hits).sum::<usize>().max(cl.len())
        } else {
            count_dense_agreeing_subwindows(
                master,
                donor,
                cfg.sample_rate,
                cfg.donor_scale_ratio,
                m_start,
                m_end,
                med_off,
                &phat_sub,
                &mut ws_sub,
                &mut donor_buf,
            )
        };

        let passes_gate = if cl.len() >= 2 {
            // 2+ agreeing query windows: require >= 3 agreeing 4s sub-windows and solid PHAT.
            (subwin_confirmed >= 3 && max_conf >= 6.5) || (cl.len() >= 3 && max_conf >= 6.0)
        } else {
            // Isolated single window: MUST have >= 3 agreeing 4s sub-windows within 0.20s,
            // strong peak confidence (>= 7.5), and positive 10 ms envelope correlation (>= 0.28).
            if subwin_confirmed >= 3 && max_conf >= 7.5 && max_ncc >= 0.25 {
                let env_c = window_10ms_env_corr(
                    master,
                    donor,
                    cfg.sample_rate,
                    cfg.donor_scale_ratio,
                    m_start,
                    (m_end - m_start).min(QUERY_WIN_S),
                    med_off,
                );
                env_c >= 0.28
            } else {
                false
            }
        };

        if !passes_gate || (m_end - m_start) < MIN_BLOCK_DUR_S {
            continue;
        }

        // Refine block edges slightly inward if a single edge query window had low sub-hits,
        // and ensure donor range is physically valid.
        let donor_start = m_start + med_off;
        let donor_dur_logical =
            (donor.len() as f32 / cfg.sample_rate as f32) * cfg.donor_scale_ratio.max(0.5) as f32;
        let clamped_start = if donor_start < 0.0 {
            (m_start - donor_start).min(m_end)
        } else {
            m_start
        };
        let clamped_end = if m_end + med_off > donor_dur_logical {
            (donor_dur_logical - med_off).max(clamped_start)
        } else {
            m_end
        };
        if clamped_end - clamped_start < MIN_BLOCK_DUR_S {
            continue;
        }

        validated.push(CandidateCluster {
            master_start_s: clamped_start,
            master_end_s: clamped_end,
            offset_s: med_off,
            weight_sum,
            window_count: cl.len(),
            max_confidence: max_conf,
            subwin_confirmed,
        });
    }

    // 3. Resolve overlapping Master intervals by keeping higher-evidence clusters
    //    and trimming weaker overlaps cleanly.
    resolve_overlapping_clusters(validated)
}

/// Sweep dense `4.0 s` sub-windows at `2.0 s` hop across `[m_start, m_end]`
/// around `expected_offset_s` and count how many agree within `<= 0.20 s`.
#[allow(clippy::too_many_arguments)]
fn count_dense_agreeing_subwindows<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    m_start: f32,
    m_end: f32,
    expected_offset_s: f32,
    phat_sub: &PhatEngine,
    ws_sub: &mut PhatWorkspace,
    donor_buf: &mut Vec<f32>,
) -> usize {
    let mut hits = 0usize;
    let mut t = m_start;
    while t + SUBWIN_DUR_S <= m_end + 0.05 {
        if let Some((off, conf, psr)) = local_phat_at_offset(
            master,
            donor,
            sample_rate,
            donor_scale_ratio,
            t,
            SUBWIN_DUR_S,
            expected_offset_s,
            0.35,
            phat_sub,
            ws_sub,
            donor_buf,
        ) {
            if conf >= 5.5 && psr >= 1.25 && (off - expected_offset_s).abs() <= SUBWIN_AGREE_TOL_S {
                hits += 1;
            }
        }
        t += SUBWIN_HOP_S;
    }
    hits
}

/// Resolve any overlapping Master spans between validated clusters, preserving
/// the higher-evidence cluster in the overlap region and sorting by `master_start_s`.
fn resolve_overlapping_clusters(mut clusters: Vec<CandidateCluster>) -> Vec<CandidateCluster> {
    if clusters.len() <= 1 {
        return clusters;
    }
    clusters.sort_by(|a, b| a.master_start_s.total_cmp(&b.master_start_s));

    let mut out: Vec<CandidateCluster> = Vec::with_capacity(clusters.len());
    for mut cur in clusters {
        while let Some(prev) = out.last_mut() {
            if cur.master_start_s >= prev.master_end_s {
                break;
            }
            // Same offset overlap -> merge directly.
            if (cur.offset_s - prev.offset_s).abs() <= 0.30 {
                let total_w = prev.weight_sum + cur.weight_sum;
                prev.offset_s =
                    (prev.offset_s * prev.weight_sum + cur.offset_s * cur.weight_sum)
                        / total_w.max(1e-6);
                prev.master_end_s = prev.master_end_s.max(cur.master_end_s);
                prev.weight_sum = total_w;
                prev.window_count += cur.window_count;
                prev.max_confidence = prev.max_confidence.max(cur.max_confidence);
                prev.subwin_confirmed += cur.subwin_confirmed;
                cur.master_start_s = cur.master_end_s;
                break;
            }

            // Different offset overlap: trim boundary between them at the midpoint
            // if both extend well beyond the overlap, or keep the stronger cluster.
            let prev_extends_before = cur.master_start_s - prev.master_start_s >= 4.0;
            let cur_extends_after = cur.master_end_s - prev.master_end_s >= 4.0;
            if prev_extends_before && cur_extends_after {
                let mid = 0.5 * (cur.master_start_s + prev.master_end_s);
                prev.master_end_s = mid;
                cur.master_start_s = mid;
                break;
            } else if cur.weight_sum > prev.weight_sum {
                if cur.master_start_s - prev.master_start_s >= MIN_BLOCK_DUR_S {
                    prev.master_end_s = cur.master_start_s;
                    break;
                } else {
                    out.pop();
                }
            } else {
                cur.master_start_s = prev.master_end_s;
                break;
            }
        }
        if cur.master_end_s - cur.master_start_s >= MIN_BLOCK_DUR_S {
            out.push(cur);
        }
    }
    out
}

/// Guard against spurious distant reordered rescues (`|jump| > cfg.max_segment_jump_s`)
/// caused by repetitive music cues, ambient drones, or duplicate Donor matches:
///
/// For every segment `S` jumping by more than `cfg.max_segment_jump_s`:
/// - Evaluates full-rate `3.0 s` GCC-PHAT (`med_conf`, `med_psr`) and `20 ms` RMS
///   temporal modulation (`max_mod_db = p90 - p20`) across `S`.
/// - Measures Donor overlap fraction against any strictly longer segment (`dur > 1.25 * dur_S`).
/// - Evaluates monotonic continuation of the preceding segment (`prev.donor_offset_s`)
///   across `S`.
///
/// Rejects `S` when:
/// - **Criterion A (Monotonic continuation superior):** continuing `prev` monotonically
///   achieves strong GCC-PHAT (`cont_med_conf >= 20.0`, `cont_med_psr >= 2.50`) clearly
///   beating the distant jump (`cont_med_conf > med_conf * 1.50`). When triggered, extends
///   `prev.master_end_s` forward across its PHAT-confirmed continuation.
/// - **Criterion B (Weak low-modulation / duplicate-Donor distant jump):** `S` fails
///   strong waveform/PHAT lock (`med_conf < 12.0 || med_psr < 1.75`) AND exhibits either
///   low temporal modulation (`max_mod_db < 10.5 dB`, no speech/sharp transients) or
///   substantial Donor reuse (`donor_overlap_frac >= 0.35`).
///
/// Preserves genuine reordered dialogue scenes (`med_conf >> 12`, `med_psr >> 1.75`,
/// `donor_overlap_frac ≈ 0%`) untouched.
pub fn filter_spurious_distant_reordered_segments<S: AnchorSample>(
    segments: &[Segment],
    master: &[S],
    donor: &[S],
    cfg: GlobalMapConfig,
) -> (Vec<Segment>, usize) {
    if segments.len() <= 1 || cfg.sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return (segments.to_vec(), 0);
    }

    let sr = f64::from(cfg.sample_rate);
    let master_dur_s = master.len() as f32 / cfg.sample_rate as f32;
    let donor_logical_dur_s =
        ((donor.len() as f64 / sr) * cfg.donor_scale_ratio.max(0.5)) as f32;
    let jump_thresh = cfg.max_segment_jump_s.max(10.0);

    let win_s_nom = 3.0_f32;
    let win_samps_nom = (f64::from(win_s_nom) * sr).round() as usize;
    let search_r_s = 0.30_f32;
    let donor_samps_nom = win_samps_nom + 2 * (f64::from(search_r_s) * sr).ceil() as usize + 64;
    if win_samps_nom < 512 || win_samps_nom > master.len() {
        return (segments.to_vec(), 0);
    }
    let phat = PhatEngine::new(win_samps_nom, donor_samps_nom, cfg.sample_rate);
    let mut ws = phat.make_workspace();
    let mut donor_buf = Vec::new();

    let eval_span_phat = |m_start: f32,
                          m_end: f32,
                          offset_s: f32,
                          ws: &mut PhatWorkspace,
                          donor_buf: &mut Vec<f32>|
     -> (f32, f32, f32, f32) {
        let dur = (m_end - m_start).max(0.0);
        if dur < win_s_nom {
            return (0.0, 0.0, 0.0, m_start);
        }
        let span_hi = (m_start + 20.0).min(m_end).min(master_dur_s);
        let mut confs: Vec<f32> = Vec::new();
        let mut psrs: Vec<f32> = Vec::new();
        let mut max_mod = 0.0_f32;
        let mut last_confirmed_end = m_start;
        let mut t = m_start;
        while t + win_s_nom <= span_hi + 0.05 {
            let qt = t.min(span_hi - win_s_nom).max(m_start);
            let m0 = (f64::from(qt) * sr).round() as usize;
            if m0 + win_samps_nom <= master.len() {
                let m_slice = &master[m0..m0 + win_samps_nom];
                max_mod = max_mod.max(window_20ms_dynamic_mod_db(m_slice, cfg.sample_rate));
                if let Some((off, conf, psr)) = local_phat_at_offset(
                    master,
                    donor,
                    cfg.sample_rate,
                    cfg.donor_scale_ratio,
                    qt,
                    win_s_nom,
                    offset_s,
                    search_r_s,
                    &phat,
                    ws,
                    donor_buf,
                ) {
                    if (off - offset_s).abs() <= 0.12 {
                        confs.push(conf);
                        psrs.push(psr);
                        if conf >= 20.0 && psr >= 2.50 {
                            last_confirmed_end = last_confirmed_end.max(qt + win_s_nom);
                        }
                    } else {
                        confs.push(0.0);
                        psrs.push(1.0);
                    }
                }
            }
            t += 1.8;
        }
        if confs.is_empty() {
            return (0.0, 0.0, max_mod, last_confirmed_end);
        }
        let med_c = median_f32(&mut confs);
        let med_p = median_f32(&mut psrs);
        (med_c, med_p, max_mod, last_confirmed_end)
    };

    // Identify non-backbone (genuinely reordered) segments via weighted LIS on Donor time.
    // Backbone segments (even after returning from a reordered block with a large jump,
    // e.g. returning from `23:38..25:25` to `25:34..26:08` at `-309.63s`) must NEVER be
    // discarded as spurious distant reordered segments.
    let reordered_indices: std::collections::HashSet<usize> =
        detect_reordered_scenes(segments, cfg.donor_scale_ratio)
            .into_iter()
            .map(|r| r.segment_index)
            .collect();

    let mut out: Vec<Segment> = Vec::with_capacity(segments.len());
    let mut rejected = 0usize;

    for (idx, &seg) in segments.iter().enumerate() {
        let dur = (seg.master_end_s - seg.master_start_s).max(0.0);
        let prev_seg = out.last().copied();
        let next_seg = segments.get(idx + 1).copied();
        let jump_from_prev = prev_seg.map(|p| (seg.donor_offset_s - p.donor_offset_s).abs());
        let jump_to_next = next_seg.map(|n| (n.donor_offset_s - seg.donor_offset_s).abs());
        let is_distant_jump = jump_from_prev.is_some_and(|j| j > jump_thresh)
            || (prev_seg.is_none() && jump_to_next.is_some_and(|j| j > jump_thresh));

        if !reordered_indices.contains(&idx) || !is_distant_jump || dur < win_s_nom {
            out.push(seg);
            continue;
        }

        let (med_c, med_psr, max_mod_db, _) = eval_span_phat(
            seg.master_start_s,
            seg.master_end_s,
            seg.donor_offset_s,
            &mut ws,
            &mut donor_buf,
        );

        // Compute Donor overlap fraction with any strictly longer segment in the map.
        let seg_d0 = seg.master_start_s + seg.donor_offset_s;
        let seg_d1 = seg.master_end_s + seg.donor_offset_s;
        let mut max_donor_ov_frac = 0.0_f32;
        for (j, other) in segments.iter().enumerate() {
            if j == idx {
                continue;
            }
            let other_dur = (other.master_end_s - other.master_start_s).max(0.0);
            if other_dur <= dur * 1.25 {
                continue;
            }
            let od0 = other.master_start_s + other.donor_offset_s;
            let od1 = other.master_end_s + other.donor_offset_s;
            let ov = (seg_d1.min(od1) - seg_d0.max(od0)).max(0.0);
            max_donor_ov_frac = max_donor_ov_frac.max(ov / dur.max(0.1));
        }

        // Check monotonic continuation from `prev_seg` across `seg` (and any short gap between them).
        let (cont_med_c, cont_med_psr, cont_end_s) = if let Some(prev) = prev_seg {
            let cont_start = prev.master_end_s.min(seg.master_start_s);
            let cont_d0 = cont_start + prev.donor_offset_s;
            let cont_d1 = seg.master_end_s + prev.donor_offset_s;
            if cont_d0 >= 0.0 && cont_d1 <= donor_logical_dur_s && seg.master_start_s - prev.master_end_s <= 15.0 {
                let (cc, cp, _, c_end) = eval_span_phat(
                    seg.master_start_s,
                    seg.master_end_s,
                    prev.donor_offset_s,
                    &mut ws,
                    &mut donor_buf,
                );
                (cc, cp, c_end)
            } else {
                (0.0, 0.0, prev.master_end_s)
            }
        } else {
            (0.0, 0.0, 0.0)
        };

        let beaten_by_continuation =
            cont_med_c >= 20.0 && cont_med_psr >= 2.50 && cont_med_c > med_c * 1.50;
        let heavy_donor_dup_spurious =
            max_donor_ov_frac >= 0.40 && (med_c < 18.0 || med_psr < 2.20 || max_mod_db < 10.5);
        let weak_low_mod_spurious = med_c < 10.5 && med_psr < 1.85 && max_mod_db < 10.5;

        if beaten_by_continuation || heavy_donor_dup_spurious || weak_low_mod_spurious {
            tracing::info!(
                start_s = format!("{:.2}", seg.master_start_s),
                end_s = format!("{:.2}", seg.master_end_s),
                offset_s = format!("{:+.2}", seg.donor_offset_s),
                med_conf = format!("{:.1}", med_c),
                med_psr = format!("{:.2}", med_psr),
                max_mod_db = format!("{:.1}", max_mod_db),
                donor_overlap_pct = format!("{:.0}%", max_donor_ov_frac * 100.0),
                cont_med_conf = format!("{:.1}", cont_med_c),
                beaten_by_continuation,
                "rejecting spurious distant reordered segment"
            );
            if beaten_by_continuation {
                if let Some(prev_mut) = out.last_mut() {
                    let max_ext = next_seg
                        .map(|n| n.master_start_s)
                        .unwrap_or(master_dur_s)
                        .min(donor_logical_dur_s - prev_mut.donor_offset_s);
                    let extended_end = cont_end_s.min(max_ext);
                    if extended_end > prev_mut.master_end_s + 0.5 {
                        prev_mut.master_end_s = extended_end;
                    }
                }
            }
            rejected += 1;
            continue;
        }

        out.push(seg);
    }

    (out, rejected)
}

/// Minimum duration (seconds) below which an isolated / jump-incoherent segment
/// without strong correlation support is pruned in `--reordered-scenes` mode.
pub const REORDERED_MICRO_ISLAND_MAX_DUR_S: f32 = 2.5;

/// Optional per-segment correlation evidence used to break ties and score
/// competitors during Donor-interval collision resolution and micro-island pruning.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SegmentEvidence {
    pub med_conf: f32,
    pub med_psr: f32,
    pub med_env_corr: f32,
    pub max_mod_db: f32,
}

impl SegmentEvidence {
    /// Returns `true` when this evidence represents a decisively strong,
    /// waveform-confirmed match (sufficient to retain a short monotonic island).
    pub fn is_strong_micro_support(&self) -> bool {
        self.med_conf >= 24.0 && self.med_psr >= 2.50 && self.med_env_corr >= 0.35
    }

    /// Bounded `[0.0 .. 40.0]` quality score combining GCC-PHAT SNR, peak-to-second
    /// ratio, and 10 ms temporal envelope correlation.
    fn quality_score(self) -> f32 {
        let conf_pts = (self.med_conf.clamp(0.0, 40.0) / 40.0) * 18.0;
        let psr_pts = ((self.med_psr - 1.0).clamp(0.0, 4.0) / 4.0) * 12.0;
        let env_pts = self.med_env_corr.clamp(0.0, 1.0) * 10.0;
        conf_pts + psr_pts + env_pts
    }
}

/// Summary of Donor-interval collision resolution in `--reordered-scenes` mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DonorCollisionStats {
    pub evicted_clones: usize,
    pub trimmed_clones: usize,
    pub evicted_cluster_companions: usize,
}

/// Combined summary of Donor collision resolution and spurious micro-island pruning.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReorderedCleanupStats {
    pub collisions: DonorCollisionStats,
    pub pruned_micro_islands: usize,
}

impl ReorderedCleanupStats {
    pub fn total_modified(self) -> usize {
        self.collisions.evicted_clones
            + self.collisions.trimmed_clones
            + self.collisions.evicted_cluster_companions
            + self.pruned_micro_islands
    }
}

/// Returns `true` when two Donor-time intervals `(d0_a, d1_a)` and `(d0_b, d1_b)`
/// represent a duplicate Donor-interval collision (as opposed to tiny boundary jitter
/// or a monotonic adjacent Master-insertion overhang prior to edge refinement).
fn donor_intervals_collide(
    idx_a: usize,
    seg_a: Segment,
    d0_a: f32,
    d1_a: f32,
    idx_b: usize,
    seg_b: Segment,
    d0_b: f32,
    d1_b: f32,
) -> bool {
    let ov = (d1_a.min(d1_b) - d0_a.max(d0_b)).max(0.0);
    if ov < 1.5 {
        return false;
    }
    let dur_a = (d1_a - d0_a).max(0.0);
    let dur_b = (d1_b - d0_b).max(0.0);
    let min_dur = dur_a.min(dur_b);
    if min_dur <= 1e-3 {
        return false;
    }

    let (lo_idx, hi_idx, lo_d0, lo_d1, hi_d0, hi_d1) = if idx_a < idx_b {
        (idx_a, idx_b, d0_a, d1_a, d0_b, d1_b)
    } else {
        (idx_b, idx_a, d0_b, d1_b, d0_a, d1_a)
    };
    let is_adjacent = hi_idx == lo_idx + 1;
    let adjacent_monotonic = is_adjacent && hi_d0 > lo_d0 + 1.0 && hi_d1 > lo_d1 + 1.0;

    if adjacent_monotonic {
        // Adjacent monotonically-advancing segments (e.g. a negative-delta Master
        // insertion before or right at edge trimming) are only a duplicate loop when
        // nearly half of the shorter segment repeats the exact same Donor audio.
        let _ = (seg_a, seg_b);
        ov >= 3.0 && ov >= 0.45 * min_dur
    } else {
        ov >= 0.25 * min_dur || ov >= 6.0
    }
}

/// Subtract a list of already-claimed Donor intervals from `[d0, d1]`, returning
/// the remaining unclaimed contiguous sub-intervals in ascending order.
fn subtract_donor_intervals(d0: f32, d1: f32, claimed: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut pieces = vec![(d0, d1)];
    for &(c0, c1) in claimed {
        if c1 <= d0 || c0 >= d1 {
            continue;
        }
        let mut next = Vec::with_capacity(pieces.len() + 1);
        for (p0, p1) in pieces {
            if c1 <= p0 || c0 >= p1 {
                next.push((p0, p1));
            } else {
                if c0 > p0 {
                    next.push((p0, c0));
                }
                if c1 < p1 {
                    next.push((c1, p1));
                }
            }
        }
        pieces = next;
        if pieces.is_empty() {
            break;
        }
    }
    pieces
}

/// Resolve duplicate Donor-interval collisions exclusively in `--reordered-scenes` mode.
///
/// When two or more segments claim the same Donor-time interval (typical of repetitive
/// credits/theme music falsely matching an exclusive Master scene, or looping blocks
/// inside end credits):
/// 1. Scores every competitor by combined evidence: continuous duration, optional
///    correlation quality (`evidence`), monotonic/temporal coherence with the Master
///    neighborhood backbone (strongly penalizing extreme jumps and chronological
///    inversions), and fragmentation penalty for erratic multi-jump remote clusters.
/// 2. Greedily awards each Donor interval to its highest-scoring claimant, discarding
///    (or trimming when only a minor edge overlapped) lower-scoring clones.
/// 3. Sweeps any surviving companion fragments belonging to an erratically fragmented
///    remote cluster (`min_dev > 360 s`) whose siblings were evicted by external winners
///    in the same Donor neighborhood.
///
/// Segments whose Donor intervals do not collide with any other segment (such as genuine
/// reordered scenes that moved to a different position without duplicating) are never
/// modified.
pub fn resolve_donor_interval_collisions(
    segments: &[Segment],
    evidence: Option<&[SegmentEvidence]>,
    donor_scale_ratio: f64,
) -> (Vec<Segment>, DonorCollisionStats) {
    let n = segments.len();
    if n <= 1 {
        return (segments.to_vec(), DonorCollisionStats::default());
    }

    let inv_scale = 1.0 / donor_scale_ratio.max(0.5);
    let scale = donor_scale_ratio.max(0.5);
    let d0: Vec<f32> = segments
        .iter()
        .map(|s| ((f64::from(s.master_start_s) + f64::from(s.donor_offset_s)) * inv_scale) as f32)
        .collect();
    let d1: Vec<f32> = segments
        .iter()
        .map(|s| ((f64::from(s.master_end_s) + f64::from(s.donor_offset_s)) * inv_scale) as f32)
        .collect();
    let dur: Vec<f32> = segments
        .iter()
        .map(|s| (s.master_end_s - s.master_start_s).max(0.0))
        .collect();

    // 1. Detect pairwise Donor collisions.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut any_collision = false;
    for i in 0..n {
        for j in (i + 1)..n {
            if donor_intervals_collide(
                i,
                segments[i],
                d0[i],
                d1[i],
                j,
                segments[j],
                d0[j],
                d1[j],
            ) {
                adj[i].push(j);
                adj[j].push(i);
                any_collision = true;
            }
        }
    }
    if !any_collision {
        return (segments.to_vec(), DonorCollisionStats::default());
    }

    // 2. Connected components of the collision graph so a competitor is scored
    //    against clean backbone neighbors outside its own conflict group.
    let mut comp_id = vec![usize::MAX; n];
    let mut next_comp = 0usize;
    let mut stack = Vec::new();
    for i in 0..n {
        if comp_id[i] != usize::MAX {
            continue;
        }
        comp_id[i] = next_comp;
        stack.push(i);
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if comp_id[v] == usize::MAX {
                    comp_id[v] = next_comp;
                    stack.push(v);
                }
            }
        }
        next_comp += 1;
    }

    // 3. Identify weighted-LIS monotonic backbone.
    let reordered_set: std::collections::HashSet<usize> =
        detect_reordered_scenes(segments, donor_scale_ratio)
            .into_iter()
            .map(|r| r.segment_index)
            .collect();
    let in_backbone: Vec<bool> = (0..n).map(|i| !reordered_set.contains(&i)).collect();

    // Helper: nearest clean reference neighbors (preferring backbone segments outside
    // `comp_id[i]`, falling back to any segment outside `comp_id[i]`).
    let find_ref_neighbors = |i: usize| -> (Option<usize>, Option<usize>) {
        let mut left_bb = None;
        for k in (0..i).rev() {
            if comp_id[k] != comp_id[i] && in_backbone[k] {
                left_bb = Some(k);
                break;
            }
        }
        let mut right_bb = None;
        for k in (i + 1)..n {
            if comp_id[k] != comp_id[i] && in_backbone[k] {
                right_bb = Some(k);
                break;
            }
        }
        if left_bb.is_some() || right_bb.is_some() {
            return (left_bb, right_bb);
        }
        let left_any = (0..i).rev().find(|&k| comp_id[k] != comp_id[i]);
        let right_any = ((i + 1)..n).find(|&k| comp_id[k] != comp_id[i]);
        (left_any, right_any)
    };

    // Precompute backbone offset deviation for every segment.
    let mut backbone_dev = vec![0.0_f32; n];
    let mut ref_neighbors: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(n);
    for i in 0..n {
        let (l_ref, r_ref) = find_ref_neighbors(i);
        ref_neighbors.push((l_ref, r_ref));
        backbone_dev[i] = match (l_ref, r_ref) {
            (Some(l), Some(r)) => (segments[i].donor_offset_s - segments[l].donor_offset_s)
                .abs()
                .min((segments[i].donor_offset_s - segments[r].donor_offset_s).abs()),
            (Some(l), None) => (segments[i].donor_offset_s - segments[l].donor_offset_s).abs(),
            (None, Some(r)) => (segments[i].donor_offset_s - segments[r].donor_offset_s).abs(),
            (None, None) => 0.0,
        };
    }

    // 4. Identify contiguous remote clusters (off-backbone segments with large deviation
    //    `> 180 s` grouped closely in Master time and targeting the same remote Donor region).
    struct RemoteCluster {
        members: Vec<usize>,
        internal_jumps: usize,
        sign_reversals: usize,
        all_extreme: bool,
    }
    let mut remote_cluster_of: Vec<Option<usize>> = vec![None; n];
    let mut remote_clusters: Vec<RemoteCluster> = Vec::new();
    {
        let mut idx = 0usize;
        while idx < n {
            if in_backbone[idx] || backbone_dev[idx] <= 180.0 {
                idx += 1;
                continue;
            }
            let mut members = vec![idx];
            let mut min_d = d0[idx];
            let mut max_d = d1[idx];
            let mut j = idx + 1;
            while j < n {
                if in_backbone[j] || backbone_dev[j] <= 180.0 {
                    break;
                }
                let prev = *members.last().unwrap();
                let m_gap = segments[j].master_start_s - segments[prev].master_end_s;
                let cand_min_d = min_d.min(d0[j]);
                let cand_max_d = max_d.max(d1[j]);
                let prev_mid = 0.5 * (d0[prev] + d1[prev]);
                let cur_mid = 0.5 * (d0[j] + d1[j]);
                if m_gap <= 45.0
                    && (cand_max_d - cand_min_d <= 350.0 || (cur_mid - prev_mid).abs() <= 250.0)
                {
                    members.push(j);
                    min_d = cand_min_d;
                    max_d = cand_max_d;
                    j += 1;
                } else {
                    break;
                }
            }

            let mut internal_jumps = 0usize;
            let mut sign_reversals = 0usize;
            let mut last_jump_sign = 0.0_f32;
            for w in members.windows(2) {
                let delta = segments[w[1]].donor_offset_s - segments[w[0]].donor_offset_s;
                if delta.abs() > 10.0 {
                    internal_jumps += 1;
                    let sign = delta.signum();
                    if last_jump_sign != 0.0 && sign * last_jump_sign < 0.0 {
                        sign_reversals += 1;
                    }
                    last_jump_sign = sign;
                }
            }
            let all_extreme = members.iter().all(|&m| backbone_dev[m] > 360.0);
            let cid = remote_clusters.len();
            for &m in &members {
                remote_cluster_of[m] = Some(cid);
            }
            remote_clusters.push(RemoteCluster {
                members,
                internal_jumps,
                sign_reversals,
                all_extreme,
            });
            idx = j;
        }
    }

    // 5. Score every segment combining duration, optional correlation evidence,
    //    neighborhood temporal/monotonic coherence, LIS membership, and anti-fragmentation.
    let mut scores = vec![0.0_f32; n];
    for i in 0..n {
        let dur_score = 8.0 * (1.0 + dur[i].min(180.0)).ln();
        let ev_score = evidence
            .and_then(|ev| ev.get(i))
            .map_or(0.0, |e| e.quality_score());

        let min_dev = backbone_dev[i];
        let mut coh_score = 25.0 / (1.0 + min_dev / 60.0);
        if min_dev > 360.0 {
            coh_score -= 15.0 * (min_dev / 360.0).ln().min(3.5);
        }

        let (l_ref, r_ref) = ref_neighbors[i];
        let mono_left = l_ref.is_none_or(|l| d0[i] >= d1[l] - 10.0);
        let mono_right = r_ref.is_none_or(|r| d1[i] <= d0[r] + 10.0);
        let mono_score = match (mono_left, mono_right) {
            (true, true) => 15.0,
            (false, false) => -15.0,
            _ => -10.0,
        };

        let lis_bonus = if in_backbone[i] { 8.0 } else { 0.0 };

        let frag_penalty = if let Some(cid) = remote_cluster_of[i] {
            let cl = &remote_clusters[cid];
            if cl.members.len() >= 2 && cl.internal_jumps >= 1 {
                ((cl.internal_jumps as f32) * 6.0 + (cl.sign_reversals as f32) * 8.0).min(40.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        scores[i] = dur_score + ev_score + coh_score + mono_score + lis_bonus - frag_penalty;
    }

    // 6. Greedy Winner-Takes-Donor pass in descending score order.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .total_cmp(&scores[a])
            .then_with(|| dur[b].total_cmp(&dur[a]))
            .then_with(|| a.cmp(&b))
    });

    let mut kept_seg: Vec<Option<Segment>> = vec![None; n];
    let mut claimed: Vec<(f32, f32, usize)> = Vec::with_capacity(n);
    let mut evicted_by_external = vec![false; n];
    let mut stats = DonorCollisionStats::default();

    for i in order {
        let mut colliding_intervals: Vec<(f32, f32)> = Vec::new();
        let mut hit_external = false;
        for &(cd0, cd1, w) in &claimed {
            if donor_intervals_collide(i, segments[i], d0[i], d1[i], w, segments[w], cd0, cd1) {
                colliding_intervals.push((cd0, cd1));
                if remote_cluster_of[i].is_none() || remote_cluster_of[i] != remote_cluster_of[w] {
                    hit_external = true;
                }
            }
        }

        if colliding_intervals.is_empty() {
            kept_seg[i] = Some(segments[i]);
            claimed.push((d0[i], d1[i], i));
            continue;
        }

        // Compute remaining unclaimed Donor sub-interval(s).
        let pieces = subtract_donor_intervals(d0[i], d1[i], &colliding_intervals);
        let best_piece = pieces
            .into_iter()
            .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)));
        let total_unclaimed: f32 = best_piece.map_or(0.0, |(p0, p1)| (p1 - p0).max(0.0));
        let orig_donor_dur = (d1[i] - d0[i]).max(1e-3);
        let overlap_frac = 1.0 - (total_unclaimed / orig_donor_dur).clamp(0.0, 1.0);

        let discard = best_piece.is_none()
            || total_unclaimed < 6.0
            || total_unclaimed < 0.50 * orig_donor_dur
            || scores[i] < 0.0
            || (!in_backbone[i] && overlap_frac >= 0.45);

        if discard {
            stats.evicted_clones += 1;
            if hit_external {
                evicted_by_external[i] = true;
            }
            tracing::info!(
                seg_idx = i,
                master_start_s = format!("{:.2}", segments[i].master_start_s),
                master_end_s = format!("{:.2}", segments[i].master_end_s),
                donor_start_s = format!("{:.2}", d0[i]),
                donor_end_s = format!("{:.2}", d1[i]),
                offset_s = format!("{:+.2}", segments[i].donor_offset_s),
                score = format!("{:.1}", scores[i]),
                overlap_pct = format!("{:.0}%", overlap_frac * 100.0),
                "evicting duplicate Donor-interval clone in --reordered-scenes"
            );
        } else if let Some((rem_d0, rem_d1)) = best_piece {
            let new_m_start = ((f64::from(rem_d0) * scale) - f64::from(segments[i].donor_offset_s))
                .max(f64::from(segments[i].master_start_s)) as f32;
            let new_m_end = ((f64::from(rem_d1) * scale) - f64::from(segments[i].donor_offset_s))
                .min(f64::from(segments[i].master_end_s)) as f32;
            if new_m_end - new_m_start >= 6.0 {
                let trimmed = Segment {
                    master_start_s: new_m_start,
                    master_end_s: new_m_end,
                    donor_offset_s: segments[i].donor_offset_s,
                };
                kept_seg[i] = Some(trimmed);
                claimed.push((rem_d0, rem_d1, i));
                stats.trimmed_clones += 1;
                tracing::info!(
                    seg_idx = i,
                    orig_start_s = format!("{:.2}", segments[i].master_start_s),
                    orig_end_s = format!("{:.2}", segments[i].master_end_s),
                    trimmed_start_s = format!("{:.2}", new_m_start),
                    trimmed_end_s = format!("{:.2}", new_m_end),
                    offset_s = format!("{:+.2}", segments[i].donor_offset_s),
                    score = format!("{:.1}", scores[i]),
                    "trimmed overlapping Donor-interval edge in --reordered-scenes"
                );
            } else {
                stats.evicted_clones += 1;
                if hit_external {
                    evicted_by_external[i] = true;
                }
            }
        }
    }

    // 7. Fragmented Remote Cluster Companion Cleanup:
    //    If an erratically fragmented remote cluster (`min_dev > 360 s`, internal jumps > 10 s)
    //    lost >= 25% of its duration to external Donor-collision winners (e.g. opening clones
    //    colliding with real end credits), sweep any surviving fragment in the same remote
    //    Donor neighborhood (e.g. a fragment that happened to land inside a gap between end-credit
    //    segments). Genuine reordered scenes have 0 externally evicted siblings and are untouched.
    for cl in &remote_clusters {
        if cl.members.len() < 2 || cl.internal_jumps == 0 || !cl.all_extreme {
            continue;
        }
        let total_dur: f32 = cl.members.iter().map(|&m| dur[m]).sum();
        let mut ext_evicted_dur = 0.0_f32;
        let mut ev_d0 = f32::INFINITY;
        let mut ev_d1 = f32::NEG_INFINITY;
        for &m in &cl.members {
            if evicted_by_external[m] {
                ext_evicted_dur += dur[m];
                ev_d0 = ev_d0.min(d0[m]);
                ev_d1 = ev_d1.max(d1[m]);
            }
        }
        if ext_evicted_dur > 0.0 && ext_evicted_dur >= 0.25 * total_dur.max(1e-3) {
            for &m in &cl.members {
                if kept_seg[m].is_some() && d1[m] >= ev_d0 - 45.0 && d0[m] <= ev_d1 + 45.0 {
                    kept_seg[m] = None;
                    stats.evicted_cluster_companions += 1;
                    tracing::info!(
                        seg_idx = m,
                        master_start_s = format!("{:.2}", segments[m].master_start_s),
                        master_end_s = format!("{:.2}", segments[m].master_end_s),
                        donor_start_s = format!("{:.2}", d0[m]),
                        donor_end_s = format!("{:.2}", d1[m]),
                        offset_s = format!("{:+.2}", segments[m].donor_offset_s),
                        "evicting companion fragment of collision-evicted remote cluster"
                    );
                }
            }
        }
    }

    let mut out: Vec<Segment> = kept_seg.into_iter().flatten().collect();
    if out.is_empty() {
        // Defensive invariant: never return an empty map for non-empty input.
        let best_idx = (0..n)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| dur[a].total_cmp(&dur[b])))
            .unwrap_or(0);
        out.push(segments[best_idx]);
    } else {
        out.sort_by(|a, b| a.master_start_s.total_cmp(&b.master_start_s));
    }

    (out, stats)
}

/// Remove very short (`< REORDERED_MICRO_ISLAND_MAX_DUR_S`, `2.5 s`) spurious isolated
/// micro-segments in `--reordered-scenes` mode when they lack strong correlation support
/// and are surrounded by gaps (`>= 0.50 s`) or incoherent jumps (`|Δoff| > 1.5 s`), or
/// jump non-monotonically off the Donor backbone.
///
/// Segments `>= 2.5 s` and monotonic micro-segments with strong waveform confirmation
/// (or sitting continuously on a neighbor's offset plateau) are preserved intact.
pub fn prune_spurious_reordered_micro_islands(
    segments: &[Segment],
    evidence: Option<&[SegmentEvidence]>,
    donor_scale_ratio: f64,
    master_dur_s: f32,
) -> (Vec<Segment>, usize) {
    let n = segments.len();
    if n <= 1 {
        return (segments.to_vec(), 0);
    }

    let reordered_set: std::collections::HashSet<usize> =
        detect_reordered_scenes(segments, donor_scale_ratio)
            .into_iter()
            .map(|r| r.segment_index)
            .collect();

    let mut out = Vec::with_capacity(n);
    let mut pruned = 0usize;

    for (idx, &seg) in segments.iter().enumerate() {
        let dur = (seg.master_end_s - seg.master_start_s).max(0.0);
        if dur >= REORDERED_MICRO_ISLAND_MAX_DUR_S {
            out.push(seg);
            continue;
        }

        let prev = idx.checked_sub(1).map(|p| segments[p]);
        let next = segments.get(idx + 1).copied();
        let prev_gap = prev
            .map(|p| (seg.master_start_s - p.master_end_s).max(0.0))
            .unwrap_or(seg.master_start_s.max(0.0));
        let next_gap = next
            .map(|nx| (nx.master_start_s - seg.master_end_s).max(0.0))
            .unwrap_or((master_dur_s - seg.master_end_s).max(0.0));
        let jump_prev = prev.map(|p| (seg.donor_offset_s - p.donor_offset_s).abs());
        let jump_next = next.map(|nx| (nx.donor_offset_s - seg.donor_offset_s).abs());

        let is_off_backbone = reordered_set.contains(&idx);
        let min_jump = match (jump_prev, jump_next) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => 0.0,
        };

        let left_incoherent = prev_gap >= 0.50 || jump_prev.is_none_or(|j| j > 1.5);
        let right_incoherent = next_gap >= 0.50 || jump_next.is_none_or(|j| j > 1.5);
        let surrounded_by_gaps = prev_gap >= 0.50 && next_gap >= 0.50;
        let same_plateau_both =
            jump_prev.is_some_and(|j| j <= 0.15) && jump_next.is_some_and(|j| j <= 0.15);

        let isolated_or_incoherent = is_off_backbone
            || (left_incoherent && right_incoherent && !same_plateau_both)
            || (surrounded_by_gaps && !same_plateau_both);

        let strong_monotonic_support = !is_off_backbone
            && min_jump <= 25.0
            && evidence
                .and_then(|ev| ev.get(idx))
                .is_some_and(SegmentEvidence::is_strong_micro_support);

        if isolated_or_incoherent && !strong_monotonic_support {
            pruned += 1;
            tracing::info!(
                seg_idx = idx,
                start_s = format!("{:.2}", seg.master_start_s),
                end_s = format!("{:.2}", seg.master_end_s),
                dur_s = format!("{:.2}", dur),
                offset_s = format!("{:+.2}", seg.donor_offset_s),
                prev_gap_s = format!("{:.2}", prev_gap),
                next_gap_s = format!("{:.2}", next_gap),
                off_backbone = is_off_backbone,
                "pruning spurious micro-island in --reordered-scenes"
            );
            continue;
        }
        out.push(seg);
    }

    if out.is_empty() {
        let longest_idx = (0..n)
            .max_by(|&a, &b| {
                (segments[a].master_end_s - segments[a].master_start_s)
                    .total_cmp(&(segments[b].master_end_s - segments[b].master_start_s))
            })
            .unwrap_or(0);
        out.push(segments[longest_idx]);
        pruned = n.saturating_sub(1);
    }

    (out, pruned)
}

/// Probe lightweight GCC-PHAT + 10 ms envelope correlation evidence for a single
/// segment without allocating any extra audio buffers.
#[allow(clippy::too_many_arguments)]
fn probe_segment_audio_evidence<S: AnchorSample>(
    seg: Segment,
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    phat_std: &PhatEngine,
    ws_std: &mut PhatWorkspace,
    std_win_s: f32,
    donor_buf: &mut Vec<f32>,
) -> SegmentEvidence {
    let dur = (seg.master_end_s - seg.master_start_s).max(0.0);
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 || dur < 0.75 {
        return SegmentEvidence::default();
    }
    let sr = f64::from(sample_rate);
    let search_r_s = 0.25_f32;

    let (win_s, short_engine_opt) = if dur >= std_win_s {
        (std_win_s, None)
    } else {
        let ws_s = (dur * 0.85).clamp(0.75, std_win_s);
        let w_samps = (f64::from(ws_s) * sr).round() as usize;
        let d_samps = w_samps + 2 * (f64::from(search_r_s) * sr).ceil() as usize + 64;
        if w_samps < 512 || w_samps > master.len() {
            return SegmentEvidence::default();
        }
        let eng = PhatEngine::new(w_samps, d_samps, sample_rate);
        let ws = eng.make_workspace();
        (ws_s, Some((eng, ws)))
    };

    let win_samps = (f64::from(win_s) * sr).round() as usize;
    if win_samps < 512 || win_samps > master.len() {
        return SegmentEvidence::default();
    }

    let max_probes = 6usize;
    let span = (dur - win_s).max(0.0);
    let n_probes = if span < 0.25 {
        1
    } else {
        ((span / win_s).ceil() as usize + 1).clamp(2, max_probes)
    };

    let mut confs = Vec::with_capacity(n_probes);
    let mut psrs = Vec::with_capacity(n_probes);
    let mut envs = Vec::with_capacity(n_probes);
    let mut max_mod = 0.0_f32;

    let mut short_engine_opt = short_engine_opt;
    for p in 0..n_probes {
        let frac = if n_probes == 1 {
            0.0
        } else {
            p as f32 / (n_probes - 1) as f32
        };
        let qt = seg.master_start_s + frac * span;
        let m0 = (f64::from(qt) * sr).round() as usize;
        if m0 + win_samps > master.len() {
            continue;
        }
        let m_slice = &master[m0..m0 + win_samps];
        if rms_dbfs(m_slice) < QUERY_SILENCE_FLOOR_DB {
            continue;
        }
        max_mod = max_mod.max(window_20ms_dynamic_mod_db(m_slice, sample_rate));

        let phat_res = match short_engine_opt.as_mut() {
            Some((eng, ws)) => local_phat_at_offset(
                master,
                donor,
                sample_rate,
                donor_scale_ratio,
                qt,
                win_s,
                seg.donor_offset_s,
                search_r_s,
                eng,
                ws,
                donor_buf,
            ),
            None => local_phat_at_offset(
                master,
                donor,
                sample_rate,
                donor_scale_ratio,
                qt,
                win_s,
                seg.donor_offset_s,
                search_r_s,
                phat_std,
                ws_std,
                donor_buf,
            ),
        };
        if let Some((off, conf, psr)) = phat_res {
            if (off - seg.donor_offset_s).abs() <= 0.15 {
                let env_c = window_10ms_env_corr(
                    master,
                    donor,
                    sample_rate,
                    donor_scale_ratio,
                    qt,
                    win_s,
                    off,
                );
                confs.push(conf);
                psrs.push(psr);
                envs.push(env_c);
            } else {
                confs.push(0.0);
                psrs.push(1.0);
                envs.push(0.0);
            }
        }
    }

    if confs.is_empty() {
        return SegmentEvidence {
            max_mod_db: max_mod,
            ..SegmentEvidence::default()
        };
    }

    SegmentEvidence {
        med_conf: median_f32(&mut confs),
        med_psr: median_f32(&mut psrs),
        med_env_corr: median_f32(&mut envs),
        max_mod_db: max_mod,
    }
}

/// High-level `--reordered-scenes` cleanup combining Donor-interval collision
/// resolution and spurious micro-island pruning.
///
/// Only evaluates lightweight local GCC-PHAT probes on segments actually participating
/// in a Donor collision or shorter than `REORDERED_MICRO_ISLAND_MAX_DUR_S` (`2.5 s`),
/// keeping CPU overhead negligible and zero extra audio allocations.
pub fn deduplicate_and_prune_reordered_segments<S: AnchorSample>(
    segments: &[Segment],
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    master_dur_s: f32,
) -> (Vec<Segment>, ReorderedCleanupStats) {
    let n = segments.len();
    if n <= 1 {
        return (segments.to_vec(), ReorderedCleanupStats::default());
    }

    let inv_scale = 1.0 / donor_scale_ratio.max(0.5);
    let d0: Vec<f32> = segments
        .iter()
        .map(|s| ((f64::from(s.master_start_s) + f64::from(s.donor_offset_s)) * inv_scale) as f32)
        .collect();
    let d1: Vec<f32> = segments
        .iter()
        .map(|s| ((f64::from(s.master_end_s) + f64::from(s.donor_offset_s)) * inv_scale) as f32)
        .collect();

    let mut need_probe = vec![false; n];
    let mut any_probe = false;
    for i in 0..n {
        if segments[i].master_end_s - segments[i].master_start_s < REORDERED_MICRO_ISLAND_MAX_DUR_S {
            need_probe[i] = true;
            any_probe = true;
        }
        for j in (i + 1)..n {
            if donor_intervals_collide(
                i,
                segments[i],
                d0[i],
                d1[i],
                j,
                segments[j],
                d0[j],
                d1[j],
            ) {
                need_probe[i] = true;
                need_probe[j] = true;
                any_probe = true;
            }
        }
    }

    if !any_probe {
        return (segments.to_vec(), ReorderedCleanupStats::default());
    }

    let evidence_vec: Option<Vec<SegmentEvidence>> = if sample_rate > 0
        && !master.is_empty()
        && donor.len() >= 2
    {
        let sr = f64::from(sample_rate);
        let std_win_s = 2.5_f32;
        let std_win_samps = (f64::from(std_win_s) * sr).round() as usize;
        let std_donor_samps = std_win_samps + 2 * (0.25 * sr).ceil() as usize + 64;
        if std_win_samps >= 512 && std_win_samps <= master.len() {
            let phat_std = PhatEngine::new(std_win_samps, std_donor_samps, sample_rate);
            let mut ws_std = phat_std.make_workspace();
            let mut donor_buf = Vec::new();
            let mut evs = vec![SegmentEvidence::default(); n];
            for i in 0..n {
                if need_probe[i] {
                    evs[i] = probe_segment_audio_evidence(
                        segments[i],
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                        &phat_std,
                        &mut ws_std,
                        std_win_s,
                        &mut donor_buf,
                    );
                }
            }
            Some(evs)
        } else {
            None
        }
    } else {
        None
    };

    let (deduped, collisions) =
        resolve_donor_interval_collisions(segments, evidence_vec.as_deref(), donor_scale_ratio);

    // Map evidence to surviving segments for the micro-island pruning pass.
    let dedup_ev: Option<Vec<SegmentEvidence>> = evidence_vec.as_ref().map(|orig_ev| {
        deduped
            .iter()
            .map(|s| {
                segments
                    .iter()
                    .enumerate()
                    .find(|(_, orig)| {
                        (orig.donor_offset_s - s.donor_offset_s).abs() <= 1e-3
                            && s.master_start_s >= orig.master_start_s - 0.05
                            && s.master_end_s <= orig.master_end_s + 0.05
                    })
                    .map_or(SegmentEvidence::default(), |(idx, _)| orig_ev[idx])
            })
            .collect()
    });

    let (final_segs, pruned_micro_islands) = prune_spurious_reordered_micro_islands(
        &deduped,
        dedup_ev.as_deref(),
        donor_scale_ratio,
        master_dur_s,
    );

    (
        final_segs,
        ReorderedCleanupStats {
            collisions,
            pruned_micro_islands,
        },
    )
}

/// Measure 20 ms RMS dynamic modulation (`p90 - p20` in dB) of a mono window.
/// Speech and sharp acoustic transients typically exceed `10..20 dB`, whereas
/// smooth tonal music swells and steady drones stay below `4..8 dB`.
fn window_20ms_dynamic_mod_db<S: AnchorSample>(slice: &[S], sample_rate: u32) -> f32 {
    let hop = ((0.020 * f64::from(sample_rate)).round() as usize).max(16);
    let n = slice.len() / hop;
    if n < 10 {
        return 0.0;
    }
    let mut dbs: Vec<f32> = Vec::with_capacity(n);
    for chunk in slice.chunks_exact(hop) {
        let sq: f64 = chunk
            .iter()
            .map(|&s| {
                let v = f64::from(s.to_f32());
                v * v
            })
            .sum();
        let rms = (sq / hop as f64).sqrt();
        let db = if rms > 1e-6 {
            20.0 * (rms as f32).log10()
        } else {
            -120.0
        };
        dbs.push(db);
    }
    dbs.sort_by(|a, b| a.total_cmp(b));
    let p20 = dbs[(n * 20) / 100];
    let p90 = dbs[((n * 90) / 100).min(n - 1)];
    (p90 - p20).max(0.0)
}

/// Guard against inward over-trimming by raw zero-lag correlation on edges whose
/// interior still holds strong full-rate GCC-PHAT lock at `offset_s` (e.g. noisy pub
/// chatter or bass-rumble scenes where `eval_edge_match_score < 0.28` despite crisp
/// phase-whitened PHAT peaks).
///
/// Only restores inward shrinkage (`refined_edge` moved inside `orig_edge`); never
/// expands outward past `orig_edge`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn restore_phat_confirmed_edge<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    offset_s: f32,
    donor_scale_ratio: f64,
    refined_edge_s: f32,
    orig_edge_s: f32,
    hard_limit_s: f32,
    is_end: bool,
) -> f32 {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return refined_edge_s;
    }
    let shrunk = if is_end {
        orig_edge_s.min(hard_limit_s) - refined_edge_s
    } else {
        refined_edge_s - orig_edge_s.max(hard_limit_s)
    };
    if shrunk < 1.20 {
        return refined_edge_s;
    }

    let sr = f64::from(sample_rate);
    let win_s = 2.5_f32.min(shrunk);
    let win_samps = (f64::from(win_s) * sr).round() as usize;
    let search_r_s = 0.20_f32;
    let donor_samps = win_samps + 2 * (f64::from(search_r_s) * sr).ceil() as usize + 64;
    if win_samps < 512 || win_samps > master.len() {
        return refined_edge_s;
    }
    let phat = PhatEngine::new(win_samps, donor_samps, sample_rate);
    let mut ws = phat.make_workspace();
    let mut donor_buf = Vec::new();
    let master_dur_s = master.len() as f32 / sample_rate as f32;

    let window_confirmed = |qt: f32,
                            ws: &mut PhatWorkspace,
                            donor_buf: &mut Vec<f32>|
     -> bool {
        if let Some((off, conf, psr)) = local_phat_at_offset(
            master,
            donor,
            sample_rate,
            donor_scale_ratio,
            qt,
            win_s,
            offset_s,
            search_r_s,
            &phat,
            ws,
            donor_buf,
        ) {
            if (off - offset_s).abs() <= 0.10 {
                if conf >= 16.0 && psr >= 2.20 {
                    return true;
                }
                if conf >= 10.0 && psr >= 1.50 {
                    let env_c = window_10ms_env_corr(
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                        qt,
                        win_s,
                        off,
                    );
                    if env_c >= 0.14 {
                        return true;
                    }
                }
            }
        }
        false
    };

    if is_end {
        let cap = orig_edge_s.min(hard_limit_s).min(master_dur_s);
        if cap - refined_edge_s < win_s - 0.05 {
            return refined_edge_s;
        }
        // Walk strictly inside `[refined_edge_s .. cap]` (ZERO overlap into the confirmed
        // side `< refined_edge_s`), stopping after 2 consecutive unconfirmed windows.
        let mut best = refined_edge_s;
        let mut misses = 0usize;
        let mut t = refined_edge_s.max(0.0);
        while t + win_s <= cap + 0.05 {
            let qt = t.min((cap - win_s).max(refined_edge_s));
            if window_confirmed(qt, &mut ws, &mut donor_buf) {
                best = best.max((qt + win_s).min(cap));
                misses = 0;
            } else {
                misses += 1;
                if misses >= 2 || best <= refined_edge_s {
                    break;
                }
            }
            if qt + win_s >= cap - 0.05 {
                break;
            }
            t += 1.0;
        }
        best
    } else {
        let floor = orig_edge_s.max(hard_limit_s).max(0.0);
        if refined_edge_s - floor < win_s - 0.05 {
            return refined_edge_s;
        }
        // Walk strictly inside `[floor .. refined_edge_s]` (ZERO overlap into the confirmed
        // side `> refined_edge_s`), stopping after 2 consecutive unconfirmed windows.
        let mut best = refined_edge_s;
        let mut misses = 0usize;
        let mut t = (refined_edge_s - win_s).max(floor);
        loop {
            if window_confirmed(t, &mut ws, &mut donor_buf) {
                best = best.min(t.max(floor));
                misses = 0;
            } else {
                misses += 1;
                if misses >= 2 || best >= refined_edge_s {
                    break;
                }
            }
            if t <= floor + 0.05 {
                break;
            }
            t = (t - 1.0).max(floor);
        }
        best
    }
}

/// Compute max zero-lag (±2 samples) waveform Pearson |r| over `win_dur_s` at `offset_s`.
fn window_wave_abs_corr<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    master_start_s: f32,
    win_dur_s: f32,
    offset_s: f32,
) -> f32 {
    let sr = f64::from(sample_rate);
    let win_len = (f64::from(win_dur_s) * sr).round() as usize;
    let m_idx = (f64::from(master_start_s) * sr).round() as usize;
    if win_len < 64 || m_idx + win_len > master.len() || donor.len() < 4 {
        return 0.0;
    }
    let off_samps = f64::from(offset_s) * sr;
    let step = (sample_rate / 8_000).max(1) as usize;
    let mut best = 0.0_f32;

    if (donor_scale_ratio - 1.0).abs() < 1e-9 {
        let last_j = ((win_len - 1) / step) * step;
        let mut saa = 0.0_f64;
        let mut j = 0usize;
        while j < win_len {
            let a = f64::from(master[m_idx + j].to_f32());
            saa += a * a;
            j += step;
        }
        if saa <= 1e-18 {
            return 0.0;
        }
        for dlag in [-2_i64, -1, 0, 1, 2] {
            let base_pos = m_idx as f64 + off_samps + dlag as f64;
            if base_pos < 0.0 {
                continue;
            }
            let d_base = base_pos as usize;
            if d_base + last_j + 1 >= donor.len() {
                continue;
            }
            let frac = base_pos - d_base as f64;
            let one_m_frac = 1.0 - frac;
            let mut sbb = 0.0_f64;
            let mut sab = 0.0_f64;
            let mut j = 0usize;
            if frac < 1e-9 {
                while j < win_len {
                    let a = f64::from(master[m_idx + j].to_f32());
                    let b = f64::from(donor[d_base + j].to_f32());
                    sbb += b * b;
                    sab += a * b;
                    j += step;
                }
            } else {
                while j < win_len {
                    let a = f64::from(master[m_idx + j].to_f32());
                    let b = f64::from(donor[d_base + j].to_f32()) * one_m_frac
                        + f64::from(donor[d_base + j + 1].to_f32()) * frac;
                    sbb += b * b;
                    sab += a * b;
                    j += step;
                }
            }
            let denom = (saa * sbb).sqrt();
            if denom > 1e-12 {
                best = best.max((sab / denom).abs() as f32);
            }
        }
        return best;
    }

    let inv_ratio = 1.0 / donor_scale_ratio.max(0.5);
    for dlag in [-2_i64, -1, 0, 1, 2] {
        let mut saa = 0.0_f64;
        let mut sbb = 0.0_f64;
        let mut sab = 0.0_f64;
        let mut j = 0usize;
        let mut ok = true;
        while j < win_len {
            let a = f64::from(master[m_idx + j].to_f32());
            let d_pos = ((m_idx + j) as f64 + off_samps + dlag as f64) * inv_ratio;
            if d_pos < 0.0 || (d_pos as usize) + 1 >= donor.len() {
                ok = false;
                break;
            }
            let d_i = d_pos as usize;
            let frac = d_pos - d_i as f64;
            let b = f64::from(donor[d_i].to_f32()) * (1.0 - frac)
                + f64::from(donor[d_i + 1].to_f32()) * frac;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
            j += step;
        }
        if ok {
            let denom = (saa * sbb).sqrt();
            if denom > 1e-12 {
                best = best.max((sab / denom).abs() as f32);
            }
        }
    }
    best
}

/// **Local Neighborhood Gap Rescue (`±25 s`) + Hybrid Monotonic Sub-Shot Recovery**:
/// After global Stage A/B finds the main segments, inspect every unmatched
/// interior gap `[seg[k].master_end_s, seg[k+1].master_start_s]` (`>= 2.2 s`)
/// using short `2.5 s` windows (`0.50..0.75 s` hop) focused exclusively on
/// `[offset_k ± 25 s]` and `[offset_{k+1} ± 25 s]`. Rescues short sub-shots
/// after micro-cuts (`-1160s -> -1152s -> -1147s`) without requiring full-episode
/// peak-to-second uniqueness or `>= 3` 4 s sub-windows.
pub fn rescue_local_neighborhood_gaps<S: AnchorSample>(
    segments: &[Segment],
    master: &[S],
    donor: &[S],
    cfg: GlobalMapConfig,
) -> (Vec<Segment>, usize) {
    if segments.len() < 2 || cfg.sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return (segments.to_vec(), 0);
    }

    let sr = f64::from(cfg.sample_rate);
    let sr_f32 = cfg.sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr_f32;
    let donor_logical_dur_s =
        ((donor.len() as f64 / sr) * cfg.donor_scale_ratio.max(0.5)) as f32;

    let decim = (cfg.sample_rate / LOCAL_RESCUE_TARGET_SR).max(1) as usize;
    let dec_sr = (cfg.sample_rate / decim as u32).max(1);
    let dec_sr_f = dec_sr as f32;
    let win_samps_full = (f64::from(LOCAL_RESCUE_WIN_S) * sr).round() as usize;
    let win_samps_dec = win_samps_full / decim;
    if win_samps_dec < 64 || win_samps_full > master.len() {
        return (segments.to_vec(), 0);
    }

    let max_band_span_s = 2.0 * LOCAL_RESCUE_RADIUS_S + LOCAL_RESCUE_WIN_S + 2.0;
    let max_band_dec = ((max_band_span_s * dec_sr_f).ceil() as usize).max(win_samps_dec + 64);
    let dec_engine = PhatEngine::new(win_samps_dec, max_band_dec, dec_sr);
    let mut dec_time = vec![0.0_f32; dec_engine.fft_len()];
    let mut dec_m_spec = vec![Complex::new(0.0, 0.0); dec_engine.spectrum_len()];
    let mut dec_d_spec = vec![Complex::new(0.0, 0.0); dec_engine.spectrum_len()];
    let mut dec_scratch = vec![Complex::new(0.0, 0.0); dec_engine.scratch_len()];
    let mut m_dec_buf = Vec::with_capacity(win_samps_dec);
    let mut d_dec_buf = Vec::with_capacity(max_band_dec);

    let full_donor_samps =
        win_samps_full + 2 * (0.35 * sr).ceil() as usize + 64;
    let full_engine = PhatEngine::new(win_samps_full, full_donor_samps, cfg.sample_rate);
    let mut full_ws = full_engine.make_workspace();
    let mut full_donor_buf = Vec::new();

    // Lazily initialized extended `±60 s` decimated engine for short/medium gaps `< 15 s`
    // where the primary `±25 s` search found no verified GCC-PHAT lock.
    struct ExtDecEngine {
        engine: PhatEngine,
        max_band_dec: usize,
        time: Vec<f32>,
        m_spec: Vec<Complex<f32>>,
        d_spec: Vec<Complex<f32>>,
        scratch: Vec<Complex<f32>>,
    }
    let mut ext_dec: Option<ExtDecEngine> = None;

    #[derive(Clone, Copy)]
    struct LocalHit {
        start_s: f32,
        end_s: f32,
        offset_s: f32,
        conf: f32,
        psr: f32,
        env_corr: f32,
        flank_cont: bool,
    }

    #[derive(Clone, Copy)]
    struct LocalCand {
        seg: Segment,
        weight: f32,
        sustained_reordered: bool,
    }

    let is_scaled = (cfg.donor_scale_ratio - 1.0).abs() >= 1e-5;
    let inv_ratio = 1.0 / cfg.donor_scale_ratio.max(0.5);

    let mut out: Vec<Segment> = Vec::with_capacity(segments.len() + 8);
    let mut rescued_total = 0usize;

    for idx in 0..segments.len() - 1 {
        out.push(segments[idx]);
        let gap_start = segments[idx].master_end_s;
        let gap_end = segments[idx + 1].master_start_s;
        let gap_dur = gap_end - gap_start;

        let off_a = segments[idx].donor_offset_s;
        let off_b = segments[idx + 1].donor_offset_s;
        let prev_donor_end = segments[idx].master_end_s + off_a;
        let next_donor_start = segments[idx + 1].master_start_s + off_b;
        let donor_gap_s = next_donor_start - prev_donor_end;
        let neighbors_monotonic = donor_gap_s >= -0.50;

        // Pure Master insertion (`ΔD = d_next - d_prev <= 1.5 s` with monotonic Donor):
        // no unused Donor audio exists inside this gap -> preserve as one unified extra block.
        if neighbors_monotonic && donor_gap_s <= PURE_INSERTION_MAX_DONOR_GAP_S {
            continue;
        }

        let is_short_pos_dead_gap = neighbors_monotonic
            && gap_dur >= SHORT_POS_GAP_MIN_S
            && gap_dur < LOCAL_RESCUE_MIN_GAP_S
            && donor_gap_s > 2.0
            && (off_a - off_b).abs() <= 20.0;

        let is_hybrid_monotonic_gap = neighbors_monotonic
            && gap_dur > HYBRID_GAP_MIN_MASTER_S
            && gap_dur <= HYBRID_GAP_MAX_MASTER_S
            && donor_gap_s > PURE_INSERTION_MAX_DONOR_GAP_S
            && donor_gap_s <= gap_dur + 15.0
            && (off_a - off_b).abs() <= HYBRID_GAP_MAX_OFFSET_SPAN_S;

        if gap_dur < LOCAL_RESCUE_MIN_GAP_S && !is_short_pos_dead_gap {
            continue;
        }
        if gap_dur > 45.0
            && !is_hybrid_monotonic_gap
            && (off_a - off_b).abs() > 25.0
        {
            continue;
        }

        let build_bands = |radius: f32| -> Vec<(f32, f32)> {
            if (off_a - off_b).abs() <= radius * 0.6 {
                let lo = off_a.min(off_b) - radius;
                let hi = off_a.max(off_b) + radius;
                vec![(lo, hi)]
            } else {
                vec![
                    (off_a - radius, off_a + radius),
                    (off_b - radius, off_b + radius),
                ]
            }
        };

        let scan_lo = (gap_start - 0.50).max(segments[idx].master_start_s).max(0.0);
        let scan_hi = (gap_end + 0.50)
            .min(segments[idx + 1].master_end_s)
            .min(master_dur_s);
        let mut hits: Vec<LocalHit> = Vec::new();

        if !is_short_pos_dead_gap && scan_hi - scan_lo >= LOCAL_RESCUE_WIN_S {
            let hop_s = if gap_dur <= 30.0 { 0.50_f32 } else { 0.75_f32 };
            let mut q_times: Vec<f32> = Vec::new();
            let mut qt = scan_lo;
            while qt + LOCAL_RESCUE_WIN_S <= scan_hi + 0.05 {
                q_times.push(qt.min(scan_hi - LOCAL_RESCUE_WIN_S));
                qt += hop_s;
            }
            let last_qt = (scan_hi - LOCAL_RESCUE_WIN_S).max(scan_lo);
            if q_times
                .last()
                .is_none_or(|&prev| last_qt - prev >= hop_s * 0.45)
            {
                q_times.push(last_qt);
            }

            let run_band_pass = |bands: &[(f32, f32)],
                                 engine: &PhatEngine,
                                 band_cap_dec: usize,
                                 time_buf: &mut Vec<f32>,
                                 m_spec_buf: &mut Vec<Complex<f32>>,
                                 d_spec_buf: &mut Vec<Complex<f32>>,
                                 scratch_buf: &mut Vec<Complex<f32>>,
                                 m_dec_buf: &mut Vec<f32>,
                                 d_dec_buf: &mut Vec<f32>,
                                 full_ws: &mut PhatWorkspace,
                                 full_donor_buf: &mut Vec<f32>|
             -> Vec<LocalHit> {
                // Pre-decimate each band's union Donor span once per gap, and precompute
                // `R2C(donor_union)` once per band when it fits inside `band_cap_dec`.
                struct PrecomputedBand {
                    off_lo: f32,
                    off_hi: f32,
                    union_lo_s: f32,
                    dec_samples: Vec<f32>,
                    donor_spec: Option<Vec<Complex<f32>>>,
                }
                let t_first = q_times.first().copied().unwrap_or(0.0);
                let t_last = q_times.last().copied().unwrap_or(0.0);
                let mut pre_bands: Vec<PrecomputedBand> = Vec::with_capacity(bands.len());
                for &(off_lo, off_hi) in bands {
                    let union_lo_s = (t_first + off_lo).max(0.0);
                    let union_hi_s =
                        (t_last + LOCAL_RESCUE_WIN_S + off_hi).min(donor_logical_dur_s);
                    if union_hi_s - union_lo_s < LOCAL_RESCUE_WIN_S + 0.05 {
                        continue;
                    }
                    let mut dec_samples = Vec::new();
                    if is_scaled {
                        let dec_step_s = 1.0 / f64::from(dec_sr);
                        let n_dec = ((f64::from(union_hi_s - union_lo_s)) * f64::from(dec_sr))
                            .floor() as usize;
                        dec_samples.reserve(n_dec);
                        for i in 0..n_dec {
                            let d_phys =
                                (f64::from(union_lo_s) + i as f64 * dec_step_s) * inv_ratio * sr;
                            if d_phys < 0.0 || (d_phys as usize) + 1 >= donor.len() {
                                break;
                            }
                            let di = d_phys as usize;
                            let frac = d_phys - di as f64;
                            dec_samples.push(
                                (f64::from(donor[di].to_f32()) * (1.0 - frac)
                                    + f64::from(donor[di + 1].to_f32()) * frac)
                                    as f32,
                            );
                        }
                    } else {
                        let d0 = (f64::from(union_lo_s) * sr).round() as usize;
                        let d1 = ((f64::from(union_hi_s) * sr).round() as usize).min(donor.len());
                        if d1 > d0 + win_samps_full {
                            dec_samples.reserve((d1 - d0) / decim);
                            for chunk in donor[d0..d1].chunks_exact(decim) {
                                let sum: f32 = chunk.iter().map(|&s| s.to_f32()).sum();
                                dec_samples.push(sum / decim as f32);
                            }
                        }
                    }
                    if dec_samples.len() < win_samps_dec {
                        continue;
                    }
                    let donor_spec = if dec_samples.len() <= band_cap_dec {
                        let mut spec = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
                        engine.prepare_donor_spectrum(
                            &dec_samples,
                            time_buf,
                            &mut spec,
                            scratch_buf,
                        );
                        Some(spec)
                    } else {
                        None
                    };
                    pre_bands.push(PrecomputedBand {
                        off_lo,
                        off_hi,
                        union_lo_s,
                        dec_samples,
                        donor_spec,
                    });
                }

                let mut pass_hits: Vec<LocalHit> = Vec::new();
                for &t in &q_times {
                    let m0 = (f64::from(t) * sr).round() as usize;
                    if m0 + win_samps_full > master.len() {
                        continue;
                    }
                    let m_slice = &master[m0..m0 + win_samps_full];
                    if rms_dbfs(m_slice) < QUERY_SILENCE_FLOOR_DB {
                        continue;
                    }

                    m_dec_buf.clear();
                    for chunk in m_slice.chunks_exact(decim) {
                        let sum: f32 = chunk.iter().map(|&s| s.to_f32()).sum();
                        m_dec_buf.push(sum / decim as f32);
                    }
                    if m_dec_buf.len() < win_samps_dec {
                        continue;
                    }
                    m_dec_buf.truncate(win_samps_dec);
                    let mut m_spec_prepared = false;

                    let mut best_hit: Option<LocalHit> = None;
                    for band in &pre_bands {
                        let d_lo_s = (t + band.off_lo).max(0.0);
                        let d_hi_s = (t + LOCAL_RESCUE_WIN_S + band.off_hi).min(donor_logical_dur_s);
                        if d_hi_s - d_lo_s < LOCAL_RESCUE_WIN_S + 0.05 {
                            continue;
                        }
                        let rel_lo = ((f64::from(d_lo_s - band.union_lo_s)).max(0.0)
                            * f64::from(dec_sr))
                        .round() as usize;
                        let max_valid_lag = band.dec_samples.len().saturating_sub(win_samps_dec);
                        let rel_span = ((f64::from(d_hi_s - d_lo_s)) * f64::from(dec_sr))
                            .floor() as usize;
                        if rel_lo >= band.dec_samples.len() || rel_span < win_samps_dec {
                            continue;
                        }

                        let (dec_res, base_lo_s) = if let Some(ref pre_d_spec) = band.donor_spec {
                            let lag_lo = rel_lo.min(max_valid_lag);
                            let lag_hi = (rel_lo + rel_span.min(band_cap_dec) - win_samps_dec)
                                .min(max_valid_lag);
                            if lag_hi < lag_lo {
                                continue;
                            }
                            let res = engine.locate_with_donor_spectrum_in_range(
                                m_dec_buf,
                                band.dec_samples.len(),
                                pre_d_spec,
                                lag_lo,
                                lag_hi,
                                time_buf,
                                d_spec_buf,
                                scratch_buf,
                            );
                            (res, band.union_lo_s)
                        } else {
                            let slice_end = (rel_lo + rel_span.min(band_cap_dec))
                                .min(band.dec_samples.len());
                            if slice_end < rel_lo + win_samps_dec {
                                continue;
                            }
                            let d_sub = &band.dec_samples[rel_lo..slice_end];
                            if !m_spec_prepared {
                                engine.prepare_master_spectrum(
                                    m_dec_buf,
                                    time_buf,
                                    m_spec_buf,
                                    scratch_buf,
                                );
                                m_spec_prepared = true;
                            }
                            let res = engine.locate_with_master_spectrum(
                                win_samps_dec,
                                m_spec_buf,
                                d_sub,
                                time_buf,
                                d_spec_buf,
                                scratch_buf,
                            );
                            (res, band.union_lo_s + rel_lo as f32 / dec_sr_f)
                        };
                        let _ = &d_dec_buf;
                        if !dec_res.confidence.is_finite() || dec_res.confidence < 5.5 {
                            continue;
                        }
                        let cand_off = base_lo_s + (dec_res.donor_offset_exact / dec_sr_f) - t;
                        let Some((off, conf, psr)) = local_phat_at_offset(
                            master,
                            donor,
                            cfg.sample_rate,
                            cfg.donor_scale_ratio,
                            t,
                            LOCAL_RESCUE_WIN_S,
                            cand_off,
                            0.35,
                            &full_engine,
                            full_ws,
                            full_donor_buf,
                        ) else {
                            continue;
                        };
                        let env_corr = window_10ms_env_corr(
                            master,
                            donor,
                            cfg.sample_rate,
                            cfg.donor_scale_ratio,
                            t,
                            LOCAL_RESCUE_WIN_S,
                            off,
                        );
                        // Require genuine full-rate GCC-PHAT waveform peak significance;
                        // never accept weak PHAT peaks supported solely by 10 ms RMS envelope.
                        let ok = (conf >= 14.0 && psr >= 1.60 && env_corr >= 0.20)
                            || (conf >= 22.0 && psr >= 1.90 && env_corr >= 0.12);
                        if !ok {
                            continue;
                        }
                        if best_hit.is_none_or(|b| conf > b.conf) {
                            best_hit = Some(LocalHit {
                                start_s: t,
                                end_s: t + LOCAL_RESCUE_WIN_S,
                                offset_s: off,
                                conf,
                                psr,
                                env_corr,
                                flank_cont: false,
                            });
                        }
                    }

                    if let Some(h) = best_hit {
                        pass_hits.push(h);
                    }
                }
                pass_hits
            };

            let primary_bands = build_bands(LOCAL_RESCUE_RADIUS_S);
            hits = run_band_pass(
                &primary_bands,
                &dec_engine,
                max_band_dec,
                &mut dec_time,
                &mut dec_m_spec,
                &mut dec_d_spec,
                &mut dec_scratch,
                &mut m_dec_buf,
                &mut d_dec_buf,
                &mut full_ws,
                &mut full_donor_buf,
            );

            // If a short/medium gap (< 15 s) yielded no verified hits within ±25 s, try an
            // expanded ±60 s GCC-PHAT neighborhood search before giving up on dubbed coverage.
            if hits.is_empty() && gap_dur < LOCAL_RESCUE_EXTENDED_MAX_GAP_S {
                let ext = ext_dec.get_or_insert_with(|| {
                    let ext_span_s =
                        2.0 * LOCAL_RESCUE_EXTENDED_RADIUS_S + LOCAL_RESCUE_WIN_S + 2.0;
                    let ext_max_dec =
                        ((ext_span_s * dec_sr_f).ceil() as usize).max(win_samps_dec + 64);
                    let engine = PhatEngine::new(win_samps_dec, ext_max_dec, dec_sr);
                    let time = vec![0.0_f32; engine.fft_len()];
                    let m_spec = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
                    let d_spec = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
                    let scratch = vec![Complex::new(0.0, 0.0); engine.scratch_len()];
                    ExtDecEngine {
                        engine,
                        max_band_dec: ext_max_dec,
                        time,
                        m_spec,
                        d_spec,
                        scratch,
                    }
                });
                let ext_bands = build_bands(LOCAL_RESCUE_EXTENDED_RADIUS_S);
                hits = run_band_pass(
                    &ext_bands,
                    &ext.engine,
                    ext.max_band_dec,
                    &mut ext.time,
                    &mut ext.m_spec,
                    &mut ext.d_spec,
                    &mut ext.scratch,
                    &mut m_dec_buf,
                    &mut d_dec_buf,
                    &mut full_ws,
                    &mut full_donor_buf,
                );
            }
        }

        // Hybrid monotonic fine sub-window pass (`3.5 s` window, `1.0 s` hop) restricted
        // strictly to `[d_prev - 2.0 .. d_next + 2.0]`: recovers shared dubbed shots and
        // flanking-offset continuations in noisy/mixed hybrid gaps (e.g. `26:08..27:02`)
        // while keeping pure Master insertions (`ΔD <= 1.5 s`) untouched and blocking
        // re-recorded/substituted false hits via waveform verification.
        if is_hybrid_monotonic_gap {
            let d_lo_s = (prev_donor_end - HYBRID_GAP_DONOR_MARGIN_S).max(0.0);
            let d_hi_s = (next_donor_start + HYBRID_GAP_DONOR_MARGIN_S).min(donor_logical_dur_s);
            let h_win_s = HYBRID_GAP_WIN_S
                .min((d_hi_s - d_lo_s - 0.10).max(2.0))
                .min(gap_dur.max(2.0));
            let h_win_samps = (f64::from(h_win_s) * sr).round() as usize;
            let h_rad_s = 0.25_f32;
            let h_donor_samps = h_win_samps + 2 * (f64::from(h_rad_s) * sr).ceil() as usize + 64;
            if h_win_samps >= 512 && h_win_samps <= master.len() && d_hi_s - d_lo_s >= h_win_s + 0.05
            {
                let h_engine = PhatEngine::new(h_win_samps, h_donor_samps, cfg.sample_rate);
                let mut h_ws = h_engine.make_workspace();
                let mut h_donor_buf = Vec::new();

                // Optional decimated restricted-Donor engine for intermediate offsets inside `[d_lo .. d_hi]`.
                let h_win_dec = h_win_samps / decim;
                let h_band_dec = (((d_hi_s - d_lo_s + 0.5) * dec_sr_f).ceil() as usize)
                    .max(h_win_dec + 64);
                let h_dec_opt = if h_win_dec >= 64 && h_band_dec <= 400_000 {
                    let eng = PhatEngine::new(h_win_dec, h_band_dec, dec_sr);
                    let mut tbuf = vec![0.0_f32; eng.fft_len()];
                    let ms = vec![Complex::new(0.0, 0.0); eng.spectrum_len()];
                    let mut ds = vec![Complex::new(0.0, 0.0); eng.spectrum_len()];
                    let mut sc = vec![Complex::new(0.0, 0.0); eng.scratch_len()];
                    // Pre-extract restricted donor slice `[d_lo_s .. d_hi_s]` AND precompute
                    // `R2C(donor)` once per gap so every query skips repeating the donor FFT.
                    let mut d_slice_dec = Vec::with_capacity(h_band_dec);
                    if is_scaled {
                        let dec_step_s = 1.0 / f64::from(dec_sr);
                        let n_dec = ((f64::from(d_hi_s - d_lo_s)) * f64::from(dec_sr)).floor() as usize;
                        for i in 0..n_dec.min(h_band_dec) {
                            let d_phys = (f64::from(d_lo_s) + i as f64 * dec_step_s) * inv_ratio * sr;
                            if d_phys < 0.0 || (d_phys as usize) + 1 >= donor.len() {
                                break;
                            }
                            let di = d_phys as usize;
                            let frac = d_phys - di as f64;
                            d_slice_dec.push(
                                (f64::from(donor[di].to_f32()) * (1.0 - frac)
                                    + f64::from(donor[di + 1].to_f32()) * frac)
                                    as f32,
                            );
                        }
                    } else {
                        let d0 = (f64::from(d_lo_s) * sr).round() as usize;
                        let d1 = ((f64::from(d_hi_s) * sr).round() as usize).min(donor.len());
                        let capped = (d0 + h_band_dec * decim).min(d1);
                        for chunk in donor[d0..capped].chunks_exact(decim) {
                            let sum: f32 = chunk.iter().map(|&s| s.to_f32()).sum();
                            d_slice_dec.push(sum / decim as f32);
                        }
                    }
                    if d_slice_dec.len() >= h_win_dec {
                        let d_len_dec = d_slice_dec.len();
                        eng.prepare_donor_spectrum(&d_slice_dec, &mut tbuf, &mut ds, &mut sc);
                        Some((eng, tbuf, ms, ds, sc, d_len_dec))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut h_dec_state = h_dec_opt;

                let mut qt = gap_start;
                while qt + h_win_s <= gap_end + 0.15 {
                    let t = qt.min((gap_end - h_win_s).max(gap_start));
                    let m0 = (f64::from(t) * sr).round() as usize;
                    if m0 + h_win_samps <= master.len()
                        && rms_dbfs(&master[m0..m0 + h_win_samps]) >= QUERY_SILENCE_FLOOR_DB
                    {
                        let mut best_h: Option<LocalHit> = None;

                        // 1. Direct full-rate 16 kHz local PHAT probes along flanking offsets `off_a` & `off_b`.
                        for &flank_off in &[off_a, off_b] {
                            let d_nom = t + flank_off;
                            if d_nom < d_lo_s - 0.25 || d_nom + h_win_s > d_hi_s + 0.25 {
                                continue;
                            }
                            if let Some((off, conf, psr)) = local_phat_at_offset(
                                master,
                                donor,
                                cfg.sample_rate,
                                cfg.donor_scale_ratio,
                                t,
                                h_win_s,
                                flank_off,
                                h_rad_s,
                                &h_engine,
                                &mut h_ws,
                                &mut h_donor_buf,
                            ) {
                                if (off - flank_off).abs() <= 0.20 && conf >= 8.5 && psr >= 1.55 {
                                    let env_c = window_10ms_env_corr(
                                        master,
                                        donor,
                                        cfg.sample_rate,
                                        cfg.donor_scale_ratio,
                                        t,
                                        h_win_s,
                                        off,
                                    );
                                    if best_h.is_none_or(|b| conf > b.conf) {
                                        best_h = Some(LocalHit {
                                            start_s: t,
                                            end_s: t + h_win_s,
                                            offset_s: off,
                                            conf,
                                            psr,
                                            env_corr: env_c,
                                            flank_cont: true,
                                        });
                                    }
                                }
                            }
                        }

                        // 2. Restricted `[d_prev - 2s .. d_next + 2s]` intermediate-offset search
                        //    when neither flanking offset already achieved a strong lock.
                        if best_h.is_none_or(|b| b.conf < 14.0) {
                            if let Some((
                                ref eng,
                                ref mut tbuf,
                                ref mut mspec,
                                ref dspec,
                                ref mut sc,
                                d_len_dec,
                            )) = h_dec_state
                            {
                                m_dec_buf.clear();
                                for chunk in master[m0..m0 + h_win_samps].chunks_exact(decim) {
                                    let sum: f32 = chunk.iter().map(|&s| s.to_f32()).sum();
                                    m_dec_buf.push(sum / decim as f32);
                                }
                                if m_dec_buf.len() >= h_win_dec {
                                    m_dec_buf.truncate(h_win_dec);
                                    let dec_res = eng.locate_with_donor_spectrum(
                                        &m_dec_buf,
                                        d_len_dec,
                                        dspec,
                                        tbuf,
                                        mspec,
                                        sc,
                                    );
                                    if dec_res.confidence.is_finite() && dec_res.confidence >= 6.0 {
                                        let cand_off =
                                            d_lo_s + (dec_res.donor_offset_exact / dec_sr_f) - t;
                                        if let Some((off, conf, psr)) = local_phat_at_offset(
                                            master,
                                            donor,
                                            cfg.sample_rate,
                                            cfg.donor_scale_ratio,
                                            t,
                                            h_win_s,
                                            cand_off,
                                            0.30,
                                            &h_engine,
                                            &mut h_ws,
                                            &mut h_donor_buf,
                                        ) {
                                            let is_flank = (off - off_a).abs() <= 0.35
                                                || (off - off_b).abs() <= 0.35;
                                            let env_c = window_10ms_env_corr(
                                                master,
                                                donor,
                                                cfg.sample_rate,
                                                cfg.donor_scale_ratio,
                                                t,
                                                h_win_s,
                                                off,
                                            );
                                            let wave_c = if is_flank {
                                                1.0
                                            } else {
                                                window_wave_abs_corr(
                                                    master,
                                                    donor,
                                                    cfg.sample_rate,
                                                    cfg.donor_scale_ratio,
                                                    t,
                                                    h_win_s,
                                                    off,
                                                )
                                            };
                                            // Non-flanking intermediate offsets must pass BOTH
                                            // envelope and waveform verification (blocks substituted
                                            // takes sharing only background music/room ambience).
                                            let ok_mid = if is_flank {
                                                conf >= 8.5 && psr >= 1.55
                                            } else {
                                                conf >= 16.0
                                                    && psr >= 1.80
                                                    && env_c >= 0.25
                                                    && wave_c >= 0.22
                                            };
                                            if ok_mid && best_h.is_none_or(|b| conf > b.conf) {
                                                best_h = Some(LocalHit {
                                                    start_s: t,
                                                    end_s: t + h_win_s,
                                                    offset_s: off,
                                                    conf,
                                                    psr,
                                                    env_corr: env_c,
                                                    flank_cont: is_flank,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if let Some(h) = best_h {
                            hits.push(h);
                        }
                    }
                    if t + h_win_s >= gap_end - 0.05 {
                        break;
                    }
                    qt += HYBRID_GAP_HOP_S;
                }
            }
        }

        // Short positive-delta dead-gap rescue (`1.5..3.5 s` gap inside `> 2.0 s` unused Donor,
        // e.g. missed intermediate shot like `17:11.5..17:14.0` at `-215.19 s` inside `+8.88 s` jump).
        let run_short_pos_fallback = hits.is_empty()
            && neighbors_monotonic
            && gap_dur >= SHORT_POS_GAP_MIN_S
            && gap_dur < 3.5
            && donor_gap_s > 2.0
            && (off_a - off_b).abs() <= 20.0;
        let mut used_short_pos_pass = false;
        if is_short_pos_dead_gap || run_short_pos_fallback {
            used_short_pos_pass = true;
            let d_lo_s = (prev_donor_end - 1.0).max(0.0);
            let d_hi_s = (next_donor_start + 1.0).min(donor_logical_dur_s);
            let s_win_s = SHORT_POS_GAP_WIN_S;
            let s_win_samps = (f64::from(s_win_s) * sr).round() as usize;
            let s_win_dec = s_win_samps / decim;
            let s_band_dec = (((d_hi_s - d_lo_s + 0.5) * dec_sr_f).ceil() as usize)
                .max(s_win_dec + 64);
            if s_win_dec >= 64
                && s_win_samps <= master.len()
                && d_hi_s - d_lo_s >= s_win_s + 0.10
                && s_band_dec <= 400_000
            {
                let s_dec_eng = PhatEngine::new(s_win_dec, s_band_dec, dec_sr);
                let mut s_time = vec![0.0_f32; s_dec_eng.fft_len()];
                let mut s_mspec = vec![Complex::new(0.0, 0.0); s_dec_eng.spectrum_len()];
                let mut s_dspec = vec![Complex::new(0.0, 0.0); s_dec_eng.spectrum_len()];
                let mut s_scratch = vec![Complex::new(0.0, 0.0); s_dec_eng.scratch_len()];
                let s_full_donor = s_win_samps + 2 * (0.30 * sr).ceil() as usize + 64;
                let s_full_eng = PhatEngine::new(s_win_samps, s_full_donor, cfg.sample_rate);
                let mut s_full_ws = s_full_eng.make_workspace();
                let mut s_full_buf = Vec::new();

                d_dec_buf.clear();
                if is_scaled {
                    let dec_step_s = 1.0 / f64::from(dec_sr);
                    let n_dec = ((f64::from(d_hi_s - d_lo_s)) * f64::from(dec_sr)).floor() as usize;
                    for i in 0..n_dec.min(s_band_dec) {
                        let d_phys = (f64::from(d_lo_s) + i as f64 * dec_step_s) * inv_ratio * sr;
                        if d_phys < 0.0 || (d_phys as usize) + 1 >= donor.len() {
                            break;
                        }
                        let di = d_phys as usize;
                        let frac = d_phys - di as f64;
                        d_dec_buf.push(
                            (f64::from(donor[di].to_f32()) * (1.0 - frac)
                                + f64::from(donor[di + 1].to_f32()) * frac)
                                as f32,
                        );
                    }
                } else {
                    let d0 = (f64::from(d_lo_s) * sr).round() as usize;
                    let d1 = ((f64::from(d_hi_s) * sr).round() as usize).min(donor.len());
                    let capped = (d0 + s_band_dec * decim).min(d1);
                    for chunk in donor[d0..capped].chunks_exact(decim) {
                        let sum: f32 = chunk.iter().map(|&s| s.to_f32()).sum();
                        d_dec_buf.push(sum / decim as f32);
                    }
                }

                if d_dec_buf.len() >= s_win_dec {
                    let mut qt = (gap_start - 0.25).max(0.0);
                    let hi = (gap_end + 0.25).min(master_dur_s);
                    while qt + s_win_s <= hi + 0.05 {
                        let t = qt.min((hi - s_win_s).max(0.0));
                        let m0 = (f64::from(t) * sr).round() as usize;
                        if m0 + s_win_samps <= master.len()
                            && rms_dbfs(&master[m0..m0 + s_win_samps]) >= QUERY_SILENCE_FLOOR_DB
                        {
                            m_dec_buf.clear();
                            for chunk in master[m0..m0 + s_win_samps].chunks_exact(decim) {
                                let sum: f32 = chunk.iter().map(|&s| s.to_f32()).sum();
                                m_dec_buf.push(sum / decim as f32);
                            }
                            if m_dec_buf.len() >= s_win_dec {
                                m_dec_buf.truncate(s_win_dec);
                                s_dec_eng.prepare_master_spectrum(
                                    &m_dec_buf,
                                    &mut s_time,
                                    &mut s_mspec,
                                    &mut s_scratch,
                                );
                                let dec_res = s_dec_eng.locate_with_master_spectrum(
                                    s_win_dec,
                                    &s_mspec,
                                    &d_dec_buf,
                                    &mut s_time,
                                    &mut s_dspec,
                                    &mut s_scratch,
                                );
                                if dec_res.confidence.is_finite() && dec_res.confidence >= 6.0 {
                                    let cand_off =
                                        d_lo_s + (dec_res.donor_offset_exact / dec_sr_f) - t;
                                    if let Some((off, conf, psr)) = local_phat_at_offset(
                                        master,
                                        donor,
                                        cfg.sample_rate,
                                        cfg.donor_scale_ratio,
                                        t,
                                        s_win_s,
                                        cand_off,
                                        0.30,
                                        &s_full_eng,
                                        &mut s_full_ws,
                                        &mut s_full_buf,
                                    ) {
                                        let env_c = window_10ms_env_corr(
                                            master,
                                            donor,
                                            cfg.sample_rate,
                                            cfg.donor_scale_ratio,
                                            t,
                                            s_win_s,
                                            off,
                                        );
                                        if conf >= 24.0 && psr >= 2.50 && env_c >= 0.20 {
                                            hits.push(LocalHit {
                                                start_s: t,
                                                end_s: t + s_win_s,
                                                offset_s: off,
                                                conf,
                                                psr,
                                                env_corr: env_c,
                                                flank_cont: false,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        if t + s_win_s >= hi - 0.05 {
                            break;
                        }
                        qt += SHORT_POS_GAP_HOP_S;
                    }
                }
            }
        }

        if hits.is_empty() {
            continue;
        }
        hits.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));

        // Cluster hits that agree within <= 0.20 s and lie close in time.
        let mut clusters: Vec<Vec<LocalHit>> = Vec::new();
        for h in hits {
            let mut attached = false;
            for cl in clusters.iter_mut().rev() {
                let last = cl.last().unwrap();
                if h.start_s - last.end_s > 2.0 {
                    break;
                }
                let mut offs: Vec<f32> = cl.iter().map(|x| x.offset_s).collect();
                let med = median_f32(&mut offs);
                if (h.offset_s - med).abs() <= SUBWIN_AGREE_TOL_S {
                    cl.push(h);
                    attached = true;
                    break;
                }
            }
            if !attached {
                clusters.push(vec![h]);
            }
        }

        let mut local_cands: Vec<LocalCand> = Vec::new();
        for cl in clusters {
            let mut offs: Vec<f32> = cl.iter().map(|x| x.offset_s).collect();
            let med_off = median_f32(&mut offs);
            let max_conf = cl.iter().map(|x| x.conf).fold(0.0_f32, f32::max);
            let max_psr = cl.iter().map(|x| x.psr).fold(0.0_f32, f32::max);
            let max_env = cl.iter().map(|x| x.env_corr).fold(0.0_f32, f32::max);
            let mut env_vals: Vec<f32> = cl.iter().map(|x| x.env_corr).collect();
            let med_env = median_f32(&mut env_vals);
            let near_neighbor =
                (med_off - off_a).abs() <= 12.0 || (med_off - off_b).abs() <= 12.0;
            let matches_flank =
                (med_off - off_a).abs() <= 0.35 || (med_off - off_b).abs() <= 0.35;
            let flank_hits = cl.iter().filter(|x| x.flank_cont).count();

            let accepted = if used_short_pos_pass {
                (cl.len() >= 2 && max_conf >= 24.0 && max_psr >= 2.50)
                    || (cl.len() == 1 && max_conf >= 35.0 && max_psr >= 3.50 && max_env >= 0.40)
            } else if cl.len() >= 3 && matches_flank && flank_hits >= 3 {
                max_conf >= 10.5 && max_psr >= 2.0 && med_env >= 0.12
            } else if cl.len() >= 2 {
                max_conf >= 14.0 && max_psr >= 1.60
            } else {
                max_conf >= 24.0 && max_psr >= 2.10 && max_env >= 0.40 && near_neighbor
            };
            if !accepted {
                continue;
            }

            let raw_start = cl.first().unwrap().start_s;
            let raw_end = cl.last().unwrap().end_s;
            let clamped_start = raw_start.max(gap_start).max(-med_off);
            let clamped_end = raw_end.min(gap_end).min(donor_logical_dur_s - med_off);
            let dur = clamped_end - clamped_start;
            if dur < 1.25 {
                continue;
            }

            // Strict Donor monotonicity gate for short rescued islands:
            // Short islands must lie monotonically between flanking Donor timestamps
            // (`cand_donor_start >= prev_donor_end - 0.35s` and `cand_donor_end <= next_donor_start + 0.35s`
            // when neighbors are monotonic). A non-monotonic (reordered) rescue is permitted
            // ONLY if it is a sustained scene (`>= 6.0 s`) confirmed by `>= 3` separated
            // GCC-PHAT sub-windows agreeing within `<= 0.18 s`.
            let cand_donor_start = clamped_start + med_off;
            let cand_donor_end = clamped_end + med_off;
            let is_monotonic_with_neighbors = if neighbors_monotonic {
                cand_donor_start >= prev_donor_end - LOCAL_RESCUE_MONO_TOL_S
                    && cand_donor_end <= next_donor_start + LOCAL_RESCUE_MONO_TOL_S
            } else {
                let extends_prev = cand_donor_start >= prev_donor_end - LOCAL_RESCUE_MONO_TOL_S
                    && (med_off - off_a).abs() <= LOCAL_RESCUE_RADIUS_S;
                let precedes_next = cand_donor_end <= next_donor_start + LOCAL_RESCUE_MONO_TOL_S
                    && (med_off - off_b).abs() <= LOCAL_RESCUE_RADIUS_S;
                extends_prev || precedes_next
            };

            let mut coherent_subwins = 0usize;
            let mut last_counted_t = f32::NEG_INFINITY;
            for h in &cl {
                if (h.offset_s - med_off).abs() <= LOCAL_RESCUE_REORDERED_AGREE_TOL_S
                    && h.start_s - last_counted_t >= 1.45
                {
                    coherent_subwins += 1;
                    last_counted_t = h.start_s;
                }
            }
            let sustained_reordered = dur >= LOCAL_RESCUE_REORDERED_MIN_DUR_S
                && coherent_subwins >= LOCAL_RESCUE_REORDERED_MIN_SUBWINS;

            if !is_monotonic_with_neighbors && !sustained_reordered {
                continue;
            }

            let weight = dur * max_conf.min(60.0);
            local_cands.push(LocalCand {
                seg: Segment {
                    master_start_s: clamped_start,
                    master_end_s: clamped_end,
                    donor_offset_s: med_off,
                },
                weight,
                sustained_reordered,
            });
        }

        if local_cands.is_empty() {
            continue;
        }

        // Resolve overlaps cleanly and enforce pairwise Donor monotonicity among short
        // rescued sub-segments inside the same gap (eliminating repeated-music-loop hops
        // that jump backwards to the same 2..3 s Donor bar over and over).
        local_cands.sort_by(|a, b| a.seg.master_start_s.total_cmp(&b.seg.master_start_s));

        // Select the maximum-weight Donor-monotonic chain among short candidates,
        // while always retaining any genuinely sustained (`>= 6.0 s`, `>= 3` GCC-PHAT
        // sub-windows) reordered scene.
        let n_cands = local_cands.len();
        let mut keep_cand = vec![false; n_cands];
        if n_cands == 1 {
            keep_cand[0] = true;
        } else {
            let mut dp = vec![0.0_f32; n_cands];
            let mut parent: Vec<Option<usize>> = vec![None; n_cands];
            for i in 0..n_cands {
                dp[i] = local_cands[i].weight;
                let di_start = local_cands[i].seg.master_start_s + local_cands[i].seg.donor_offset_s;
                for j in 0..i {
                    let dj_end =
                        local_cands[j].seg.master_end_s + local_cands[j].seg.donor_offset_s;
                    let same_offset =
                        (local_cands[i].seg.donor_offset_s - local_cands[j].seg.donor_offset_s)
                            .abs()
                            <= 0.25;
                    let mono_ok = same_offset
                        || di_start >= dj_end - LOCAL_RESCUE_MONO_TOL_S
                        || local_cands[i].sustained_reordered;
                    if mono_ok {
                        let cand_w = dp[j] + local_cands[i].weight;
                        if cand_w > dp[i] {
                            dp[i] = cand_w;
                            parent[i] = Some(j);
                        }
                    }
                }
            }
            let mut best_i = 0usize;
            for i in 1..n_cands {
                if dp[i] > dp[best_i] {
                    best_i = i;
                }
            }
            let mut cur = Some(best_i);
            while let Some(ci) = cur {
                keep_cand[ci] = true;
                cur = parent[ci];
            }
            for i in 0..n_cands {
                if local_cands[i].sustained_reordered {
                    keep_cand[i] = true;
                }
            }
        }

        let mut clean_local: Vec<Segment> = Vec::with_capacity(n_cands);
        for (i, cand) in local_cands.into_iter().enumerate() {
            if !keep_cand[i] {
                continue;
            }
            let mut seg = cand.seg;
            if let Some(prev) = clean_local.last_mut() {
                if seg.master_start_s < prev.master_end_s {
                    if (seg.donor_offset_s - prev.donor_offset_s).abs() <= 0.25 {
                        prev.master_end_s = prev.master_end_s.max(seg.master_end_s);
                        continue;
                    }
                    let mid = 0.5 * (prev.master_end_s + seg.master_start_s);
                    prev.master_end_s = mid;
                    seg.master_start_s = mid;
                }
            }
            if seg.master_end_s - seg.master_start_s >= 1.0 {
                clean_local.push(seg);
            }
        }

        if !clean_local.is_empty() {
            rescued_total += clean_local.len();
            tracing::info!(
                gap_start_s = format!("{:.2}", gap_start),
                gap_end_s = format!("{:.2}", gap_end),
                rescued_segments = clean_local.len(),
                "local neighborhood gap rescue recovered monotonic sub-segments"
            );
            out.extend(clean_local);
        }
    }
    out.push(*segments.last().unwrap());
    (out, rescued_total)
}

/// Verify whether a short dubbed segment (`< 4.5 s`) has high continuous
/// full-rate **GCC-PHAT waveform correlation** at its assigned `donor_offset_s`
/// (used by speech-oriented anti-chatter consolidation to distinguish genuine
/// short dubbed lines from fragile envelope/music-only islands).
pub(crate) fn verify_segment_gcc_phat_continuous<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    seg: Segment,
) -> bool {
    let dur = seg.master_end_s - seg.master_start_s;
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 || dur < 0.75 {
        return false;
    }
    let sr = f64::from(sample_rate);
    let win_s = (dur * 0.5).clamp(0.75, 1.40);
    let win_samps = (f64::from(win_s) * sr).round() as usize;
    let search_r_s = 0.20_f32;
    let donor_samps = win_samps + 2 * (f64::from(search_r_s) * sr).ceil() as usize + 64;
    if win_samps < 512 || win_samps > master.len() {
        return false;
    }
    let engine = PhatEngine::new(win_samps, donor_samps, sample_rate);
    let mut ws = engine.make_workspace();
    let mut donor_buf = Vec::new();

    let hop_s = (win_s * 0.85).max(0.60);
    let mut q_times = Vec::new();
    let mut t = seg.master_start_s;
    while t + win_s <= seg.master_end_s + 0.05 {
        q_times.push(t.min(seg.master_end_s - win_s));
        t += hop_s;
    }
    let last_t = (seg.master_end_s - win_s).max(seg.master_start_s);
    if q_times.last().is_none_or(|&prev| last_t - prev >= 0.35) {
        q_times.push(last_t);
    }

    let mut evaluated = 0usize;
    let mut confirmed = 0usize;
    for &qt in &q_times {
        let m0 = (f64::from(qt) * sr).round() as usize;
        if m0 + win_samps > master.len() {
            continue;
        }
        if rms_dbfs(&master[m0..m0 + win_samps]) < QUERY_SILENCE_FLOOR_DB {
            continue;
        }
        evaluated += 1;
        if let Some((off, conf, psr)) = local_phat_at_offset(
            master,
            donor,
            sample_rate,
            donor_scale_ratio,
            qt,
            win_s,
            seg.donor_offset_s,
            search_r_s,
            &engine,
            &mut ws,
            &mut donor_buf,
        ) {
            let env_c = window_10ms_env_corr(
                master,
                donor,
                sample_rate,
                donor_scale_ratio,
                qt,
                win_s,
                off,
            );
            if conf >= 16.0
                && psr >= 1.80
                && env_c >= 0.25
                && (off - seg.donor_offset_s).abs() <= 0.10
            {
                confirmed += 1;
            }
        }
    }
    // Require strong continuous GCC-PHAT confirmation across the full island (all
    // evaluated windows on <= 2-window short islands, or >= 80% on longer ones).
    evaluated > 0 && confirmed * 5 >= evaluated * 4 && (q_times.len() < 2 || confirmed >= 2)
}

/// **Same-Offset Bridge Healing**: merge consecutive matched segments `k` and
/// `k+1` whose offsets agree within `<= 0.50 s` and whose Master gap is
/// `<= 90.0 s`:
/// - Short gaps (`< 2.5 s`) are bridged unconditionally in Portuguese.
/// - Wider gaps (`2.5 .. 90.0 s`) stay bridged across music/pauses unless the gap
///   contains `>= 2.5 s` of sustained active speech (`>= speech_db`) where both
///   waveform and `10 ms` envelope correlation fail simultaneously.
/// - When `<= 0.18 s` offset diff, merges into 1 segment; when `0.18 .. 0.50 s`,
///   closes the gap with a direct `Dub -> Dub` cut preserving exact offsets.
pub fn heal_same_offset_bridges<S: AnchorSample>(
    segments: &[Segment],
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    silence_db: f32,
    speech_db: f32,
) -> (Vec<Segment>, usize) {
    if segments.len() <= 1 {
        return (segments.to_vec(), 0);
    }

    let mut out: Vec<Segment> = Vec::with_capacity(segments.len());
    out.push(segments[0]);
    let mut healed = 0usize;

    for &next in &segments[1..] {
        let prev_idx = out.len() - 1;
        let off_diff = (next.donor_offset_s - out[prev_idx].donor_offset_s).abs();
        let gap_s = next.master_start_s - out[prev_idx].master_end_s;
        if off_diff <= BRIDGE_MAX_OFFSET_DIFF_S && gap_s >= -0.05 && gap_s <= BRIDGE_MAX_GAP_S {
            let prev_dur = (out[prev_idx].master_end_s - out[prev_idx].master_start_s).max(1.0);
            let next_dur = (next.master_end_s - next.master_start_s).max(1.0);
            let mid_offset =
                (out[prev_idx].donor_offset_s * prev_dur + next.donor_offset_s * next_dur)
                    / (prev_dur + next_dur);

            let can_bridge = if gap_s < BRIDGE_UNCONDITIONAL_GAP_S {
                true
            } else {
                !gap_has_active_divergent_audio(
                    master,
                    donor,
                    sample_rate,
                    donor_scale_ratio,
                    out[prev_idx].master_end_s,
                    next.master_start_s,
                    mid_offset,
                    silence_db,
                    speech_db,
                )
            };

            if can_bridge {
                if off_diff <= BRIDGE_MERGE_OFFSET_DIFF_S {
                    out[prev_idx].master_end_s = out[prev_idx].master_end_s.max(next.master_end_s);
                    out[prev_idx].donor_offset_s = mid_offset;
                } else {
                    let join_t = (0.5 * (out[prev_idx].master_end_s + next.master_start_s))
                        .clamp(out[prev_idx].master_start_s, next.master_end_s);
                    out[prev_idx].master_end_s = join_t;
                    let mut joined = next;
                    joined.master_start_s = join_t;
                    out.push(joined);
                }
                healed += 1;
                continue;
            }
        }
        out.push(next);
    }

    (out, healed)
}

/// Returns `true` if `[gap_start_s, gap_end_s]` contains `>= 2.5 s` of sustained
/// active Master speech (`>= speech_db`) where Donor is silent OR both waveform
/// correlation (`|r_wave| < 0.18`) and `10 ms` envelope correlation (`< 0.15`)
/// fail simultaneously at `offset_s`.
#[allow(clippy::too_many_arguments)]
fn gap_has_active_divergent_audio<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
    gap_start_s: f32,
    gap_end_s: f32,
    offset_s: f32,
    silence_db: f32,
    speech_db: f32,
) -> bool {
    let sr = f64::from(sample_rate);
    let step_s = 1.0_f32;
    let env_hop = (0.010 * sr).round() as usize;
    let slice_len = sr.round() as usize;
    let mut divergent_s = 0.0_f32;
    let mut t = gap_start_s;
    let mut m_env = Vec::with_capacity(100);
    let mut d_env = Vec::with_capacity(100);
    let wave_step = (sample_rate / 8_000).max(1) as usize;

    while t + step_s <= gap_end_s + 0.05 {
        let m_idx = (f64::from(t) * sr).round() as usize;
        if m_idx + slice_len > master.len() {
            break;
        }
        let m_slice = &master[m_idx..m_idx + slice_len];
        let m_db = rms_dbfs(m_slice);

        // Only inspect blocks with clear active speech/audio above speech_db.
        if m_db >= speech_db {
            let d_phys_s = (f64::from(t) + f64::from(offset_s)) / donor_scale_ratio.max(0.5);
            let d_idx_signed = (d_phys_s * sr).round() as isize;
            if d_idx_signed < 0 || (d_idx_signed as usize) + slice_len > donor.len() {
                divergent_s += step_s;
            } else {
                let d_idx = d_idx_signed as usize;
                let d_slice = &donor[d_idx..d_idx + slice_len];
                let d_db = rms_dbfs(d_slice);
                if d_db < silence_db - 6.0 {
                    // Loud Master speech where Donor is dead silent -> real extra audio!
                    divergent_s += step_s;
                } else {
                    // Require BOTH waveform AND 10 ms RMS envelope correlation to fail
                    // before treating active audio as a genuinely different scene.
                    fill_10ms_env(m_slice, env_hop, &mut m_env);
                    fill_10ms_env(d_slice, env_hop, &mut d_env);
                    let env_corr = pearson_corr(&m_env, &d_env);
                    let mut wave_corr = 0.0_f32;
                    for dlag in [-2_isize, -1, 0, 1, 2] {
                        let ds = d_idx_signed + dlag;
                        if ds < 0 || (ds as usize) + slice_len > donor.len() {
                            continue;
                        }
                        let d_lag_slice = &donor[ds as usize..ds as usize + slice_len];
                        let mut saa = 0.0_f64;
                        let mut sbb = 0.0_f64;
                        let mut sab = 0.0_f64;
                        let mut j = 0usize;
                        while j < slice_len {
                            let a = f64::from(m_slice[j].to_f32());
                            let b = f64::from(d_lag_slice[j].to_f32());
                            saa += a * a;
                            sbb += b * b;
                            sab += a * b;
                            j += wave_step;
                        }
                        let denom = (saa * sbb).sqrt();
                        if denom > 1e-12 {
                            wave_corr = wave_corr.max((sab / denom).abs() as f32);
                        }
                    }
                    if wave_corr < 0.18 && env_corr < 0.15 {
                        // Also check ±0.35 s lag-tolerant 2.0 s envelope correlation to avoid
                        // breaking genuine same-offset scenes with small ADR / edit micro-jitter.
                        let mut lag_env_best = env_corr;
                        let win2_len = (2.0 * sr).round() as usize;
                        if m_idx + win2_len <= master.len() {
                            let mut m_env2 = Vec::with_capacity(200);
                            let mut d_env2 = Vec::with_capacity(200);
                            fill_10ms_env(&master[m_idx..m_idx + win2_len], env_hop, &mut m_env2);
                            for lag_ms in (-350_isize..=350).step_by(50) {
                                let lag_samps = ((lag_ms as f64 / 1000.0) * sr).round() as isize;
                                let ds = d_idx_signed + lag_samps;
                                if ds < 0 || (ds as usize) + win2_len > donor.len() {
                                    continue;
                                }
                                fill_10ms_env(
                                    &donor[ds as usize..ds as usize + win2_len],
                                    env_hop,
                                    &mut d_env2,
                                );
                                lag_env_best = lag_env_best.max(pearson_corr(&m_env2, &d_env2));
                                if lag_env_best >= 0.25 {
                                    break;
                                }
                            }
                        }
                        if lag_env_best < 0.25 {
                            divergent_s += step_s;
                        }
                    }
                }
            }
        }
        if divergent_s >= BRIDGE_DIVERGENT_MIN_S {
            return true;
        }
        t += step_s;
    }
    false
}

/// Identify reordered (non-monotonic donor-time) segments using maximum-duration
/// weighted Longest Increasing Subsequence (LIS) on `donor_start_s`.
///
/// Any segment outside the maximum-duration monotonic donor backbone is flagged
/// as a [`ReorderedSceneDiag`].
pub fn detect_reordered_scenes(
    segments: &[Segment],
    donor_scale_ratio: f64,
) -> Vec<ReorderedSceneDiag> {
    let n = segments.len();
    if n <= 1 {
        return Vec::new();
    }

    let inv_scale = 1.0 / donor_scale_ratio.max(0.5);
    let donor_starts: Vec<f32> = segments
        .iter()
        .map(|s| ((f64::from(s.master_start_s) + f64::from(s.donor_offset_s)) * inv_scale) as f32)
        .collect();
    let weights: Vec<f32> = segments
        .iter()
        .map(|s| (s.master_end_s - s.master_start_s).max(0.1))
        .collect();

    // Quick monotonicity check: if every consecutive segment moves forward in donor
    // time (allowing 0.5 s tolerance for seam jitter), nothing is reordered.
    let mut strictly_monotonic = true;
    for i in 0..n - 1 {
        let prev_d_end =
            ((f64::from(segments[i].master_end_s) + f64::from(segments[i].donor_offset_s))
                * inv_scale) as f32;
        if donor_starts[i + 1] < prev_d_end - 0.5 {
            strictly_monotonic = false;
            break;
        }
    }
    if strictly_monotonic {
        return Vec::new();
    }

    // Weighted LIS by donor_start_s (requiring donor_starts[j] <= donor_starts[i] + 0.5
    // AND donor_end[j] <= donor_starts[i] + 1.0 for clean chronological order).
    let mut dp = vec![0.0_f32; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        dp[i] = weights[i];
        for j in 0..i {
            let prev_d_end =
                ((f64::from(segments[j].master_end_s) + f64::from(segments[j].donor_offset_s))
                    * inv_scale) as f32;
            if donor_starts[j] <= donor_starts[i] + 0.5 && prev_d_end <= donor_starts[i] + 1.0 {
                let cand = dp[j] + weights[i];
                if cand > dp[i] {
                    dp[i] = cand;
                    parent[i] = Some(j);
                }
            }
        }
    }

    let mut best_end = 0usize;
    for i in 1..n {
        if dp[i] > dp[best_end] {
            best_end = i;
        }
    }
    let mut in_backbone = vec![false; n];
    let mut cur = Some(best_end);
    while let Some(idx) = cur {
        in_backbone[idx] = true;
        cur = parent[idx];
    }

    let mut out = Vec::new();
    for (idx, seg) in segments.iter().enumerate() {
        if !in_backbone[idx] {
            let d_start =
                ((f64::from(seg.master_start_s) + f64::from(seg.donor_offset_s)) * inv_scale)
                    .max(0.0) as f32;
            let d_end =
                ((f64::from(seg.master_end_s) + f64::from(seg.donor_offset_s)) * inv_scale)
                    .max(f64::from(d_start)) as f32;
            out.push(ReorderedSceneDiag {
                segment_index: idx,
                master_start_s: seg.master_start_s,
                master_end_s: seg.master_end_s,
                donor_start_s: d_start,
                donor_end_s: d_end,
                offset_s: seg.donor_offset_s,
            });
        }
    }
    out
}

/// Find orphan Master spans (`>= 8.0 s`) that failed sliding correlation
/// (`low-conf` / `outlier` / uncovered edges) for the Hybrid Fast-Path.
fn find_orphan_master_spans(
    map: &OffsetMap,
    raw_sliding: &[AnchorPoint],
    silent_flags: &[bool],
    correlation_window_s: f32,
    master_dur_s: f32,
) -> Vec<(f32, f32)> {
    let mut spans: Vec<(f32, f32)> = Vec::new();

    // 1. Uncovered opening or tail >= QUERY_WIN_S.
    if map.valid_master_start_s >= QUERY_WIN_S {
        spans.push((0.0, (map.valid_master_start_s + 2.0).min(master_dur_s)));
    }
    if master_dur_s - map.valid_master_end_s >= QUERY_WIN_S {
        spans.push(((map.valid_master_end_s - 2.0).max(0.0), master_dur_s));
    }

    // 2. Runs of non-silent rejected windows (`low-conf` or `outlier`).
    let half_w = correlation_window_s * 0.5;
    for w in &map.diagnostics.rejected_windows {
        if matches!(w.reason, RejectedReason::LowConf | RejectedReason::Outlier) {
            let lo = (w.master_s - half_w).max(0.0);
            let hi = (w.master_s + correlation_window_s + half_w).min(master_dur_s);
            spans.push((lo, hi));
        }
    }

    // Also include any raw non-silent window that had low confidence.
    for (i, a) in raw_sliding.iter().enumerate() {
        if silent_flags.get(i).copied().unwrap_or(false) {
            continue;
        }
        if a.confidence < 6.0 {
            let lo = a.master_time_s.max(0.0);
            let hi = (a.master_time_s + correlation_window_s).min(master_dur_s);
            spans.push((lo, hi));
        }
    }

    if spans.is_empty() {
        return spans;
    }

    // Merge overlapping/adjacent orphan spans.
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f32, f32)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1 + 2.0 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged.retain(|&(lo, hi)| hi - lo >= QUERY_WIN_S * 0.85);
    merged
}

/// Splice rescued orphan global blocks into an existing linear segment list
/// when a rescued block disagrees with the enclosing linear offset by `> 0.5 s`.
fn splice_rescued_clusters_into_linear(
    linear: &[Segment],
    rescued: &[CandidateCluster],
    master_dur_s: f32,
) -> (Vec<Segment>, usize) {
    let mut segs = linear.to_vec();
    let mut rescued_count = 0usize;

    for cl in rescued {
        // Check whether this rescued cluster introduces a genuinely new offset
        // (> 0.5 s away from what `segs` currently maps over [cl.start, cl.end]).
        let mid = 0.5 * (cl.master_start_s + cl.master_end_s);
        let existing_off = segs
            .iter()
            .find(|s| mid >= s.master_start_s && mid <= s.master_end_s)
            .map(|s| s.donor_offset_s);
        if existing_off.is_some_and(|off| (off - cl.offset_s).abs() <= 0.5) {
            continue;
        }

        let mut next_segs = Vec::with_capacity(segs.len() + 2);
        let mut inserted = false;
        let new_seg = Segment {
            master_start_s: cl.master_start_s.clamp(0.0, master_dur_s),
            master_end_s: cl.master_end_s.clamp(0.0, master_dur_s),
            donor_offset_s: cl.offset_s,
        };

        for s in segs {
            if s.master_end_s <= new_seg.master_start_s {
                next_segs.push(s);
            } else if s.master_start_s >= new_seg.master_end_s {
                if !inserted {
                    next_segs.push(new_seg);
                    inserted = true;
                }
                next_segs.push(s);
            } else {
                // Overlaps `new_seg`: keep left piece if >= 1.0 s, insert `new_seg`,
                // keep right piece if >= 1.0 s.
                if new_seg.master_start_s - s.master_start_s >= 1.0 {
                    next_segs.push(Segment {
                        master_start_s: s.master_start_s,
                        master_end_s: new_seg.master_start_s,
                        donor_offset_s: s.donor_offset_s,
                    });
                }
                if !inserted {
                    next_segs.push(new_seg);
                    inserted = true;
                }
                if s.master_end_s - new_seg.master_end_s >= 1.0 {
                    next_segs.push(Segment {
                        master_start_s: new_seg.master_end_s,
                        master_end_s: s.master_end_s,
                        donor_offset_s: s.donor_offset_s,
                    });
                }
            }
        }
        if !inserted {
            next_segs.push(new_seg);
        }
        segs = next_segs;
        rescued_count += 1;
    }

    (segs, rescued_count)
}

fn cluster_median_offset(cl: &[StageBMatch]) -> f32 {
    let mut vals: Vec<f32> = cl.iter().map(|m| m.offset_s).collect();
    median_f32(&mut vals)
}

fn median_f32(vals: &mut [f32]) -> f32 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn rms_dbfs<S: AnchorSample>(slice: &[S]) -> f32 {
    if slice.is_empty() {
        return -120.0;
    }
    let sq: f64 = slice
        .iter()
        .map(|&s| {
            let v = f64::from(s.to_f32());
            v * v
        })
        .sum();
    let rms = (sq / slice.len() as f64).sqrt();
    if rms > 1e-6 {
        20.0 * (rms as f32).log10()
    } else {
        -120.0
    }
}

fn fill_10ms_env<S: AnchorSample>(slice: &[S], hop: usize, out: &mut Vec<f32>) {
    out.clear();
    let hop = hop.max(1);
    for chunk in slice.chunks_exact(hop) {
        let sq: f32 = chunk
            .iter()
            .map(|&s| {
                let v = s.to_f32();
                v * v
            })
            .sum();
        out.push((sq / hop as f32).sqrt());
    }
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 4 {
        return 0.0;
    }
    let mean_a = a[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let mean_b = b[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let mut num = 0.0_f64;
    let mut den_a = 0.0_f64;
    let mut den_b = 0.0_f64;
    for i in 0..n {
        let da = f64::from(a[i]) - mean_a;
        let db = f64::from(b[i]) - mean_b;
        num += da * db;
        den_a += da * da;
        den_b += db * db;
    }
    let denom = (den_a * den_b).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn speech_like_signal(rng: &mut StdRng, sr: u32, dur_s: f32) -> Vec<f32> {
        let n = (dur_s * sr as f32).round() as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            // Syllable-cadence modulation (~3 Hz words + 0.55 Hz clause pauses)
            // so 20 ms RMS dynamic modulation (p90 - p10) is >= 14 dB like real speech.
            let clause = if (t * 0.55) % 1.0 < 0.72 { 1.0 } else { 0.05 };
            let syl = (0.15 + 0.85 * (std::f32::consts::PI * 2.8 * t).sin().powi(2)) * clause;
            out.push(rng.gen_range(-0.45_f32..0.45) * syl);
        }
        out
    }

    fn low_mod_drone(sr: u32, dur_s: f32, base_hz: f32) -> Vec<f32> {
        let n = (dur_s * sr as f32).round() as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let env = 0.20 + 0.02 * (2.0 * std::f32::consts::PI * 0.4 * t).sin();
            let s = (2.0 * std::f32::consts::PI * base_hz * t).sin()
                + 0.4 * (2.0 * std::f32::consts::PI * (base_hz * 1.5) * t).sin();
            out.push(s * env * 0.5);
        }
        out
    }

    /// Hybrid monotonic gap (`ΔD > 1.5 s` and `ΔM > 4.0 s`, e.g. 26:08..27:02) must
    /// rescue shared dubbed sub-blocks inside `[d_prev .. d_next]`, while a pure Master
    /// insertion (`ΔD <= 1.5 s`, e.g. 05:22..07:14 or 50:14..50:28) must stay unified.
    #[test]
    fn hybrid_monotonic_gap_rescues_dubbed_subblock_while_pure_insertion_stays_unified() {
        let sr = 16_000u32;
        let mut rng = StdRng::seed_from_u64(0x2608_2702);

        let a = speech_like_signal(&mut rng, sr, 20.0);
        let extra1 = speech_like_signal(&mut rng, sr, 6.0);
        let shared_mid = speech_like_signal(&mut rng, sr, 12.0);
        let extra2 = speech_like_signal(&mut rng, sr, 4.0);
        let b = speech_like_signal(&mut rng, sr, 20.0);

        let cfg = GlobalMapConfig {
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

        // Case A: Pure Master insertion (`ΔD = 0.0 s <= 1.5 s`):
        // Master = [A (0..20) | extra1+extra2 (20..30) | B (30..50)], Donor = [A (0..20) | B (20..40)].
        let mut master_pure = Vec::new();
        master_pure.extend_from_slice(&a);
        master_pure.extend_from_slice(&extra1);
        master_pure.extend_from_slice(&extra2);
        master_pure.extend_from_slice(&b);
        let mut donor_pure = Vec::new();
        donor_pure.extend_from_slice(&a);
        donor_pure.extend_from_slice(&b);
        let pure_segs = vec![
            Segment {
                master_start_s: 0.0,
                master_end_s: 20.0,
                donor_offset_s: 0.0,
            },
            Segment {
                master_start_s: 30.0,
                master_end_s: 50.0,
                donor_offset_s: -10.0,
            },
        ];
        let (pure_out, pure_rescued) =
            rescue_local_neighborhood_gaps(&pure_segs, &master_pure, &donor_pure, cfg);
        assert_eq!(
            pure_rescued, 0,
            "pure Master insertion (ΔD = 0 <= 1.5s) must stay one unified block, got {pure_out:?}"
        );
        assert_eq!(pure_out.len(), 2);

        // Case B: Hybrid monotonic gap (`ΔD = 12.0 s > 1.5 s`, `ΔM = 22.0 s > 4.0 s`):
        // Master = [A (0..20) | extra1 (20..26) | shared_mid (26..38) | extra2 (38..42) | B (42..62)]
        // Donor  = [A (0..20) | shared_mid (20..32) | B (32..52)] -> shared_mid has offset -6.0s!
        let mut master_hyb = Vec::new();
        master_hyb.extend_from_slice(&a);
        master_hyb.extend_from_slice(&extra1);
        master_hyb.extend_from_slice(&shared_mid);
        master_hyb.extend_from_slice(&extra2);
        master_hyb.extend_from_slice(&b);
        let mut donor_hyb = Vec::new();
        donor_hyb.extend_from_slice(&a);
        donor_hyb.extend_from_slice(&shared_mid);
        donor_hyb.extend_from_slice(&b);
        let hyb_segs = vec![
            Segment {
                master_start_s: 0.0,
                master_end_s: 20.0,
                donor_offset_s: 0.0,
            },
            Segment {
                master_start_s: 42.0,
                master_end_s: 62.0,
                donor_offset_s: -10.0,
            },
        ];
        let (hyb_out, hyb_rescued) =
            rescue_local_neighborhood_gaps(&hyb_segs, &master_hyb, &donor_hyb, cfg);
        assert!(
            hyb_rescued >= 1 && hyb_out.len() >= 3,
            "hybrid monotonic gap (ΔD = 12s) must rescue shared dubbed sub-block, got {hyb_out:?}"
        );
        let rescued_mid = hyb_out
            .iter()
            .find(|s| (s.donor_offset_s - (-6.0)).abs() < 0.25)
            .expect("expected rescued sub-block at offset -6.0s");
        assert!(
            rescued_mid.master_start_s >= 23.5 && rescued_mid.master_end_s <= 40.5,
            "raw rescued sub-block must bracket [26..38s] within 1 sub-window before edge refinement, got {rescued_mid:?}"
        );
        assert!(
            rescued_mid.master_end_s - rescued_mid.master_start_s >= 8.0,
            "rescued sub-block should cover the bulk of the 12s shared scene, got {rescued_mid:?}"
        );
    }

    /// Distant reordered jump with low-modulation stationary score / heavy Donor overlap
    /// (modeled on Drummer Girl 39:18 `-1216s` false cello match) must be rejected,
    /// while a genuine reordered dialogue scene (modeled on 23:38..25:25) is preserved.
    #[test]
    fn spurious_distant_reordered_low_modulation_jump_rejected_while_real_dialogue_reordered_preserved()
    {
        let sr = 16_000u32;
        let mut rng = StdRng::seed_from_u64(0x3915_1216);

        let backbone_a_lead = speech_like_signal(&mut rng, sr, 20.0);
        let drone_shared = low_mod_drone(sr, 15.0, 146.8);
        let backbone_a_tail = speech_like_signal(&mut rng, sr, 25.0);
        let backbone_b = speech_like_signal(&mut rng, sr, 50.0);
        let reordered_real = speech_like_signal(&mut rng, sr, 20.0);
        let extra_pad = speech_like_signal(&mut rng, sr, 15.0);

        // Donor layout (185 s):
        //   [0..60]   = backbone_a (with `drone_shared` at D 20..35)
        //   [60..110] = backbone_b
        //   [110..150]= filler
        //   [150..170]= reordered_real (unique Donor audio!)
        let mut donor = Vec::new();
        donor.extend_from_slice(&backbone_a_lead);
        donor.extend_from_slice(&drone_shared);
        donor.extend_from_slice(&backbone_a_tail);
        donor.extend_from_slice(&backbone_b);
        donor.extend_from_slice(&speech_like_signal(&mut rng, sr, 40.0));
        donor.extend_from_slice(&reordered_real);
        donor.extend_from_slice(&extra_pad);

        // Master layout (145 s):
        //   [0..60]   = backbone_a      (off = 0.0 -> D 0..60)
        //   [60..80]  = reordered_real  (off = +90.0 -> D 150..170, REAL reordered dialogue!)
        //   [80..95]  = drone_shared    (off = -60.0 -> D 20..35, SPURIOUS distant low-mod duplicate!)
        //   [95..145] = backbone_b      (off = -35.0 -> D 60..110)
        let mut master = Vec::new();
        master.extend_from_slice(&backbone_a_lead);
        master.extend_from_slice(&drone_shared);
        master.extend_from_slice(&backbone_a_tail);
        master.extend_from_slice(&reordered_real);
        master.extend_from_slice(&drone_shared);
        master.extend_from_slice(&backbone_b);

        let raw_segs = vec![
            Segment {
                master_start_s: 0.0,
                master_end_s: 60.0,
                donor_offset_s: 0.0,
            },
            Segment {
                master_start_s: 60.0,
                master_end_s: 80.0,
                donor_offset_s: 90.0,
            },
            Segment {
                master_start_s: 80.0,
                master_end_s: 95.0,
                donor_offset_s: -60.0,
            },
            Segment {
                master_start_s: 95.0,
                master_end_s: 145.0,
                donor_offset_s: -35.0,
            },
        ];

        let cfg = GlobalMapConfig {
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

        let (filtered, dropped) =
            filter_spurious_distant_reordered_segments(&raw_segs, &master, &donor, cfg);
        assert_eq!(
            dropped, 1,
            "expected exactly 1 spurious low-modulation/duplicate reordered segment dropped, got {filtered:?}"
        );
        assert!(
            !filtered
                .iter()
                .any(|s| (s.donor_offset_s - (-60.0)).abs() < 1.0),
            "spurious low-modulation duplicate-Donor segment (-60s) must be dropped"
        );
        assert!(
            filtered
                .iter()
                .any(|s| (s.donor_offset_s - 90.0).abs() < 1.0),
            "genuine reordered dialogue scene (+90s) must be preserved, got {filtered:?}"
        );
        assert_eq!(filtered.len(), 3);
    }

    /// 1. Opening exclusive scene vs end credits collision (`master 100..235 s` and
    /// `master 7816..7899 s` both claiming `donor 7811..7933 s`, modeled directly on
    /// Miami Vice Director's Final Cut `#00..#04` vs `#62..#63`): must keep the
    /// coherent end-credits segments and evict every fragmented opening clone
    /// (including companion fragments landing between `#62` and `#63`).
    #[test]
    fn donor_collision_opening_exclusive_vs_end_credits_keeps_coherent_credits() {
        let segs = vec![
            // Fragmented opening clones (#00..#04, master 98..235 s -> donor 7819..7933 s)
            // with erratic jumps (+35.9, -105.3, -15.2, +60.1) around off ≈ +7700 s.
            Segment {
                master_start_s: 98.0,
                master_end_s: 122.0,
                donor_offset_s: 7721.0, // donor 7819..7843 (collides with #62)
            },
            Segment {
                master_start_s: 122.0,
                master_end_s: 147.0,
                donor_offset_s: 7756.9, // donor 7878.9..7903.9 (lands in #62/#63 gap -> companion!)
            },
            Segment {
                master_start_s: 147.0,
                master_end_s: 176.0,
                donor_offset_s: 7651.6, // donor 7798.6..7827.6 (overlaps #62)
            },
            Segment {
                master_start_s: 176.0,
                master_end_s: 205.0,
                donor_offset_s: 7636.4, // donor 7812.4..7841.4 (collides with #62)
            },
            Segment {
                master_start_s: 205.0,
                master_end_s: 235.0,
                donor_offset_s: 7696.5, // donor 7901.5..7931.5 (collides with #63)
            },
            // Main movie monotonic backbone (#05..#61)
            Segment {
                master_start_s: 258.0,
                master_end_s: 7601.0,
                donor_offset_s: -258.0, // donor 0..7343
            },
            Segment {
                master_start_s: 7601.0,
                master_end_s: 7816.0,
                donor_offset_s: 4.6, // donor 7605.6..7820.6
            },
            // Legitimate coherent end credits (#62 and #63)
            Segment {
                master_start_s: 7816.0,
                master_end_s: 7869.0,
                donor_offset_s: -3.0, // donor 7813..7866
            },
            Segment {
                master_start_s: 7869.0,
                master_end_s: 7899.0,
                donor_offset_s: 33.0, // donor 7902..7932
            },
        ];

        // Even with equal synthetic audio evidence, temporal/monotonic coherence and
        // anti-fragmentation must decisively favor #62/#63 and discard #00..#04.
        let ev = vec![
            SegmentEvidence {
                med_conf: 18.0,
                med_psr: 2.2,
                med_env_corr: 0.45,
                max_mod_db: 12.0,
            };
            segs.len()
        ];

        let (out, stats) = resolve_donor_interval_collisions(&segs, Some(&ev), 1.0);
        assert!(
            stats.evicted_clones >= 4,
            "expected opening clones evicted, got stats={stats:?}"
        );
        assert_eq!(
            stats.evicted_cluster_companions, 1,
            "expected middle companion fragment in #00..#04 cluster evicted, got stats={stats:?}"
        );
        assert!(
            out.iter().all(|s| s.master_start_s >= 257.9),
            "all opening clones (master < 258s) must be removed, got {out:?}"
        );
        assert_eq!(out.len(), 4, "expected backbone + #62 + #63 kept, got {out:?}");
        assert!(
            out.iter()
                .any(|s| (s.master_start_s - 7816.0).abs() < 0.1
                    && (s.donor_offset_s - (-3.0)).abs() < 0.1),
            "legitimate #62 end-credits segment must be preserved"
        );
        assert!(
            out.iter()
                .any(|s| (s.master_start_s - 7869.0).abs() < 0.1
                    && (s.donor_offset_s - 33.0).abs() < 0.1),
            "legitimate #63 end-credits segment must be preserved"
        );
    }

    /// 2. Duplicate loop inside end credits (`#62` and `#64` both claiming `donor 7811..7866 s`,
    /// and `#63` vs `#65` claiming `donor 7902..7933 s`): must keep only the single best match
    /// for each Donor range.
    #[test]
    fn donor_collision_credits_duplicate_loop_keeps_only_best_match() {
        let segs = vec![
            Segment {
                master_start_s: 7601.0,
                master_end_s: 7816.0,
                donor_offset_s: 4.6, // donor 7605.6..7820.6
            },
            // #62: coherent continuation into end credits
            Segment {
                master_start_s: 7816.0,
                master_end_s: 7869.0,
                donor_offset_s: -3.0, // donor 7813..7866
            },
            // #63: later credits section
            Segment {
                master_start_s: 7869.0,
                master_end_s: 7899.0,
                donor_offset_s: 33.0, // donor 7902..7932
            },
            // #64: duplicate loop back onto #62's Donor span (donor 7811..7863)
            Segment {
                master_start_s: 7899.0,
                master_end_s: 7951.0,
                donor_offset_s: -88.0, // donor 7811..7863
            },
            // #65: duplicate loop onto #63's Donor tail (donor 7924..7933)
            Segment {
                master_start_s: 7951.0,
                master_end_s: 7960.0,
                donor_offset_s: -27.0, // donor 7924..7933
            },
        ];

        let ev = vec![
            SegmentEvidence {
                med_conf: 30.0,
                med_psr: 3.5,
                med_env_corr: 0.70,
                max_mod_db: 18.0,
            },
            SegmentEvidence {
                med_conf: 22.0,
                med_psr: 2.6,
                med_env_corr: 0.55,
                max_mod_db: 13.0,
            },
            SegmentEvidence {
                med_conf: 20.0,
                med_psr: 2.4,
                med_env_corr: 0.50,
                max_mod_db: 12.0,
            },
            SegmentEvidence {
                med_conf: 21.0,
                med_psr: 2.5,
                med_env_corr: 0.52,
                max_mod_db: 12.5,
            },
            SegmentEvidence {
                med_conf: 14.0,
                med_psr: 1.8,
                med_env_corr: 0.35,
                max_mod_db: 10.0,
            },
        ];

        let (out, stats) = resolve_donor_interval_collisions(&segs, Some(&ev), 1.0);
        assert_eq!(
            stats.evicted_clones, 2,
            "expected #64 and #65 duplicate loops evicted, got stats={stats:?}, out={out:?}"
        );
        assert_eq!(out.len(), 3, "expected #61, #62, #63 preserved, got {out:?}");
        assert!(
            out.iter()
                .any(|s| (s.master_start_s - 7816.0).abs() < 0.1
                    && (s.donor_offset_s - (-3.0)).abs() < 0.1),
            "#62 must win over duplicate loop #64"
        );
        assert!(
            !out.iter().any(|s| (s.donor_offset_s - (-88.0)).abs() < 0.1),
            "#64 duplicate loop must be evicted"
        );
        assert!(
            !out.iter().any(|s| (s.donor_offset_s - (-27.0)).abs() < 0.1),
            "#65 duplicate loop must be evicted"
        );
    }

    /// 3. Genuine reordered scenes (shifted `-111 s` and `+158 s`, claiming unique
    /// non-colliding Donor intervals) must be preserved 100% intact.
    #[test]
    fn genuine_reordered_scenes_without_donor_collision_preserved_intact() {
        let segs = vec![
            Segment {
                master_start_s: 258.0,
                master_end_s: 5150.0,
                donor_offset_s: -258.0, // donor 0..4892
            },
            // Real reordered scene shifted by -111 s relative to surrounding timeline
            // (unique Donor span 4907..4932, zero collision).
            Segment {
                master_start_s: 5200.0,
                master_end_s: 5225.0,
                donor_offset_s: -293.0, // donor 4907..4932
            },
            // Mid section after reordered scene (donor 5060..7350)
            Segment {
                master_start_s: 5242.0,
                master_end_s: 7532.0,
                donor_offset_s: -182.0, // donor 5060..7350 (delta from prev = +111 s)
            },
            // Reordered 3rd act jumping +158 s (unique Donor span 7605.6..7820.6)
            Segment {
                master_start_s: 7601.0,
                master_end_s: 7816.0,
                donor_offset_s: 4.6, // donor 7605.6..7820.6 (delta ~ +186.6 s; +158 s class)
            },
            // Coherent credits (#62) + a duplicate clone (#64) to exercise full solver
            Segment {
                master_start_s: 7816.0,
                master_end_s: 7869.0,
                donor_offset_s: -3.0, // donor 7813..7866
            },
            Segment {
                master_start_s: 7869.0,
                master_end_s: 7921.0,
                donor_offset_s: -58.0, // donor 7811..7863 (duplicate of #62!)
            },
        ];

        let (deduped, stats) = resolve_donor_interval_collisions(&segs, None, 1.0);
        let (final_segs, pruned) =
            prune_spurious_reordered_micro_islands(&deduped, None, 1.0, 7967.8);

        assert_eq!(stats.evicted_clones, 1, "only duplicate credits clone should be evicted");
        assert_eq!(pruned, 0, "no real segments should be pruned as micro-islands");
        assert_eq!(final_segs.len(), 5, "all 5 non-duplicate scenes must remain, got {final_segs:?}");

        let reord_neg = final_segs
            .iter()
            .find(|s| (s.master_start_s - 5200.0).abs() < 0.01)
            .expect("reordered scene (-111 s shift) must be preserved");
        assert_eq!(reord_neg.master_end_s, 5225.0);
        assert_eq!(reord_neg.donor_offset_s, -293.0);

        let reord_pos = final_segs
            .iter()
            .find(|s| (s.master_start_s - 7601.0).abs() < 0.01)
            .expect("reordered 3rd act (+158 s class) must be preserved");
        assert_eq!(reord_pos.master_end_s, 7816.0);
        assert_eq!(reord_pos.donor_offset_s, 4.6);
    }

    /// 4. Spurious isolated micro-island (`~1.3 s`, e.g. `#47`) must be discarded
    /// without affecting real segments or strongly-confirmed short monotonic lines.
    #[test]
    fn spurious_isolated_micro_island_pruned_without_affecting_real_segments() {
        let segs = vec![
            Segment {
                master_start_s: 100.0,
                master_end_s: 300.0,
                donor_offset_s: -10.0,
            },
            // Spurious 1.3 s micro-island surrounded by gaps & incoherent jump (#47 pattern)
            Segment {
                master_start_s: 305.0,
                master_end_s: 306.3,
                donor_offset_s: -95.0,
            },
            // Spurious 1.3 s micro-island contiguous on one edge with incoherent jumps on both
            Segment {
                master_start_s: 310.0,
                master_end_s: 311.3,
                donor_offset_s: 42.0,
            },
            Segment {
                master_start_s: 311.3,
                master_end_s: 600.0,
                donor_offset_s: -12.0,
            },
            // Real short 2.0 s monotonic segment WITH strong waveform confirmation -> kept
            // (donor 589..591 sits strictly monotonically between 588 and 592)
            Segment {
                master_start_s: 602.0,
                master_end_s: 604.0,
                donor_offset_s: -13.0,
            },
            // Real normal segment -> kept
            Segment {
                master_start_s: 606.0,
                master_end_s: 900.0,
                donor_offset_s: -14.0,
            },
        ];

        let ev = vec![
            SegmentEvidence {
                med_conf: 30.0,
                med_psr: 3.5,
                med_env_corr: 0.70,
                max_mod_db: 18.0,
            },
            SegmentEvidence {
                med_conf: 9.0,
                med_psr: 1.4,
                med_env_corr: 0.15,
                max_mod_db: 7.0,
            },
            SegmentEvidence {
                med_conf: 11.0,
                med_psr: 1.5,
                med_env_corr: 0.18,
                max_mod_db: 8.0,
            },
            SegmentEvidence {
                med_conf: 32.0,
                med_psr: 3.8,
                med_env_corr: 0.75,
                max_mod_db: 18.0,
            },
            SegmentEvidence {
                med_conf: 28.0,
                med_psr: 3.2,
                med_env_corr: 0.55,
                max_mod_db: 16.0,
            },
            SegmentEvidence {
                med_conf: 31.0,
                med_psr: 3.6,
                med_env_corr: 0.72,
                max_mod_db: 17.0,
            },
        ];

        let (out, pruned) = prune_spurious_reordered_micro_islands(&segs, Some(&ev), 1.0, 920.0);
        assert_eq!(pruned, 2, "expected both 1.3s spurious micro-islands pruned, got {out:?}");
        assert_eq!(out.len(), 4, "expected 3 long segments + 1 strongly confirmed short line kept");
        assert!(
            !out.iter().any(|s| (s.master_start_s - 305.0).abs() < 0.01),
            "gap-isolated 1.3 s micro-island must be pruned"
        );
        assert!(
            !out.iter().any(|s| (s.master_start_s - 310.0).abs() < 0.01),
            "jump-incoherent 1.3 s micro-island must be pruned"
        );
        assert!(
            out.iter().any(|s| (s.master_start_s - 602.0).abs() < 0.01),
            "strongly confirmed monotonic 2.0 s line must be preserved"
        );
    }
}
