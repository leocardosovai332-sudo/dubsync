use super::gcc_phat::PhatEngine;
use super::sliding::AnchorPoint;
use crate::audio::AnchorSample;
use crate::error::Result;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

/// Minimum peak-to-second ratio (`p2s`) required for real sliding anchors
/// (`peak_to_second_ratio > 0.0`) before entering `OffsetMap::build` median
/// smoothing. Uncorrelated cross-language noise over `±60 s` routinely hits
/// `confidence ≈ 6..9.5` while staying at `p2s ≈ 1.00..1.20`.
/// Legacy/synthetic anchors with `peak_to_second_ratio == 0.0` are exempt.
const ANCHOR_MIN_P2S: f32 = 1.25;

/// High-confidence exception for genuinely periodic audio (e.g. repetitive
/// theme music) whose secondary peak slightly lowers `p2s` below `1.25` while
/// SNR confidence remains decisively strong.
const ANCHOR_PERIODIC_HIGH_CONF: f32 = 12.0;
const ANCHOR_PERIODIC_MIN_P2S: f32 = 1.12;

/// Maximum `|delta_s|` (`35 ms`) to merge two adjacent segments across an unanchored
/// (`low-conf`) gap in `--reordered-scenes` mode into a single continuous segment.
/// Also caps the cumulative offset drift across all original sub-segments within
/// any merged chain to `<= 35 ms`.
pub const REORDERED_GAP_MERGE_MAX_DELTA_S: f32 = 0.035;

/// Maximum `|delta_s|` (`150 ms`) to bridge an unanchored (`low-conf`) gap in
/// `--reordered-scenes` mode end-to-end while keeping both original `donor_offset_s`
/// values separate and placing the micro-splice inside a Master silence within or
/// adjacent to the closed gap. Gaps with `|delta_s| > 150 ms` are left untouched
/// to preserve real cuts, extended scenes, and reordered scenes.
pub const REORDERED_GAP_BRIDGE_MAX_DELTA_S: f32 = 0.150;

/// Minimum open gap width (seconds) considered by [`OffsetMap::close_reordered_continuous_gaps`].
const REORDERED_GAP_MIN_OPEN_S: f32 = 1e-3;

/// Tolerance (seconds) for `[0.0, donor_duration_s]` Donor boundary coverage checks.
const REORDERED_GAP_DONOR_BOUNDS_EPS_S: f32 = 1e-4;

/// Minimum Donor-time overlap (seconds) considered a collision with another kept segment.
const REORDERED_GAP_DONOR_COLLISION_EPS_S: f32 = 0.01;

/// Opening-silence exclusion threshold (seconds), matching `OPENING_SILENCE_EPS_S`
/// in `sync::applier`.
const REORDERED_BRIDGE_OPENING_SILENCE_EPS_S: f32 = 0.15;

/// Minimum distance from outer segment bounds for interior silence snaps (seconds),
/// matching `INTERIOR_SNAP_MIN_TIME_S` in `sync::applier`.
const REORDERED_BRIDGE_MIN_SEG_MARGIN_S: f32 = 0.50;

/// Summary of unanchored (`low-conf`) gap closures and outer-edge extensions
/// performed by [`OffsetMap::close_reordered_continuous_gaps`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReorderedGapCloseStats {
    pub merged_gaps: usize,
    pub bridged_gaps: usize,
    pub bridged_in_master_silence: usize,
    pub extended_head: bool,
    pub extended_tail: bool,
}

/// Shared anchor quality gate combining SNR `confidence >= min_confidence` with
/// `peak_to_second_ratio` (`p2s`) rejection of broad-search noise peaks.
#[inline]
pub(crate) fn anchor_passes_quality(a: AnchorPoint, min_confidence: f32) -> bool {
    if !a.master_time_s.is_finite()
        || !a.offset_s.is_finite()
        || !a.confidence.is_finite()
        || a.confidence < min_confidence
    {
        return false;
    }
    if a.peak_to_second_ratio.is_nan() {
        return false;
    }
    if a.peak_to_second_ratio <= 0.0 || a.peak_to_second_ratio.is_infinite() {
        return true;
    }
    if a.peak_to_second_ratio >= ANCHOR_MIN_P2S {
        return true;
    }
    a.confidence >= ANCHOR_PERIODIC_HIGH_CONF
        && a.peak_to_second_ratio >= ANCHOR_PERIODIC_MIN_P2S
}

/// Estimate typical intra-plateau consecutive anchor jitter (median `|Δoff|`
/// over pairs agreeing within `<= 0.25 s`). Returns `0.0` for clean/synthetic
/// tracks with fewer than 6 intra-plateau pairs.
fn estimate_intra_plateau_jitter_mad(kept: &[AnchorPoint]) -> f32 {
    if kept.len() < 7 {
        return 0.0;
    }
    let mut diffs: Vec<f64> = Vec::with_capacity(kept.len());
    for w in kept.windows(2) {
        let d = (w[1].offset_s - w[0].offset_s).abs();
        if d <= 0.25 {
            diffs.push(f64::from(d));
        }
    }
    if diffs.len() < 6 {
        return 0.0;
    }
    median_f64(&mut diffs).unwrap_or(0.0) as f32
}

/// Failure modes for `OffsetMap::build`. Surfaced to the caller (instead of returning
/// a dummy `OffsetMap` with zero-length valid range) so the binary can fail with a
/// non-zero exit code when the inputs share no detectable content.
#[derive(Debug, Error)]
pub enum BuildError {
    #[error(
        "no anchors survived the confidence filter (kept 0 of {total}, min_confidence={min_confidence}); \
         the master and donor files may not share content, or the anchor track choice is wrong"
    )]
    NoUsableAnchors { total: usize, min_confidence: f32 },
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Segment {
    pub master_start_s: f32,
    pub master_end_s: f32,
    pub donor_offset_s: f32,
}

/// Confirmed high-confidence anchor bounds flanking interior boundary `i`
/// (between `segments[i]` and `segments[i + 1]`).
///
/// Populated automatically by [`OffsetMap::build`] and tightened against the
/// refined boundaries by [`OffsetMap::update_boundary_guards`]. Used both by
/// local coarse-to-fine boundary refinement (to bracket the uncertain zone)
/// and by the splicer's silence-snap safety lock (so snapping never crosses a
/// confirmed anchor of either segment).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct BoundaryAnchorGuard {
    /// Start timestamp (master seconds) of the last confirmed anchor in `segments[i]`.
    pub prev_anchor_start_s: f32,
    /// Effective correlation window duration (seconds) of that anchor.
    pub prev_anchor_window_s: f32,
    /// Start timestamp (master seconds) of the first confirmed anchor in `segments[i + 1]`.
    pub next_anchor_start_s: f32,
    /// Effective correlation window duration (seconds) of that anchor.
    pub next_anchor_window_s: f32,
}

impl BoundaryAnchorGuard {
    pub fn prev_anchor_center_s(self) -> f32 {
        self.prev_anchor_start_s + self.prev_anchor_window_s * 0.5
    }

    pub fn prev_anchor_end_s(self) -> f32 {
        self.prev_anchor_start_s + self.prev_anchor_window_s
    }

    pub fn next_anchor_center_s(self) -> f32 {
        self.next_anchor_start_s + self.next_anchor_window_s * 0.5
    }

    pub fn next_anchor_end_s(self) -> f32 {
        self.next_anchor_start_s + self.next_anchor_window_s
    }
}

/// Reason why a sliding correlation window did not survive into `anchors_kept`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RejectedReason {
    Silent,
    LowConf,
    Outlier,
}

impl RejectedReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::LowConf => "low-conf",
            Self::Outlier => "outlier",
        }
    }

    /// Display priority for terminal diagnostics: actionable anomalies
    /// (`outlier`, `low-conf`) come first, benign `silent` windows last.
    pub fn display_priority(self) -> u8 {
        match self {
            Self::Outlier => 0,
            Self::LowConf => 1,
            Self::Silent => 2,
        }
    }
}

/// Exact per-reason counts of rejected correlation windows.
/// Always satisfies `silent + low_conf + outlier == OffsetMap::rejected_count`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedBreakdown {
    pub silent: usize,
    pub low_conf: usize,
    pub outlier: usize,
}

impl RejectedBreakdown {
    pub fn total(self) -> usize {
        self.silent + self.low_conf + self.outlier
    }
}

/// Lightweight per-rejected-window metadata (~16 bytes, zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RejectedAnchorDiag {
    pub master_s: f32,
    pub reason: RejectedReason,
    #[serde(default)]
    pub measured_offset_s: Option<f32>,
}

/// Origin of a detected `--max-segment-jump-s` jump suppression event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SuppressedJumpSource {
    TransitionLimit,
    OutlierCluster,
}

impl SuppressedJumpSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TransitionLimit => "transition_limit",
            Self::OutlierCluster => "outlier_cluster",
        }
    }
}

/// Lightweight metadata for a candidate segment jump blocked by `--max-segment-jump-s`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SuppressedJumpDiag {
    pub master_time_s: f32,
    pub delta_s: f32,
    pub proposed_offset_s: f32,
    pub max_segment_jump_s: f32,
    pub window_count: usize,
    pub source: SuppressedJumpSource,
}

/// Confirmed pre-cut / post-cut transition edges recorded by `[5/7]` boundary
/// refinement for one interior segment boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BoundaryTransitionZone {
    pub last_a_s: Option<f32>,
    pub first_b_s: Option<f32>,
    /// Exact `(t_in_s, t_out_s)` insertion/cut seam pinned by Dual-Edge Seam Lock
    /// when `seam_locked` is true (`t_out_s == t_in_s + |delta_s|` for `delta_s < -0.15`,
    /// or `t_out_s == t_in_s` for symmetric positive-delta lock `delta_s > +0.15`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_edge_seam_s: Option<(f32, f32)>,
    /// True when a Dual-Edge locked seam already lies inside a clean
    /// Master silence (act break) without active speech across the seam.
    #[serde(default)]
    pub seam_in_master_silence: bool,
    /// True when a Dual-Edge locked negative-delta Master insertion `[t_in, t_out]`
    /// contains confirmed active vocal speech (distinct from steady room-tone/music).
    #[serde(default)]
    pub seam_has_active_speech: bool,
    /// True only when Dual-Edge Seam Lock positively confirmed strong pre/post
    /// correlation and internal divergence across the pinned seam. Speech Guard
    /// (`±250 ms` micro-snap) is strictly conditioned on `seam_locked == true`.
    #[serde(default)]
    pub seam_locked: bool,
    /// True when Donor is discontinuous across this boundary (reordered scene
    /// or simultaneous scene substitution), so `segments[i].master_end_s` and
    /// `segments[i + 1].master_start_s` were refined independently and their
    /// real unmapped gap `W_gap = m_start_{i+1} - m_end_i` must be preserved
    /// instead of synthesizing a gap from `delta_s`.
    #[serde(default)]
    pub independent_edges: bool,
}

/// Metadata for a rescued reordered (non-monotonic donor order) scene.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReorderedSceneDiag {
    pub segment_index: usize,
    pub master_start_s: f32,
    pub master_end_s: f32,
    pub donor_start_s: f32,
    pub donor_end_s: f32,
    pub offset_s: f32,
}

/// Record of a large (`> --max-segment-jump-s`, `<= 180 s`) coherent extended-cut
/// plateau accepted under `--fill-extended-scenes`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AcceptedExtendedJumpDiag {
    pub master_time_s: f32,
    pub delta_s: f32,
    pub window_count: usize,
}

/// Lightweight `[5/7]` diagnostics attached to [`OffsetMap`] (< 4 KiB total).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnchorDiagnostics {
    #[serde(default)]
    pub rejected_breakdown: RejectedBreakdown,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected_windows: Vec<RejectedAnchorDiag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suppressed_jumps: Vec<SuppressedJumpDiag>,
    /// Direct transition suppressions captured during `OffsetMap::build`,
    /// retained so post-refinement refresh merges cleanly without losing them.
    #[serde(skip)]
    direct_suppressed_jumps: Vec<SuppressedJumpDiag>,
    /// Master-time ranges `(lo, hi)` of spurious opening/lead-in staircase
    /// segments collapsed by [`OffsetMap::collapse_spurious_lead_in_staircase`],
    /// excluded from `suppressed_jumps` diagnostics.
    #[serde(skip)]
    collapsed_lead_in_ranges: Vec<(f32, f32)>,
    /// Effective correlation window duration (seconds) used when building or
    /// refining this map, enabling wide-window rescue bounds without changing
    /// downstream signatures.
    #[serde(skip)]
    pub(crate) correlation_window_s: f32,
    /// Per-interior-boundary confirmed transition edges `(last_a_s, first_b_s)`
    /// populated by transition refinement (`len == segments.len() - 1` when set).
    #[serde(skip)]
    pub(crate) transition_zones: Vec<BoundaryTransitionZone>,
    /// Large coherent extended-scene jumps accepted under `--fill-extended-scenes`.
    #[serde(skip)]
    pub(crate) accepted_extended_jumps: Vec<AcceptedExtendedJumpDiag>,
    /// Rescued reordered (non-monotonic donor-time) scenes from the global mapper.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reordered_scenes: Vec<ReorderedSceneDiag>,
    /// True when this map was produced or augmented by the global non-linear
    /// active-interval mapper (`--reordered-scenes`).
    #[serde(default)]
    pub non_linear_active_intervals: bool,
}

impl AnchorDiagnostics {
    pub fn is_empty(&self) -> bool {
        self.rejected_breakdown.total() == 0
            && self.rejected_windows.is_empty()
            && self.suppressed_jumps.is_empty()
            && self.reordered_scenes.is_empty()
            && !self.non_linear_active_intervals
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OffsetMap {
    pub segments: Vec<Segment>,
    pub master_duration_s: f32,
    pub anchor_count: usize,
    pub rejected_count: usize,
    /// Number of would-be segment boundaries that were suppressed because the
    /// proposed offset jump exceeded `max_jump_s`. These are typically GCC-PHAT
    /// false positives in low-information regions (end credits' repetitive music,
    /// long sustained tones, etc.) where the autocorrelation has multiple
    /// equally-plausible peaks.
    #[serde(default)]
    pub suppressed_jumps: usize,
    /// Master timestamps outside `[valid_master_start_s, valid_master_end_s]` had no
    /// confident correlation evidence and are rendered as silence in synced dubs to
    /// avoid playing extrapolated garbage (e.g. mismatched intros).
    pub valid_master_start_s: f32,
    pub valid_master_end_s: f32,
    /// Per-interior-boundary confirmed anchor guards (`len == segments.len() - 1`
    /// when built from anchors; may be empty for synthetic maps).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundary_guards: Vec<BoundaryAnchorGuard>,
    /// Optional master timestamp `T_entry_master` when positive-evidence auditing
    /// proves that the donor opens with an incompatible streaming intro/bumper
    /// (`0 <= donor_t < T_entry_donor <= 30 s`) while the master has active speech
    /// (`>= speech_db`) and correlation steps up abruptly at `T_entry_master`.
    /// `None` whenever uncertain (e.g. silent/musical opening) so dubbing plays from `donor_t = 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_intro_end_master_s: Option<f32>,
    /// Lightweight per-window rejection and suppressed-jump diagnostics from `[5/7]`.
    #[serde(default, skip_serializing_if = "AnchorDiagnostics::is_empty")]
    pub diagnostics: AnchorDiagnostics,
}

impl OffsetMap {
    /// Build a piecewise-constant map from raw anchors.
    ///
    /// Pipeline:
    ///   1. drop anchors with confidence below `min_confidence`
    ///   2. median-filter offsets in a 5-wide kernel to kill single-window outliers
    ///   3. detect jumps where successive offsets differ by more than one frame
    ///      (1 / `frame_rate`), emit a transition between the two windows
    ///   4. **suppress** any jump whose magnitude exceeds `max_jump_s` — those are
    ///      almost always GCC-PHAT false positives in low-information regions
    ///      (repetitive end-credits music, long tones) where the autocorrelation
    ///      has multiple equally-good peaks. The current offset extrapolates past
    ///      the suppressed point.
    ///   5. clamp the last segment to `master_duration_s`
    ///   6. record the master-time range covered by kept anchors as the "valid" range
    pub fn build(
        anchors: &[AnchorPoint],
        frame_rate: f32,
        master_duration_s: f32,
        correlation_window_s: f32,
        min_confidence: f32,
        max_jump_s: f32,
    ) -> std::result::Result<Self, BuildError> {
        Self::build_with_silent_flags(
            anchors,
            &[],
            frame_rate,
            master_duration_s,
            correlation_window_s,
            min_confidence,
            max_jump_s,
        )
    }

    /// Same as [`OffsetMap::build`], accepting per-window `silent_flags` from
    /// [`super::sliding::correlate_sliding_with_silent_flags`] so silence-skipped
    /// windows are distinguished cleanly from low-confidence peaks in diagnostics.
    pub fn build_with_silent_flags(
        anchors: &[AnchorPoint],
        silent_flags: &[bool],
        frame_rate: f32,
        master_duration_s: f32,
        correlation_window_s: f32,
        min_confidence: f32,
        max_jump_s: f32,
    ) -> std::result::Result<Self, BuildError> {
        Self::build_with_options(
            anchors,
            silent_flags,
            frame_rate,
            master_duration_s,
            correlation_window_s,
            min_confidence,
            max_jump_s,
            false,
        )
    }

    /// Full map builder with optional extended-scene plateau rescue
    /// (`allow_extended_scenes`, enabled by `--fill-extended-scenes`): accepts
    /// verified coherent plateaus (`>= 3` consecutive raw windows agreeing within
    /// `<= 0.25 s` with strong correlation confidence) even when `|delta_s| > max_jump_s`
    /// up to `180 s`, while still rejecting isolated 1–2 window spikes.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_options(
        anchors: &[AnchorPoint],
        silent_flags: &[bool],
        frame_rate: f32,
        master_duration_s: f32,
        correlation_window_s: f32,
        min_confidence: f32,
        max_jump_s: f32,
        allow_extended_scenes: bool,
    ) -> std::result::Result<Self, BuildError> {
        Self::build_with_mode(
            anchors,
            silent_flags,
            frame_rate,
            master_duration_s,
            correlation_window_s,
            min_confidence,
            max_jump_s,
            allow_extended_scenes,
            true,
        )
    }

    /// Internal builder with explicit `monotonic_mode` flag (`true` for default and
    /// `--fill-extended-scenes`, `false` when invoked as the linear fast-path under
    /// `--reordered-scenes`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_mode(
        anchors: &[AnchorPoint],
        silent_flags: &[bool],
        frame_rate: f32,
        master_duration_s: f32,
        correlation_window_s: f32,
        min_confidence: f32,
        max_jump_s: f32,
        allow_extended_scenes: bool,
        monotonic_mode: bool,
    ) -> std::result::Result<Self, BuildError> {
        let total = anchors.len();
        let kept: Vec<AnchorPoint> = anchors
            .iter()
            .copied()
            .filter(|&a| anchor_passes_quality(a, min_confidence))
            .collect();
        let rejected_count = total - kept.len();

        if kept.is_empty() {
            return Err(BuildError::NoUsableAnchors {
                total,
                min_confidence,
            });
        }

        let smoothed = median_filter_offsets(&kept, 5);
        let global_dom = find_global_dominant_plateau(&kept, correlation_window_s);

        let active_total = anchors
            .iter()
            .enumerate()
            .filter(|&(i, _)| !silent_flags.get(i).copied().unwrap_or(false))
            .count()
            .max(kept.len());
        let kept_active_frac = if active_total > 0 {
            kept.len() as f32 / active_total as f32
        } else {
            1.0
        };
        let intra_plateau_mad_s = estimate_intra_plateau_jitter_mad(&kept);
        let noisy_cross_lang = kept_active_frac < 0.70 || intra_plateau_mad_s > 0.015;

        let frame_threshold = 1.0 / frame_rate;
        let plateau_tol = frame_threshold.max(0.05);
        let short_jitter_tol = if noisy_cross_lang {
            frame_threshold.max((intra_plateau_mad_s * 4.0).clamp(0.08, 0.18))
        } else {
            frame_threshold
        };
        let mut segments: Vec<Segment> = Vec::new();
        let mut run_ranges: Vec<(usize, usize)> = Vec::new();
        let mut run_start_idx = 0usize;
        let mut seg_start_s = 0.0_f32;
        let mut current_offset = smoothed[0].offset_s;
        let mut suppressed_jumps = 0usize;
        let mut suppressed_log: Vec<SuppressedJump> = Vec::new();
        let mut accepted_extended_jumps: Vec<AcceptedExtendedJumpDiag> = Vec::new();
        let mut alias_suppress_until = 0usize;
        let mut noise_skip_until = 0usize;
        let mut visited_global_dom = global_dom.is_some_and(|d| {
            d.is_clearly_dominant
                && (current_offset - d.offset_s).abs() <= DOMINANT_PLATEAU_CLUSTER_TOL_S
        });

        // Track the strongest confirmed plateau seen so far using RAW `kept` anchor
        // agreement (immune to 5-wide median-filter copying a single noise outlier
        // onto adjacent indices).
        let mut cur_agree_count =
            usize::from((kept[0].offset_s - current_offset).abs() <= plateau_tol);
        let mut cur_agree_first_t = kept[0].master_time_s;
        let mut cur_agree_last_end_t =
            kept[0].master_time_s + kept[0].effective_window_s(correlation_window_s);
        let mut max_prev_plateau_count = cur_agree_count;
        let mut max_prev_plateau_span_s = if cur_agree_count > 0 {
            cur_agree_last_end_t - cur_agree_first_t
        } else {
            0.0
        };

        // A window of length W starting at master time t reports the *dominant* offset
        // across [t, t+W], so a 50/50 split (where the reported offset flips between
        // adjacent anchors) happens near the midpoint of their window centers:
        //   center(a) = a.master_time_s + a.effective_window_s(W) * 0.5
        // When both anchors use the global window W this reduces identically to
        // (t_a + t_b) / 2 + W / 2, while staying accurate for denser opening windows.
        for idx in 1..smoothed.len() {
            if idx < alias_suppress_until {
                suppressed_jumps += 1;
                continue;
            }
            if idx < noise_skip_until {
                continue;
            }
            let prev = smoothed[idx - 1];
            let curr = smoothed[idx];
            let jump = curr.offset_s - current_offset;
            let jump_abs = jump.abs();
            if jump_abs <= frame_threshold {
                if (kept[idx].offset_s - current_offset).abs() <= plateau_tol {
                    if cur_agree_count == 0 {
                        cur_agree_first_t = kept[idx].master_time_s;
                    }
                    cur_agree_count += 1;
                    let curr_end =
                        kept[idx].master_time_s + kept[idx].effective_window_s(correlation_window_s);
                    if curr_end > cur_agree_last_end_t {
                        cur_agree_last_end_t = curr_end;
                    }
                    let span = cur_agree_last_end_t - cur_agree_first_t;
                    if cur_agree_count > max_prev_plateau_count {
                        max_prev_plateau_count = cur_agree_count;
                    }
                    if span > max_prev_plateau_span_s {
                        max_prev_plateau_span_s = span;
                    }
                }
                continue;
            }
            if jump_abs > max_jump_s {
                // Global Dominant Plateau exception:
                // Before allowing `--max-segment-jump-s` to block a large jump, check
                // whether `curr` enters the file's globally dominant offset plateau
                // (never previously visited) that clearly dominates every micro-plateau
                // seen so far (e.g. a false 4-window lock inside a long opening recap
                // must never block entering the 200-window episode body at `-195.08 s`).
                let (is_entering_global_dom, rem_dom_count, rem_dom_span_s) =
                    check_entering_global_dominant_plateau(
                        &kept,
                        idx,
                        curr.offset_s,
                        global_dom,
                        visited_global_dom,
                        correlation_window_s,
                        max_prev_plateau_count,
                        max_prev_plateau_span_s,
                    );

                // Opening/recap dominant-plateau exception: also allow a strictly larger
                // opening plateau when no dominant global plateau exists at a different offset
                // (prevents premature lock onto a 4-window recap false match when the true
                // global plateau is far larger at another offset).
                let (is_dominant_opening_plateau, new_run_count) = if is_entering_global_dom {
                    (true, rem_dom_count)
                } else {
                    let (ok, run_cnt, run_span_s) = check_dominant_opening_plateau_with_span(
                        &smoothed,
                        &kept,
                        idx,
                        plateau_tol,
                        correlation_window_s,
                        max_prev_plateau_count,
                        max_prev_plateau_span_s,
                    );
                    let blocked_by_larger_global = global_dom.is_some_and(|d| {
                        d.is_clearly_dominant
                            && !visited_global_dom
                            && (curr.offset_s - d.offset_s).abs() > DOMINANT_PLATEAU_CLUSTER_TOL_S
                            && run_span_s < d.covered_duration_s * 0.40
                            && run_cnt < 8
                    });
                    (ok && !blocked_by_larger_global, run_cnt)
                };

                let extended_plateau_windows = if !is_dominant_opening_plateau
                    && allow_extended_scenes
                    && jump_abs <= EXTENDED_CUT_MAX_JUMP_S
                {
                    check_extended_cut_plateau(&kept, idx, curr.offset_s, min_confidence)
                } else {
                    None
                };

                if !is_dominant_opening_plateau && extended_plateau_windows.is_none() {
                    // GCC-PHAT picked a different correlation peak in a low-information
                    // region (e.g. credits music). Real master/donor pairs rarely have
                    // jumps this large — credits can shift by tens of seconds in theory,
                    // but anything past `max_jump_s` is overwhelmingly more likely a
                    // false positive than a real edit. Suppress and keep extrapolating
                    // the current offset; the user can raise `--max-segment-jump-s` if
                    // they're working with content that has genuinely large jumps.
                    tracing::warn!(
                        master_time_s = curr.master_time_s,
                        proposed_offset_s = curr.offset_s,
                        current_offset_s = current_offset,
                        jump_s = jump,
                        max_allowed_s = max_jump_s,
                        "suppressing offset jump as likely false detection — raise --max-segment-jump-s if this is a real edit"
                    );
                    suppressed_log.push(SuppressedJump {
                        idx,
                        master_time_s: curr.master_time_s,
                        proposed_offset_s: curr.offset_s,
                        jump_s: jump,
                    });
                    suppressed_jumps += 1;
                    continue;
                }
                if let Some(ext_wins) = extended_plateau_windows {
                    let prev_center =
                        prev.master_time_s + prev.effective_window_s(correlation_window_s) * 0.5;
                    let curr_center =
                        curr.master_time_s + curr.effective_window_s(correlation_window_s) * 0.5;
                    let boundary_est = ((prev_center + curr_center) * 0.5).min(master_duration_s);
                    accepted_extended_jumps.push(AcceptedExtendedJumpDiag {
                        master_time_s: boundary_est,
                        delta_s: jump,
                        window_count: ext_wins,
                    });
                    tracing::info!(
                        master_time_s = format!("{:.3}", boundary_est),
                        proposed_offset_s = format!("{:+.3}", curr.offset_s),
                        current_offset_s = format!("{:+.3}", current_offset),
                        jump_s = format!("{:+.3}", jump),
                        coherent_windows = ext_wins,
                        "Extended cut jump accepted (--fill-extended-scenes)"
                    );
                } else {
                    tracing::info!(
                        master_time_s = curr.master_time_s,
                        proposed_offset_s = curr.offset_s,
                        current_offset_s = current_offset,
                        jump_s = jump,
                        new_run_count,
                        max_prev_plateau_count,
                        global_dominant = is_entering_global_dom,
                        rem_dom_span_s = format!("{:.1}", rem_dom_span_s),
                        "accepting large jump into global dominant episode plateau (recap/lead-in)"
                    );
                }
            } else if cur_agree_count >= 2 {
                // Anti-fragmentation guard on candidate transitions (`<= max_jump_s`)
                // once we are on an established plateau (`cur_agree_count >= 2`):
                // 1. Block 0-raw-anchor "ghost medians" fabricated by the 5-wide median
                //    filter across noisy outlier bursts (zero raw anchors in the run
                //    actually measured `curr.offset_s`).
                // 2. In noisy/cross-language tracks, absorb short intra-plateau jitter
                //    oscillations (`<= short_jitter_tol`, `<= 2` raw anchors) while
                //    preserving sustained `>= 3`-anchor reel micro-cuts and clean-audio
                //    1–2 frame cuts.
                // 3. Block isolated 1-raw-anchor interior excursions that bounce back
                //    to `current_offset` (or fail to form a plateau in noisy tracks),
                //    while always preserving real short scenes with `>= 2` anchors.
                let mut cand_run_end = idx + 1;
                while cand_run_end < smoothed.len()
                    && (smoothed[cand_run_end].offset_s - curr.offset_s).abs() <= plateau_tol
                {
                    cand_run_end += 1;
                }
                let cand_raw_count =
                    count_agreeing_raw_anchors(&kept[idx..cand_run_end], curr.offset_s, plateau_tol);
                if cand_raw_count == 0 && cand_run_end < smoothed.len() {
                    tracing::debug!(
                        master_time_s = curr.master_time_s,
                        proposed_offset_s = curr.offset_s,
                        current_offset_s = current_offset,
                        run_smoothed_len = cand_run_end - idx,
                        "skipping 0-raw-anchor ghost median step"
                    );
                    noise_skip_until = cand_run_end;
                    continue;
                }
                if noisy_cross_lang
                    && jump_abs <= short_jitter_tol
                    && cand_raw_count <= 2
                    && cand_run_end < smoothed.len()
                {
                    tracing::debug!(
                        master_time_s = curr.master_time_s,
                        proposed_offset_s = curr.offset_s,
                        current_offset_s = current_offset,
                        jump_s = jump,
                        short_jitter_tol,
                        cand_raw_count,
                        "absorbing cross-language intra-plateau jitter oscillation"
                    );
                    noise_skip_until = cand_run_end;
                    continue;
                }
                if cand_raw_count == 1 && cand_run_end < smoothed.len() {
                    let returns_to_plateau = smoothed[cand_run_end
                        ..(cand_run_end + 4).min(smoothed.len())]
                        .iter()
                        .any(|a| {
                            (a.offset_s - current_offset).abs() <= SYMMETRIC_ISLAND_PLATEAU_TOL_S
                        });
                    let next_agrees = (smoothed[cand_run_end].offset_s - curr.offset_s).abs()
                        <= SYMMETRIC_ISLAND_PLATEAU_TOL_S;
                    let raw_strong = kept[idx..cand_run_end]
                        .iter()
                        .filter(|a| (a.offset_s - curr.offset_s).abs() <= plateau_tol)
                        .any(|&a| {
                            a.confidence >= 14.0
                                && (a.peak_to_second_ratio <= 0.0
                                    || a.peak_to_second_ratio.is_infinite()
                                    || a.peak_to_second_ratio >= 2.5)
                        });
                    if returns_to_plateau || (noisy_cross_lang && !next_agrees && !raw_strong) {
                        tracing::debug!(
                            master_time_s = curr.master_time_s,
                            proposed_offset_s = curr.offset_s,
                            current_offset_s = current_offset,
                            jump_s = jump,
                            returns_to_plateau,
                            noisy_cross_lang,
                            "skipping isolated 1-raw-anchor interior excursion"
                        );
                        noise_skip_until = cand_run_end;
                        continue;
                    }
                }

                // Defense 1: block short runs (<= 2 RAW anchors) adjacent to suppressed
                // (`> max_jump_s`) windows when they exhibit window-boundary aliasing
                // (e.g. `|suppressed_jump - jump| ≈ k * 0.5 * W`) or jump briefly at the
                // edge/middle of an unstable suppressed block and return to the prior plateau.
                if let Some((run_end, raw_run_count, sup, reason)) =
                    detect_suppressed_neighbor_aliasing(
                        &smoothed,
                        &kept,
                        idx,
                        current_offset,
                        jump,
                        plateau_tol,
                        correlation_window_s,
                        max_jump_s,
                        max_prev_plateau_count,
                        max_prev_plateau_span_s,
                        &suppressed_log,
                    )
                {
                    tracing::warn!(
                        master_time_s = curr.master_time_s,
                        proposed_offset_s = curr.offset_s,
                        current_offset_s = current_offset,
                        jump_s = jump,
                        run_raw_anchors = raw_run_count,
                        run_smoothed_anchors = run_end - idx,
                        neighbor_suppressed_time_s = sup.master_time_s,
                        neighbor_suppressed_offset_s = sup.proposed_offset_s,
                        neighbor_suppressed_jump_s = sup.jump_s,
                        reason,
                        "suppressing aliased/unstable offset jump adjacent to suppressed region"
                    );
                    alias_suppress_until = run_end;
                    suppressed_jumps += 1;
                    continue;
                }
            }
            let prev_center =
                prev.master_time_s + prev.effective_window_s(correlation_window_s) * 0.5;
            let curr_center =
                curr.master_time_s + curr.effective_window_s(correlation_window_s) * 0.5;
            let boundary = ((prev_center + curr_center) * 0.5).min(master_duration_s);
            segments.push(Segment {
                master_start_s: seg_start_s,
                master_end_s: boundary,
                donor_offset_s: current_offset,
            });
            run_ranges.push((run_start_idx, idx));
            run_start_idx = idx;
            seg_start_s = boundary;
            current_offset = curr.offset_s;
            if global_dom.is_some_and(|d| {
                d.is_clearly_dominant
                    && (current_offset - d.offset_s).abs() <= DOMINANT_PLATEAU_CLUSTER_TOL_S
            }) {
                visited_global_dom = true;
            }
            cur_agree_count =
                usize::from((kept[idx].offset_s - current_offset).abs() <= plateau_tol);
            cur_agree_first_t = kept[idx].master_time_s;
            cur_agree_last_end_t =
                kept[idx].master_time_s + kept[idx].effective_window_s(correlation_window_s);
        }
        segments.push(Segment {
            master_start_s: seg_start_s,
            master_end_s: master_duration_s,
            donor_offset_s: current_offset,
        });
        run_ranges.push((run_start_idx, smoothed.len()));

        // Defense 2: post-segmentation filter for spurious short round-trip excursions
        // (`A -> B_1..B_m -> C`) where `A` and `C` share the same plateau within `<= 0.25 s`
        // and the intermediate excursion is too short / weakly supported to be a real sustained
        // edit. In monotonic alignment mode (`!reordered_scenes`), this covers both 1-segment
        // islands and multi-segment step/zigzag round-trips (e.g. `+0.61s -> -4.39s -> +3.78s`).
        let max_excursion_segments = if monotonic_mode {
            SYMMETRIC_EXCURSION_MAX_SEGMENTS
        } else {
            1
        };
        suppressed_jumps += filter_spurious_symmetric_islands_inner(
            &mut segments,
            &mut run_ranges,
            &kept,
            &suppressed_log,
            plateau_tol,
            correlation_window_s,
            max_jump_s,
            max_excursion_segments,
        );

        // Defense 3: discard isolated terminal anchor jumps (`<= 1` raw agreeing anchor and
        // `|delta| > 1.0 s`) at the end of the episode where no subsequent plateau exists to
        // confirm or refute the jump, extending the prior stable plateau to `master_duration_s`.
        let _ = filter_isolated_terminal_anchor_jump(
            &mut segments,
            &mut run_ranges,
            &kept,
            plateau_tol,
        );

        // Record the confirmed high-confidence anchor flanking each interior boundary.
        let anchor_tol = frame_threshold.max(0.05);
        let mut boundary_guards = Vec::with_capacity(segments.len().saturating_sub(1));
        for i in 0..segments.len().saturating_sub(1) {
            let (a_lo, a_hi) = run_ranges[i];
            let (b_lo, b_hi) = run_ranges[i + 1];
            let off_a = segments[i].donor_offset_s;
            let off_b = segments[i + 1].donor_offset_s;

            let last_a = kept[a_lo..a_hi]
                .iter()
                .rev()
                .find(|a| (a.offset_s - off_a).abs() <= anchor_tol)
                .copied()
                .unwrap_or(kept[a_hi - 1]);
            let first_b = kept[b_lo..b_hi]
                .iter()
                .find(|a| (a.offset_s - off_b).abs() <= anchor_tol)
                .copied()
                .unwrap_or(kept[b_lo]);

            boundary_guards.push(BoundaryAnchorGuard {
                prev_anchor_start_s: last_a.master_time_s,
                prev_anchor_window_s: last_a.effective_window_s(correlation_window_s),
                next_anchor_start_s: first_b.master_time_s,
                next_anchor_window_s: first_b.effective_window_s(correlation_window_s),
            });

            // When rejected/outlier/low-conf windows create an asymmetric gap between
            // the last confirmed Segment-A anchor and the first confirmed Segment-B
            // anchor, center `coarse_s` in the middle of the uncertain gap instead of
            // leaving it biased against `first_b` or `last_a`.
            let last_a_center =
                last_a.master_time_s + last_a.effective_window_s(correlation_window_s) * 0.5;
            let first_b_center =
                first_b.master_time_s + first_b.effective_window_s(correlation_window_s) * 0.5;
            if first_b_center > last_a_center {
                let cur_b = segments[i].master_end_s;
                let gap_mid = (0.5 * (last_a_center + first_b_center)).min(master_duration_s);
                if gap_mid > segments[i].master_start_s
                    && gap_mid < segments[i + 1].master_end_s
                    && ((cur_b - gap_mid).abs() > 0.25 * correlation_window_s.max(4.0)
                        || cur_b < last_a_center
                        || cur_b > first_b_center)
                {
                    segments[i].master_end_s = gap_mid;
                    segments[i + 1].master_start_s = gap_mid;
                }
            }
        }

        // Anchor at master_time T correlated content over [T, T + window]. The first kept
        // anchor backs from its own start; the last extends evidence one window forward.
        let first_t = kept.first().unwrap().master_time_s;
        let last_anchor = kept.last().unwrap();
        let last_w = last_anchor.effective_window_s(correlation_window_s);
        let valid_master_end_s = (last_anchor.master_time_s + last_w).min(master_duration_s);

        let direct_suppressed_jumps = coalesce_direct_suppressed_jumps(&suppressed_log, max_jump_s);

        let mut map = OffsetMap {
            segments,
            master_duration_s,
            anchor_count: kept.len(),
            rejected_count,
            suppressed_jumps,
            valid_master_start_s: first_t,
            valid_master_end_s,
            boundary_guards,
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics {
                rejected_breakdown: RejectedBreakdown::default(),
                rejected_windows: Vec::new(),
                suppressed_jumps: Vec::new(),
                direct_suppressed_jumps,
                collapsed_lead_in_ranges: Vec::new(),
                correlation_window_s,
                transition_zones: Vec::new(),
                accepted_extended_jumps,
                reordered_scenes: Vec::new(),
                non_linear_active_intervals: false,
            },
        };
        map.refresh_anchor_diagnostics(
            anchors,
            silent_flags,
            frame_rate,
            correlation_window_s,
            min_confidence,
            max_jump_s,
        );
        Ok(map)
    }

    /// Read-only diagnostic pass classifying every window in `anchors` against
    /// the current (possibly collapsed/refined) `segments` and detecting
    /// `--max-segment-jump-s` suppressed transitions + coherent `>= 3`-window
    /// outlier clusters above `max_jump_s`. Never alters `segments`, guards, or
    /// valid bounds.
    pub fn refresh_anchor_diagnostics(
        &mut self,
        anchors: &[AnchorPoint],
        silent_flags: &[bool],
        frame_rate: f32,
        correlation_window_s: f32,
        min_confidence: f32,
        max_jump_s: f32,
    ) {
        let outlier_tol = (1.0 / frame_rate.max(1.0)).max(OUTLIER_CLUSTER_TOL_S);
        let mut breakdown = RejectedBreakdown::default();
        let mut rejected_windows: Vec<RejectedAnchorDiag> = Vec::new();
        let mut kept_count = 0usize;

        // Opening/recap unmapped zone and any lead-in staircase collapsed by
        // `collapse_spurious_lead_in_staircase`: anchors inside these zones have
        // no valid Donor counterpart and must never trigger `Suppressed jumps`.
        let opening_unmapped_end_s = {
            let mut end = self.valid_master_start_s.max(0.0);
            if let Some(first) = self.segments.first() {
                end = end.max((-first.donor_offset_s).max(0.0));
                if first.master_start_s > 0.05 {
                    end = end.max(first.master_start_s);
                }
            }
            if let Some(intro_end) = self.donor_intro_end_master_s {
                end = end.max(intro_end);
            }
            end
        };
        let in_opening_or_collapsed_recap = |t_s: f32| -> bool {
            if opening_unmapped_end_s > 0.05 && t_s < opening_unmapped_end_s + 0.05 {
                return true;
            }
            self.diagnostics
                .collapsed_lead_in_ranges
                .iter()
                .any(|&(lo, hi)| t_s >= lo - 0.05 && t_s <= hi + 0.05)
        };

        enum WindowClass {
            Kept,
            NonOutlierRejected,
            Outlier {
                master_s: f32,
                measured_offset_s: f32,
                active_seg_offset_s: f32,
            },
        }
        let mut classes: Vec<WindowClass> = Vec::with_capacity(anchors.len());

        for (i, &a) in anchors.iter().enumerate() {
            let is_silent = silent_flags.get(i).copied().unwrap_or(false);
            if is_silent {
                breakdown.silent += 1;
                rejected_windows.push(RejectedAnchorDiag {
                    master_s: a.master_time_s,
                    reason: RejectedReason::Silent,
                    measured_offset_s: None,
                });
                classes.push(WindowClass::NonOutlierRejected);
                continue;
            }
            if !anchor_passes_quality(a, min_confidence) {
                breakdown.low_conf += 1;
                rejected_windows.push(RejectedAnchorDiag {
                    master_s: a.master_time_s,
                    reason: RejectedReason::LowConf,
                    measured_offset_s: None,
                });
                classes.push(WindowClass::NonOutlierRejected);
                continue;
            }

            let win_w = a.effective_window_s(correlation_window_s);
            let win_start = a.master_time_s;
            let win_end = win_start + win_w;
            if matches_any_overlapping_segment(
                &self.segments,
                win_start,
                win_end,
                a.offset_s,
                outlier_tol,
            ) {
                kept_count += 1;
                classes.push(WindowClass::Kept);
            } else {
                breakdown.outlier += 1;
                rejected_windows.push(RejectedAnchorDiag {
                    master_s: a.master_time_s,
                    reason: RejectedReason::Outlier,
                    measured_offset_s: Some(a.offset_s),
                });
                if in_opening_or_collapsed_recap(win_start) {
                    classes.push(WindowClass::NonOutlierRejected);
                } else {
                    let active_off =
                        active_segment_offset_at(&self.segments, win_start + 0.5 * win_w)
                            .unwrap_or(0.0);
                    classes.push(WindowClass::Outlier {
                        master_s: a.master_time_s,
                        measured_offset_s: a.offset_s,
                        active_seg_offset_s: active_off,
                    });
                }
            }
        }

        // Preserve direct transition-limit suppressions ONLY when they represent a
        // genuine coherent plateau (`>= OUTLIER_CLUSTER_MIN_WINDOWS` raw agreeing
        // anchors) outside the opening recap / collapsed lead-in zone whose offset
        // still diverges from the current active segment by `> max_jump_s`.
        let pad_s = 2.0 * correlation_window_s.max(10.0);
        let mut suppressed_jumps: Vec<SuppressedJumpDiag> = self
            .diagnostics
            .direct_suppressed_jumps
            .iter()
            .copied()
            .filter_map(|mut ev| {
                if ev.window_count < OUTLIER_CLUSTER_MIN_WINDOWS {
                    return None;
                }
                if in_opening_or_collapsed_recap(ev.master_time_s) {
                    return None;
                }
                if ev.master_time_s + ev.proposed_offset_s + correlation_window_s <= 0.0 {
                    return None;
                }
                let seg_off = active_segment_offset_at(&self.segments, ev.master_time_s)?;
                let delta_s = ev.proposed_offset_s - seg_off;
                if delta_s.abs() <= max_jump_s {
                    return None;
                }
                let span_hi = ev.master_time_s
                    + (ev.window_count as f32 + 2.0) * correlation_window_s.max(10.0);
                let raw_hits = anchors
                    .iter()
                    .enumerate()
                    .filter(|&(idx, a)| {
                        let is_silent = silent_flags.get(idx).copied().unwrap_or(false);
                        !is_silent
                            && anchor_passes_quality(*a, min_confidence)
                            && !in_opening_or_collapsed_recap(a.master_time_s)
                            && a.master_time_s >= ev.master_time_s - pad_s
                            && a.master_time_s <= span_hi
                            && (a.offset_s - ev.proposed_offset_s).abs() <= OUTLIER_CLUSTER_TOL_S
                    })
                    .count();
                if raw_hits < OUTLIER_CLUSTER_MIN_WINDOWS {
                    return None;
                }
                ev.delta_s = delta_s;
                ev.window_count = ev.window_count.max(raw_hits);
                Some(ev)
            })
            .collect();

        // Detect coherent clusters of >= 3 consecutive `outlier` windows agreeing
        // within <= 0.25s while diverging from the active segment by > max_jump_s.
        let max_gap_s = 2.5 * correlation_window_s.max(10.0);
        let mut run: Vec<(f32, f32, f32)> = Vec::new();
        let flush_run = |run: &mut Vec<(f32, f32, f32)>,
                         suppressed_jumps: &mut Vec<SuppressedJumpDiag>| {
            let mut j = 0usize;
            while j < run.len() {
                if (run[j].1 - run[j].2).abs() <= max_jump_s {
                    j += 1;
                    continue;
                }
                let mut min_off = run[j].1;
                let mut max_off = run[j].1;
                let mut k = j + 1;
                while k < run.len() {
                    let (t_k, off_k, seg_off_k) = run[k];
                    if t_k - run[k - 1].0 > max_gap_s {
                        break;
                    }
                    if (off_k - seg_off_k).abs() <= max_jump_s {
                        break;
                    }
                    let next_min = min_off.min(off_k);
                    let next_max = max_off.max(off_k);
                    if next_max - next_min > OUTLIER_CLUSTER_TOL_S {
                        break;
                    }
                    min_off = next_min;
                    max_off = next_max;
                    k += 1;
                }
                let count = k - j;
                if count >= OUTLIER_CLUSTER_MIN_WINDOWS {
                    let master_time_s = run[j].0;
                    let cluster_end_s = run[k - 1].0;
                    let mut offs: Vec<f64> = run[j..k].iter().map(|&(_, o, _)| f64::from(o)).collect();
                    let proposed_offset_s = median_f64(&mut offs).unwrap_or(f64::from(run[j].1)) as f32;
                    let delta_s = proposed_offset_s - run[j].2;
                    if delta_s.abs() > max_jump_s
                        && master_time_s + proposed_offset_s + correlation_window_s > 0.0
                    {
                        let pad_s = 2.0 * correlation_window_s.max(10.0);
                        if let Some(existing) = suppressed_jumps.iter_mut().find(|ev| {
                            (ev.proposed_offset_s - proposed_offset_s).abs() <= OUTLIER_CLUSTER_TOL_S
                                && ev.master_time_s >= master_time_s - pad_s
                                && ev.master_time_s <= cluster_end_s + pad_s
                        }) {
                            existing.window_count = existing.window_count.max(count);
                        } else {
                            suppressed_jumps.push(SuppressedJumpDiag {
                                master_time_s,
                                delta_s,
                                proposed_offset_s,
                                max_segment_jump_s: max_jump_s,
                                window_count: count,
                                source: SuppressedJumpSource::OutlierCluster,
                            });
                        }
                    }
                    j = k;
                } else {
                    j += 1;
                }
            }
            run.clear();
        };

        for cls in classes {
            match cls {
                WindowClass::Outlier {
                    master_s,
                    measured_offset_s,
                    active_seg_offset_s,
                } => {
                    if let Some(&(prev_t, _, _)) = run.last() {
                        if master_s - prev_t > max_gap_s {
                            flush_run(&mut run, &mut suppressed_jumps);
                        }
                    }
                    run.push((master_s, measured_offset_s, active_seg_offset_s));
                }
                WindowClass::Kept => {
                    flush_run(&mut run, &mut suppressed_jumps);
                }
                WindowClass::NonOutlierRejected => {
                    // Silent/low-conf windows do not confirm the active segment;
                    // `max_gap_s` prevents distant outliers from being grouped.
                }
            }
        }
        flush_run(&mut run, &mut suppressed_jumps);

        suppressed_jumps.sort_by(|a, b| a.master_time_s.total_cmp(&b.master_time_s));

        self.anchor_count = kept_count;
        self.rejected_count = breakdown.total();
        self.diagnostics.rejected_breakdown = breakdown;
        self.diagnostics.rejected_windows = rejected_windows;
        self.diagnostics.suppressed_jumps = suppressed_jumps;
    }

    /// Refresh per-boundary confirmed anchor guards against the final (refined)
    /// segment boundaries so the splicer's silence-snap lock uses the tightest
    /// confirmed high-confidence anchor strictly on each side of every refined cut.
    pub fn update_boundary_guards(
        &mut self,
        anchors: &[AnchorPoint],
        frame_rate: f32,
        default_window_s: f32,
        min_confidence: f32,
    ) {
        if self.segments.len() < 2 {
            self.boundary_guards.clear();
            return;
        }
        let tol = (1.0 / frame_rate).max(0.05);
        let kept: Vec<AnchorPoint> = anchors
            .iter()
            .copied()
            .filter(|&a| anchor_passes_quality(a, min_confidence))
            .collect();
        if kept.is_empty() {
            return;
        }

        let mut updated = Vec::with_capacity(self.segments.len() - 1);
        for i in 0..self.segments.len() - 1 {
            let existing = self.boundary_guards.get(i).copied();
            let boundary = self.segments[i].master_end_s;
            let seg_a_start = self.segments[i].master_start_s;
            let seg_b_end = self.segments[i + 1].master_end_s;
            let off_a = self.segments[i].donor_offset_s;
            let off_b = self.segments[i + 1].donor_offset_s;

            let prev_a = kept
                .iter()
                .rev()
                .find(|a| {
                    let w = a.effective_window_s(default_window_s);
                    let c = a.master_time_s + w * 0.5;
                    c >= seg_a_start && c < boundary && (a.offset_s - off_a).abs() <= tol
                })
                .copied();

            let next_b = kept
                .iter()
                .find(|a| {
                    let w = a.effective_window_s(default_window_s);
                    let c = a.master_time_s + w * 0.5;
                    c > boundary && c <= seg_b_end && (a.offset_s - off_b).abs() <= tol
                })
                .copied();

            let guard = match (prev_a, next_b, existing) {
                (Some(a), Some(b), _) => Some(BoundaryAnchorGuard {
                    prev_anchor_start_s: a.master_time_s,
                    prev_anchor_window_s: a.effective_window_s(default_window_s),
                    next_anchor_start_s: b.master_time_s,
                    next_anchor_window_s: b.effective_window_s(default_window_s),
                }),
                (Some(a), None, Some(ex)) => Some(BoundaryAnchorGuard {
                    prev_anchor_start_s: a.master_time_s,
                    prev_anchor_window_s: a.effective_window_s(default_window_s),
                    ..ex
                }),
                (None, Some(b), Some(ex)) => Some(BoundaryAnchorGuard {
                    next_anchor_start_s: b.master_time_s,
                    next_anchor_window_s: b.effective_window_s(default_window_s),
                    ..ex
                }),
                (_, _, Some(ex)) => Some(ex),
                _ => None,
            };

            if let Some(g) = guard {
                updated.push(g);
            } else {
                // Keep alignment if we somehow lack both sides for any boundary.
                updated.clear();
                break;
            }
        }
        if updated.len() == self.segments.len() - 1 {
            self.boundary_guards = updated;
        }
    }

    /// Effective correlation window (seconds) recorded for this map, falling back
    /// to the maximum anchor window recorded in `boundary_guards`.
    pub fn correlation_window_s(&self) -> f32 {
        if self.diagnostics.correlation_window_s > 0.0 {
            self.diagnostics.correlation_window_s
        } else {
            self.boundary_guards
                .iter()
                .map(|g| g.prev_anchor_window_s.max(g.next_anchor_window_s))
                .fold(0.0_f32, f32::max)
        }
    }

    /// Record the effective correlation window (seconds) on this map (used by
    /// synthetic maps and refinement callers).
    pub fn set_correlation_window_s(&mut self, window_s: f32) {
        if window_s > 0.0 && window_s.is_finite() {
            self.diagnostics.correlation_window_s = window_s;
        }
    }

    /// Accepted large extended-cut jumps (`> --max-segment-jump-s`, `<= 180 s`)
    /// rescued under `--fill-extended-scenes`.
    pub fn accepted_extended_jumps(&self) -> &[AcceptedExtendedJumpDiag] {
        &self.diagnostics.accepted_extended_jumps
    }

    /// Confirmed pre-cut / post-cut transition edges `(last_a_s, first_b_s)` for
    /// interior boundary `boundary_idx`, when recorded by transition refinement.
    pub fn transition_zone(&self, boundary_idx: usize) -> Option<(Option<f32>, Option<f32>)> {
        self.diagnostics
            .transition_zones
            .get(boundary_idx)
            .map(|z| (z.last_a_s, z.first_b_s))
            .filter(|&(la, fb)| la.is_some() || fb.is_some())
    }

    /// Dual-Edge Seam Lock `(t_in_s, t_out_s)` for interior boundary `boundary_idx`,
    /// populated when `--fill-extended-scenes` locks an extended-cut insertion seam.
    pub fn dual_edge_seam(&self, boundary_idx: usize) -> Option<(f32, f32)> {
        self.diagnostics
            .transition_zones
            .get(boundary_idx)
            .and_then(|z| z.dual_edge_seam_s)
    }

    /// Returns `true` when boundary `boundary_idx` was Dual-Edge locked inside a
    /// clean Master act-break silence (no active speech across the seam).
    pub fn dual_edge_seam_in_master_silence(&self, boundary_idx: usize) -> bool {
        self.diagnostics
            .transition_zones
            .get(boundary_idx)
            .is_some_and(|z| z.seam_in_master_silence)
    }

    /// Returns `true` when boundary `boundary_idx` has a confirmed acoustic
    /// Dual-Edge Seam Lock (`seam_locked == true`).
    pub fn is_seam_locked(&self, boundary_idx: usize) -> bool {
        self.diagnostics
            .transition_zones
            .get(boundary_idx)
            .is_some_and(|z| z.seam_locked)
    }

    /// Returns `true` when boundary `boundary_idx` has a Dual-Edge locked
    /// negative-delta insertion whose interior contains confirmed active speech.
    pub fn dual_edge_seam_has_active_speech(&self, boundary_idx: usize) -> bool {
        self.diagnostics
            .transition_zones
            .get(boundary_idx)
            .is_some_and(|z| z.seam_locked && z.seam_has_active_speech)
    }

    /// Returns `true` when interior boundary `boundary_idx` has independently
    /// refined edges (discontinuous Donor: reordered or substituted scene) so
    /// its true Master gap is `W_gap = segments[i+1].master_start_s - segments[i].master_end_s`.
    pub fn boundary_has_independent_edges(&self, boundary_idx: usize) -> bool {
        self.diagnostics
            .transition_zones
            .get(boundary_idx)
            .is_some_and(|z| z.independent_edges)
    }

    /// Returns `true` when this map uses non-linear active intervals `[m_start_k, m_end_k, offset_k]`.
    pub fn is_non_linear(&self) -> bool {
        self.diagnostics.non_linear_active_intervals
            || !self.diagnostics.reordered_scenes.is_empty()
            || self
                .segments
                .windows(2)
                .any(|w| w[1].master_start_s - w[0].master_end_s > 0.05)
    }

    /// Real unmapped Master gap duration `W_gap = max(0, segments[i+1].master_start_s - segments[i].master_end_s)`
    /// at interior boundary `boundary_idx`.
    pub fn active_interval_gap_s(&self, boundary_idx: usize) -> f32 {
        if boundary_idx + 1 >= self.segments.len() {
            return 0.0;
        }
        (self.segments[boundary_idx + 1].master_start_s - self.segments[boundary_idx].master_end_s)
            .max(0.0)
    }

    /// Rescued reordered (non-monotonic donor order) scenes recorded on this map.
    pub fn reordered_scenes(&self) -> &[ReorderedSceneDiag] {
        &self.diagnostics.reordered_scenes
    }

    /// Explicitly record confirmed transition edges `(last_a_s, first_b_s)` for
    /// interior boundary `boundary_idx`.
    pub fn set_transition_zone(
        &mut self,
        boundary_idx: usize,
        last_a_s: Option<f32>,
        first_b_s: Option<f32>,
    ) {
        if self.diagnostics.transition_zones.len() <= boundary_idx {
            self.diagnostics
                .transition_zones
                .resize(boundary_idx + 1, BoundaryTransitionZone::default());
        }
        let prev = self.diagnostics.transition_zones[boundary_idx];
        self.diagnostics.transition_zones[boundary_idx] = BoundaryTransitionZone {
            last_a_s,
            first_b_s,
            dual_edge_seam_s: prev.dual_edge_seam_s,
            seam_in_master_silence: prev.seam_in_master_silence,
            seam_has_active_speech: prev.seam_has_active_speech,
            seam_locked: prev.seam_locked,
            independent_edges: prev.independent_edges,
        };
    }

    /// Explicitly record a Dual-Edge Seam Lock `(t_in_s, t_out_s)` for interior
    /// boundary `boundary_idx` (also used in tests).
    pub fn set_dual_edge_seam(
        &mut self,
        boundary_idx: usize,
        t_in_s: f32,
        t_out_s: f32,
        seam_in_master_silence: bool,
    ) {
        if self.diagnostics.transition_zones.len() <= boundary_idx {
            self.diagnostics
                .transition_zones
                .resize(boundary_idx + 1, BoundaryTransitionZone::default());
        }
        self.diagnostics.transition_zones[boundary_idx] = BoundaryTransitionZone {
            last_a_s: Some(t_in_s),
            first_b_s: Some(t_out_s),
            dual_edge_seam_s: Some((t_in_s, t_out_s)),
            seam_in_master_silence,
            seam_has_active_speech: false,
            seam_locked: true,
            independent_edges: false,
        };
    }

    /// Mark interior boundary `boundary_idx` as having independently refined
    /// discontinuous edges `[m_end_a .. m_start_b]`.
    pub fn set_independent_edge_boundary(
        &mut self,
        boundary_idx: usize,
        last_a_s: f32,
        first_b_s: f32,
    ) {
        if self.diagnostics.transition_zones.len() <= boundary_idx {
            self.diagnostics
                .transition_zones
                .resize(boundary_idx + 1, BoundaryTransitionZone::default());
        }
        self.diagnostics.transition_zones[boundary_idx] = BoundaryTransitionZone {
            last_a_s: Some(last_a_s),
            first_b_s: Some(first_b_s),
            dual_edge_seam_s: None,
            seam_in_master_silence: false,
            seam_has_active_speech: false,
            seam_locked: false,
            independent_edges: true,
        };
    }

    /// Refine each interior segment boundary in two passes:
    ///
    /// 1. **Coarse pass** — sweep a 4 s-max window at 0.25 s hop across the scaled
    ///    bracket (`±max(15.0, 0.85 * W + |delta_s|)`). Locates the transition
    ///    zone: where lag_a stops winning and lag_b starts.
    /// 2. **Sub-frame pass** — re-sweep `[last_a_center − 0.5, first_b_center + 0.5]`
    ///    with a 1 s window at 0.05 s hop. Same comparison; pins the boundary to ~50 ms
    ///    (≈ one frame at 24 fps). If sub-frame disagrees with coarse by > 1 s, the
    ///    transition zone is structurally ambiguous and we keep the coarse answer.
    ///
    /// Returns one `BoundaryTrace` per interior boundary so the caller can dump
    /// `transition_traces.json` for offline analysis.
    pub fn refine_transitions<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        half_hop_s: f32,
    ) -> Vec<BoundaryTrace> {
        self.refine_transitions_with_context(
            master,
            donor,
            sample_rate,
            half_hop_s,
            1.0,
            DEFAULT_REFINE_SILENCE_DB,
            &[],
        )
    }

    /// Same as [`refine_transitions`], but evaluates the un-resampled `donor` anchor
    /// buffer under a post-correlation drift scale `donor_scale_ratio` (`1.0` when no
    /// deferred drift correction was applied). This keeps sub-frame boundary refinement
    /// accurate across commercial breaks without re-running correlation or resampling
    /// the donor anchor WAV.
    pub fn refine_transitions_with_ratio<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        half_hop_s: f32,
        donor_scale_ratio: f64,
    ) -> Vec<BoundaryTrace> {
        self.refine_transitions_with_context(
            master,
            donor,
            sample_rate,
            half_hop_s,
            donor_scale_ratio,
            DEFAULT_REFINE_SILENCE_DB,
            &[],
        )
    }

    /// Full transition refinement with explicit `silence_db` threshold and optional
    /// precomputed `master_silences`, supporting quiet post-cut foley discrimination
    /// down to `min(silence_db - 10.0, -48.0)` dB and silence-valley placement inside
    /// wide neutral `[last_a .. first_b]` gaps.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_transitions_with_context<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        half_hop_s: f32,
        donor_scale_ratio: f64,
        silence_db: f32,
        master_silences: &[crate::audio::vad::SilenceInterval],
    ) -> Vec<BoundaryTrace> {
        self.refine_transitions_with_options(
            master,
            donor,
            sample_rate,
            half_hop_s,
            donor_scale_ratio,
            silence_db,
            -34.0,
            master_silences,
            false,
        )
    }

    /// Full transition refinement with universal Dual-Edge Seam Lock (`|delta_s| > 0.15`),
    /// locking insertion/cut seams simultaneously against both pre-seam and
    /// post-seam donor edges at ~5 ms precision in both standard and extended modes.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_transitions_with_options<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        half_hop_s: f32,
        donor_scale_ratio: f64,
        silence_db: f32,
        speech_db: f32,
        master_silences: &[crate::audio::vad::SilenceInterval],
        fill_extended_scenes: bool,
    ) -> Vec<BoundaryTrace> {
        self.refine_transitions_with_options_ex(
            master,
            donor,
            sample_rate,
            half_hop_s,
            donor_scale_ratio,
            silence_db,
            speech_db,
            master_silences,
            fill_extended_scenes,
            true,
        )
    }

    /// Same as [`Self::refine_transitions_with_options`], with `collect_full_traces`
    /// controlling whether diagnostic-only `local_phat_coarse_to_fine` probes are
    /// forced even when `regime_change_sweep` already succeeded (`true` for `--keep-temp`
    /// and unit tests inspecting `BoundaryTrace.refined_local_phat_s`; `false` in
    /// normal CLI runs where `local_phat` is strictly dead code when `regime.is_some()`).
    #[allow(clippy::too_many_arguments)]
    pub fn refine_transitions_with_options_ex<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        half_hop_s: f32,
        donor_scale_ratio: f64,
        silence_db: f32,
        speech_db: f32,
        master_silences: &[crate::audio::vad::SilenceInterval],
        fill_extended_scenes: bool,
        collect_full_traces: bool,
    ) -> Vec<BoundaryTrace> {
        if self.is_non_linear() {
            return self.refine_non_linear_active_intervals(
                master,
                donor,
                sample_rate,
                donor_scale_ratio,
                silence_db,
                speech_db,
                master_silences,
                fill_extended_scenes,
            );
        }
        if self.segments.len() < 2 {
            self.diagnostics.transition_zones.clear();
            return Vec::new();
        }
        let num_boundaries = self.segments.len() - 1;
        let mut traces = Vec::with_capacity(num_boundaries);
        self.diagnostics.transition_zones = vec![BoundaryTransitionZone::default(); num_boundaries];
        let edge_buffer_s = FINE_WINDOW_MAX_S;
        let master_dur_s = if sample_rate > 0 {
            master.len() as f32 / sample_rate as f32
        } else {
            self.master_duration_s
        };
        // Never blind quiet foley/ambience sub-windows using `--speech-db` (e.g. -34 dB);
        // allow direct 2-hypothesis (`offset_a` vs `offset_b`) comparison down to a much
        // lower energy floor so quiet scene openings classify cleanly as `B`.
        let quiet_floor_db = (silence_db - 10.0).min(QUIET_FOLEY_FLOOR_MAX_DB);

        // Precompute per-boundary effective correlation windows so we can safely
        // parallelize across boundaries with deterministic speculative + repair
        // semantics (bit-identical to sequential execution).
        let base_map_win_s = self.correlation_window_s();
        let per_boundary_win_s: Vec<f32> = (0..num_boundaries)
            .map(|i| {
                let g = self.boundary_guards.get(i).copied();
                base_map_win_s
                    .max(g.map_or(0.0, |g| g.prev_anchor_window_s.max(g.next_anchor_window_s)))
                    .max(half_hop_s * 4.0)
            })
            .collect();
        if self.diagnostics.correlation_window_s <= 0.0 {
            if let Some(&w0) = per_boundary_win_s.first() {
                if w0 > 0.0 {
                    self.diagnostics.correlation_window_s = w0;
                }
            }
        }

        enum BoundaryDeferredLog {
            ExtendForward { from: f32, to: f32 },
            ExtendBackward { from: f32, to: f32 },
            SubframeDisagree { coarse: f32, subframe: f32 },
            LocalPhatDiverged { local_phat_s: f32, pearson_s: f32 },
            DualEdgeNeg { de: DualEdgeSeamResult, extra_dur_s: f32 },
            DualEdgePos { de: DualEdgeSeamResult, donor_extra_s: f32 },
            Refined {
                coarse_s: f32,
                regime_s: Option<f32>,
                local_phat_s: Option<f32>,
                refined_s: f32,
                bracket_str: String,
                last_a_center_s: Option<f32>,
                first_b_center_s: Option<f32>,
                subframe_refined_s: Option<f32>,
            },
            Inconclusive {
                coarse_s: f32,
                bracket_str: String,
                last_a_center_s: Option<f32>,
                first_b_center_s: Option<f32>,
                reason: &'static str,
            },
        }

        struct LinearBoundaryOutcome {
            original: f32,
            delta_s: f32,
            abs_delta: f32,
            scaled_half_bracket_s: f32,
            seg_hi_bound: f32,
            min_unclamped_lo_s: f32,
            chosen_boundary: Option<f32>,
            zone: BoundaryTransitionZone,
            trace: BoundaryTrace,
            logs: Vec<BoundaryDeferredLog>,
        }

        let eval_boundary = |i: usize,
                             seg_a: Segment,
                             seg_b: Segment,
                             guard: Option<BoundaryAnchorGuard>,
                             corr_win_s: f32,
                             phat_scratch: &mut LocalPhatScratch|
         -> Option<LinearBoundaryOutcome> {
            let mut logs: Vec<BoundaryDeferredLog> = Vec::with_capacity(4);
            let mut min_unclamped_lo_s = f32::INFINITY;
            let mut track_lo = |v: f32| {
                if v < min_unclamped_lo_s {
                    min_unclamped_lo_s = v;
                }
            };

            let original = seg_a.master_end_s;
            let off_a = seg_a.donor_offset_s;
            let off_b = seg_b.donor_offset_s;
            let delta_s = off_b - off_a;
            let abs_delta = delta_s.abs();
            let seg_lo_bound = seg_a.master_start_s.max(0.0);
            let seg_hi_bound = seg_b.master_end_s.min(master_dur_s);

            // Automatically scale refinement bracket with `correlation_window_s` and
            // `|delta_s|` (`±max(15.0, 0.85 * W + |delta_s|)`) so wide windows (e.g. 25 s)
            // around loud act-ends + commercial silence + quiet openings always cover
            // the true transition.
            let scaled_half_bracket_s =
                MIN_SCALED_HALF_BRACKET_S.max(REGIME_ZONE_WINDOW_FRAC * corr_win_s + abs_delta);
            track_lo(original - scaled_half_bracket_s);
            let scaled_lo = (original - scaled_half_bracket_s)
                .max(seg_lo_bound)
                .max(0.0);
            let scaled_hi = (original + scaled_half_bracket_s)
                .min(seg_hi_bound)
                .min(master_dur_s);

            // Conservative lower-bound tracking for `regime_change_sweep`'s internal `zone_lo`.
            {
                let window_s = guard
                    .map(|g| g.prev_anchor_window_s.max(g.next_anchor_window_s))
                    .unwrap_or(half_hop_s * 4.0)
                    .max(half_hop_s * 4.0);
                let prev_ref = match guard {
                    Some(g) => g.prev_anchor_center_s().min(original),
                    None => original - half_hop_s,
                };
                let margin_s =
                    MIN_SCALED_HALF_BRACKET_S.max(window_s * REGIME_ZONE_WINDOW_FRAC + abs_delta);
                track_lo(prev_ref - margin_s);
            }

            // Stage 0a (O(N) 0.25s regime-change sweep): wide correlation windows (e.g.
            // 25s–30s) can lag `boundary_master_s` by 4–16s when the post-cut scene starts
            // with quiet ambient audio. Sweep at least `[scaled_lo, scaled_hi]` in 0.25s
            // blocks on the in-RAM 16 kHz anchors to locate the global optimal regime
            // change point `t*` (`max_k sum_{j<k} sim_A[j] + sum_{j>=k} sim_B[j]`) in <1 ms.
            let regime = regime_change_sweep(
                master,
                donor,
                sample_rate,
                original,
                half_hop_s,
                scaled_lo,
                scaled_hi,
                seg_lo_bound,
                seg_hi_bound,
                guard,
                off_a,
                off_b,
                donor_scale_ratio,
                silence_db,
                quiet_floor_db,
                master_silences,
            );

            // Stage 0b (Coarse-to-Fine Local PHAT): lazy when `regime.is_some()` and
            // `!collect_full_traces`, because every downstream branch (`initial_lo/hi`,
            // reconciliation, and `(zone_last_a, zone_first_b)`) ignores `local_phat`
            // whenever `regime` succeeded.
            let local_phat = if regime.is_none() || collect_full_traces {
                let prev_ref = match guard {
                    Some(g) => g.prev_anchor_center_s().min(original),
                    None => original - half_hop_s,
                };
                track_lo(prev_ref - LOCAL_PHAT_WIN_MAX_S);
                let lp = local_phat_coarse_to_fine_with_scratch(
                    master,
                    donor,
                    sample_rate,
                    original,
                    half_hop_s,
                    scaled_lo,
                    scaled_hi,
                    seg_lo_bound,
                    seg_hi_bound,
                    guard,
                    off_a,
                    off_b,
                    donor_scale_ratio,
                    phat_scratch,
                );
                if let Some(la) = lp.last_a_center {
                    track_lo(la - LOCAL_PHAT_WIN_MIN_S * 0.5);
                }
                lp
            } else {
                LocalPhatResult::default()
            };

            let (initial_lo, initial_hi) = if let Some(reg) = regime {
                let gap = (reg.first_b_s - reg.last_a_s).max(0.0);
                if gap <= 30.0 {
                    let raw_lo = reg.last_a_s.min(reg.refined_s) - edge_buffer_s - 1.0;
                    track_lo(raw_lo);
                    let lo = raw_lo.max(seg_lo_bound);
                    let hi = (reg.first_b_s.max(reg.refined_s) + edge_buffer_s + 1.0)
                        .min(seg_hi_bound);
                    (lo, hi)
                } else {
                    let raw_lo = reg.refined_s - edge_buffer_s - 1.0;
                    track_lo(raw_lo);
                    let lo = raw_lo.max(seg_lo_bound);
                    let hi = (reg.refined_s + edge_buffer_s + 1.0).min(seg_hi_bound);
                    (lo, hi)
                }
            } else if let (Some(la), Some(fb)) =
                (local_phat.last_a_center, local_phat.first_b_center)
            {
                track_lo(la - edge_buffer_s);
                let lo = (la - edge_buffer_s).max(seg_lo_bound);
                let hi = (fb + edge_buffer_s).min(seg_hi_bound);
                (lo, hi)
            } else {
                (scaled_lo, scaled_hi)
            };
            if initial_hi <= initial_lo {
                return None;
            }

            // Adaptive bracket extension: if the first sweep saw only one side win
            // (a `last_a` with no `first_b`, or vice versa) the true cut is past that
            // edge — extend in steps and re-sweep until both sides are seen, the cap
            // is hit, or we run out of segment to extend into.
            // Reuses incremental exact `i64` hop-block sums across extensions so
            // each +5s step only computes the newly added blocks.
            let mut bracket_lo = initial_lo;
            let mut bracket_hi = initial_hi;
            let mut extended_lo_s = 0.0_f32;
            let mut extended_hi_s = 0.0_f32;
            let mut hop_cache = BracketHopCache::default();
            let mut coarse = loop {
                let result = refine_one_boundary_with_cache(
                    master,
                    donor,
                    sample_rate,
                    bracket_lo,
                    bracket_hi,
                    off_a,
                    off_b,
                    FINE_WINDOW_MIN_S,
                    FINE_WINDOW_MAX_S,
                    FINE_HOP_S,
                    donor_scale_ratio,
                    quiet_floor_db,
                    Some(&mut hop_cache),
                );

                let need_extend_hi =
                    result.last_a_center.is_some() && result.first_b_center.is_none();
                let need_extend_lo =
                    result.first_b_center.is_some() && result.last_a_center.is_none();

                if !need_extend_hi && !need_extend_lo {
                    break result;
                }
                if need_extend_hi
                    && extended_hi_s < BRACKET_EXTEND_MAX_S
                    && bracket_hi < seg_hi_bound
                {
                    let new_hi = (bracket_hi + BRACKET_EXTEND_STEP_S).min(seg_hi_bound);
                    if new_hi <= bracket_hi {
                        break result;
                    }
                    extended_hi_s += new_hi - bracket_hi;
                    logs.push(BoundaryDeferredLog::ExtendForward {
                        from: bracket_hi,
                        to: new_hi,
                    });
                    bracket_hi = new_hi;
                } else if need_extend_lo && extended_lo_s < BRACKET_EXTEND_MAX_S {
                    track_lo(bracket_lo - BRACKET_EXTEND_STEP_S);
                    if bracket_lo > seg_lo_bound {
                        let new_lo = (bracket_lo - BRACKET_EXTEND_STEP_S).max(seg_lo_bound);
                        if new_lo >= bracket_lo {
                            break result;
                        }
                        extended_lo_s += bracket_lo - new_lo;
                        logs.push(BoundaryDeferredLog::ExtendBackward {
                            from: bracket_lo,
                            to: new_lo,
                        });
                        bracket_lo = new_lo;
                    } else {
                        break result;
                    }
                } else {
                    break result;
                }
            };

            // Quiet-foley sub-window tightening: when the 4s coarse pass leaves a wide
            // neutral zone `[last_a .. first_b]` (> 1.5s), re-evaluate with a shorter
            // 1.5s 2-hypothesis sub-window down to `quiet_floor_db` so quiet post-cut
            // foley/ambience immediately after a black screen classifies as `B` and pulls
            // `first_b` back toward the true end of the commercial break.
            if let (Some(a_c), Some(b_c)) = (coarse.last_a_center, coarse.first_b_center) {
                if b_c - a_c > 1.5 && b_c - a_c <= 35.0 {
                    let tight_lo = (a_c - 1.5).max(bracket_lo);
                    let tight_hi = (b_c + 1.5).min(bracket_hi);
                    if tight_hi - tight_lo >= QUIET_SUBWIN_S + FINE_HOP_S {
                        let tight = refine_one_boundary(
                            master,
                            donor,
                            sample_rate,
                            tight_lo,
                            tight_hi,
                            off_a,
                            off_b,
                            FINE_WINDOW_MIN_S,
                            QUIET_SUBWIN_S,
                            FINE_HOP_S,
                            donor_scale_ratio,
                            quiet_floor_db,
                        );
                        if let (Some(ta), Some(tb)) = (tight.last_a_center, tight.first_b_center) {
                            if tb >= ta && (tb - ta) < (b_c - a_c) {
                                coarse.last_a_center = Some(ta.max(a_c));
                                coarse.first_b_center = Some(tb.min(b_c));
                                if let (Some(la), Some(fb)) =
                                    (coarse.last_a_center, coarse.first_b_center)
                                {
                                    if fb >= la {
                                        coarse.refined_s = Some((la + fb) * 0.5);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let bracket_str = format!("[{:.2}, {:.2}]", bracket_lo, bracket_hi);
            let mut chosen_boundary: Option<f32> = coarse.refined_s;
            let mut subframe_refined: Option<f32> = None;
            let mut subframe_trace: Vec<TracePoint> = Vec::new();

            // Sub-frame second pass — only meaningful if the coarse pass found both sides
            // and the transition zone is sharp/narrow (multi-second silent gaps are placed
            // into their silence valley below rather than mid-silence 1 s cross-correlation).
            if let (Some(a_center), Some(b_center)) = (coarse.last_a_center, coarse.first_b_center)
            {
                if b_center - a_center <= 2.5 {
                    let sub_lo = (a_center - SUBFRAME_PAD_S).max(bracket_lo);
                    let sub_hi = (b_center + SUBFRAME_PAD_S).min(bracket_hi);
                    if sub_hi > sub_lo {
                        let sub = refine_one_boundary(
                            master,
                            donor,
                            sample_rate,
                            sub_lo,
                            sub_hi,
                            off_a,
                            off_b,
                            SUBFRAME_WINDOW_S.min((sub_hi - sub_lo) * 0.5),
                            SUBFRAME_WINDOW_S,
                            SUBFRAME_HOP_S,
                            donor_scale_ratio,
                            quiet_floor_db,
                        );
                        subframe_trace = sub.trace.clone();
                        if let (Some(sub_r), Some(coarse_r)) = (sub.refined_s, coarse.refined_s) {
                            if (sub_r - coarse_r).abs() <= SUBFRAME_DISAGREEMENT_LIMIT_S {
                                subframe_refined = Some(sub_r);
                                chosen_boundary = Some(sub_r);
                            } else {
                                logs.push(BoundaryDeferredLog::SubframeDisagree {
                                    coarse: coarse_r,
                                    subframe: sub_r,
                                });
                            }
                        }
                    }
                }
            }

            // Reconcile the global O(N) 0.25s regime-change point `t*` with the
            // fine/sub-frame passes and local PHAT probe:
            // - When `regime` found a clear global regime change `t*`, allow sub-frame
            //   or coarse to refine it within ±0.75s, otherwise keep `t*` (immune to
            //   single-window outliers or lagged local-PHAT brackets).
            // - When `regime` was inconclusive, fall back to the local PHAT reconciliation.
            if let Some(reg) = regime {
                if let Some(sub_r) = subframe_refined {
                    if (sub_r - reg.refined_s).abs() <= REGIME_AGREEMENT_TOL_S {
                        chosen_boundary = Some(sub_r);
                    } else {
                        chosen_boundary = Some(reg.refined_s);
                        subframe_refined = None;
                    }
                } else if let Some(coarse_r) = coarse.refined_s {
                    if (coarse_r - reg.refined_s).abs() <= REGIME_AGREEMENT_TOL_S {
                        chosen_boundary = Some(coarse_r);
                    } else {
                        chosen_boundary = Some(reg.refined_s);
                    }
                } else {
                    chosen_boundary = Some(reg.refined_s);
                }
            } else if let Some(phat_r) = local_phat.refined_s {
                // If time-domain Pearson failed (e.g. phase-shifted lossy codecs or
                // transient-heavy SFX) or diverged sharply from the phase-invariant
                // coarse-to-fine PHAT probe, prefer the local PHAT boundary.
                match chosen_boundary {
                    None => {
                        chosen_boundary = Some(phat_r);
                    }
                    Some(pearson_r)
                        if (pearson_r - phat_r).abs() > LOCAL_PHAT_DISAGREEMENT_LIMIT_S =>
                    {
                        logs.push(BoundaryDeferredLog::LocalPhatDiverged {
                            local_phat_s: phat_r,
                            pearson_s: pearson_r,
                        });
                        chosen_boundary = Some(phat_r);
                        subframe_refined = None;
                    }
                    _ => {}
                }
            }

            // Consolidate confirmed `(last_a_s, first_b_s)` transition edges:
            // Prefer `regime` (0.25s non-overlapping block edges, never smeared into
            // silence by a 4s window center), falling back to `coarse` or `local_phat`.
            let (mut zone_last_a, mut zone_first_b) = match (
                regime,
                coarse.last_a_center,
                coarse.first_b_center,
                local_phat.last_a_center,
                local_phat.first_b_center,
            ) {
                (Some(reg), _, _, _, _) => (Some(reg.last_a_s), Some(reg.first_b_s)),
                (None, Some(ca), Some(cb), _, _) if cb >= ca => (Some(ca), Some(cb)),
                (None, _, _, Some(pa), Some(pb)) if pb >= pa => (Some(pa), Some(pb)),
                (None, ca, cb, pa, pb) => (ca.or(pa), cb.or(pb)),
            };

            // Universal Dual-Edge Seam Lock (both standard and --fill-extended-scenes):
            let mut dual_edge_seam_s: Option<(f32, f32)> = None;
            let mut seam_in_master_silence = false;
            let mut seam_has_active_speech = false;
            let mut seam_locked = false;
            let back_reach = (2.6 * corr_win_s).max(60.0).max(scaled_half_bracket_s);
            let fwd_reach = (1.5 * corr_win_s).max(30.0).max(scaled_half_bracket_s);
            let wide_half = back_reach;
            let mut pos_search_bounds: Option<(f32, f32)> = None;
            if delta_s < -0.15 {
                let l_s = -delta_s;
                track_lo(seg_hi_bound - l_s);
                track_lo(original - back_reach - l_s);
                let max_t_in = (seg_hi_bound - l_s).max(seg_lo_bound);
                let mut t_in_lo = (original - back_reach - l_s).max(seg_lo_bound);
                let mut t_in_hi = (original + fwd_reach).min(max_t_in);
                if let Some(g) = guard {
                    track_lo(g.prev_anchor_start_s - corr_win_s);
                    t_in_lo = t_in_lo.min((g.prev_anchor_start_s - corr_win_s).max(seg_lo_bound));
                    t_in_hi = t_in_hi.max((g.next_anchor_end_s() + corr_win_s).min(max_t_in));
                }
                if let Some(la) = zone_last_a {
                    track_lo(la - corr_win_s.max(15.0));
                    t_in_lo = t_in_lo.min((la - corr_win_s.max(15.0)).max(seg_lo_bound));
                    t_in_hi = t_in_hi.max((la + 15.0).min(max_t_in));
                }
                if let Some(fb) = zone_first_b {
                    let est_in = fb - l_s;
                    track_lo(est_in - corr_win_s.max(15.0));
                    t_in_lo = t_in_lo.min((est_in - corr_win_s.max(15.0)).max(seg_lo_bound));
                    t_in_hi = t_in_hi.max((est_in + 15.0).min(max_t_in));
                }
                let require_silent_interior = !fill_extended_scenes;
                let seg_a_dur = (seg_a.master_end_s - seg_a.master_start_s).max(0.0);
                let seg_b_dur = (seg_b.master_end_s - seg_b.master_start_s).max(0.0);
                let min_seg_dur = seg_a_dur.min(seg_b_dur);
                let edge_w_cap_s = if min_seg_dur < 2.4 {
                    (min_seg_dur * 0.85).clamp(1.0, DUAL_EDGE_OUTER_W_S)
                } else {
                    DUAL_EDGE_OUTER_W_S
                };
                if let Some(de) = dual_edge_seam_lock_with_edge_cap(
                    master,
                    donor,
                    sample_rate,
                    t_in_lo,
                    t_in_hi,
                    off_a,
                    off_b,
                    donor_scale_ratio,
                    quiet_floor_db,
                    silence_db,
                    speech_db,
                    master_silences,
                    require_silent_interior,
                    edge_w_cap_s,
                ) {
                    let seam_center = de.t_in_s + 0.5 * l_s;
                    dual_edge_seam_s = Some((de.t_in_s, de.t_out_s));
                    seam_in_master_silence = de.in_master_silence;
                    seam_has_active_speech = if fill_extended_scenes {
                        interval_has_active_speech(
                            master,
                            sample_rate,
                            de.t_in_s,
                            de.t_out_s,
                            speech_db,
                        )
                    } else {
                        false
                    };
                    seam_locked = true;
                    chosen_boundary = Some(seam_center);
                    subframe_refined = Some(seam_center);
                    zone_last_a = Some(de.t_in_s);
                    zone_first_b = Some(de.t_out_s);
                    logs.push(BoundaryDeferredLog::DualEdgeNeg {
                        de,
                        extra_dur_s: l_s,
                    });
                }
            } else if delta_s >= 0.06 {
                track_lo(original - back_reach);
                let mut t_cut_lo = (original - back_reach).max(seg_lo_bound);
                let mut t_cut_hi = (original + fwd_reach).min(seg_hi_bound);
                if let Some(g) = guard {
                    track_lo(g.prev_anchor_start_s - corr_win_s);
                    t_cut_lo = t_cut_lo.min((g.prev_anchor_start_s - corr_win_s).max(seg_lo_bound));
                    t_cut_hi = t_cut_hi.max((g.next_anchor_end_s() + corr_win_s).min(seg_hi_bound));
                }
                if let Some(la) = zone_last_a {
                    track_lo(la - corr_win_s.max(15.0));
                    t_cut_lo = t_cut_lo.min((la - corr_win_s.max(15.0)).max(seg_lo_bound));
                    t_cut_hi = t_cut_hi.max((la + 15.0).min(seg_hi_bound));
                }
                if let Some(fb) = zone_first_b {
                    track_lo(fb - corr_win_s.max(15.0));
                    t_cut_lo = t_cut_lo.min((fb - corr_win_s.max(15.0)).max(seg_lo_bound));
                    t_cut_hi = t_cut_hi.max((fb + 15.0).min(seg_hi_bound));
                }
                pos_search_bounds = Some((t_cut_lo, t_cut_hi));
                if let Some(de) = dual_edge_seam_lock_positive(
                    master,
                    donor,
                    sample_rate,
                    t_cut_lo,
                    t_cut_hi,
                    off_a,
                    off_b,
                    donor_scale_ratio,
                    quiet_floor_db,
                    silence_db,
                    speech_db,
                    master_silences,
                ) {
                    dual_edge_seam_s = Some((de.t_in_s, de.t_in_s));
                    seam_in_master_silence = de.in_master_silence;
                    seam_locked = true;
                    chosen_boundary = Some(de.t_in_s);
                    subframe_refined = Some(de.t_in_s);
                    zone_last_a = Some(de.t_in_s);
                    zone_first_b = Some(de.t_in_s);
                    logs.push(BoundaryDeferredLog::DualEdgePos {
                        de,
                        donor_extra_s: delta_s,
                    });
                }
            }

            if !seam_locked
                && (chosen_boundary.is_none() || zone_last_a.is_none() || zone_first_b.is_none())
            {
                track_lo(original - wide_half);
                let edge_lo = (original - wide_half).max(seg_lo_bound);
                let edge_hi = (original + wide_half).min(seg_hi_bound);
                let end_a = refine_single_segment_edge(
                    master,
                    donor,
                    sample_rate,
                    off_a,
                    donor_scale_ratio,
                    quiet_floor_db,
                    edge_lo,
                    edge_hi,
                    true,
                );
                let start_b = refine_single_segment_edge(
                    master,
                    donor,
                    sample_rate,
                    off_b,
                    donor_scale_ratio,
                    quiet_floor_db,
                    edge_lo,
                    edge_hi,
                    false,
                );
                if let (Some(ea), Some(eb)) = (end_a, start_b) {
                    zone_last_a = Some(ea.min(eb));
                    zone_first_b = Some(ea.max(eb));
                    chosen_boundary = Some(0.5 * (ea + eb));
                } else {
                    if zone_last_a.is_none() {
                        zone_last_a = end_a;
                    }
                    if zone_first_b.is_none() {
                        zone_first_b = start_b;
                    }
                }
            }

            if !seam_locked {
                let mut directional_pos_used = false;
                if delta_s > 0.0 {
                    track_lo(original - back_reach);
                    let (fb_lo, fb_hi) = pos_search_bounds.unwrap_or((
                        (original - back_reach).max(seg_lo_bound),
                        (original + fwd_reach).min(seg_hi_bound),
                    ));
                    if let Some((t_sil, s0, s1)) = find_directional_positive_silence_fallback(
                        master,
                        donor,
                        sample_rate,
                        fb_lo,
                        fb_hi,
                        off_a,
                        off_b,
                        donor_scale_ratio,
                        quiet_floor_db,
                        silence_db,
                        speech_db,
                        master_silences,
                    ) {
                        chosen_boundary = Some(t_sil);
                        zone_last_a = Some(s0);
                        zone_first_b = Some(s1);
                        if subframe_refined.is_some_and(|sr| (sr - t_sil).abs() > 0.75) {
                            subframe_refined = None;
                        }
                        directional_pos_used = true;
                    }
                }
                if !directional_pos_used {
                    if let (Some(la), Some(fb)) = (zone_last_a, zone_first_b) {
                        if fb - la >= NEUTRAL_GAP_MIN_S {
                            track_lo(la.min(fb) - VALLEY_SEARCH_PAD_S);
                            if let Some(valley_s) = find_silence_valley_in_zone(
                                master,
                                sample_rate,
                                la,
                                fb,
                                delta_s,
                                silence_db,
                                master_silences,
                                seg_lo_bound,
                                seg_hi_bound,
                            ) {
                                track_lo(valley_s);
                                chosen_boundary = Some(valley_s);
                                if subframe_refined.is_some_and(|sr| (sr - valley_s).abs() > 0.75) {
                                    subframe_refined = None;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(r) = chosen_boundary {
                track_lo(r);
            }

            let zone = BoundaryTransitionZone {
                last_a_s: zone_last_a,
                first_b_s: zone_first_b,
                dual_edge_seam_s,
                seam_in_master_silence,
                seam_has_active_speech,
                seam_locked,
                independent_edges: false,
            };

            match chosen_boundary {
                Some(refined) => {
                    logs.push(BoundaryDeferredLog::Refined {
                        coarse_s: original,
                        regime_s: regime.map(|r| r.refined_s),
                        local_phat_s: local_phat.refined_s,
                        refined_s: refined,
                        bracket_str,
                        last_a_center_s: zone_last_a.or(coarse.last_a_center),
                        first_b_center_s: zone_first_b.or(coarse.first_b_center),
                        subframe_refined_s: subframe_refined,
                    });
                }
                None => {
                    let reason = match (coarse.last_a_center, coarse.first_b_center) {
                        (Some(_), None) => "bracket fell entirely on the pre-cut side — true cut is outside bracket_hi",
                        (None, Some(_)) => "bracket fell entirely on the post-cut side — true cut is outside bracket_lo",
                        (None, None) => "no fine window scored cleanly — possibly silent stretch or non-sharp cut",
                        _ => "unexpected — both sides seen but result was None",
                    };
                    logs.push(BoundaryDeferredLog::Inconclusive {
                        coarse_s: original,
                        bracket_str,
                        last_a_center_s: coarse.last_a_center,
                        first_b_center_s: coarse.first_b_center,
                        reason,
                    });
                }
            }

            let trace = BoundaryTrace {
                boundary_idx: i,
                coarse_boundary_s: original,
                bracket_s: (bracket_lo, bracket_hi),
                refined_local_phat_s: local_phat.refined_s,
                refined_coarse_s: coarse.refined_s,
                refined_subframe_s: subframe_refined,
                last_a_center_s: zone_last_a.or(coarse.last_a_center),
                first_b_center_s: zone_first_b.or(coarse.first_b_center),
                trace: coarse.trace,
                subframe_trace,
            };

            Some(LinearBoundaryOutcome {
                original,
                delta_s,
                abs_delta,
                scaled_half_bracket_s,
                seg_hi_bound,
                min_unclamped_lo_s,
                chosen_boundary,
                zone,
                trace,
                logs,
            })
        };

        let emit_logs = |i: usize, logs: &[BoundaryDeferredLog]| {
            for ev in logs {
                match ev {
                    BoundaryDeferredLog::ExtendForward { from, to } => {
                        tracing::info!(
                            boundary = i,
                            from = format!("{:.2}", from),
                            to = format!("{:.2}", to),
                            "extending refinement bracket forward (cut past initial bracket_hi)"
                        );
                    }
                    BoundaryDeferredLog::ExtendBackward { from, to } => {
                        tracing::info!(
                            boundary = i,
                            from = format!("{:.2}", from),
                            to = format!("{:.2}", to),
                            "extending refinement bracket backward (cut before initial bracket_lo)"
                        );
                    }
                    BoundaryDeferredLog::SubframeDisagree { coarse, subframe } => {
                        tracing::warn!(
                            boundary = i,
                            coarse = format!("{:.3}", coarse),
                            subframe = format!("{:.3}", subframe),
                            "sub-frame refinement disagrees with coarse pass by > {SUBFRAME_DISAGREEMENT_LIMIT_S}s — transition zone is ambiguous, keeping coarse"
                        );
                    }
                    BoundaryDeferredLog::LocalPhatDiverged {
                        local_phat_s,
                        pearson_s,
                    } => {
                        tracing::info!(
                            boundary = i,
                            local_phat_s = format!("{:.3}", local_phat_s),
                            pearson_s = format!("{:.3}", pearson_s),
                            "time-domain refinement diverged from local PHAT probe — keeping local PHAT boundary"
                        );
                    }
                    BoundaryDeferredLog::DualEdgeNeg { de, extra_dur_s } => {
                        tracing::info!(
                            boundary = i,
                            t_in_s = format!("{:.3}", de.t_in_s),
                            t_out_s = format!("{:.3}", de.t_out_s),
                            extra_dur_s = format!("{:.3}", extra_dur_s),
                            score = format!("{:.3}", de.score),
                            corr_pre = format!("{:.3}", de.corr_pre),
                            corr_post = format!("{:.3}", de.corr_post),
                            d_pre = format!("{:+.3}", de.d_pre),
                            d_post = format!("{:+.3}", de.d_post),
                            corr_in_left = format!("{:.3}", de.corr_in_left),
                            corr_in_right = format!("{:.3}", de.corr_in_right),
                            inside_p85_db = format!("{:.1}", de.inside_p85_db),
                            in_master_silence = de.in_master_silence,
                            "dual-edge seam lock pinned negative-delta seam"
                        );
                    }
                    BoundaryDeferredLog::DualEdgePos { de, donor_extra_s } => {
                        tracing::info!(
                            boundary = i,
                            t_cut_s = format!("{:.3}", de.t_in_s),
                            donor_extra_s = format!("{:.3}", donor_extra_s),
                            score = format!("{:.3}", de.score),
                            corr_pre = format!("{:.3}", de.corr_pre),
                            corr_post = format!("{:.3}", de.corr_post),
                            d_pre = format!("{:+.3}", de.d_pre),
                            d_post = format!("{:+.3}", de.d_post),
                            corr_in_left = format!("{:.3}", de.corr_in_left),
                            corr_in_right = format!("{:.3}", de.corr_in_right),
                            in_master_silence = de.in_master_silence,
                            "dual-edge seam lock pinned positive-delta cut"
                        );
                    }
                    BoundaryDeferredLog::Refined {
                        coarse_s,
                        regime_s,
                        local_phat_s,
                        refined_s,
                        bracket_str,
                        last_a_center_s,
                        first_b_center_s,
                        subframe_refined_s,
                    } => {
                        tracing::info!(
                            boundary = i,
                            coarse_s = format!("{:.3}", coarse_s),
                            regime_s = regime_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            local_phat_s = local_phat_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            refined_s = format!("{:.3}", refined_s),
                            shift_s = format!("{:+.3}", refined_s - coarse_s),
                            bracket = %bracket_str,
                            last_a_center_s = last_a_center_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            first_b_center_s = first_b_center_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            subframe_refined_s = subframe_refined_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            "transition refined"
                        );
                    }
                    BoundaryDeferredLog::Inconclusive {
                        coarse_s,
                        bracket_str,
                        last_a_center_s,
                        first_b_center_s,
                        reason,
                    } => {
                        tracing::warn!(
                            boundary = i,
                            coarse_s = format!("{:.3}", coarse_s),
                            bracket = %bracket_str,
                            last_a_center_s = last_a_center_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            first_b_center_s = first_b_center_s
                                .map(|v| format!("{:.3}", v))
                                .unwrap_or_else(|| "—".into()),
                            reason,
                            "transition refinement inconclusive — keeping coarse boundary"
                        );
                    }
                }
            }
        };

        let apply_outcome = |this: &mut OffsetMap,
                             traces: &mut Vec<BoundaryTrace>,
                             i: usize,
                             out: LinearBoundaryOutcome| {
            emit_logs(i, &out.logs);
            this.diagnostics.transition_zones[i] = out.zone;
            if let Some(refined) = out.chosen_boundary {
                if refined > this.segments[i].master_start_s
                    && refined < this.segments[i + 1].master_end_s
                {
                    this.segments[i].master_end_s = refined;
                    this.segments[i + 1].master_start_s = refined;
                    for ext in &mut this.diagnostics.accepted_extended_jumps {
                        if (ext.delta_s - out.delta_s).abs() <= 0.15
                            && (ext.master_time_s - out.original).abs()
                                <= out.scaled_half_bracket_s + out.abs_delta + 5.0
                        {
                            ext.master_time_s = refined;
                        }
                    }
                }
            }
            traces.push(out.trace);
        };

        // Speculative deterministic parallelization across all boundaries:
        // `apply_outcome(i)` only mutates `self.segments[i + 1].master_start_s`
        // (`seg_lo_bound` for boundary `i + 1`). Whenever the speculative run of
        // boundary `i` never approached `max(old_lo, new_lo)` (conservative 0.5 s
        // margin and >= 12 s span), its result is bit-identical to sequential
        // execution; otherwise we deterministically recompute just boundary `i`.
        if num_boundaries >= 2 {
            let segs_snap = self.segments.clone();
            let guards_snap = self.boundary_guards.clone();
            let outcomes: Vec<Option<LinearBoundaryOutcome>> = (0..num_boundaries)
                .into_par_iter()
                .map_init(LocalPhatScratch::default, |scratch, i| {
                    eval_boundary(
                        i,
                        segs_snap[i],
                        segs_snap[i + 1],
                        guards_snap.get(i).copied(),
                        per_boundary_win_s[i],
                        scratch,
                    )
                })
                .collect();
            let mut repair_scratch = LocalPhatScratch::default();
            for (i, spec_outcome) in outcomes.into_iter().enumerate() {
                let old_lo = segs_snap[i].master_start_s.max(0.0);
                let new_lo = self.segments[i].master_start_s.max(0.0);
                let need_recompute = if new_lo != old_lo {
                    let max_lo = old_lo.max(new_lo);
                    match &spec_outcome {
                        None => true,
                        Some(out) => {
                            !(out.min_unclamped_lo_s > max_lo + 0.5
                                && (out.seg_hi_bound - max_lo) > 12.0
                                && out.chosen_boundary.map_or(true, |r| r > new_lo))
                        }
                    }
                } else {
                    false
                };
                let final_outcome = if need_recompute {
                    let seg_a = self.segments[i];
                    let seg_b = self.segments[i + 1];
                    let guard = self.boundary_guards.get(i).copied();
                    eval_boundary(i, seg_a, seg_b, guard, per_boundary_win_s[i], &mut repair_scratch)
                } else {
                    spec_outcome
                };
                if let Some(out) = final_outcome {
                    apply_outcome(self, &mut traces, i, out);
                }
            }
        } else {
            let mut phat_scratch = LocalPhatScratch::default();
            for i in 0..num_boundaries {
                let seg_a = self.segments[i];
                let seg_b = self.segments[i + 1];
                let guard = self.boundary_guards.get(i).copied();
                if let Some(out) = eval_boundary(
                    i,
                    seg_a,
                    seg_b,
                    guard,
                    per_boundary_win_s[i],
                    &mut phat_scratch,
                ) {
                    apply_outcome(self, &mut traces, i, out);
                }
            }
        }

        // Post-refinement monotonic intermediate sub-segment rescue + bilateral guard
        // for unlocked wide negative-delta boundaries (`!seam_locked`, `delta_s < -0.80`):
        // When `OffsetMap::build` (wide 20–30 s sliding windows) bridges over one or more
        // short intermediate monotonic edits (e.g. 1.5–4 s beats preceding a 6 s extended
        // scene), `first_b - last_a` exceeds `L = off_a - off_b` by the intermediate Donor
        // duration `excess = (first_b - last_a) - L`, making a rigid single-gap
        // `dual_edge_seam_lock` mathematically impossible. Rescuing those verified monotonic
        // sub-segments (or, when none exist, keeping the unlocked gap inside `[edge_a, edge_b]`
        // via bilateral edge support) prevents cutting into confirmed Segment A or starting
        // Segment B early over an uncorrelated extended scene.
        let mut rescue_scratch = LocalPhatScratch::default();
        let mut bi = 0usize;
        while bi + 1 < self.segments.len() {
            let is_locked = self
                .diagnostics
                .transition_zones
                .get(bi)
                .is_some_and(|z| z.seam_locked);
            if is_locked {
                bi += 1;
                continue;
            }
            let seg_a = self.segments[bi];
            let seg_b = self.segments[bi + 1];
            let off_a = seg_a.donor_offset_s;
            let off_b = seg_b.donor_offset_s;
            let delta_s = off_b - off_a;
            let l_s = -delta_s;
            if delta_s >= -0.80 || l_s > 45.0 {
                bi += 1;
                continue;
            }

            let zone_prev = self
                .diagnostics
                .transition_zones
                .get(bi)
                .copied()
                .unwrap_or_default();
            let orig = seg_a.master_end_s;
            let eff_win_s = base_map_win_s.max(half_hop_s * 4.0);
            let half_w = MIN_SCALED_HALF_BRACKET_S
                .max(REGIME_ZONE_WINDOW_FRAC * eff_win_s + l_s)
                .max(18.0);
            let mut s_lo = (orig - half_w).max(seg_a.master_start_s).max(0.0);
            let mut s_hi = (orig + half_w).min(seg_b.master_end_s).min(master_dur_s);
            if let Some(la) = zone_prev.last_a_s {
                s_lo = s_lo.min((la - 6.0).max(seg_a.master_start_s).max(0.0));
                s_hi = s_hi.max((la + l_s + 12.0).min(seg_b.master_end_s).min(master_dur_s));
            }
            if let Some(fb) = zone_prev.first_b_s {
                s_lo = s_lo.min((fb - l_s - 12.0).max(seg_a.master_start_s).max(0.0));
                s_hi = s_hi.max((fb + 6.0).min(seg_b.master_end_s).min(master_dur_s));
            }

            let edge_a = refine_single_segment_edge(
                master,
                donor,
                sample_rate,
                off_a,
                donor_scale_ratio,
                quiet_floor_db,
                s_lo,
                s_hi,
                true,
            );
            let edge_b = refine_single_segment_edge(
                master,
                donor,
                sample_rate,
                off_b,
                donor_scale_ratio,
                quiet_floor_db,
                s_lo,
                s_hi,
                false,
            );
            let (Some(edge_a), Some(edge_b)) = (edge_a, edge_b) else {
                bi += 1;
                continue;
            };
            let span_s = edge_b - edge_a;
            let excess_s = span_s - l_s;

            // Layer 1: rescue verified strictly monotonic intermediate sub-segments
            // whenever >= 0.80 s of Donor audio lies strictly between `edge_a` and `edge_b`.
            if excess_s >= 0.80 && span_s <= 90.0 {
                let rescued = find_intermediate_monotonic_subsegments(
                    master,
                    donor,
                    sample_rate,
                    edge_a,
                    edge_b,
                    seg_a,
                    seg_b,
                    donor_scale_ratio,
                    silence_db,
                    quiet_floor_db,
                );
                if !rescued.is_empty() {
                    let k = rescued.len();
                    let mut split_pts: Vec<f32> = Vec::with_capacity(k + 1);
                    let mut prev_hi = seg_a.master_start_s;
                    let mut valid_splits = true;
                    for idx_r in 0..=k {
                        let raw_mid = if idx_r == 0 {
                            0.5 * (edge_a + rescued[0].core_start_s)
                        } else if idx_r == k {
                            0.5 * (rescued[k - 1].core_end_s + edge_b)
                        } else {
                            0.5 * (rescued[idx_r - 1].core_end_s + rescued[idx_r].core_start_s)
                        };
                        let lo_lim = if idx_r == 0 {
                            seg_a.master_start_s + 0.25
                        } else {
                            prev_hi + 0.20
                        };
                        let hi_lim = if idx_r == k {
                            seg_b.master_end_s - 0.25
                        } else {
                            rescued[idx_r].core_end_s - 0.10
                        };
                        if lo_lim >= hi_lim {
                            valid_splits = false;
                            break;
                        }
                        let pt = raw_mid.clamp(lo_lim, hi_lim);
                        if pt <= prev_hi + 0.10 {
                            valid_splits = false;
                            break;
                        }
                        split_pts.push(pt);
                        prev_hi = pt;
                    }
                    if valid_splits && *split_pts.last().unwrap() < seg_b.master_end_s - 0.10 {
                        tracing::info!(
                            boundary = bi,
                            off_a = format!("{:+.3}", off_a),
                            off_b = format!("{:+.3}", off_b),
                            edge_a_s = format!("{:.2}", edge_a),
                            edge_b_s = format!("{:.2}", edge_b),
                            excess_s = format!("{:.2}", excess_s),
                            rescued_count = k,
                            rescued_offsets = ?rescued
                                .iter()
                                .map(|r| format!("{:+.3}@{:.2}..{:.2}", r.offset_s, r.core_start_s, r.core_end_s))
                                .collect::<Vec<_>>(),
                            "rescued intermediate monotonic sub-segments inside wide unlocked negative-delta transition"
                        );

                        // Splice segments, transition_zones, and boundary_guards in lockstep.
                        self.segments[bi].master_end_s = split_pts[0];
                        self.segments[bi + 1].master_start_s = split_pts[k];
                        let new_segs: Vec<Segment> = (0..k)
                            .map(|j| Segment {
                                master_start_s: split_pts[j],
                                master_end_s: split_pts[j + 1],
                                donor_offset_s: rescued[j].offset_s,
                            })
                            .collect();
                        self.segments
                            .splice((bi + 1)..(bi + 1), new_segs.into_iter());
                        self.diagnostics.transition_zones.splice(
                            (bi + 1)..(bi + 1),
                            std::iter::repeat_n(BoundaryTransitionZone::default(), k),
                        );
                        if self.boundary_guards.len() + k + 1 == self.segments.len() {
                            let orig_g = self.boundary_guards[bi];
                            let mut new_guards = Vec::with_capacity(k + 1);
                            for j in 0..=k {
                                let (prev_s, prev_w) = if j == 0 {
                                    (orig_g.prev_anchor_start_s, orig_g.prev_anchor_window_s)
                                } else {
                                    let r = rescued[j - 1];
                                    (r.core_start_s, (r.core_end_s - r.core_start_s).max(0.5))
                                };
                                let (next_s, next_w) = if j == k {
                                    (orig_g.next_anchor_start_s, orig_g.next_anchor_window_s)
                                } else {
                                    let r = rescued[j];
                                    (r.core_start_s, (r.core_end_s - r.core_start_s).max(0.5))
                                };
                                new_guards.push(BoundaryAnchorGuard {
                                    prev_anchor_start_s: prev_s,
                                    prev_anchor_window_s: prev_w,
                                    next_anchor_start_s: next_s,
                                    next_anchor_window_s: next_w,
                                });
                            }
                            self.boundary_guards
                                .splice(bi..=bi, new_guards.into_iter());
                        }

                        // Re-refine each of the `k + 1` sub-boundaries sequentially.
                        for sub_i in bi..=(bi + k) {
                            let sa = self.segments[sub_i];
                            let sb = self.segments[sub_i + 1];
                            let g = self.boundary_guards.get(sub_i).copied();
                            let sub_win = g
                                .map(|gg| gg.prev_anchor_window_s.max(gg.next_anchor_window_s))
                                .unwrap_or(eff_win_s)
                                .min(eff_win_s)
                                .max(4.0);
                            if let Some(out) = eval_boundary(
                                sub_i,
                                sa,
                                sb,
                                g,
                                sub_win,
                                &mut rescue_scratch,
                            ) {
                                emit_logs(sub_i, &out.logs);
                                self.diagnostics.transition_zones[sub_i] = out.zone;
                                if let Some(refined) = out.chosen_boundary {
                                    if refined > self.segments[sub_i].master_start_s
                                        && refined < self.segments[sub_i + 1].master_end_s
                                    {
                                        self.segments[sub_i].master_end_s = refined;
                                        self.segments[sub_i + 1].master_start_s = refined;
                                    }
                                }
                                if let Some(slot) =
                                    traces.iter_mut().find(|t| t.boundary_idx == sub_i)
                                {
                                    *slot = out.trace;
                                } else {
                                    traces.push(out.trace);
                                }
                            }
                        }

                        // Re-index trace boundary indices after insertion so traces stay consistent.
                        for tr in &mut traces {
                            if tr.boundary_idx > bi + k {
                                tr.boundary_idx += k;
                            }
                        }

                        // Apply Layer 2 bilateral guard to any sub-boundary that still remained
                        // unlocked with `edge_b - edge_a >= L + 0.25`.
                        if fill_extended_scenes {
                            for sub_i in bi..=(bi + k) {
                                if self.diagnostics.transition_zones[sub_i].seam_locked {
                                    continue;
                                }
                                let sa = self.segments[sub_i];
                                let sb = self.segments[sub_i + 1];
                                let sub_l = sa.donor_offset_s - sb.donor_offset_s;
                                if sub_l >= 1.0 {
                                    let ea = refine_single_segment_edge(
                                        master,
                                        donor,
                                        sample_rate,
                                        sa.donor_offset_s,
                                        donor_scale_ratio,
                                        quiet_floor_db,
                                        sa.master_start_s,
                                        sb.master_end_s,
                                        true,
                                    );
                                    let eb = refine_single_segment_edge(
                                        master,
                                        donor,
                                        sample_rate,
                                        sb.donor_offset_s,
                                        donor_scale_ratio,
                                        quiet_floor_db,
                                        sa.master_start_s,
                                        sb.master_end_s,
                                        false,
                                    );
                                    if let (Some(ea), Some(eb)) = (ea, eb) {
                                        if eb >= ea + sub_l + 0.25 {
                                            self.diagnostics.transition_zones[sub_i].last_a_s =
                                                Some(ea);
                                            self.diagnostics.transition_zones[sub_i].first_b_s =
                                                Some(eb);
                                            let safe_lo = ea + 0.5 * sub_l;
                                            let safe_hi = eb - 0.5 * sub_l;
                                            let cur = self.segments[sub_i].master_end_s;
                                            if cur < safe_lo - 0.15 || cur > safe_hi + 0.15 {
                                                let best_c = select_bilateral_unlocked_center(
                                                    master,
                                                    donor,
                                                    sample_rate,
                                                    ea,
                                                    eb,
                                                    sa.donor_offset_s,
                                                    sb.donor_offset_s,
                                                    sub_l,
                                                    donor_scale_ratio,
                                                    quiet_floor_db,
                                                );
                                                if best_c > sa.master_start_s
                                                    && best_c < sb.master_end_s
                                                {
                                                    self.segments[sub_i].master_end_s = best_c;
                                                    self.segments[sub_i + 1].master_start_s =
                                                        best_c;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        bi += k + 1;
                        continue;
                    }
                }
            }

            // Layer 2 (bilateral defense-in-depth for still-unlocked wide negative-delta
            // boundaries in `--fill-extended-scenes`): when `edge_b - edge_a >= L + 0.25`
            // and no intermediate sub-segment was recovered, keep `[t_in, t_out]` strictly
            // inside `[edge_a, edge_b]` maximizing bilateral outer-edge correlation rather
            // than allowing a silence pocket near `edge_a` to pull `t_in < edge_a` and
            // leave `t_out` seconds before `edge_b`.
            if fill_extended_scenes && l_s >= 1.0 && excess_s >= 0.25 {
                self.diagnostics.transition_zones[bi].last_a_s = Some(edge_a);
                self.diagnostics.transition_zones[bi].first_b_s = Some(edge_b);
                let safe_lo = edge_a + 0.5 * l_s;
                let safe_hi = edge_b - 0.5 * l_s;
                let cur = self.segments[bi].master_end_s;
                if cur < safe_lo - 0.15 || cur > safe_hi + 0.15 {
                    let best_c = select_bilateral_unlocked_center(
                        master,
                        donor,
                        sample_rate,
                        edge_a,
                        edge_b,
                        off_a,
                        off_b,
                        l_s,
                        donor_scale_ratio,
                        quiet_floor_db,
                    );
                    if best_c > seg_a.master_start_s && best_c < seg_b.master_end_s {
                        tracing::info!(
                            boundary = bi,
                            prev_boundary_s = format!("{:.3}", cur),
                            bilateral_center_s = format!("{:.3}", best_c),
                            edge_a_s = format!("{:.2}", edge_a),
                            edge_b_s = format!("{:.2}", edge_b),
                            l_s = format!("{:.3}", l_s),
                            "re-anchored unlocked wide negative-delta boundary via bilateral edge support"
                        );
                        self.segments[bi].master_end_s = best_c;
                        self.segments[bi + 1].master_start_s = best_c;
                    }
                }
            }

            bi += 1;
        }
        traces
    }

    /// Post-refinement monotonic pass suppressing unanchored short symmetric offset
    /// excursions (`m ∈ {1, 2}` intermediate segments) whose boundaries have NO
    /// qualifying master silence (`best_master_silence_for_boundary` /
    /// `dual_edge_seam_in_master_silence`) and whose intermediate PCM fails to
    /// decisively beat the flanking plateau(s).
    ///
    /// Runs strictly on linear/monotonic maps (`!self.is_non_linear()`) right after
    /// [`Self::refine_transitions_with_options`] and before `update_boundary_guards` /
    /// `refresh_anchor_diagnostics`, reusing the in-RAM anchor PCM (`O(1)` extra RAM):
    /// - **Case A (full collapse, `|offset_C - offset_A| <= plateau_tol`):**
    ///   collapses `A + B_1..B_m + C` (`exc_dur <= 2.0 * eff_window_s`) into one
    ///   continuous segment with `merged_plateau_offset` unless any intermediate
    ///   segment is positively confirmed by PCM over the outer plateau.
    /// - **Case B (micro-island absorption, `m == 1`, `exc_dur < 15.0 s`,
    ///   `plateau_tol < |offset_C - offset_A| <= 0.25 s`):**
    ///   never merges `A` with `C`; absorbs only `B` into whichever neighbor (`A` or `C`)
    ///   scores higher on `B`'s PCM span, preserving the real `A -> C` cut.
    /// - After any merge/absorption, coalesces adjacent segments whose offsets differ
    ///   by `<= frame_threshold` (`1.0 / frame_rate`).
    ///
    /// Keeps all parallel per-boundary vectors (`transition_zones`, `boundary_guards`,
    /// `accepted_extended_jumps`) strictly aligned without inflating `suppressed_jumps`.
    /// Returns the number of removed segments (`0` when unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn suppress_post_refinement_unanchored_symmetric_islands<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        anchors: &[AnchorPoint],
        frame_rate: f32,
        correlation_window_s: f32,
        min_confidence: f32,
        donor_scale_ratio: f64,
        master_silences: &[crate::audio::vad::SilenceInterval],
        snap_radius_s: f32,
    ) -> usize {
        if self.is_non_linear()
            || self.segments.len() < 3
            || master.is_empty()
            || donor.len() < 2
            || sample_rate == 0
        {
            return 0;
        }

        let frame_threshold = 1.0 / frame_rate.max(1.0);
        let plateau_tol = frame_threshold.max(0.05);
        let eff_window_s = if correlation_window_s > 0.0 && correlation_window_s.is_finite() {
            correlation_window_s
        } else {
            self.correlation_window_s().max(10.0)
        };
        let max_unanchored_dur_s = POST_REFINE_UNANCHORED_MAX_DUR_WIN_MULT * eff_window_s;
        let mut total_removed = 0usize;

        loop {
            let mut changed_any = false;

            'excursion: for excursion_len in 1..=3usize {
                let mut i = 0usize;
                while i + excursion_len + 1 < self.segments.len() {
                    let j = i + excursion_len + 1;
                    let seg_a = self.segments[i];
                    let seg_c = self.segments[j];
                    let plateau_diff = (seg_c.donor_offset_s - seg_a.donor_offset_s).abs();
                    if plateau_diff > SYMMETRIC_ISLAND_PLATEAU_TOL_S {
                        i += 1;
                        continue;
                    }

                    let exc_start_s = self.segments[i + 1].master_start_s;
                    let exc_end_s = self.segments[j - 1].master_end_s;
                    let exc_dur_s = (exc_end_s - exc_start_s).max(0.0);
                    let dur_a = (seg_a.master_end_s - seg_a.master_start_s).max(0.0);
                    let dur_c = (seg_c.master_end_s - seg_c.master_start_s).max(0.0);

                    // Neighbor stability guard: flanking plateaus must dominate the excursion.
                    if dur_a + dur_c < 2.0 * exc_dur_s {
                        tracing::debug!(
                            range = format!("{}..{}", i, j),
                            excursion_segments = excursion_len,
                            plateau_diff_s = format!("{:.4}", plateau_diff),
                            exc_dur_s = format!("{:.2}", exc_dur_s),
                            dur_a_s = format!("{:.2}", dur_a),
                            dur_c_s = format!("{:.2}", dur_c),
                            reason = "flanking_plateaus_too_short",
                            "post-refinement symmetric island candidate skipped"
                        );
                        i += 1;
                        continue;
                    }

                    // Count quality-passing raw anchors whose center falls inside the
                    // intermediate excursion segments and agrees with each segment's offset.
                    let exc_raw_anchors: usize = ((i + 1)..j)
                        .map(|k| {
                            let sk = self.segments[k];
                            anchors
                                .iter()
                                .filter(|&&a| {
                                    if !anchor_passes_quality(a, min_confidence) {
                                        return false;
                                    }
                                    let c = a.master_time_s
                                        + a.effective_window_s(eff_window_s) * 0.5;
                                    c >= sk.master_start_s
                                        && c <= sk.master_end_s
                                        && (a.offset_s - sk.donor_offset_s).abs() <= plateau_tol
                                })
                                .count()
                        })
                        .sum();

                    // For 3-segment excursions, only attempt collapse when weakly supported
                    // (`<= 2` raw anchors across all 3 segments) and Case A applies.
                    if excursion_len >= 3 && (exc_raw_anchors > 2 || plateau_diff > plateau_tol) {
                        i += 1;
                        continue;
                    }

                    // Calibrated master-silence shield:
                    // - Preserves genuine anchor-supported edits (`exc_raw_anchors >= 2`,
                    //   or legacy callers with empty `anchors`) when a real master silence
                    //   (`dual_edge_seam_in_master_silence` OR `width >= 0.25 s` within
                    //   `10 s` of the refined boundary) sits on any of the `m + 1` boundaries.
                    // - Never lets incidental micro-pauses (`< 0.25 s`, e.g. from
                    //   `--silence-min-ms 30`) or distant pauses shield 0–1 anchor spurious
                    //   excursions from PCM verification: those still undergo PCM audit so
                    //   real edits confirmed by PCM survive while false noise collapses.
                    let boundary_checks: Vec<(usize, bool, Option<(f64, f64)>)> = (i..j)
                        .map(|b| {
                            let dual = self.dual_edge_seam_in_master_silence(b);
                            let snap = crate::sync::applier::best_master_silence_for_boundary(
                                self,
                                b,
                                master_silences,
                                f64::from(snap_radius_s),
                            );
                            (b, dual, snap)
                        })
                        .collect();
                    let has_qualifying_master_silence =
                        boundary_checks.iter().any(|&(b, dual, snap)| {
                            if dual {
                                return true;
                            }
                            let Some((snap_s, width_s)) = snap else {
                                return false;
                            };
                            let dist_s = (snap_s - f64::from(self.segments[b].master_end_s)).abs();
                            width_s >= POST_REFINE_SHIELD_MIN_SILENCE_S
                                && dist_s <= POST_REFINE_SHIELD_MAX_DIST_S
                        });
                    let anchor_supported_for_shield = anchors.is_empty() || exc_raw_anchors >= 2;
                    let has_master_silence =
                        has_qualifying_master_silence && anchor_supported_for_shield;
                    if has_master_silence {
                        if tracing::enabled!(tracing::Level::DEBUG) {
                            let details: Vec<String> = boundary_checks
                                .iter()
                                .map(|&(b, dual, snap)| {
                                    let bt = self.segments[b].master_end_s;
                                    let locked = self.is_seam_locked(b);
                                    let guard_s = self.boundary_guards.get(b).map_or_else(
                                        || "none".to_string(),
                                        |g| {
                                            format!(
                                                "[{:.2},{:.2}]",
                                                g.prev_anchor_center_s(),
                                                g.next_anchor_center_s()
                                            )
                                        },
                                    );
                                    let snap_s = snap.map_or_else(
                                        || "None".to_string(),
                                        |(s, w)| format!("Some({:.3}s,w={:.3}s)", s, w),
                                    );
                                    format!(
                                        "b={}(t={:.3},locked={},dual_edge_in_sil={},best_master_snap={},guard={})",
                                        b, bt, locked, dual, snap_s, guard_s
                                    )
                                })
                                .collect();
                            tracing::debug!(
                                range = format!("{}..{}", i, j),
                                excursion_segments = excursion_len,
                                plateau_diff_s = format!("{:.4}", plateau_diff),
                                exc_dur_s = format!("{:.2}", exc_dur_s),
                                boundaries = %details.join("; "),
                                reason = "master_silence_shield",
                                "post-refinement symmetric island candidate skipped"
                            );
                        }
                        i += 1;
                        continue;
                    }

                    if plateau_diff <= plateau_tol {
                        // Case A: Full collapse (`A + B_1..B_m + C`) into 1 continuous segment.
                        let eff_max_dur_s = if !anchors.is_empty() && exc_raw_anchors <= 1 {
                            (4.0 * eff_window_s).max(max_unanchored_dur_s)
                        } else {
                            max_unanchored_dur_s
                        };
                        if exc_dur_s > eff_max_dur_s {
                            tracing::debug!(
                                range = format!("{}..{}", i, j),
                                excursion_segments = excursion_len,
                                plateau_diff_s = format!("{:.4}", plateau_diff),
                                plateau_tol_s = format!("{:.4}", plateau_tol),
                                exc_dur_s = format!("{:.2}", exc_dur_s),
                                max_unanchored_dur_s = format!("{:.2}", max_unanchored_dur_s),
                                reason = "case_a_excursion_too_long",
                                "post-refinement symmetric island candidate skipped"
                            );
                            i += 1;
                            continue;
                        }
                        let merged_offset = compute_post_refine_merged_offset(
                            anchors,
                            min_confidence,
                            seg_a,
                            seg_c,
                            eff_window_s,
                            plateau_tol,
                        );

                        let pcm_diags: Vec<(usize, PcmConfirmDiag)> = ((i + 1)..j)
                            .map(|k| {
                                (
                                    k,
                                    eval_pcm_confirms_segment_over_ref(
                                        master,
                                        donor,
                                        sample_rate,
                                        self.segments[k],
                                        merged_offset,
                                        donor_scale_ratio,
                                    ),
                                )
                            })
                            .collect();
                        let any_confirmed = pcm_diags.iter().any(|(_, d)| d.confirmed);
                        if any_confirmed {
                            if tracing::enabled!(tracing::Level::DEBUG) {
                                let pcm_details: Vec<String> = pcm_diags
                                    .iter()
                                    .map(|(k, d)| {
                                        format!(
                                            "seg{}(off={:+.4} vs ref={:+.4}: {})",
                                            k,
                                            self.segments[*k].donor_offset_s,
                                            merged_offset,
                                            d.summary()
                                        )
                                    })
                                    .collect();
                                tracing::debug!(
                                    mode = "full_collapse",
                                    range = format!("{}..{}", i, j),
                                    excursion_segments = excursion_len,
                                    plateau_diff_s = format!("{:.4}", plateau_diff),
                                    exc_dur_s = format!("{:.2}", exc_dur_s),
                                    merged_offset_s = format!("{:+.4}", merged_offset),
                                    donor_scale_ratio = format!("{:.6}", donor_scale_ratio),
                                    pcm = %pcm_details.join(" | "),
                                    reason = "case_a_pcm_confirmed",
                                    "post-refinement symmetric island candidate skipped"
                                );
                            }
                            i += 1;
                            continue;
                        }

                        let old_len = self.segments.len();
                        let removed_boundary_times: Vec<f32> =
                            (i..j).map(|b| self.segments[b].master_end_s).collect();

                        tracing::info!(
                            mode = "full_collapse",
                            excursion_segments = excursion_len,
                            excursion_start_s = format!("{:.3}", exc_start_s),
                            excursion_end_s = format!("{:.3}", exc_end_s),
                            excursion_duration_s = format!("{:.2}", exc_dur_s),
                            plateau_a_offset_s = format!("{:+.4}", seg_a.donor_offset_s),
                            plateau_c_offset_s = format!("{:+.4}", seg_c.donor_offset_s),
                            merged_offset_s = format!("{:+.4}", merged_offset),
                            "suppressing unanchored post-refinement symmetric island — merging into continuous plateau"
                        );

                        self.segments[i] = Segment {
                            master_start_s: seg_a.master_start_s,
                            master_end_s: seg_c.master_end_s,
                            donor_offset_s: merged_offset,
                        };
                        self.segments.drain((i + 1)..=j);
                        if self.diagnostics.transition_zones.len() == old_len - 1 {
                            self.diagnostics.transition_zones.drain(i..j);
                        }
                        if self.boundary_guards.len() == old_len - 1 {
                            self.boundary_guards.drain(i..j);
                        }
                        prune_accepted_extended_jumps(
                            &mut self.diagnostics.accepted_extended_jumps,
                            &removed_boundary_times,
                        );
                        total_removed += excursion_len + 1;
                        total_removed += self.coalesce_adjacent_segments_within_threshold(
                            anchors,
                            min_confidence,
                            eff_window_s,
                            frame_threshold,
                            plateau_tol,
                        );
                        changed_any = true;
                        break 'excursion;
                    } else if excursion_len == 1 && exc_dur_s < POST_REFINE_MICRO_ISLAND_MAX_DUR_S
                    {
                        // Case B: Micro-island absorption (`plateau_tol < |C - A| <= 0.25 s`).
                        // Absorb only `B` into the better-matching neighbor (`A` or `C`),
                        // preserving the real `A -> C` boundary.
                        let seg_b = self.segments[i + 1];
                        let diag_a = eval_pcm_confirms_segment_over_ref(
                            master,
                            donor,
                            sample_rate,
                            seg_b,
                            seg_a.donor_offset_s,
                            donor_scale_ratio,
                        );
                        let diag_c = eval_pcm_confirms_segment_over_ref(
                            master,
                            donor,
                            sample_rate,
                            seg_b,
                            seg_c.donor_offset_s,
                            donor_scale_ratio,
                        );
                        if diag_a.confirmed && diag_c.confirmed {
                            tracing::debug!(
                                mode = "micro_island_absorb",
                                range = format!("{}..{}", i, j),
                                excursion_segments = excursion_len,
                                plateau_diff_s = format!("{:.4}", plateau_diff),
                                exc_dur_s = format!("{:.2}", exc_dur_s),
                                seg_b_offset_s = format!("{:+.4}", seg_b.donor_offset_s),
                                prev_offset_s = format!("{:+.4}", seg_a.donor_offset_s),
                                next_offset_s = format!("{:+.4}", seg_c.donor_offset_s),
                                donor_scale_ratio = format!("{:.6}", donor_scale_ratio),
                                vs_prev = %diag_a.summary(),
                                vs_next = %diag_c.summary(),
                                reason = "case_b_pcm_confirmed_both",
                                "post-refinement symmetric island candidate skipped"
                            );
                            i += 1;
                            continue;
                        }

                        let audit_on_a = audit_segment_pcm(
                            master,
                            donor,
                            sample_rate,
                            Segment {
                                donor_offset_s: seg_a.donor_offset_s,
                                ..seg_b
                            },
                            donor_scale_ratio,
                        );
                        let audit_on_c = audit_segment_pcm(
                            master,
                            donor,
                            sample_rate,
                            Segment {
                                donor_offset_s: seg_c.donor_offset_s,
                                ..seg_b
                            },
                            donor_scale_ratio,
                        );
                        let score_a = post_refine_neighbor_pcm_score(&audit_on_a);
                        let score_c = post_refine_neighbor_pcm_score(&audit_on_c);
                        let absorb_into_a = score_a >= score_c;

                        let old_len = self.segments.len();
                        let removed_boundary_times = [
                            self.segments[i].master_end_s,
                            self.segments[i + 1].master_end_s,
                        ];

                        tracing::info!(
                            mode = "micro_island_absorb",
                            absorbed_into = if absorb_into_a { "prev" } else { "next" },
                            island_start_s = format!("{:.3}", seg_b.master_start_s),
                            island_end_s = format!("{:.3}", seg_b.master_end_s),
                            island_duration_s = format!("{:.2}", exc_dur_s),
                            island_offset_s = format!("{:+.4}", seg_b.donor_offset_s),
                            prev_offset_s = format!("{:+.4}", seg_a.donor_offset_s),
                            next_offset_s = format!("{:+.4}", seg_c.donor_offset_s),
                            score_prev = format!("{:.3}", score_a),
                            score_next = format!("{:.3}", score_c),
                            "absorbing unanchored post-refinement micro-island into best-matching neighbor"
                        );

                        if absorb_into_a {
                            self.segments[i].master_end_s = seg_b.master_end_s;
                        } else {
                            self.segments[i + 2].master_start_s = seg_b.master_start_s;
                        }
                        self.segments.remove(i + 1);
                        if self.diagnostics.transition_zones.len() == old_len - 1 {
                            self.diagnostics.transition_zones[i] =
                                BoundaryTransitionZone::default();
                            self.diagnostics.transition_zones.remove(i + 1);
                        }
                        if self.boundary_guards.len() == old_len - 1 {
                            let g_ab = self.boundary_guards[i];
                            let g_bc = self.boundary_guards[i + 1];
                            self.boundary_guards[i] = BoundaryAnchorGuard {
                                prev_anchor_start_s: g_ab.prev_anchor_start_s,
                                prev_anchor_window_s: g_ab.prev_anchor_window_s,
                                next_anchor_start_s: g_bc.next_anchor_start_s,
                                next_anchor_window_s: g_bc.next_anchor_window_s,
                            };
                            self.boundary_guards.remove(i + 1);
                        }
                        prune_accepted_extended_jumps(
                            &mut self.diagnostics.accepted_extended_jumps,
                            &removed_boundary_times,
                        );
                        total_removed += 1;
                        total_removed += self.coalesce_adjacent_segments_within_threshold(
                            anchors,
                            min_confidence,
                            eff_window_s,
                            frame_threshold,
                            plateau_tol,
                        );
                        changed_any = true;
                        break 'excursion;
                    } else {
                        tracing::debug!(
                            range = format!("{}..{}", i, j),
                            excursion_segments = excursion_len,
                            plateau_diff_s = format!("{:.4}", plateau_diff),
                            plateau_tol_s = format!("{:.4}", plateau_tol),
                            exc_dur_s = format!("{:.2}", exc_dur_s),
                            max_micro_dur_s = format!("{:.2}", POST_REFINE_MICRO_ISLAND_MAX_DUR_S),
                            reason = "case_b_ineligible",
                            "post-refinement symmetric island candidate skipped"
                        );
                    }

                    i += 1;
                }
            }

            if !changed_any {
                break;
            }
        }

        total_removed
    }

    /// Coalesce any adjacent segments whose offset difference fell within
    /// `<= frame_threshold` after a post-refinement merge or absorption, keeping
    /// all boundary-indexed vectors (`transition_zones`, `boundary_guards`,
    /// `accepted_extended_jumps`) strictly synchronized.
    fn coalesce_adjacent_segments_within_threshold(
        &mut self,
        anchors: &[AnchorPoint],
        min_confidence: f32,
        eff_window_s: f32,
        frame_threshold: f32,
        plateau_tol: f32,
    ) -> usize {
        let mut coalesced = 0usize;
        let mut k = 0usize;
        while k + 1 < self.segments.len() {
            let seg_a = self.segments[k];
            let seg_b = self.segments[k + 1];
            if (seg_b.donor_offset_s - seg_a.donor_offset_s).abs() <= frame_threshold {
                let old_len = self.segments.len();
                let removed_boundary_t = seg_a.master_end_s;
                let merged_offset = compute_post_refine_merged_offset(
                    anchors,
                    min_confidence,
                    seg_a,
                    seg_b,
                    eff_window_s,
                    plateau_tol,
                );
                self.segments[k] = Segment {
                    master_start_s: seg_a.master_start_s,
                    master_end_s: seg_b.master_end_s,
                    donor_offset_s: merged_offset,
                };
                self.segments.remove(k + 1);
                if self.diagnostics.transition_zones.len() == old_len - 1 {
                    self.diagnostics.transition_zones.remove(k);
                }
                if self.boundary_guards.len() == old_len - 1 {
                    self.boundary_guards.remove(k);
                }
                prune_accepted_extended_jumps(
                    &mut self.diagnostics.accepted_extended_jumps,
                    &[removed_boundary_t],
                );
                coalesced += 1;
            } else {
                k += 1;
            }
        }
        coalesced
    }

    /// Selective Dual-Edge Seam Lock + Independent Edge Refinement for non-linear
    /// active intervals `[m_start_k, m_end_k, offset_k]`:
    /// - Tightens outer opening/closing edges (`seg[0].master_start_s` and
    ///   `seg.last().master_end_s`) so exclusive opening recap and exclusive final
    ///   Master tails start/end accurately.
    /// - For each interior boundary `k` (`seg[k] -> seg[k+1]`):
    ///   - Refines `m_end_k` and `m_start_{k+1}` independently using local waveform +
    ///     `10 ms` envelope correlation step-change detection (`20 ms` final precision).
    ///   - When Donor is continuous across an extended insertion
    ///     (`|(m_start_{k+1} + off_b) - (m_end_k + off_a)| <= 0.35 s`, or `<= 1.0 s`
    ///     with `delta_s < -1.0`), invokes [`dual_edge_seam_lock`] (`f7c2754`) to
    ///     lock `(t_in, t_out)` to `5 ms` precision.
    ///   - When Donor is discontinuous (reordered scene or substituted scene), keeps
    ///     independently refined edges with local `±200 ms` RMS-valley micro-snap
    ///     and marks `BoundaryTransitionZone::independent_edges = true`, collapsing
    ///     `W_gap < 0.20 s` into a clean direct `Dub -> Dub` cut (`W_gap = 0.0`).
    #[allow(clippy::too_many_arguments)]
    fn refine_non_linear_active_intervals<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        donor_scale_ratio: f64,
        silence_db: f32,
        speech_db: f32,
        master_silences: &[crate::audio::vad::SilenceInterval],
        fill_extended_scenes: bool,
    ) -> Vec<BoundaryTrace> {
        self.refine_non_linear_active_intervals_inner(
            master,
            donor,
            sample_rate,
            donor_scale_ratio,
            silence_db,
            speech_db,
            master_silences,
            fill_extended_scenes,
            true,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_non_linear_active_intervals_inner<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        donor_scale_ratio: f64,
        silence_db: f32,
        speech_db: f32,
        master_silences: &[crate::audio::vad::SilenceInterval],
        fill_extended_scenes: bool,
        allow_post_rescue: bool,
        tight_pass2_edges: &[bool],
    ) -> Vec<BoundaryTrace> {
        if self.segments.is_empty() || sample_rate == 0 {
            self.diagnostics.transition_zones.clear();
            return Vec::new();
        }
        let master_dur_s = master.len() as f32 / sample_rate as f32;
        let donor_dur_logical_s =
            (donor.len() as f32 / sample_rate as f32) * donor_scale_ratio.max(0.5) as f32;
        let quiet_floor_db = (silence_db - 10.0).min(QUIET_FOLEY_FLOOR_MAX_DB);

        // 1. Tighten outer opening edge (segments[0].master_start_s) + outward grow.
        {
            let seg0 = self.segments[0];
            let min_phys_start = (-seg0.donor_offset_s).max(0.0);
            let search_lo = (seg0.master_start_s - 10.0).max(min_phys_start);
            let search_hi = (seg0.master_start_s + 8.0).min(seg0.master_end_s - 2.0);
            if search_hi - search_lo >= 1.0 {
                if let Some(refined_start) = refine_single_segment_edge(
                    master,
                    donor,
                    sample_rate,
                    seg0.donor_offset_s,
                    donor_scale_ratio,
                    quiet_floor_db,
                    search_lo,
                    search_hi,
                    false,
                ) {
                    let grown_start = grow_segment_edge_outward(
                        master,
                        donor,
                        sample_rate,
                        seg0.donor_offset_s,
                        donor_scale_ratio,
                        quiet_floor_db,
                        refined_start,
                        min_phys_start,
                        false,
                    );
                    let snapped = if grown_start <= 0.35 && min_phys_start <= 0.05 {
                        0.0
                    } else {
                        local_rms_valley_micro_snap(
                            master,
                            sample_rate,
                            grown_start,
                            0.20,
                            min_phys_start,
                            seg0.master_end_s - 1.0,
                        )
                    };
                    self.segments[0].master_start_s = snapped;
                }
            }
        }

        // 2. Tighten outer closing edge (segments.last().master_end_s) + outward grow.
        {
            let last_idx = self.segments.len() - 1;
            let seg_last = self.segments[last_idx];
            let max_phys_end = (donor_dur_logical_s - seg_last.donor_offset_s).min(master_dur_s);
            let search_lo = (seg_last.master_end_s - 8.0).max(seg_last.master_start_s + 2.0);
            let search_hi = (seg_last.master_end_s + 10.0).min(max_phys_end);
            if search_hi - search_lo >= 1.0 {
                if let Some(refined_end) = refine_single_segment_edge(
                    master,
                    donor,
                    sample_rate,
                    seg_last.donor_offset_s,
                    donor_scale_ratio,
                    quiet_floor_db,
                    search_lo,
                    search_hi,
                    true,
                ) {
                    let grown_end = grow_segment_edge_outward(
                        master,
                        donor,
                        sample_rate,
                        seg_last.donor_offset_s,
                        donor_scale_ratio,
                        quiet_floor_db,
                        refined_end,
                        max_phys_end,
                        true,
                    );
                    let snapped = if master_dur_s - grown_end <= 0.35
                        && master_dur_s - max_phys_end <= 0.05
                    {
                        master_dur_s
                    } else {
                        local_rms_valley_micro_snap(
                            master,
                            sample_rate,
                            grown_end,
                            0.20,
                            seg_last.master_start_s + 1.0,
                            max_phys_end,
                        )
                    };
                    self.segments[last_idx].master_end_s = snapped;
                }
            }
        }

        let num_boundaries = self.segments.len().saturating_sub(1);
        self.diagnostics.transition_zones = vec![BoundaryTransitionZone::default(); num_boundaries];
        let mut traces = Vec::with_capacity(num_boundaries);
        let mut deferred_pos_boundaries: Vec<usize> = Vec::new();
        let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);

        for i in 0..num_boundaries {
            let seg_a = self.segments[i];
            let seg_b = self.segments[i + 1];
            let off_a = seg_a.donor_offset_s;
            let off_b = seg_b.donor_offset_s;
            let delta_s = off_b - off_a;
            let orig_end_a = seg_a.master_end_s;
            let orig_start_b = seg_b.master_start_s;
            let max_a_phys = (donor_dur_logical_s - off_a).min(master_dur_s);
            let min_b_phys = (-off_b).max(0.0);

            // Independently refine m_end_k (where seg_a stops matching) and
            // m_start_{k+1} (where seg_b starts matching). Use a wide search radius
            // (>= 25 s) normally so Fast-Path spliced linear segments strip coarse
            // overhangs cleanly, while using a tighter `4.5 s` radius ONLY on edges
            // of long segments just reconstructed inside a hybrid monotonic gap
            // (so pass 2 trims sub-window overhangs without chewing deep into noisy interiors).
            let wide_edge_radius = 25.0_f32.max(self.correlation_window_s() * 1.1);
            let edge_radius_a = if tight_pass2_edges.get(i).copied().unwrap_or(false) {
                4.5_f32
            } else {
                wide_edge_radius
            };
            let edge_radius_b = if tight_pass2_edges.get(i + 1).copied().unwrap_or(false) {
                4.5_f32
            } else {
                wide_edge_radius
            };
            let a_lo = (orig_end_a - edge_radius_a).max(seg_a.master_start_s + 1.5);
            let a_hi = (orig_end_a + edge_radius_a)
                .min(orig_start_b + edge_radius_a)
                .min(seg_b.master_end_s - 1.5)
                .min(max_a_phys);
            let mut m_end_a = if a_hi - a_lo >= 1.0 {
                refine_single_segment_edge(
                    master,
                    donor,
                    sample_rate,
                    off_a,
                    donor_scale_ratio,
                    quiet_floor_db,
                    a_lo,
                    a_hi,
                    true,
                )
                .unwrap_or(orig_end_a)
            } else {
                orig_end_a
            };

            let b_lo = (orig_start_b - edge_radius_b)
                .max(orig_end_a - edge_radius_b)
                .max(seg_a.master_start_s + 1.5)
                .max(min_b_phys);
            let b_hi = (orig_start_b + edge_radius_b).min(seg_b.master_end_s - 1.5);
            let mut m_start_b = if b_hi - b_lo >= 1.0 {
                refine_single_segment_edge(
                    master,
                    donor,
                    sample_rate,
                    off_b,
                    donor_scale_ratio,
                    quiet_floor_db,
                    b_lo,
                    b_hi,
                    false,
                )
                .unwrap_or(orig_start_b)
            } else {
                orig_start_b
            };

            // Outward Region Growing (`50 ms` step): recover 2..4 s truncated at scene
            // edges whenever Master continues correlating with Donor at `off_a` / `off_b`.
            let grow_a_limit = seg_b.master_end_s.min(max_a_phys);
            m_end_a = grow_segment_edge_outward(
                master,
                donor,
                sample_rate,
                off_a,
                donor_scale_ratio,
                quiet_floor_db,
                m_end_a,
                grow_a_limit,
                true,
            );
            let grow_b_limit = seg_a.master_start_s.max(min_b_phys);
            m_start_b = grow_segment_edge_outward(
                master,
                donor,
                sample_rate,
                off_b,
                donor_scale_ratio,
                quiet_floor_db,
                m_start_b,
                grow_b_limit,
                false,
            );

            // Phase-whitened GCC-PHAT inward-shrinkage guard: if raw zero-lag correlation
            // trimmed a PHAT-confirmed edge inward (e.g. noisy pub chatter or bass rumble),
            // restore it back up to `orig_end_a` / `orig_start_b` (never expanding outward).
            // Guard `m_start_b` only on local/monotonic transitions (`|delta_s| <= 45 s`)
            // so distant reordered entries (e.g. `+152 s` at `38:34..39:02`) keep their
            // waveform-verified onset where real dialogue/envelope matching starts.
            m_end_a = super::global_map::restore_phat_confirmed_edge(
                master,
                donor,
                sample_rate,
                off_a,
                donor_scale_ratio,
                m_end_a,
                orig_end_a,
                grow_a_limit,
                true,
            );
            if delta_s.abs() <= 45.0 {
                m_start_b = super::global_map::restore_phat_confirmed_edge(
                    master,
                    donor,
                    sample_rate,
                    off_b,
                    donor_scale_ratio,
                    m_start_b,
                    orig_start_b,
                    grow_b_limit,
                    false,
                );
            }

            // Before accepting a short/medium `W_gap` (`< 15 s`), check whether extending
            // `off_a` forward or `off_b` backward across a brief quiet pause (`<= 2.5 s`)
            // reconnects with matching dubbed audio inside `[m_end_a .. m_start_b]`.
            if m_start_b - m_end_a >= 0.20 && m_start_b - m_end_a < 15.0 {
                let bridged_a = grow_across_brief_pause(
                    master,
                    donor,
                    sample_rate,
                    off_a,
                    donor_scale_ratio,
                    quiet_floor_db,
                    speech_db,
                    m_end_a,
                    m_start_b.min(grow_a_limit),
                    true,
                );
                if bridged_a > m_end_a + 0.05 {
                    m_end_a = grow_segment_edge_outward(
                        master,
                        donor,
                        sample_rate,
                        off_a,
                        donor_scale_ratio,
                        quiet_floor_db,
                        bridged_a,
                        grow_a_limit,
                        true,
                    );
                }
                let bridged_b = grow_across_brief_pause(
                    master,
                    donor,
                    sample_rate,
                    off_b,
                    donor_scale_ratio,
                    quiet_floor_db,
                    speech_db,
                    m_start_b,
                    m_end_a.max(grow_b_limit),
                    false,
                );
                if bridged_b < m_start_b - 0.05 {
                    m_start_b = grow_segment_edge_outward(
                        master,
                        donor,
                        sample_rate,
                        off_b,
                        donor_scale_ratio,
                        quiet_floor_db,
                        bridged_b,
                        grow_b_limit,
                        false,
                    );
                }
            }

            // If independent edges crossed (direct cut), solve the exact crossing
            // via 2-hypothesis A-vs-B discrimination so `m_end_a == m_start_b`.
            if m_end_a > m_start_b {
                let cross_lo = (m_start_b - 2.0).max(seg_a.master_start_s + 1.0).max(min_b_phys);
                let cross_hi = (m_end_a + 2.0).min(seg_b.master_end_s - 1.0).min(max_a_phys);
                let cut = refine_crossing_two_hypothesis(
                    master,
                    donor,
                    sample_rate,
                    off_a,
                    off_b,
                    donor_scale_ratio,
                    quiet_floor_db,
                    cross_lo,
                    cross_hi,
                )
                .unwrap_or(0.5 * (m_end_a + m_start_b));
                let snapped = local_rms_valley_micro_snap(
                    master,
                    sample_rate,
                    cut,
                    0.20,
                    cross_lo,
                    cross_hi,
                );
                m_end_a = snapped;
                m_start_b = snapped;
            }

            // Check Donor continuity and test Dual-Edge Seam Lock BEFORE falling back
            // to independent `W_gap`:
            // - For `delta_s > +0.15` (Donor jumped forward — extra footage in WEB-DL cut
            //   from Blu-ray, continuous Master): run `dual_edge_seam_lock_positive` in
            //   `[m_end_a - 4s .. m_start_b + 4s]`; if a single `t_cut` matches `off_a`
            //   immediately before and `off_b` immediately after, close `W_gap = 0` to
            //   eliminate false short English `extra` flashes.
            // - For `delta_s < -0.20` (continuous Donor across a Master insertion): run
            //   `dual_edge_seam_lock` and measure whether the locked interior has active speech.
            let donor_gap_s = ((m_start_b + off_b) - (m_end_a + off_a)).abs();
            let raw_gap_s = (orig_start_b - orig_end_a).max(m_start_b - m_end_a);
            let mut dual_edge_seam_s: Option<(f32, f32)> = None;
            let mut seam_in_master_silence = false;
            let mut seam_has_active_speech = false;
            let mut independent_edges = true;

            let mut defer_pos_seam_for_rescue = false;

            if delta_s >= 0.06 && (m_start_b - m_end_a) <= 10.0 {
                let pos_lo = (m_end_a.min(orig_end_a) - 4.0)
                    .max(seg_a.master_start_s + 0.5)
                    .max((-off_a).max(min_b_phys));
                let pos_hi = (m_start_b.max(orig_start_b) + 4.0)
                    .min(seg_b.master_end_s - 0.5)
                    .min(max_a_phys.min(donor_dur_logical_s - off_b));
                if pos_hi > pos_lo + 0.1 {
                    if let Some(de) = dual_edge_seam_lock_positive(
                        master,
                        donor,
                        sample_rate,
                        pos_lo,
                        pos_hi,
                        off_a,
                        off_b,
                        donor_scale_ratio,
                        quiet_floor_db,
                        silence_db,
                        speech_db,
                        master_silences,
                    ) {
                        // On pass 1 with a wide positive Donor jump (`delta_s >= 2.5 s`),
                        // inspect `[de.t_in_s - 0.50 .. de.t_in_s + 0.50]`: if active speech
                        // sits right at `de.t_in_s` and fails BOTH flanking offsets (`< 0.22`),
                        // defer seam locking and open a `1.90 s` rescue bracket so
                        // `rescue_local_neighborhood_gaps` can recover an intermediate dubbed
                        // shot (e.g. `17:11.5..17:14.0` at `-215.19 s` inside a `+8.88 s` jump).
                        let dead_speech_at_cut = allow_post_rescue && delta_s >= 2.5 && {
                            let probe_lo = (de.t_in_s - 0.50).max(seg_a.master_start_s + 0.5);
                            let probe_hi = (de.t_in_s + 0.50).min(seg_b.master_end_s - 0.5);
                            let p0 = ((f64::from(probe_lo) * f64::from(sample_rate)).round()
                                as usize)
                                .min(master.len());
                            let p1 = ((f64::from(probe_hi) * f64::from(sample_rate)).round()
                                as usize)
                                .min(master.len());
                            let probe_rms_db = if p1 > p0 {
                                let msq = master[p0..p1]
                                    .iter()
                                    .map(|&x| {
                                        let v = f64::from(x.to_f32());
                                        v * v
                                    })
                                    .sum::<f64>()
                                    / (p1 - p0) as f64;
                                10.0 * msq.max(1e-12).log10()
                            } else {
                                -120.0
                            };
                            let score_a = eval_edge_match_score(
                                master,
                                donor,
                                sample_rate,
                                probe_lo,
                                1.0,
                                off_a,
                                donor_scale_ratio,
                                quiet_msq,
                            );
                            let score_b = eval_edge_match_score(
                                master,
                                donor,
                                sample_rate,
                                probe_lo,
                                1.0,
                                off_b,
                                donor_scale_ratio,
                                quiet_msq,
                            );
                            probe_hi > probe_lo + 0.4
                                && probe_rms_db >= f64::from(quiet_floor_db + 3.0)
                                && score_a.is_some_and(|s| s < 0.22)
                                && score_b.is_some_and(|s| s < 0.22)
                        };
                        if dead_speech_at_cut {
                            defer_pos_seam_for_rescue = true;
                            m_end_a = (de.t_in_s - 0.95).max(seg_a.master_start_s + 1.0);
                            m_start_b = (de.t_in_s + 0.95).min(seg_b.master_end_s - 1.0);
                            deferred_pos_boundaries.push(i);
                            tracing::info!(
                                boundary = i,
                                t_cut_s = format!("{:.3}", de.t_in_s),
                                donor_extra_s = format!("{:.3}", delta_s),
                                "deferred positive-delta seam lock to check for intermediate dubbed shot"
                            );
                        } else {
                            dual_edge_seam_s = Some((de.t_in_s, de.t_in_s));
                            seam_in_master_silence = de.in_master_silence;
                            independent_edges = false;
                            m_end_a = de.t_in_s;
                            m_start_b = de.t_in_s;
                            tracing::info!(
                                boundary = i,
                                t_cut_s = format!("{:.3}", de.t_in_s),
                                donor_extra_s = format!("{:.3}", delta_s),
                                score = format!("{:.3}", de.score),
                                in_master_silence = de.in_master_silence,
                                "non-linear positive-delta boundary locked via dual-edge seam lock (W_gap = 0)"
                            );
                        }
                    }
                }
            } else if fill_extended_scenes && delta_s < -0.20 && raw_gap_s >= (-delta_s - 0.35) {
                let l_s = -delta_s;
                let t_in_lo = (m_end_a.min(orig_end_a) - 6.0).max(seg_a.master_start_s + 0.5);
                let t_in_hi = (m_start_b.max(orig_start_b) - l_s + 6.0)
                    .min(seg_b.master_end_s - l_s - 0.5);
                if t_in_hi > t_in_lo + 0.1 {
                    if let Some(de) = dual_edge_seam_lock(
                        master,
                        donor,
                        sample_rate,
                        t_in_lo,
                        t_in_hi,
                        off_a,
                        off_b,
                        donor_scale_ratio,
                        quiet_floor_db,
                        silence_db,
                        speech_db,
                        master_silences,
                        false,
                    ) {
                        dual_edge_seam_s = Some((de.t_in_s, de.t_out_s));
                        seam_in_master_silence = de.in_master_silence;
                        seam_has_active_speech = interval_has_active_speech(
                            master,
                            sample_rate,
                            de.t_in_s,
                            de.t_out_s,
                            speech_db,
                        );
                        independent_edges = false;
                        m_end_a = de.t_in_s;
                        m_start_b = de.t_out_s;
                        tracing::info!(
                            boundary = i,
                            t_in_s = format!("{:.3}", de.t_in_s),
                            t_out_s = format!("{:.3}", de.t_out_s),
                            extra_dur_s = format!("{:.3}", l_s),
                            score = format!("{:.3}", de.score),
                            has_active_speech = seam_has_active_speech,
                            in_master_silence = de.in_master_silence,
                            "non-linear continuous-donor boundary locked via dual-edge seam lock"
                        );
                    }
                }
            }

            if independent_edges {
                let w_gap = (m_start_b - m_end_a).max(0.0);
                let donor_discontinuous = ((m_start_b + off_b) - (m_end_a + off_a)).abs() > 0.50;
                let close_discontinuous_micro_gap = !defer_pos_seam_for_rescue
                    && (w_gap < 0.80 || (w_gap < 2.0 && (delta_s >= -0.35 || donor_discontinuous)));
                let gap_is_quiet_no_speech = if !defer_pos_seam_for_rescue
                    && delta_s > 0.0
                    && w_gap >= 2.0
                    && w_gap < 2.5
                {
                    !interval_has_active_speech(master, sample_rate, m_end_a, m_start_b, speech_db)
                } else {
                    false
                };
                if close_discontinuous_micro_gap || gap_is_quiet_no_speech {
                    // Direct Dub -> Dub cut (linear or reordered): collapse discontinuous
                    // micro-gaps (< 2.0 s when delta >= 0 or Donor is discontinuous) onto
                    // the local ±200 ms RMS valley with equal-power crossfade.
                    let mid = 0.5 * (m_end_a + m_start_b);
                    let cut = local_rms_valley_micro_snap(
                        master,
                        sample_rate,
                        mid,
                        0.20,
                        seg_a.master_start_s + 0.5,
                        seg_b.master_end_s - 0.5,
                    );
                    m_end_a = cut;
                    m_start_b = cut;
                } else {
                    // Genuine unmapped Master gap [m_end_a .. m_start_b]: micro-snap each
                    // edge independently within ±200 ms to the local RMS valley.
                    m_end_a = local_rms_valley_micro_snap(
                        master,
                        sample_rate,
                        m_end_a,
                        0.20,
                        seg_a.master_start_s + 0.5,
                        m_start_b - 0.05,
                    );
                    m_start_b = local_rms_valley_micro_snap(
                        master,
                        sample_rate,
                        m_start_b,
                        0.20,
                        m_end_a + 0.05,
                        seg_b.master_end_s - 0.5,
                    );
                }
                tracing::info!(
                    boundary = i,
                    m_end_a = format!("{:.3}", m_end_a),
                    m_start_b = format!("{:.3}", m_start_b),
                    w_gap_s = format!("{:.3}", (m_start_b - m_end_a).max(0.0)),
                    delta_s = format!("{:+.3}", delta_s),
                    donor_gap_s = format!("{:.3}", donor_gap_s),
                    "non-linear discontinuous-donor edges refined independently"
                );
            }

            self.segments[i].master_end_s = m_end_a;
            self.segments[i + 1].master_start_s = m_start_b;
            self.diagnostics.transition_zones[i] = BoundaryTransitionZone {
                last_a_s: Some(m_end_a),
                first_b_s: Some(m_start_b),
                dual_edge_seam_s,
                seam_in_master_silence,
                seam_has_active_speech,
                seam_locked: dual_edge_seam_s.is_some(),
                independent_edges,
            };

            let mid_ref = 0.5 * (m_end_a + m_start_b);
            traces.push(BoundaryTrace {
                boundary_idx: i,
                coarse_boundary_s: 0.5 * (orig_end_a + orig_start_b),
                bracket_s: (a_lo.min(b_lo), a_hi.max(b_hi)),
                refined_local_phat_s: None,
                refined_coarse_s: Some(mid_ref),
                refined_subframe_s: Some(mid_ref),
                last_a_center_s: Some(m_end_a),
                first_b_center_s: Some(m_start_b),
                trace: Vec::new(),
                subframe_trace: Vec::new(),
            });
        }

        // One-shot post-refinement local neighborhood rescue: Stage-B overhang trimming may
        // expose 2..45 s gaps near neighbor offsets (or ±60 s for short/medium < 15 s gaps),
        // hybrid monotonic gaps (ΔM > 4s, ΔD > 1.5s), or deferred short positive-delta dead
        // gaps (`1.5..4 s`, ΔD > 2s) that were narrower or seam-locked before refinement.
        if allow_post_rescue {
            let needs_post_rescue = !deferred_pos_boundaries.is_empty()
                || self.segments.windows(2).any(|w| {
                    let gap = w[1].master_start_s - w[0].master_end_s;
                    let off_span = (w[1].donor_offset_s - w[0].donor_offset_s).abs();
                    let d_gap = (w[1].master_start_s + w[1].donor_offset_s)
                        - (w[0].master_end_s + w[0].donor_offset_s);
                    ((2.0..=45.0).contains(&gap) && off_span <= 25.0)
                        || ((2.0..15.0).contains(&gap) && off_span <= 60.0)
                        || (gap > 4.0
                            && gap <= 65.0
                            && d_gap > 1.5
                            && d_gap <= gap + 15.0
                            && off_span <= 35.0)
                        || (gap >= 1.5 && gap < 4.0 && d_gap > 2.0 && off_span <= 20.0)
                });
            if needs_post_rescue {
                let hybrid_gap_spans: Vec<(f32, f32)> = self
                    .segments
                    .windows(2)
                    .filter_map(|w| {
                        let gap = w[1].master_start_s - w[0].master_end_s;
                        let off_span = (w[1].donor_offset_s - w[0].donor_offset_s).abs();
                        let d_gap = (w[1].master_start_s + w[1].donor_offset_s)
                            - (w[0].master_end_s + w[0].donor_offset_s);
                        if gap >= 15.0
                            && gap <= 65.0
                            && d_gap > 1.5
                            && d_gap <= gap + 15.0
                            && off_span <= 35.0
                        {
                            Some((w[0].master_end_s, w[1].master_start_s))
                        } else {
                            None
                        }
                    })
                    .collect();
                let rescue_cfg = super::global_map::GlobalMapConfig {
                    sample_rate,
                    frame_rate: 25.0,
                    correlation_window_s: 25.0,
                    max_drift_s: 60.0,
                    max_segment_jump_s: 15.0,
                    min_confidence: 6.0,
                    silence_db,
                    speech_db,
                    donor_scale_ratio,
                    allow_extended_scenes: fill_extended_scenes,
                };
                let (rescued_segs, rescued) = super::global_map::rescue_local_neighborhood_gaps(
                    &self.segments,
                    master,
                    donor,
                    rescue_cfg,
                );
                if rescued > 0 {
                    // Heal same-offset bridges immediately so rescued flanking sub-blocks
                    // coalesce with their parent segment BEFORE pass-2 edge refinement.
                    let (healed_rescued, _) = super::global_map::heal_same_offset_bridges(
                        &rescued_segs,
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                        silence_db,
                        speech_db,
                    );
                    // Protect long bridge-healed segments (>= 20 s total and >= 15 s newly
                    // reconstructed INSIDE wide >= 15 s hybrid monotonic gaps, e.g. 26:28..26:58)
                    // with a tighter `4.5 s` pass-2 edge radius so noisy interiors aren't chewed
                    // away while shorter gaps (e.g. 04:58..05:09) keep wide pass-2 trimming.
                    let tight_edges: Vec<bool> = healed_rescued
                        .iter()
                        .map(|s| {
                            let dur = s.master_end_s - s.master_start_s;
                            let hybrid_overlap_s: f32 = hybrid_gap_spans
                                .iter()
                                .map(|&(g0, g1)| {
                                    (s.master_end_s.min(g1) - s.master_start_s.max(g0)).max(0.0)
                                })
                                .sum();
                            dur >= 20.0 && hybrid_overlap_s >= 15.0
                        })
                        .collect();
                    self.segments = healed_rescued;
                    return self.refine_non_linear_active_intervals_inner(
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                        silence_db,
                        speech_db,
                        master_silences,
                        fill_extended_scenes,
                        false,
                        &tight_edges,
                    );
                }
            }
            // If no intermediate shot was rescued, restore positive-delta dual-edge seam lock
            // on any deferred boundary so behavior is identical to standard seam locking.
            if !deferred_pos_boundaries.is_empty() {
                for &i in &deferred_pos_boundaries {
                    if i + 1 >= self.segments.len() {
                        continue;
                    }
                    let seg_a = self.segments[i];
                    let seg_b = self.segments[i + 1];
                    let off_a = seg_a.donor_offset_s;
                    let off_b = seg_b.donor_offset_s;
                    let max_a_phys = (donor_dur_logical_s - off_a).min(master_dur_s);
                    let min_b_phys = (-off_b).max(0.0);
                    let pos_lo = (seg_a.master_end_s - 4.0)
                        .max(seg_a.master_start_s + 0.5)
                        .max((-off_a).max(min_b_phys));
                    let pos_hi = (seg_b.master_start_s + 4.0)
                        .min(seg_b.master_end_s - 0.5)
                        .min(max_a_phys.min(donor_dur_logical_s - off_b));
                    if pos_hi > pos_lo + 0.1 {
                        if let Some(de) = dual_edge_seam_lock_positive(
                            master,
                            donor,
                            sample_rate,
                            pos_lo,
                            pos_hi,
                            off_a,
                            off_b,
                            donor_scale_ratio,
                            quiet_floor_db,
                            silence_db,
                            speech_db,
                            master_silences,
                        ) {
                            self.segments[i].master_end_s = de.t_in_s;
                            self.segments[i + 1].master_start_s = de.t_in_s;
                            if let Some(tz) = self.diagnostics.transition_zones.get_mut(i) {
                                tz.last_a_s = Some(de.t_in_s);
                                tz.first_b_s = Some(de.t_in_s);
                                tz.dual_edge_seam_s = Some((de.t_in_s, de.t_in_s));
                                tz.seam_in_master_silence = de.in_master_silence;
                                tz.seam_locked = true;
                                tz.independent_edges = false;
                            }
                            continue;
                        }
                    }
                    let w_gap = (seg_b.master_start_s - seg_a.master_end_s).max(0.0);
                    if w_gap < 2.0 {
                        let mid = 0.5 * (seg_a.master_end_s + seg_b.master_start_s);
                        let cut = local_rms_valley_micro_snap(
                            master,
                            sample_rate,
                            mid,
                            0.20,
                            seg_a.master_start_s + 0.5,
                            seg_b.master_end_s - 0.5,
                        );
                        self.segments[i].master_end_s = cut;
                        self.segments[i + 1].master_start_s = cut;
                        if let Some(tz) = self.diagnostics.transition_zones.get_mut(i) {
                            tz.last_a_s = Some(cut);
                            tz.first_b_s = Some(cut);
                        }
                    }
                }
            }
        }

        // Speech-oriented anti-chatter consolidation + isolated micro-island pruning +
        // Same-Offset Bridge Healing:
        // 1. Prune tiny isolated PT islands squeezed between unmapped blocks.
        // 2. When `fill_extended_scenes == true`, prevent rapid voice ping-pong
        //    (`EN speech <-> short PT (< 4.5s) or fragmented micro-cluster (< 3.5s) <-> EN speech`
        //    in `< 15 s`): keep a short PT island ONLY if it has high continuous GCC-PHAT
        //    waveform correlation and zero internal micro-jumps; otherwise absorb it into one
        //    continuous English `extra` block. Never absorb PT segments flanked by pure
        //    ambient/non-speech extras (preserving `04:28..05:18`) or long scenes (`23:38..25:27`).
        let before_prune = self.segments.len();
        if before_prune > 1 {
            let mut keep = vec![true; before_prune];
            for (idx, seg) in self.segments.iter().enumerate() {
                let dur = seg.master_end_s - seg.master_start_s;
                let prev_gap = if idx > 0 {
                    seg.master_start_s - self.segments[idx - 1].master_end_s
                } else {
                    seg.master_start_s
                };
                let next_gap = if idx + 1 < before_prune {
                    self.segments[idx + 1].master_start_s - seg.master_end_s
                } else {
                    master_dur_s - seg.master_end_s
                };
                if (dur < 2.0 && prev_gap >= 0.80 && next_gap >= 0.80)
                    || (dur < 4.5 && prev_gap >= 6.0 && next_gap >= 6.0)
                {
                    keep[idx] = false;
                }
            }

            if fill_extended_scenes {
                let mut cur_segs: Vec<Segment> = self
                    .segments
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &s)| keep[idx].then_some(s))
                    .collect();
                if cur_segs.len() >= 3 {
                    let n = cur_segs.len();
                    let mut speech_keep = vec![true; n];
                    // Identify gap[g] = [cur_segs[g].master_end_s .. cur_segs[g+1].master_start_s]
                    // that form active-speech English `extra` blocks (`>= 1.8 s`).
                    let is_speech_extra_gap = |g0: f32, g1: f32| -> bool {
                        let w = g1 - g0;
                        w >= 1.80
                            && interval_has_active_speech(master, sample_rate, g0, g1, speech_db)
                    };
                    let gap_is_extra: Vec<bool> = (0..n - 1)
                        .map(|g| cur_segs[g + 1].master_start_s - cur_segs[g].master_end_s >= 1.80)
                        .collect();
                    let gap_is_speech_extra: Vec<bool> = (0..n - 1)
                        .map(|g| {
                            is_speech_extra_gap(
                                cur_segs[g].master_end_s,
                                cur_segs[g + 1].master_start_s,
                            )
                        })
                        .collect();

                    let mut run_start = 1usize;
                    while run_start + 1 < n {
                        if !gap_is_extra[run_start - 1] {
                            run_start += 1;
                            continue;
                        }
                        let mut run_end = run_start;
                        while run_end + 1 < n && !gap_is_extra[run_end] {
                            run_end += 1;
                        }
                        if run_end + 1 < n
                            && gap_is_speech_extra[run_start - 1]
                            && gap_is_speech_extra[run_end]
                        {
                            let left_gap_dur =
                                cur_segs[run_start].master_start_s - cur_segs[run_start - 1].master_end_s;
                            let right_gap_dur =
                                cur_segs[run_end + 1].master_start_s - cur_segs[run_end].master_end_s;
                            let run_span =
                                cur_segs[run_end].master_end_s - cur_segs[run_start].master_start_s;
                            let rapid_switch =
                                left_gap_dur < 15.0 && right_gap_dur < 15.0 && run_span < 12.0;

                            if rapid_switch {
                                if run_start == run_end {
                                    // Single short PT island (< 4.5 s) between two English speech extras:
                                    // retain ONLY if continuous full-rate GCC-PHAT waveform confirms it.
                                    let seg = cur_segs[run_start];
                                    if seg.master_end_s - seg.master_start_s < 4.5
                                        && !super::global_map::verify_segment_gcc_phat_continuous(
                                            master,
                                            donor,
                                            sample_rate,
                                            donor_scale_ratio,
                                            seg,
                                        )
                                    {
                                        speech_keep[run_start] = false;
                                        tracing::info!(
                                            start_s = format!("{:.2}", seg.master_start_s),
                                            end_s = format!("{:.2}", seg.master_end_s),
                                            offset_s = format!("{:+.2}", seg.donor_offset_s),
                                            "anti-chatter absorbed unconfirmed short PT island between English speech extras"
                                        );
                                    }
                                } else {
                                    // Fragmented cluster of micro-segments (< 3.5 s each) with internal
                                    // micro-jumps squeezed between two English speech extras.
                                    let all_micro = (run_start..=run_end).all(|k| {
                                        cur_segs[k].master_end_s - cur_segs[k].master_start_s < 3.5
                                    });
                                    let has_micro_jumps = (run_start..run_end).any(|k| {
                                        (cur_segs[k + 1].donor_offset_s
                                            - cur_segs[k].donor_offset_s)
                                            .abs()
                                            > 0.25
                                    });
                                    if all_micro && has_micro_jumps {
                                        for slot in &mut speech_keep[run_start..=run_end] {
                                            *slot = false;
                                        }
                                        tracing::info!(
                                            start_s = format!("{:.2}", cur_segs[run_start].master_start_s),
                                            end_s = format!("{:.2}", cur_segs[run_end].master_end_s),
                                            count = run_end - run_start + 1,
                                            "anti-chatter absorbed fragmented PT micro-cluster between English speech extras"
                                        );
                                    }
                                }
                            }
                        }
                        run_start = run_end + 1;
                    }

                    cur_segs = cur_segs
                        .into_iter()
                        .enumerate()
                        .filter_map(|(idx, s)| speech_keep[idx].then_some(s))
                        .collect();
                }

                if !cur_segs.is_empty() {
                    let suppressed_islands = suppress_unconfirmed_non_linear_symmetric_islands(
                        &mut cur_segs,
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                    );
                    let (healed, bridges_after) = super::global_map::heal_same_offset_bridges(
                        &cur_segs,
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                        silence_db,
                        speech_db,
                    );
                    if cur_segs.len() < before_prune || suppressed_islands > 0 || bridges_after > 0 {
                        let old_zones = std::mem::take(&mut self.diagnostics.transition_zones);
                        self.segments = healed;
                        let nb = self.segments.len().saturating_sub(1);
                        self.diagnostics.transition_zones = (0..nb)
                            .map(|idx| {
                                let a_end = self.segments[idx].master_end_s;
                                let b_start = self.segments[idx + 1].master_start_s;
                                if let Some(prev) = old_zones.iter().find(|z| {
                                    z.last_a_s.is_some_and(|la| (la - a_end).abs() < 0.05)
                                        && z.first_b_s.is_some_and(|fb| (fb - b_start).abs() < 0.05)
                                }) {
                                    *prev
                                } else {
                                    BoundaryTransitionZone {
                                        last_a_s: Some(a_end),
                                        first_b_s: Some(b_start),
                                        dual_edge_seam_s: None,
                                        seam_in_master_silence: false,
                                        seam_has_active_speech: false,
                                        seam_locked: false,
                                        independent_edges: true,
                                    }
                                }
                            })
                            .collect();
                    }
                }
            } else {
                let mut pruned: Vec<Segment> = self
                    .segments
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &s)| keep[idx].then_some(s))
                    .collect();
                if !pruned.is_empty() {
                    let suppressed_islands = suppress_unconfirmed_non_linear_symmetric_islands(
                        &mut pruned,
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                    );
                    let (healed, bridges_after) = super::global_map::heal_same_offset_bridges(
                        &pruned,
                        master,
                        donor,
                        sample_rate,
                        donor_scale_ratio,
                        silence_db,
                        speech_db,
                    );
                    if pruned.len() < before_prune || suppressed_islands > 0 || bridges_after > 0 {
                        let old_zones = std::mem::take(&mut self.diagnostics.transition_zones);
                        self.segments = healed;
                        let nb = self.segments.len().saturating_sub(1);
                        self.diagnostics.transition_zones = (0..nb)
                            .map(|idx| {
                                let a_end = self.segments[idx].master_end_s;
                                let b_start = self.segments[idx + 1].master_start_s;
                                if let Some(prev) = old_zones.iter().find(|z| {
                                    z.last_a_s.is_some_and(|la| (la - a_end).abs() < 0.05)
                                        && z.first_b_s.is_some_and(|fb| (fb - b_start).abs() < 0.05)
                                }) {
                                    *prev
                                } else {
                                    BoundaryTransitionZone {
                                        last_a_s: Some(a_end),
                                        first_b_s: Some(b_start),
                                        dual_edge_seam_s: None,
                                        seam_in_master_silence: false,
                                        seam_has_active_speech: false,
                                        seam_locked: false,
                                        independent_edges: true,
                                    }
                                }
                            })
                            .collect();
                    }
                }
            }
        }

        // Recompute reordered-scene diagnostics after non-linear refinement & consolidation.
        self.diagnostics.reordered_scenes =
            super::global_map::detect_reordered_scenes(&self.segments, donor_scale_ratio);

        // Keep valid_master_start_s / valid_master_end_s aligned with refined outer edges.
        if let Some(first) = self.segments.first() {
            self.valid_master_start_s = first.master_start_s;
        }
        if let Some(last) = self.segments.last() {
            self.valid_master_end_s = last.master_end_s;
        }
        traces
    }

    /// Resolve duplicate Donor-interval collisions and prune isolated spurious
    /// micro-islands (`< 2.5 s`) in `--reordered-scenes` mode while keeping
    /// `transition_zones`, `boundary_guards`, valid bounds, and reordered-scene
    /// diagnostics synchronized.
    pub fn deduplicate_and_prune_reordered_segments<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        donor_scale_ratio: f64,
    ) -> super::global_map::ReorderedCleanupStats {
        let (cleaned, stats) = super::global_map::deduplicate_and_prune_reordered_segments(
            &self.segments,
            master,
            donor,
            sample_rate,
            donor_scale_ratio,
            self.master_duration_s,
        );
        if stats.total_modified() > 0 {
            let old_zones = std::mem::take(&mut self.diagnostics.transition_zones);
            self.segments = cleaned;
            let nb = self.segments.len().saturating_sub(1);
            self.diagnostics.transition_zones = (0..nb)
                .map(|idx| {
                    let a_end = self.segments[idx].master_end_s;
                    let b_start = self.segments[idx + 1].master_start_s;
                    if let Some(prev) = old_zones.iter().find(|z| {
                        z.last_a_s.is_some_and(|la| (la - a_end).abs() < 0.05)
                            && z.first_b_s.is_some_and(|fb| (fb - b_start).abs() < 0.05)
                    }) {
                        *prev
                    } else {
                        BoundaryTransitionZone {
                            last_a_s: Some(a_end),
                            first_b_s: Some(b_start),
                            dual_edge_seam_s: None,
                            seam_in_master_silence: false,
                            seam_has_active_speech: false,
                            seam_locked: false,
                            independent_edges: true,
                        }
                    }
                })
                .collect();
            self.boundary_guards.clear();
            if let Some(first) = self.segments.first() {
                self.valid_master_start_s = first.master_start_s;
            }
            if let Some(last) = self.segments.last() {
                self.valid_master_end_s = last.master_end_s;
            }
            self.diagnostics.reordered_scenes =
                super::global_map::detect_reordered_scenes(&self.segments, donor_scale_ratio);
        }
        stats
    }

    /// Close unanchored (`low-conf`) gaps between adjacent segments in `--reordered-scenes`
    /// mode using a two-regime policy that preserves lip-sync precision:
    /// - **Regime 1 (`|delta_s| <= REORDERED_GAP_MERGE_MAX_DELTA_S`, `35 ms`):** merges
    ///   adjacent segments into a single continuous segment (duration-weighted offset),
    ///   capped so cumulative drift across all original sub-segments in the merged chain
    ///   never exceeds `35 ms`. Chains that would exceed `35 ms` automatically fall back
    ///   to Regime 2.
    /// - **Regime 2 (`35 ms < |delta_s| <= REORDERED_GAP_BRIDGE_MAX_DELTA_S`, `150 ms`,
    ///   or chain-drift fallback `> 35 ms`):** closes the silent gap end-to-end
    ///   (`seg_i.master_end_s == seg_{i+1}.master_start_s == boundary_s`), keeps both
    ///   `donor_offset_s` values intact, and chooses `boundary_s` from the best qualifying
    ///   Master silence inside the closed gap (with `--snap-radius-s` edge fallback),
    ///   clearing `independent_edges` so `best_master_silence_for_boundary` snaps into
    ///   Master silence (`master_silence_used = true`) instead of forcing per-dub fallback.
    /// - **`|delta_s| > 150 ms`:** untouched (preserves real cuts, extended scenes, and
    ///   reordered scenes).
    ///
    /// Every gap closure requires all four safety guards:
    /// 1. Offset continuity (`|delta_s| <= 150 ms`).
    /// 2. Full Donor coverage inside `[0.0, donor_duration_s]`.
    /// 3. Zero Donor-interval collision with any other kept segment (reordered-scene invariant).
    /// 4. Zero conflicting accepted anchors inside the gap pointing to a different offset.
    ///
    /// Finally extends uncovered outer edges (`head`: `0.0 .. first.master_start_s`; `tail`:
    /// `last.master_end_s .. master_duration_s` when `keep_tail == true`) subject to Donor
    /// coverage, non-collision, and absence of conflicting accepted anchors.
    #[allow(clippy::too_many_arguments)]
    pub fn close_reordered_continuous_gaps(
        &mut self,
        donor_duration_s: f32,
        donor_scale_ratio: f64,
        master_silences: &[crate::audio::vad::SilenceInterval],
        snap_radius_s: f32,
        accepted_anchors: &[AnchorPoint],
        min_confidence: f32,
        keep_tail: bool,
    ) -> ReorderedGapCloseStats {
        self.close_reordered_continuous_gaps_inner::<f32>(
            donor_duration_s,
            donor_scale_ratio,
            master_silences,
            snap_radius_s,
            accepted_anchors,
            min_confidence,
            keep_tail,
            None,
        )
    }

    /// Same as [`Self::close_reordered_continuous_gaps`], but uses the in-RAM anchor PCM
    /// (`master`, `donor`) to perform an evidence-backed backward walk before extending the
    /// opening edge (`segments[0].master_start_s`) toward `donor = 0.0 s`.
    ///
    /// When the Master has an exclusive opening and the Donor starts with uncorrelated audio
    /// (e.g. studio logo + silence before the first shared scene), the backward walk stops at
    /// the real correlation onset instead of blindly pulling `#00` back to `donor = 0.0 s`,
    /// letting the Master `recap` fill cover `00:00.000` cleanly up to the shared scene.
    /// When Master and Donor genuinely correlate (or share a brief opening silence) all the
    /// way to `donor = 0.0 s`, `#00` still extends fully to `donor = 0.0 s`.
    #[allow(clippy::too_many_arguments)]
    pub fn close_reordered_continuous_gaps_with_audio<S: AnchorSample>(
        &mut self,
        donor_duration_s: f32,
        donor_scale_ratio: f64,
        master_silences: &[crate::audio::vad::SilenceInterval],
        snap_radius_s: f32,
        accepted_anchors: &[AnchorPoint],
        min_confidence: f32,
        keep_tail: bool,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        silence_db: f32,
    ) -> ReorderedGapCloseStats {
        self.close_reordered_continuous_gaps_inner(
            donor_duration_s,
            donor_scale_ratio,
            master_silences,
            snap_radius_s,
            accepted_anchors,
            min_confidence,
            keep_tail,
            Some((master, donor, sample_rate, silence_db)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn close_reordered_continuous_gaps_inner<S: AnchorSample>(
        &mut self,
        donor_duration_s: f32,
        donor_scale_ratio: f64,
        master_silences: &[crate::audio::vad::SilenceInterval],
        snap_radius_s: f32,
        accepted_anchors: &[AnchorPoint],
        min_confidence: f32,
        keep_tail: bool,
        audio: Option<(&[S], &[S], u32, f32)>,
    ) -> ReorderedGapCloseStats {
        let mut stats = ReorderedGapCloseStats::default();
        if self.segments.is_empty() || !donor_duration_s.is_finite() || donor_duration_s <= 0.0 {
            return stats;
        }

        let donor_interval_covered = |d0: f32, d1: f32| -> bool {
            let lo = d0.min(d1);
            let hi = d0.max(d1);
            lo >= -REORDERED_GAP_DONOR_BOUNDS_EPS_S
                && hi <= donor_duration_s + REORDERED_GAP_DONOR_BOUNDS_EPS_S
        };

        let donor_interval_collides = |d0: f32, d1: f32, others: &[(f32, f32)]| -> bool {
            let lo = d0.min(d1);
            let hi = d0.max(d1);
            if hi - lo <= REORDERED_GAP_DONOR_COLLISION_EPS_S {
                return false;
            }
            others.iter().any(|&(od0, od1)| {
                let overlap = hi.min(od1) - lo.max(od0);
                overlap > REORDERED_GAP_DONOR_COLLISION_EPS_S
            })
        };

        let has_conflicting_anchor =
            |span_start_s: f32, span_end_s: f32, off_a: f32, off_b: f32| -> bool {
                if span_end_s <= span_start_s + REORDERED_GAP_MIN_OPEN_S {
                    return false;
                }
                accepted_anchors.iter().any(|&a| {
                    if !anchor_passes_quality(a, min_confidence) {
                        return false;
                    }
                    let t = if a.window_s > 0.0 {
                        a.master_time_s + 0.5 * a.window_s
                    } else {
                        a.master_time_s
                    };
                    if t <= span_start_s + REORDERED_GAP_MIN_OPEN_S
                        || t >= span_end_s - REORDERED_GAP_MIN_OPEN_S
                    {
                        return false;
                    }
                    (a.offset_s - off_a).abs() > REORDERED_GAP_BRIDGE_MAX_DELTA_S + 1e-6
                        && (a.offset_s - off_b).abs() > REORDERED_GAP_BRIDGE_MAX_DELTA_S + 1e-6
                })
            };

        let orig_segs = self.segments.clone();
        let orig_nb = orig_segs.len().saturating_sub(1);
        let orig_zones: Vec<BoundaryTransitionZone> =
            if self.diagnostics.transition_zones.len() == orig_nb {
                self.diagnostics.transition_zones.clone()
            } else {
                (0..orig_nb)
                    .map(|i| {
                        let a_end = orig_segs[i].master_end_s;
                        let b_start = orig_segs[i + 1].master_start_s;
                        let is_open = b_start - a_end > 0.05;
                        BoundaryTransitionZone {
                            last_a_s: Some(a_end),
                            first_b_s: Some(b_start),
                            dual_edge_seam_s: None,
                            seam_in_master_silence: false,
                            seam_has_active_speech: false,
                            seam_locked: false,
                            independent_edges: is_open,
                        }
                    })
                    .collect()
            };

        struct MergeChain {
            seg: Segment,
            orig_min_off: f64,
            orig_max_off: f64,
            weighted_off_sum: f64,
            total_weight: f64,
        }
        impl MergeChain {
            fn from_segment(seg: Segment) -> Self {
                let w = f64::from((seg.master_end_s - seg.master_start_s).max(1.0));
                let off = f64::from(seg.donor_offset_s);
                Self {
                    seg,
                    orig_min_off: off,
                    orig_max_off: off,
                    weighted_off_sum: off * w,
                    total_weight: w,
                }
            }
        }
        struct PendingBoundary {
            orig_zone: BoundaryTransitionZone,
            bridge_gap: Option<(f32, f32)>,
        }

        // Pass 1: Execute Regime 1 merges (|delta| <= 35 ms with <= 35 ms cumulative chain
        // cap) and flag Regime 2 bridge candidates so all final segment offsets are fixed
        // before Pass 2 selects Master silences.
        let mut chains: Vec<MergeChain> = Vec::with_capacity(orig_segs.len());
        let mut boundaries: Vec<PendingBoundary> = Vec::with_capacity(orig_nb);
        chains.push(MergeChain::from_segment(orig_segs[0]));

        for orig_idx in 1..orig_segs.len() {
            let next = orig_segs[orig_idx];
            let orig_zone = orig_zones[orig_idx - 1];
            let cur_seg = chains.last().unwrap().seg;
            let gap_start = cur_seg.master_end_s;
            let gap_end = next.master_start_s;
            let gap_s = gap_end - gap_start;

            if gap_s <= REORDERED_GAP_MIN_OPEN_S {
                boundaries.push(PendingBoundary {
                    orig_zone,
                    bridge_gap: None,
                });
                chains.push(MergeChain::from_segment(next));
                continue;
            }

            let delta_s = next.donor_offset_s - cur_seg.donor_offset_s;
            let abs_delta = delta_s.abs();
            if abs_delta > REORDERED_GAP_BRIDGE_MAX_DELTA_S + 1e-6 {
                boundaries.push(PendingBoundary {
                    orig_zone,
                    bridge_gap: None,
                });
                chains.push(MergeChain::from_segment(next));
                continue;
            }

            if has_conflicting_anchor(
                gap_start,
                gap_end,
                cur_seg.donor_offset_s,
                next.donor_offset_s,
            ) {
                boundaries.push(PendingBoundary {
                    orig_zone,
                    bridge_gap: None,
                });
                chains.push(MergeChain::from_segment(next));
                continue;
            }

            let mut other_donor_intervals: Vec<(f32, f32)> =
                Vec::with_capacity(chains.len().saturating_sub(1) + orig_segs.len() - orig_idx);
            for c in &chains[..chains.len() - 1] {
                other_donor_intervals.push((
                    c.seg.master_start_s + c.seg.donor_offset_s,
                    c.seg.master_end_s + c.seg.donor_offset_s,
                ));
            }
            for s in &orig_segs[orig_idx + 1..] {
                other_donor_intervals.push((
                    s.master_start_s + s.donor_offset_s,
                    s.master_end_s + s.donor_offset_s,
                ));
            }

            // Check Regime 1: |delta| <= 35 ms AND cumulative drift across every original
            // sub-segment in the chain stays <= 35 ms.
            let cur = chains.last().unwrap();
            let next_off = f64::from(next.donor_offset_s);
            let next_w = f64::from((next.master_end_s - next.master_start_s).max(1.0));
            let cand_min = cur.orig_min_off.min(next_off);
            let cand_max = cur.orig_max_off.max(next_off);
            let cand_w = cur.total_weight + next_w;
            let cand_off_f64 = (cur.weighted_off_sum + next_off * next_w) / cand_w;
            let cand_off = cand_off_f64 as f32;
            let max_subseg_dev = (cand_off_f64 - cand_min)
                .abs()
                .max((cand_max - cand_off_f64).abs());
            let chain_span = cand_max - cand_min;
            let merge_tol = f64::from(REORDERED_GAP_MERGE_MAX_DELTA_S) + 1e-6;

            if f64::from(abs_delta) <= merge_tol
                && chain_span <= merge_tol
                && max_subseg_dev <= merge_tol
            {
                let d0 = gap_start + cand_off;
                let d1 = gap_end + cand_off;
                if donor_interval_covered(d0, d1)
                    && !donor_interval_collides(d0, d1, &other_donor_intervals)
                {
                    let cur_mut = chains.last_mut().unwrap();
                    cur_mut.seg.master_end_s = next.master_end_s;
                    cur_mut.seg.donor_offset_s = cand_off;
                    cur_mut.orig_min_off = cand_min;
                    cur_mut.orig_max_off = cand_max;
                    cur_mut.weighted_off_sum += next_off * next_w;
                    cur_mut.total_weight = cand_w;
                    stats.merged_gaps += 1;
                    continue;
                }
            }

            // Eligible for Regime 2 (either 35 ms < |delta| <= 150 ms, or chain-drift > 35 ms
            // fallback). Pass 2 will re-verify final offset delta, Donor bounds, and collision.
            boundaries.push(PendingBoundary {
                orig_zone,
                bridge_gap: Some((gap_start, gap_end)),
            });
            chains.push(MergeChain::from_segment(next));
        }

        let mut segs: Vec<Segment> = chains.into_iter().map(|c| c.seg).collect();
        let mut zones: Vec<BoundaryTransitionZone> =
            boundaries.iter().map(|b| b.orig_zone).collect();

        // Pass 2: Close Regime 2 gaps end-to-end while keeping both finalized offsets
        // intact and placing the boundary inside the best Master silence within the
        // closed gap (with `--snap-radius-s` edge fallback).
        for (i, pb) in boundaries.iter().enumerate() {
            let Some((orig_gap_start, orig_gap_end)) = pb.bridge_gap else {
                continue;
            };
            let seg_a = segs[i];
            let seg_b = segs[i + 1];
            let off_a = seg_a.donor_offset_s;
            let off_b = seg_b.donor_offset_s;
            let delta_s = off_b - off_a;
            let abs_delta = delta_s.abs();
            if abs_delta > REORDERED_GAP_BRIDGE_MAX_DELTA_S + 1e-6 {
                continue;
            }
            if has_conflicting_anchor(orig_gap_start, orig_gap_end, off_a, off_b) {
                continue;
            }

            let other_donor_intervals: Vec<(f32, f32)> = segs
                .iter()
                .enumerate()
                .filter_map(|(k, s)| {
                    (k != i && k != i + 1)
                        .then_some((s.master_start_s + s.donor_offset_s, s.master_end_s + s.donor_offset_s))
                })
                .collect();

            // Check Donor coverage for both gap endpoints and valid boundary range.
            if !donor_interval_covered(orig_gap_start + off_a, orig_gap_start + off_a)
                || !donor_interval_covered(orig_gap_end + off_b, orig_gap_end + off_b)
            {
                continue;
            }
            let donor_lo = (-off_a).max(-off_b);
            let donor_hi = (donor_duration_s - off_a).min(donor_duration_s - off_b);
            if donor_lo > donor_hi + REORDERED_GAP_DONOR_BOUNDS_EPS_S {
                continue;
            }

            let half_gap = if delta_s < 0.0 { 0.5 * abs_delta } else { 0.0 };
            let boundary_valid = |b: f32| -> bool {
                if b < donor_lo - REORDERED_GAP_DONOR_BOUNDS_EPS_S
                    || b > donor_hi + REORDERED_GAP_DONOR_BOUNDS_EPS_S
                {
                    return false;
                }
                if b <= seg_a.master_start_s || b >= seg_b.master_end_s {
                    return false;
                }
                // Check newly claimed Donor spans on each side of `b`.
                if b > orig_gap_start {
                    let ld0 = orig_gap_start + off_a;
                    let ld1 = b + off_a;
                    if !donor_interval_covered(ld0, ld1)
                        || donor_interval_collides(ld0, ld1, &other_donor_intervals)
                    {
                        return false;
                    }
                }
                if b < orig_gap_end {
                    let rd0 = b + off_b;
                    let rd1 = orig_gap_end + off_b;
                    if !donor_interval_covered(rd0, rd1)
                        || donor_interval_collides(rd0, rd1, &other_donor_intervals)
                    {
                        return false;
                    }
                }
                true
            };

            let seg_a_floor = (seg_a.master_start_s + REORDERED_BRIDGE_MIN_SEG_MARGIN_S)
                .max(REORDERED_BRIDGE_OPENING_SILENCE_EPS_S + half_gap + 1e-3);
            let seg_b_ceil = (seg_b.master_end_s - REORDERED_BRIDGE_MIN_SEG_MARGIN_S)
                .min(seg_b.master_end_s - half_gap - 1e-3);
            let search_lo = (orig_gap_start - snap_radius_s.max(0.0))
                .max(seg_a_floor)
                .max(donor_lo);
            let search_hi = (orig_gap_end + snap_radius_s.max(0.0))
                .min(seg_b_ceil)
                .min(donor_hi);
            let gap_mid = 0.5 * (orig_gap_start + orig_gap_end);

            // Pick the best qualifying Master silence inside `[orig_gap_start, orig_gap_end]`
            // first, falling back to `[search_lo, search_hi]` (within `snap_radius_s` of the
            // gap edges). All chosen silences satisfy `best_master_silence_for_boundary`'s
            // eligibility criteria so `master_silence_used == true`.
            let mut best_sil: Option<(bool, f32, f32)> = None; // (inside_gap, score, center)
            if search_hi >= search_lo {
                for s in master_silences {
                    let s0 = s.start_s;
                    let s1 = s.end_s;
                    if s0 <= REORDERED_BRIDGE_OPENING_SILENCE_EPS_S {
                        continue;
                    }
                    let width = s1 - s0;
                    if width < abs_delta || width <= 0.0 {
                        continue;
                    }
                    let center = 0.5 * (s0 + s1);
                    if center < search_lo || center > search_hi {
                        continue;
                    }
                    if center - half_gap <= REORDERED_BRIDGE_OPENING_SILENCE_EPS_S
                        || center - half_gap < seg_a.master_start_s
                        || center + half_gap > seg_b.master_end_s
                    {
                        continue;
                    }
                    if !boundary_valid(center) {
                        continue;
                    }
                    let inside_gap = center >= orig_gap_start && center <= orig_gap_end;
                    let score = if inside_gap {
                        // Strongly prefer wider, clearer pauses (saturated at 2 s) and break
                        // ties toward the center of the closed gap.
                        -width.min(2.0) * 10.0 + (center - gap_mid).abs() * 0.02
                    } else {
                        let edge_dist = if center < orig_gap_start {
                            orig_gap_start - center
                        } else {
                            center - orig_gap_end
                        };
                        edge_dist * 5.0 - width.min(2.0)
                    };
                    let better = match best_sil {
                        None => true,
                        Some((best_in, best_score, _)) => {
                            (inside_gap && !best_in)
                                || (inside_gap == best_in && score < best_score)
                        }
                    };
                    if better {
                        best_sil = Some((inside_gap, score, center));
                    }
                }
            }

            let (boundary_s, in_master_silence) = if let Some((_, _, c)) = best_sil {
                (c, true)
            } else {
                let lo = orig_gap_start.max(donor_lo);
                let hi = orig_gap_end.min(donor_hi);
                if hi < lo - REORDERED_GAP_DONOR_BOUNDS_EPS_S {
                    continue;
                }
                let mid = gap_mid.clamp(lo.min(hi), lo.max(hi));
                if !boundary_valid(mid) {
                    continue;
                }
                (mid, false)
            };

            segs[i].master_end_s = boundary_s;
            segs[i + 1].master_start_s = boundary_s;
            zones[i] = BoundaryTransitionZone {
                last_a_s: None,
                first_b_s: None,
                dual_edge_seam_s: None,
                seam_in_master_silence: false,
                seam_has_active_speech: false,
                seam_locked: false,
                independent_edges: false,
            };
            stats.bridged_gaps += 1;
            if in_master_silence {
                stats.bridged_in_master_silence += 1;
            }
        }

        self.segments = segs;
        self.diagnostics.transition_zones = zones;

        // Pass 3: Extend uncovered outer edges (`head` and `tail`) when the trim is purely
        // due to missing anchors, covered by `[0.0, donor_duration_s]`, collision-free with
        // all other kept segments, and free of conflicting accepted anchors.
        // For `head`, when anchor PCM is available, walk backward by acoustic evidence so an
        // uncorrelated Donor opening (studio logo + silence) never leaks over an exclusive
        // Master opening.
        if let Some(&first) = self.segments.first() {
            let mut min_target_start = (-first.donor_offset_s).max(0.0);
            if let Some(intro_end) = self.donor_intro_end_master_s {
                min_target_start = min_target_start.max(intro_end);
            }
            if first.master_start_s > min_target_start + REORDERED_GAP_MIN_OPEN_S {
                let target_start = if let Some((master, donor, sample_rate, silence_db)) = audio {
                    refine_reordered_head_start_with_audio(
                        master,
                        donor,
                        sample_rate,
                        first,
                        min_target_start,
                        donor_scale_ratio,
                        silence_db,
                        master_silences,
                    )
                } else {
                    min_target_start
                };
                if first.master_start_s > target_start + REORDERED_GAP_MIN_OPEN_S {
                    let d0 = target_start + first.donor_offset_s;
                    let d1 = first.master_start_s + first.donor_offset_s;
                    let others: Vec<(f32, f32)> = self.segments[1..]
                        .iter()
                        .map(|s| {
                            (
                                s.master_start_s + s.donor_offset_s,
                                s.master_end_s + s.donor_offset_s,
                            )
                        })
                        .collect();
                    if donor_interval_covered(d0, d1)
                        && !donor_interval_collides(d0, d1, &others)
                        && !has_conflicting_anchor(
                            target_start,
                            first.master_start_s,
                            first.donor_offset_s,
                            first.donor_offset_s,
                        )
                    {
                        self.segments[0].master_start_s = target_start;
                        stats.extended_head = true;
                    }
                }
            }
        }

        if keep_tail {
            if let Some(&last) = self.segments.last() {
                let last_idx = self.segments.len() - 1;
                let target_end = (donor_duration_s - last.donor_offset_s).min(self.master_duration_s);
                if target_end > last.master_end_s + REORDERED_GAP_MIN_OPEN_S {
                    let d0 = last.master_end_s + last.donor_offset_s;
                    let d1 = target_end + last.donor_offset_s;
                    let others: Vec<(f32, f32)> = self.segments[..last_idx]
                        .iter()
                        .map(|s| {
                            (
                                s.master_start_s + s.donor_offset_s,
                                s.master_end_s + s.donor_offset_s,
                            )
                        })
                        .collect();
                    if donor_interval_covered(d0, d1)
                        && !donor_interval_collides(d0, d1, &others)
                        && !has_conflicting_anchor(
                            last.master_end_s,
                            target_end,
                            last.donor_offset_s,
                            last.donor_offset_s,
                        )
                    {
                        self.segments[last_idx].master_end_s = target_end;
                        stats.extended_tail = true;
                    }
                }
            }
        }

        if stats.merged_gaps > 0 || stats.bridged_gaps > 0 {
            self.boundary_guards.clear();
        }
        if let Some(first) = self.segments.first() {
            self.valid_master_start_s = first.master_start_s;
        }
        if let Some(last) = self.segments.last() {
            self.valid_master_end_s = last.master_end_s;
        }
        self.diagnostics.reordered_scenes =
            super::global_map::detect_reordered_scenes(&self.segments, donor_scale_ratio);

        stats
    }

    /// Audit and collapse spurious opening "staircase" micro-segments before the
    /// dominant stable episode segment `S_main`, directly against the in-RAM 16 kHz
    /// anchor PCM (`O(1)` extra RAM, `< 2 ms` CPU).
    ///
    /// Handles both exclusive-recap topologies without breaking shared cold opens:
    /// - **Case 1 (100% exclusive recap at start of Master or Donor):** Every
    ///   preceding micro-segment fails PCM waveform/envelope/PHAT verification ->
    ///   collapse the entire opening staircase into `S_main` starting at `0.0 s`
    ///   (1 segment, 0 false splices) and align `valid_master_start_s` to the
    ///   exact donor onset `(-off_main).max(0.0)`.
    /// - **Case 2 (Real shared cold-open/vinheta followed by an exclusive recap):**
    ///   The real cold-open `S_0` passes PCM verification while intermediate noise
    ///   steps inside the recap fail -> keep `S_0` intact, drop only the spurious
    ///   intermediate steps, and place 1 clean transition boundary between `S_0`
    ///   and `S_main`.
    ///
    /// Returns the number of collapsed spurious segments (`0` when unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn collapse_spurious_lead_in_staircase<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        anchors: &[AnchorPoint],
        frame_rate: f32,
        default_window_s: f32,
        min_confidence: f32,
        donor_scale_ratio: f64,
    ) -> usize {
        if self.segments.is_empty() || master.is_empty() || donor.len() < 2 || sample_rate == 0 {
            return 0;
        }

        // Single-segment negative lead-in alignment: if the first kept anchor
        // started slightly after `t_onset = -off_0` (e.g. a 10 s window couldn't
        // start before `t_onset` because donor < 0), align `valid_master_start_s`
        // to `t_onset` so the start of `donor[0..]` is never muted.
        if self.segments.len() == 1 {
            let off0 = self.segments[0].donor_offset_s;
            if off0 < -0.5 {
                let t_onset = (-off0).min(self.master_duration_s);
                if self.valid_master_start_s > t_onset
                    && self.valid_master_start_s - t_onset <= default_window_s + 2.0
                {
                    self.valid_master_start_s = t_onset;
                }
            }
            return 0;
        }

        // Locate the longest segment in the map (strongest candidate for the global
        // dominant episode plateau).
        let longest_idx = self
            .segments
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                (a.master_end_s - a.master_start_s)
                    .total_cmp(&(b.master_end_s - b.master_start_s))
            })
            .map(|(i, _)| i)
            .unwrap_or(0);

        // Fast-exit guard (< 0.2 ms): if segment 0 has substantial donor-overlapping
        // duration (>= 25 s), is genuinely confirmed on the PCM, AND does NOT collide
        // with donor audio belonging to a later dominant episode segment, return
        // immediately with zero work.
        let seg0 = self.segments[0];
        let (seg0_ov_start, seg0_ov_end) = segment_donor_overlap_bounds(
            seg0,
            master.len(),
            donor.len(),
            sample_rate,
            donor_scale_ratio,
        );
        let seg0_dur = (seg0_ov_end - seg0_ov_start).max(0.0);
        let seg0_collides_with_longest = if longest_idx > 0 {
            let seg_long = self.segments[longest_idx];
            let anchor_tol = (1.0 / frame_rate).max(0.25);
            let t_entry_master = anchors
                .iter()
                .filter(|a| {
                    a.confidence >= min_confidence
                        && (a.offset_s - seg_long.donor_offset_s).abs() <= anchor_tol
                })
                .map(|a| a.master_time_s)
                .fold(f32::INFINITY, f32::min);
            let t_entry_master = if t_entry_master.is_finite() {
                t_entry_master
            } else {
                seg_long.master_start_s
            };
            let t_entry_donor = (t_entry_master + seg_long.donor_offset_s).max(0.0);
            let long_d_hi = (seg_long.master_end_s + seg_long.donor_offset_s).max(t_entry_donor);
            let s0_anchor_d_lo = anchors
                .iter()
                .filter(|a| {
                    a.confidence >= min_confidence
                        && a.master_time_s <= seg0.master_end_s
                        && (a.offset_s - seg0.donor_offset_s).abs() <= anchor_tol
                })
                .map(|a| a.master_time_s + seg0.donor_offset_s)
                .fold(f32::INFINITY, f32::min);
            let s0_d_lo = if s0_anchor_d_lo.is_finite() {
                s0_anchor_d_lo
            } else {
                seg0.master_start_s + seg0.donor_offset_s
            };
            let s0_d_hi = seg0.master_end_s + seg0.donor_offset_s;
            s0_d_hi <= 0.5 || (s0_d_lo >= t_entry_donor - 0.5 && s0_d_lo < long_d_hi)
        } else {
            false
        };

        let check_main = |seg: Segment| -> Option<SegmentPcmAudit> {
            let audit = audit_segment_pcm(master, donor, sample_rate, seg, donor_scale_ratio);
            if audit.passes_fast_pcm()
                || audit.passes_envelope_pcm()
                || local_phat_confirm_segment(master, donor, sample_rate, seg, donor_scale_ratio)
                    .0
                    >= LEADIN_PHAT_MIN_CONF
            {
                Some(audit)
            } else {
                None
            }
        };

        if seg0_dur >= LEADIN_FAST_EXIT_SEG0_DUR_S && !seg0_collides_with_longest {
            let audit0 = audit_segment_pcm(master, donor, sample_rate, seg0, donor_scale_ratio);
            if audit0.passes_fast_pcm() {
                return 0;
            }
            if longest_idx == 0 {
                // Keep the fast-exit criterion for a dominant `seg0` symmetric with
                // `check_main` when `seg0` is separated from `seg1` by a genuine edit
                // (> 0.25 s, wider than the envelope/PHAT ambiguity tolerance), so
                // phase-dispersed valid Act-1 audio is never demoted into a staircase
                // candidate, while tiny residual-drift micro-steps (<= 0.25 s) still
                // pass through the full lead-in collision check.
                let seg1_distinct = self
                    .segments
                    .get(1)
                    .map_or(true, |s1| (seg0.donor_offset_s - s1.donor_offset_s).abs() > 0.25);
                if seg1_distinct
                    && (audit0.passes_envelope_pcm()
                        || local_phat_confirm_segment(
                            master,
                            donor,
                            sample_rate,
                            seg0,
                            donor_scale_ratio,
                        )
                        .0
                            >= LEADIN_PHAT_MIN_CONF)
                {
                    return 0;
                }
            }
        }

        // Locate the dominant PCM-verified episode segment `S_main` (`idx >= 1`).
        // Prefer `longest_idx` first (the global dominant episode plateau) if it is
        // PCM-verified so a spurious intermediate pre-episode match cannot shadow the
        // true episode body; otherwise fall back to the first verified substantial segment.
        let mut main_choice: Option<(usize, SegmentPcmAudit)> = None;
        if longest_idx >= 1 {
            if let Some(audit) = check_main(self.segments[longest_idx]) {
                main_choice = Some((longest_idx, audit));
            }
        }
        if main_choice.is_none() {
            for (i, &seg) in self.segments.iter().enumerate().skip(1) {
                let dur = seg.master_end_s - seg.master_start_s;
                if dur < LEADIN_MAIN_MIN_DUR_S && i != longest_idx {
                    continue;
                }
                if let Some(audit) = check_main(seg) {
                    main_choice = Some((i, audit));
                    break;
                }
            }
        }

        let Some((main_idx, main_audit)) = main_choice else {
            return 0;
        };
        let seg_main = self.segments[main_idx];
        let tol = (1.0 / frame_rate).max(0.05);

        // Audit every candidate segment strictly before `S_main`, preserving real
        // monotonic cold opens (`0 <= donor_t < T_entry_donor`) while discarding false
        // recap matches that reuse episode-body audio (`donor_t >= T_entry_donor`) or
        // have erratic/uncorrelated offsets.
        let mut kept_pre: Vec<Segment> = Vec::new();
        let mut dropped_ranges: Vec<(f32, f32)> = Vec::new();
        let mut prev_kept_donor_end: Option<f32> = None;
        for &cand in &self.segments[..main_idx] {
            let audit = audit_segment_pcm(master, donor, sample_rate, cand, donor_scale_ratio);
            let confirmed = is_leadin_candidate_confirmed(
                cand,
                &audit,
                seg_main,
                &main_audit,
                prev_kept_donor_end,
                master,
                donor,
                sample_rate,
                anchors,
                default_window_s,
                min_confidence,
                tol,
                donor_scale_ratio,
            );
            if confirmed {
                let cand_d_end = cand.master_end_s + cand.donor_offset_s;
                prev_kept_donor_end = Some(
                    prev_kept_donor_end.map_or(cand_d_end, |p| p.max(cand_d_end)),
                );
                kept_pre.push(cand);
            } else {
                dropped_ranges.push((cand.master_start_s, cand.master_end_s));
            }
        }

        let collapsed = main_idx - kept_pre.len();
        if collapsed == 0 {
            return 0;
        }
        self.diagnostics
            .collapsed_lead_in_ranges
            .extend(dropped_ranges);
        if kept_pre.is_empty() {
            self.diagnostics
                .collapsed_lead_in_ranges
                .push((0.0, seg_main.master_start_s));
        }

        if kept_pre.is_empty() {
            // Case 1: Pure exclusive lead-in / recap before `S_main`.
            // Collapse entire opening staircase into `S_main` starting at master 0.0 s.
            let mut new_segs = Vec::with_capacity(self.segments.len() - main_idx);
            new_segs.push(Segment {
                master_start_s: 0.0,
                master_end_s: seg_main.master_end_s,
                donor_offset_s: seg_main.donor_offset_s,
            });
            new_segs.extend_from_slice(&self.segments[main_idx + 1..]);
            self.segments = new_segs;
            self.valid_master_start_s = (-seg_main.donor_offset_s)
                .max(0.0)
                .min(self.master_duration_s);
            tracing::info!(
                collapsed_segments = collapsed,
                main_offset_s = format!("{:+.3}", seg_main.donor_offset_s),
                valid_start_s = format!("{:.3}", self.valid_master_start_s),
                remaining_segments = self.segments.len(),
                "collapsed spurious lead-in staircase into dominant segment"
            );
        } else {
            // Case 2: Confirmed cold-open/vinheta before exclusive recap.
            // Merge any adjacent kept pre-segments with matching offsets, drop only
            // the spurious staircase steps, and place clean PCM boundaries.
            let mut merged_pre: Vec<Segment> = Vec::with_capacity(kept_pre.len());
            for seg in kept_pre {
                if let Some(last) = merged_pre.last_mut() {
                    if (last.donor_offset_s - seg.donor_offset_s).abs() <= tol {
                        last.master_end_s = seg.master_end_s;
                        continue;
                    }
                }
                merged_pre.push(seg);
            }
            merged_pre[0].master_start_s = 0.0;

            let mut chain: Vec<Segment> = Vec::with_capacity(merged_pre.len() + 1);
            chain.extend(merged_pre);
            chain.push(seg_main);

            for i in 0..chain.len() - 1 {
                let prev = chain[i];
                let next = chain[i + 1];
                // Directly adjacent confirmed acts already share a clean boundary
                // (e.g. commercial-break step between preserved acts before `S_main`);
                // only search across gaps where spurious recap steps were dropped.
                if (next.master_start_s - prev.master_end_s).abs() <= 0.05 {
                    continue;
                }
                let boundary = find_clean_gap_boundary(
                    master,
                    donor,
                    sample_rate,
                    prev,
                    next,
                    donor_scale_ratio,
                );
                chain[i].master_end_s = boundary;
                chain[i + 1].master_start_s = boundary;
            }

            let mut new_segs =
                Vec::with_capacity(chain.len() + self.segments.len().saturating_sub(main_idx + 1));
            new_segs.extend(chain);
            new_segs.extend_from_slice(&self.segments[main_idx + 1..]);
            self.segments = new_segs;

            let first_onset = (-self.segments[0].donor_offset_s)
                .max(0.0)
                .min(self.master_duration_s);
            if self.valid_master_start_s < first_onset {
                self.valid_master_start_s = first_onset;
            }
            tracing::info!(
                collapsed_segments = collapsed,
                preserved_cold_open_s = format!("{:.2}", self.segments[0].master_end_s),
                cold_open_offset_s = format!("{:+.3}", self.segments[0].donor_offset_s),
                main_offset_s = format!("{:+.3}", seg_main.donor_offset_s),
                remaining_segments = self.segments.len(),
                "collapsed spurious intermediate recap steps while preserving shared cold-open"
            );
        }

        self.boundary_guards.clear();
        self.update_boundary_guards(anchors, frame_rate, default_window_s, min_confidence);
        collapsed
    }

    /// Positive-evidence audit for Rule 2 (donor initial intro/bumper border,
    /// `0 <= donor_t < T_entry_donor`, strictly capped at the first `30.0 s` of the donor).
    ///
    /// Extends opening Master-audio fill beyond `donor_t = 0` (`t_donor0 = max(0, -offset_dom)`)
    /// up to `T_entry_master` ONLY when ALL of the following hold:
    /// 1. The master carries active speech/energy (`>= speech_db`) across the sub-interval
    ///    `[t_donor0 .. T_entry_master)` (`>= 1.0 s` and `>= 25%` of the sub-interval);
    /// 2. Correlation at `offset_dom` remains clearly below the valid match floor throughout
    ///    `[t_donor0 .. T_entry_master)`;
    /// 3. Correlation steps up abruptly to a strong valid match at `T_entry_master`.
    ///
    /// Whenever uncertain (e.g. silent/musical intro on both tracks, or valid correlation
    /// already present at `donor_t = 0`), leaves `donor_intro_end_master_s = None` so
    /// dubbing plays untouched from `donor_time = 0`.
    pub fn detect_incompatible_donor_intro<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        speech_db: f32,
        donor_scale_ratio: f64,
    ) -> Option<f32> {
        let res = self.detect_incompatible_donor_intro_inner(
            master,
            donor,
            sample_rate,
            speech_db,
            donor_scale_ratio,
        );
        if res.is_none() {
            // Priority-to-dubbing rule: when no positive incompatibility evidence
            // proves an incompatible donor opening intro/bumper, preserve the dub
            // cleanly starting from physical `donor_time = 0` (`t_donor0 = max(0, -offset)`).
            if let Some(seg0) = self.segments.first() {
                if seg0.master_start_s <= 0.05 {
                    let t_donor0 = (-seg0.donor_offset_s).max(0.0).min(self.master_duration_s);
                    if self.valid_master_start_s > t_donor0 {
                        self.valid_master_start_s = t_donor0;
                    }
                }
            }
        }
        res
    }

    fn detect_incompatible_donor_intro_inner<S: AnchorSample>(
        &mut self,
        master: &[S],
        donor: &[S],
        sample_rate: u32,
        speech_db: f32,
        donor_scale_ratio: f64,
    ) -> Option<f32> {
        self.donor_intro_end_master_s = None;
        if self.segments.is_empty() || master.is_empty() || donor.len() < 2 || sample_rate == 0 {
            return None;
        }
        let seg0 = self.segments[0];
        if seg0.master_start_s > 0.05 {
            return None;
        }
        let sr = sample_rate as f32;
        let master_dur_s = master.len() as f32 / sr;
        let offset_dom = seg0.donor_offset_s;
        let t_donor0 = (-offset_dom).max(0.0);
        let seg0_end = seg0.master_end_s.min(master_dur_s);

        // Strictly limited to the first 30.0 s of the donor, leaving >= 8 s of episode
        // body afterwards to verify an abrupt correlation step-up.
        let max_intro_s = DONOR_INTRO_MAX_SCAN_S.min((seg0_end - t_donor0 - 8.0).max(0.0));
        if max_intro_s < 1.5 {
            return None;
        }

        // Step A: Phase-invariant 2.0 s local GCC-PHAT scan at 1.0 s step over
        // `[t_donor0 .. t_donor0 + max_intro_s + 12.0 s]`.
        let probe_win_s = 2.0_f32;
        let win_samps = (probe_win_s * sr).round() as usize;
        if win_samps < 64 || master.len() < win_samps || donor.len() < win_samps {
            return None;
        }
        let probe_margin_samps = (LOCAL_PHAT_PROBE_MARGIN_S * sr).round() as usize;
        let donor_probe_len = win_samps + 2 * probe_margin_samps;
        let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
        let lag_tol_s = 0.045_f32;

        let engine = PhatEngine::new(win_samps, donor_probe_len, sample_rate);
        let mut time_buf = vec![0.0_f32; engine.fft_len()];
        let mut master_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
        let mut donor_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
        let mut scratch = vec![Complex::new(0.0_f32, 0.0); engine.scratch_len()];
        let mut scaled_buf: Vec<f32> = Vec::new();

        let scan_total_s = (max_intro_s + 12.0).min((seg0_end - t_donor0 - probe_win_s).max(0.0));
        let n_steps = (scan_total_s.floor() as usize) + 1;
        let max_intro_idx = (max_intro_s.floor() as usize).min(n_steps.saturating_sub(4));
        if max_intro_idx < 1 || n_steps < 6 {
            return None;
        }

        let mut phat_scores = Vec::with_capacity(n_steps);
        for k in 0..n_steps {
            let t_m = t_donor0 + k as f32;
            let m_start = (t_m * sr).round() as usize;
            if m_start + win_samps > master.len() {
                break;
            }
            let m_slice = &master[m_start..m_start + win_samps];
            engine.prepare_master_spectrum(m_slice, &mut time_buf, &mut master_spec, &mut scratch);
            let sc = score_probe_offset(
                &engine,
                win_samps,
                &master_spec,
                donor,
                m_start,
                offset_dom,
                probe_margin_samps,
                donor_probe_len,
                lag_tol_s,
                sr,
                is_scaled,
                donor_scale_ratio,
                &mut scaled_buf,
                &mut time_buf,
                &mut donor_spec,
                &mut scratch,
            );
            phat_scores.push(sc);
        }
        if phat_scores.len() < 6 {
            return None;
        }

        // If the donor already matches right at t = 0, preserve dubbing untouched.
        if phat_scores[0] >= DONOR_INTRO_PHAT_VALID {
            return None;
        }

        // Locate the earliest entry step `k_entry` in `[1 ..= max_intro_idx]` where
        // correlation rises abruptly and stays strongly matched while all earlier
        // probes `[0 .. k_entry)` stay below the valid match threshold.
        let mut k_entry_opt: Option<usize> = None;
        let max_k = max_intro_idx.min(phat_scores.len().saturating_sub(4));
        for k in 1..=max_k {
            if phat_scores[k] < DONOR_INTRO_PHAT_VALID {
                continue;
            }
            let post_hi = (k + 6).min(phat_scores.len());
            let post_slice = &phat_scores[k..post_hi];
            let post_strong = post_slice
                .iter()
                .filter(|&&s| s >= DONOR_INTRO_PHAT_VALID)
                .count();
            let mut post_vals: Vec<f64> = post_slice.iter().map(|&s| f64::from(s)).collect();
            let post_med = median_f64(&mut post_vals).unwrap_or(0.0);
            if post_strong < 3 || post_med < f64::from(DONOR_INTRO_POST_MED_MIN) {
                continue;
            }

            let pre_slice = &phat_scores[..k];
            let pre_has_valid = pre_slice.iter().any(|&s| s >= DONOR_INTRO_PHAT_VALID);
            if pre_has_valid {
                // Valid correlation existed earlier — do NOT overwrite dubbing.
                return None;
            }
            let mut pre_vals: Vec<f64> = pre_slice.iter().map(|&s| f64::from(s)).collect();
            let pre_med = median_f64(&mut pre_vals).unwrap_or(0.0);
            if pre_med < f64::from(DONOR_INTRO_PRE_MED_MAX)
                && post_med >= pre_med + f64::from(DONOR_INTRO_STEP_MIN_DELTA)
            {
                k_entry_opt = Some(k);
                break;
            }
        }
        let k_entry = k_entry_opt?;

        // Step B: Fine boundary refinement inside `[t_donor0 + max(0, k_entry - 1.5) .. t_donor0 + k_entry + 2.5]`
        // using 1.0 s local PHAT at 0.15 s hop (phase-invariant across AAC/EAC3/AC3/Opus).
        let coarse_entry_s = t_donor0 + k_entry as f32;
        let fine_lo_s = (coarse_entry_s - 1.5).max(t_donor0);
        let fine_hi_s = (coarse_entry_s + 2.5)
            .min(t_donor0 + DONOR_INTRO_MAX_SCAN_S)
            .min(seg0_end - 1.0);
        let mut refined_entry_s = coarse_entry_s;

        let fine_win_s = 1.0_f32;
        let fine_win_samps = (fine_win_s * sr).round() as usize;
        if fine_win_samps >= 64 && fine_hi_s > fine_lo_s + 0.3 {
            let fine_donor_len = fine_win_samps + 2 * probe_margin_samps;
            let fine_engine = PhatEngine::new(fine_win_samps, fine_donor_len, sample_rate);
            let mut f_time = vec![0.0_f32; fine_engine.fft_len()];
            let mut f_mspec = vec![Complex::new(0.0_f32, 0.0); fine_engine.spectrum_len()];
            let mut f_dspec = vec![Complex::new(0.0_f32, 0.0); fine_engine.spectrum_len()];
            let mut f_scratch = vec![Complex::new(0.0_f32, 0.0); fine_engine.scratch_len()];
            let mut f_scaled: Vec<f32> = Vec::new();

            let mut fine_pts: Vec<(f32, f32)> = Vec::new();
            let mut t = fine_lo_s;
            while t <= fine_hi_s {
                let m_start = (t * sr).round() as usize;
                if m_start + fine_win_samps > master.len() {
                    break;
                }
                fine_engine.prepare_master_spectrum(
                    &master[m_start..m_start + fine_win_samps],
                    &mut f_time,
                    &mut f_mspec,
                    &mut f_scratch,
                );
                let sc = score_probe_offset(
                    &fine_engine,
                    fine_win_samps,
                    &f_mspec,
                    donor,
                    m_start,
                    offset_dom,
                    probe_margin_samps,
                    fine_donor_len,
                    lag_tol_s,
                    sr,
                    is_scaled,
                    donor_scale_ratio,
                    &mut f_scaled,
                    &mut f_time,
                    &mut f_dspec,
                    &mut f_scratch,
                );
                fine_pts.push((t, sc));
                t += 0.15;
            }
            // Pick earliest `t` where 2 consecutive 1.0 s probes clear `DONOR_INTRO_FINE_PHAT_VALID`
            // (a 1.0 s window starting at `t` spans `[t .. t + 1.0]`, so the match begins near `t`).
            if let Some(pos) = fine_pts
                .windows(2)
                .position(|w| w[0].1 >= DONOR_INTRO_FINE_PHAT_VALID && w[1].1 >= DONOR_INTRO_FINE_PHAT_VALID)
            {
                refined_entry_s = fine_pts[pos].0;
            } else if let Some(&(t_hit, _)) = fine_pts
                .iter()
                .find(|&&(_, sc)| sc >= DONOR_INTRO_FINE_PHAT_VALID)
            {
                refined_entry_s = t_hit;
            }
        }

        // Clamp strictly to donor's initial 30.0 s and enforce minimum total unmapped
        // duration >= 2.0 s.
        refined_entry_s = refined_entry_s.clamp(t_donor0 + 0.5, t_donor0 + DONOR_INTRO_MAX_SCAN_S);
        let intro_dur_s = refined_entry_s - t_donor0;
        if intro_dur_s < 0.5 || refined_entry_s < 2.0 {
            return None;
        }

        // Step C: Positive speech/energy gate on `[t_donor0 .. refined_entry_s)` in 0.25 s blocks.
        // Require master to carry active speech/energy (`>= speech_db`) across at least
        // `max(1.0 s, 25% of intro_dur_s)`. Also trim `refined_entry_s` back into any
        // trailing quiet pause right before Scene 1 so the first dubbed syllable is never clipped.
        let blk_s = 0.25_f32;
        let blk_samps = (blk_s * sr).round().max(1.0) as usize;
        let speech_msq = 10.0_f64.powf(f64::from(speech_db) / 10.0);
        let quiet_msq = 10.0_f64.powf((f64::from(speech_db) - 8.0) / 10.0);
        let lo_samp = (t_donor0 * sr).round() as usize;
        let hi_samp = ((refined_entry_s * sr).round() as usize).min(master.len());
        let nb = hi_samp.saturating_sub(lo_samp) / blk_samps;
        if nb < 2 {
            return None;
        }
        let mut active_blocks = 0usize;
        let mut last_active_block: Option<usize> = None;
        for b in 0..nb {
            let s0 = lo_samp + b * blk_samps;
            let mut sum_sq = 0.0_f64;
            for &x in &master[s0..s0 + blk_samps] {
                let xf = f64::from(x.to_f32());
                sum_sq += xf * xf;
            }
            let msq = sum_sq / blk_samps as f64;
            if msq >= speech_msq {
                active_blocks += 1;
                last_active_block = Some(b);
            } else if msq >= quiet_msq && last_active_block.is_some() {
                // Keep soft speech decay tails inside the recap.
                last_active_block = Some(b);
            }
        }
        let active_s = active_blocks as f32 * blk_s;
        let min_active_s = 1.0_f32.max(intro_dur_s * 0.25).min(intro_dur_s);
        if active_s < min_active_s {
            return None;
        }

        // If there is a brief quiet pause (`0.25..2.0 s`) between the end of master recap
        // speech and `refined_entry_s`, place the switch inside the midpoint of that pause.
        if let Some(last_b) = last_active_block {
            let last_active_end_s = t_donor0 + (last_b + 1) as f32 * blk_s;
            let pause_s = refined_entry_s - last_active_end_s;
            if pause_s >= 0.25 && pause_s <= 2.5 {
                refined_entry_s = (last_active_end_s + 0.5 * pause_s).max(t_donor0 + 0.5);
            }
        }

        if refined_entry_s < 2.0 {
            return None;
        }

        let pre_med = {
            let mut v: Vec<f64> = phat_scores[..k_entry].iter().map(|&s| f64::from(s)).collect();
            median_f64(&mut v).unwrap_or(0.0)
        };
        let post_med = {
            let hi = (k_entry + 6).min(phat_scores.len());
            let mut v: Vec<f64> = phat_scores[k_entry..hi].iter().map(|&s| f64::from(s)).collect();
            median_f64(&mut v).unwrap_or(0.0)
        };

        self.donor_intro_end_master_s = Some(refined_entry_s);
        if self.valid_master_start_s < refined_entry_s {
            self.valid_master_start_s = refined_entry_s;
        }
        tracing::info!(
            t_donor0_s = format!("{:.3}", t_donor0),
            t_entry_master_s = format!("{:.3}", refined_entry_s),
            t_entry_donor_s = format!("{:.3}", refined_entry_s - t_donor0),
            pre_phat_med = format!("{:.2}", pre_med),
            post_phat_med = format!("{:.2}", post_med),
            active_master_s = format!("{:.2}", active_s),
            "detected incompatible donor opening intro/bumper — extending master fill to episode entry"
        );
        Some(refined_entry_s)
    }

    pub fn dump_json(&self, path: &Path) -> Result<()> {
        let f = std::fs::File::create(path)?;
        serde_json::to_writer_pretty(f, self)?;
        Ok(())
    }
}

/// Minimum and maximum linear drift slope `|d(offset) / d(master_time)|` accepted
/// by post-correlation automatic drift correction.
///
/// - `0.00025` (0.025% ≈ 0.9 s/hour) catches subtle clock/FPS drifts (including
///   23.976 <-> 24.000 at ~0.1%) while ignoring quantization noise and minor jitter.
/// - `0.05` (5%) covers PAL/NTSC 23.976 <-> 25.000 (~4.27%).
pub const LINEAR_DRIFT_MIN_SLOPE: f64 = 0.00025;
pub const LINEAR_DRIFT_MAX_SLOPE: f64 = 0.05;

/// Boundary (`1.5%`) separating fine/medium linear drift (23.976 <-> 24.000 and
/// analog clock drift) from coarse PAL/NTSC speed mismatches (25 <-> 24 / 23.976,
/// ~4.17–4.27%), where 30 s sliding windows experience `~1.28 s` intra-window smear
/// and require an uncensored, mode-seeded coarse-ramp estimator.
pub const COARSE_DRIFT_MIN_SLOPE: f64 = 0.015;
const COARSE_DRIFT_MAX_SLOPE: f64 = LINEAR_DRIFT_MAX_SLOPE;

pub(crate) const MIN_VALID_ANCHORS_FOR_DRIFT: usize = 6;
const MIN_RUN_ANCHORS_FOR_DRIFT: usize = 3;
const MIN_DRIFT_SPAN_S: f64 = 120.0;
const MIN_CUMULATIVE_DRIFT_S: f64 = 0.10;
const MAX_LINEAR_RESIDUAL_MAD_S: f64 = 0.10;
const MIN_RESIDUAL_IMPROVEMENT_FACTOR: f64 = 0.55;
const MIN_RESIDUAL_MAD_REDUCTION_S: f64 = 0.025;
const MIN_SLOPE_SIGN_AGREEMENT: f64 = 0.70;
const MAX_RUN_POINTS_FOR_PAIRS: usize = 300;
const LOCAL_PAIR_MAX_DT_S: f64 = 600.0;
const LOCAL_PAIR_MAX_DOFF_S: f64 = 3.0;
const LOCAL_PAIR_MAX_SLOPE: f64 = 0.06;

const COARSE_MIN_INLIERS: usize = 10;
const COARSE_MIN_INLIER_PCT: usize = 35;
const COARSE_MIN_SPAN_S: f64 = 300.0;
const COARSE_INLIER_BAND_S: f64 = 1.35;
const COARSE_MAX_LINEAR_MAD_S: f64 = 0.65;
const COARSE_MAX_MAD_RATIO: f64 = 0.20;
const COARSE_MIN_MAD_REDUCTION_S: f64 = 2.0;
const COARSE_MIN_SIGN_AGREEMENT: f64 = 0.90;
const COARSE_MAX_FLAT_PLATEAU_PCT: usize = 40;
/// Relative snap tolerance (`±400 ppm`) for coarse PAL/NTSC ramps (`|slope| >= 1.5%`),
/// where 30 s window smear (~1.28 s) induces ~100–300 ppm raw slope jitter while
/// adjacent standard PAL/NTSC ratios (`24/25`, `23.976/25`, `24/24.975`) stay
/// `1000 ppm` apart.
const COARSE_RATIONAL_SNAP_TOL_REL: f64 = 0.000_400;

/// Relative tolerance (`±50 ppm`) for snapping an estimated speed ratio to an
/// exact cinema/broadcast rational (23.976 / 24 / 24.975 / 25 / 29.97 / 30).
pub const RATIONAL_SNAP_TOL_REL: f64 = 0.000_050;

/// Complete algebraic group `{1, 25/24, 24/25} × {1, 1000/1001, 1001/1000}` of
/// exact cinema/broadcast absolute final FPS ratios (`donor_fps / master_fps`,
/// also covering `29.97 / 30 = 1000/1001` and `30 / 29.97 = 1001/1000`).
pub const STANDARD_FINAL_FPS_RATIOS: [(&str, f64); 9] = [
    ("1:1", 1.0),
    ("1000/1001 (23.976/24)", 1000.0 / 1001.0),
    ("1001/1000 (24/23.976)", 1001.0 / 1000.0),
    ("25/24", 25.0 / 24.0),
    ("24/25", 24.0 / 25.0),
    ("25025/24000 (25/23.976)", 25_025.0 / 24_000.0),
    ("24000/25025 (23.976/25)", 24_000.0 / 25_025.0),
    ("25000/24024 (24.975/24)", 25_000.0 / 24_024.0),
    ("24024/25000 (24/24.975)", 24_024.0 / 25_000.0),
];

/// Exact non-identity residual factors on top of an arbitrary `initial_ratio`.
pub const STANDARD_RESIDUAL_FPS_RATIOS: [(&str, f64); 8] = [
    ("1000/1001", 1000.0 / 1001.0),
    ("1001/1000", 1001.0 / 1000.0),
    ("25/24", 25.0 / 24.0),
    ("24/25", 24.0 / 25.0),
    ("25025/24000", 25_025.0 / 24_000.0),
    ("24000/25025", 24_000.0 / 25_025.0),
    ("25000/24024", 25_000.0 / 24_024.0),
    ("24024/25000", 24_024.0 / 25_000.0),
];

/// Result of post-correlation robust linear drift estimation (Theil-Sen).
#[derive(Debug, Clone, Copy)]
pub struct LinearDriftEstimate {
    /// Estimated slope `d(donor_offset) / d(master_time)`.
    pub slope: f64,
    /// Stretch/resample ratio to apply to donor WAVs: `ratio = 1.0 / (1.0 + slope)`.
    /// Matches the pipeline convention `target_duration = input_duration * ratio`.
    pub ratio: f64,
    /// Number of valid anchors across continuous runs used in the estimate.
    pub anchors_used: usize,
    /// Number of continuous (jump-free) runs contributing to the estimate.
    pub runs_used: usize,
    /// Cumulative master-time span (seconds) across continuous runs.
    pub span_s: f64,
    /// Median absolute residual (seconds) under a per-run constant-offset model.
    pub residual_const_s: f64,
    /// Median absolute residual (seconds) under the linear-drift model.
    pub residual_linear_s: f64,
}

/// Rational-snapped (or continuous) drift correction composed with `initial_ratio`.
#[derive(Debug, Clone, Copy)]
pub struct SnappedDriftEstimate {
    /// Raw robust linear drift estimate measured on current anchors.
    pub raw: LinearDriftEstimate,
    /// Residual factor to apply to current donor anchors (`final_ratio / initial_ratio`).
    pub residual_factor: f64,
    /// Final absolute ratio `donor_fps / master_fps` to apply in `[6-7/7]`.
    pub final_ratio: f64,
    /// Matched rational label if snapped within `±50 ppm` without worsening MAD;
    /// `None` when using the continuous clock-drift estimate.
    pub snap_label: Option<&'static str>,
    /// Linear-model MAD (seconds) evaluated at `residual_factor`.
    pub snapped_residual_mad_s: f64,
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some(0.5 * (values[mid - 1] + values[mid]))
    }
}

/// Evaluate per-run constant-offset MAD and linear-model MAD at `slope`.
fn eval_runs_mad(runs: &[Vec<AnchorPoint>], slope: f64) -> Option<(f64, f64)> {
    let total: usize = runs.iter().map(Vec::len).sum();
    if total == 0 {
        return None;
    }
    let mut const_residuals = Vec::with_capacity(total);
    let mut lin_residuals = Vec::with_capacity(total);
    for run in runs {
        let mut raw_offs: Vec<f64> = run.iter().map(|a| f64::from(a.offset_s)).collect();
        let c_const = median_f64(&mut raw_offs)?;
        let mut intercepts: Vec<f64> = run
            .iter()
            .map(|a| f64::from(a.offset_s) - slope * f64::from(a.master_time_s))
            .collect();
        let c_lin = median_f64(&mut intercepts)?;
        for a in run {
            let t = f64::from(a.master_time_s);
            let o = f64::from(a.offset_s);
            const_residuals.push((o - c_const).abs());
            lin_residuals.push((o - (c_lin + slope * t)).abs());
        }
    }
    Some((
        median_f64(&mut const_residuals)?,
        median_f64(&mut lin_residuals)?,
    ))
}

/// Attempt to snap `(initial_ratio, raw_residual_factor)` to either an exact
/// standard final absolute ratio or an exact standard residual factor within
/// `tol_rel` relative tolerance.
///
/// Returns `Some((label, snapped_residual_factor, snapped_final_ratio))`.
pub fn snap_standard_fps_ratio_with_tol(
    initial_ratio: f64,
    raw_residual_factor: f64,
    tol_rel: f64,
) -> Option<(&'static str, f64, f64)> {
    if !initial_ratio.is_finite()
        || initial_ratio <= 0.0
        || !raw_residual_factor.is_finite()
        || raw_residual_factor <= 0.0
        || !tol_rel.is_finite()
        || tol_rel <= 0.0
    {
        return None;
    }
    let raw_final = initial_ratio * raw_residual_factor;
    let mut best: Option<(&'static str, f64, f64, f64, bool)> = None;

    for &(label, abs_ratio) in &STANDARD_FINAL_FPS_RATIOS {
        let rel_err = ((raw_final - abs_ratio) / abs_ratio).abs();
        if rel_err <= tol_rel {
            let res_factor = abs_ratio / initial_ratio;
            let better = best.map_or(true, |(_, _, _, b_err, _)| rel_err < b_err);
            if better {
                best = Some((label, res_factor, abs_ratio, rel_err, true));
            }
        }
    }

    for &(label, res_ratio) in &STANDARD_RESIDUAL_FPS_RATIOS {
        let rel_err = ((raw_residual_factor - res_ratio) / res_ratio).abs();
        if rel_err <= tol_rel {
            let final_ratio = initial_ratio * res_ratio;
            // Prefer an absolute-final label on ties within 1e-9.
            let better = best.map_or(true, |(_, _, _, b_err, b_is_abs)| {
                if b_is_abs {
                    rel_err + 1e-9 < b_err
                } else {
                    rel_err < b_err
                }
            });
            if better {
                best = Some((label, res_ratio, final_ratio, rel_err, false));
            }
        }
    }

    best.map(|(label, res, fin, _, _)| (label, res, fin))
}

/// Attempt to snap `(initial_ratio, raw_residual_factor)` to either an exact
/// standard final absolute ratio or an exact standard residual factor within
/// `RATIONAL_SNAP_TOL_REL` (`±50 ppm`).
///
/// Returns `Some((label, snapped_residual_factor, snapped_final_ratio))`.
pub fn snap_standard_fps_ratio(
    initial_ratio: f64,
    raw_residual_factor: f64,
) -> Option<(&'static str, f64, f64)> {
    snap_standard_fps_ratio_with_tol(initial_ratio, raw_residual_factor, RATIONAL_SNAP_TOL_REL)
}

/// Compute per-run constant-offset MAD across continuous (`jump <= 0.40 s`) anchor
/// runs, ignoring isolated 1-anchor outliers. Used by the `[5/7]` fail-safe gate
/// to measure whether drift refinement actually collapsed offset spread.
pub fn measure_anchor_piecewise_const_mad(
    anchors: &[AnchorPoint],
    min_confidence: f32,
) -> Option<f64> {
    let mut kept: Vec<AnchorPoint> = anchors
        .iter()
        .copied()
        .filter(|&a| anchor_passes_quality(a, min_confidence))
        .collect();
    if kept.len() < MIN_RUN_ANCHORS_FOR_DRIFT {
        return None;
    }
    kept.sort_by(|a, b| a.master_time_s.total_cmp(&b.master_time_s));

    let mut runs: Vec<Vec<AnchorPoint>> = Vec::new();
    let mut current_run: Vec<AnchorPoint> = vec![kept[0]];
    for k in 1..kept.len() {
        let a = kept[k];
        let prev = *current_run.last().unwrap();
        let doff = (f64::from(a.offset_s) - f64::from(prev.offset_s)).abs();
        if doff <= 0.40 {
            current_run.push(a);
        } else {
            let is_isolated_outlier = kept.get(k + 1).is_some_and(|&next| {
                (f64::from(next.offset_s) - f64::from(prev.offset_s)).abs() <= 0.40
            });
            if is_isolated_outlier {
                continue;
            }
            if current_run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT {
                runs.push(current_run);
            }
            current_run = vec![a];
        }
    }
    if current_run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT {
        runs.push(current_run);
    }
    if runs.is_empty() {
        return None;
    }
    let (mad_const, _) = eval_runs_mad(&runs, 0.0)?;
    Some(mad_const)
}

/// Count quality-passing anchors already belonging to flat (`slope ≈ 0`) plateaus
/// of `>= 3` anchors within `±0.40 s` spanning at least `60 s`. Used as a
/// step-function shield so normal movies and commercial-break episodes never
/// trigger the coarse (`>= 1.5%`) PAL/NTSC ramp detector.
fn count_flat_plateau_anchors(kept: &[AnchorPoint]) -> usize {
    if kept.len() < MIN_RUN_ANCHORS_FOR_DRIFT {
        return 0;
    }
    let mut flat_total = 0usize;
    let mut current_run: Vec<AnchorPoint> = vec![kept[0]];
    for k in 1..kept.len() {
        let a = kept[k];
        let prev = *current_run.last().unwrap();
        let doff = (f64::from(a.offset_s) - f64::from(prev.offset_s)).abs();
        if doff <= 0.40 {
            current_run.push(a);
        } else {
            let is_isolated_outlier = kept.get(k + 1).is_some_and(|&next| {
                (f64::from(next.offset_s) - f64::from(prev.offset_s)).abs() <= 0.40
            });
            if is_isolated_outlier {
                continue;
            }
            let span_s = f64::from(current_run.last().unwrap().master_time_s)
                - f64::from(current_run[0].master_time_s);
            if current_run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT && span_s >= 60.0 {
                flat_total += current_run.len();
            }
            current_run = vec![a];
        }
    }
    let span_s = f64::from(current_run.last().unwrap().master_time_s)
        - f64::from(current_run[0].master_time_s);
    if current_run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT && span_s >= 60.0 {
        flat_total += current_run.len();
    }
    flat_total
}

/// Mode-seeded piecewise-linear run extraction under a candidate coarse `slope`
/// (`b_k = offset_k - slope * t_k`), skipping interspersed random outliers while
/// cleanly splitting across real mid-movie cuts (`>= 3` coherent anchors at a
/// shifted intercept).
fn extract_coarse_runs(
    kept: &[AnchorPoint],
    slope: f64,
    band_s: f64,
) -> Vec<Vec<AnchorPoint>> {
    let n = kept.len();
    if n < MIN_RUN_ANCHORS_FOR_DRIFT {
        return Vec::new();
    }
    let bs: Vec<f64> = kept
        .iter()
        .map(|a| f64::from(a.offset_s) - slope * f64::from(a.master_time_s))
        .collect();

    let mut runs: Vec<Vec<AnchorPoint>> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let look_end = (i + 12).min(n);
        let mut seed_bs = Vec::with_capacity(12);
        for &b_j in &bs[i..look_end] {
            if (b_j - bs[i]).abs() <= band_s {
                seed_bs.push(b_j);
            }
        }
        if seed_bs.len() < MIN_RUN_ANCHORS_FOR_DRIFT {
            i += 1;
            continue;
        }
        let mut run_b = median_f64(&mut seed_bs).unwrap_or(bs[i]);
        let mut run: Vec<AnchorPoint> = Vec::new();
        let mut run_bs: Vec<f64> = Vec::new();
        let mut k = i;
        while k < n {
            if (bs[k] - run_b).abs() <= band_s {
                run.push(kept[k]);
                run_bs.push(bs[k]);
                if run_bs.len() <= 15 || run_bs.len() % 4 == 0 {
                    let mut tmp = run_bs.clone();
                    if let Some(m) = median_f64(&mut tmp) {
                        run_b = m;
                    }
                }
                k += 1;
            } else {
                let cut_end = (k + 6).min(n);
                let mut new_cluster = 0usize;
                let mut return_found = false;
                for &b_m in &bs[k..cut_end] {
                    if (b_m - run_b).abs() <= band_s {
                        return_found = true;
                        break;
                    }
                    if (b_m - bs[k]).abs() <= band_s {
                        new_cluster += 1;
                    }
                }
                if return_found && new_cluster < MIN_RUN_ANCHORS_FOR_DRIFT {
                    k += 1;
                } else if new_cluster >= MIN_RUN_ANCHORS_FOR_DRIFT {
                    break;
                } else {
                    let far_end = (k + 16).min(n);
                    let far_return = bs[cut_end..far_end]
                        .iter()
                        .any(|&b_m| (b_m - run_b).abs() <= band_s);
                    if far_return {
                        k += 1;
                    } else {
                        break;
                    }
                }
            }
        }
        let span_s = run
            .last()
            .zip(run.first())
            .map(|(b, a)| f64::from(b.master_time_s) - f64::from(a.master_time_s))
            .unwrap_or(0.0);
        if run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT && span_s >= 60.0 {
            runs.push(run);
        }
        i = k.max(i + 1);
    }
    runs
}

/// Unbiased RANSAC + standard-PAL/NTSC coarse-ramp estimator for large speed
/// mismatches (`1.5% <= |slope| <= 5.0%`, e.g. `25 <-> 24 / 23.976` with lying
/// `1:1` video headers).
///
/// Immune to:
/// - `LOCAL_PAIR_MAX_DOFF_S = 3.0` truncation bias (censors `dt > 70 s` pairs),
/// - overlapping-window duplicate-transient locks (`dt = 15 s, doff = 0`),
/// - `0.60 s` run-break shattering under `~1.28 s` within-window smear,
/// - pure step-cut / commercial-break staircases (blocked by flat-plateau shield
///   and intra-run continuous progression gates).
fn detect_coarse_linear_drift_internal(
    kept: &[AnchorPoint],
) -> Option<(LinearDriftEstimate, Vec<Vec<AnchorPoint>>)> {
    if kept.len() < COARSE_MIN_INLIERS {
        return None;
    }
    let full_span_s =
        f64::from(kept.last()?.master_time_s) - f64::from(kept.first()?.master_time_s);
    if full_span_s < COARSE_MIN_SPAN_S {
        return None;
    }

    // Step-function shield: tracks with >= 40% of quality-passing anchors already
    // resting on flat (>= 60 s) plateaus are piecewise-constant, not ~4% PAL/NTSC ramps.
    let flat_inliers = count_flat_plateau_anchors(kept);
    if flat_inliers * 100 >= kept.len() * COARSE_MAX_FLAT_PLATEAU_PCT {
        return None;
    }

    // Build candidate coarse slopes: exact standard PAL/NTSC slopes + deterministic
    // long-baseline pairs (`dt >= 90 s`) sampled across `kept`.
    let mut candidates: Vec<f64> = Vec::with_capacity(220);
    for &(_, std_ratio) in &STANDARD_RESIDUAL_FPS_RATIOS {
        let s = (1.0 / std_ratio) - 1.0;
        if s.abs() >= COARSE_DRIFT_MIN_SLOPE && s.abs() <= COARSE_DRIFT_MAX_SLOPE {
            candidates.push(s);
        }
    }
    let sample_step = (kept.len() / 20).max(1);
    let sampled: Vec<AnchorPoint> = kept.iter().step_by(sample_step).copied().collect();
    for i in 0..sampled.len() {
        for j in (i + 1)..sampled.len() {
            let dt = f64::from(sampled[j].master_time_s) - f64::from(sampled[i].master_time_s);
            if dt < 90.0 {
                continue;
            }
            let doff = f64::from(sampled[j].offset_s) - f64::from(sampled[i].offset_s);
            let s = doff / dt;
            if s.is_finite()
                && s.abs() >= COARSE_DRIFT_MIN_SLOPE
                && s.abs() <= COARSE_DRIFT_MAX_SLOPE + 0.005
            {
                candidates.push(s);
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }

    let mut best_cand: Option<(usize, f64, f64)> = None; // (inliers, mad_lin, slope)
    for &s_cand in &candidates {
        let runs = extract_coarse_runs(kept, s_cand, COARSE_INLIER_BAND_S);
        let inliers: usize = runs.iter().map(Vec::len).sum();
        if inliers < COARSE_MIN_INLIERS {
            continue;
        }
        let span_s: f64 = runs
            .iter()
            .map(|r| {
                f64::from(r.last().unwrap().master_time_s) - f64::from(r[0].master_time_s)
            })
            .sum();
        if span_s < COARSE_MIN_SPAN_S {
            continue;
        }
        let Some((_, mad_lin)) = eval_runs_mad(&runs, s_cand) else {
            continue;
        };
        if mad_lin > COARSE_MAX_LINEAR_MAD_S {
            continue;
        }
        let better = match best_cand {
            None => true,
            Some((b_inliers, b_mad, _)) => {
                inliers > b_inliers || (inliers == b_inliers && mad_lin < b_mad)
            }
        };
        if better {
            best_cand = Some((inliers, mad_lin, s_cand));
        }
    }

    let (_, _, s_seed) = best_cand?;
    let seed_runs = extract_coarse_runs(kept, s_seed, COARSE_INLIER_BAND_S);

    // Unbiased long-baseline intra-run Theil-Sen slope refinement (no `doff` cap,
    // preferring `dt >= 90 s` pairs so overlapping `dt = 15 s, doff = 0` windows
    // cannot bias the slope).
    let mut long_pair_slopes = Vec::new();
    let mut med_pair_slopes = Vec::new();
    for run in &seed_runs {
        let step = (run.len() / MAX_RUN_POINTS_FOR_PAIRS).max(1);
        let pts: Vec<AnchorPoint> = run.iter().step_by(step).copied().collect();
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                let dt = f64::from(pts[j].master_time_s) - f64::from(pts[i].master_time_s);
                if dt >= 45.0 {
                    let doff = f64::from(pts[j].offset_s) - f64::from(pts[i].offset_s);
                    let s = doff / dt;
                    if s.is_finite() {
                        med_pair_slopes.push(s);
                        if dt >= 90.0 {
                            long_pair_slopes.push(s);
                        }
                    }
                }
            }
        }
    }
    let active_slopes = if long_pair_slopes.len() >= 10 {
        &mut long_pair_slopes
    } else if !med_pair_slopes.is_empty() {
        &mut med_pair_slopes
    } else {
        return None;
    };
    let slope = median_f64(active_slopes)?;
    if !slope.is_finite()
        || slope.abs() < COARSE_DRIFT_MIN_SLOPE
        || slope.abs() > COARSE_DRIFT_MAX_SLOPE
    {
        return None;
    }

    let sign = slope.signum();
    let same_sign_count = active_slopes.iter().filter(|&&s| s * sign > 0.0).count();
    let sign_agreement = same_sign_count as f64 / active_slopes.len().max(1) as f64;
    if sign_agreement < COARSE_MIN_SIGN_AGREEMENT {
        return None;
    }

    // Re-extract runs and evaluate all consistency gates strictly at the refined `slope`.
    let runs = extract_coarse_runs(kept, slope, COARSE_INLIER_BAND_S);
    let anchors_used: usize = runs.iter().map(Vec::len).sum();
    let total_span_s: f64 = runs
        .iter()
        .map(|r| f64::from(r.last().unwrap().master_time_s) - f64::from(r[0].master_time_s))
        .sum();
    if anchors_used < COARSE_MIN_INLIERS
        || anchors_used * 100 < kept.len() * COARSE_MIN_INLIER_PCT
        || total_span_s < COARSE_MIN_SPAN_S
    {
        return None;
    }

    // Anti-staircase continuous progression check on the largest run: verify the
    // run spans >= 4.0 s in offset and is not concentrated on 1-2 flat levels.
    let largest_run = runs.iter().max_by_key(|r| r.len())?;
    let mut min_off = f64::INFINITY;
    let mut max_off = f64::NEG_INFINITY;
    for a in largest_run {
        let o = f64::from(a.offset_s);
        if o < min_off {
            min_off = o;
        }
        if o > max_off {
            max_off = o;
        }
    }
    if (max_off - min_off) < 4.0 {
        return None;
    }
    let max_flat_bucket = largest_run
        .iter()
        .map(|a| {
            largest_run
                .iter()
                .filter(|b| (f64::from(b.offset_s) - f64::from(a.offset_s)).abs() <= 0.40)
                .count()
        })
        .max()
        .unwrap_or(0);
    if max_flat_bucket * 100 > largest_run.len() * 45 {
        return None;
    }

    let (residual_const_s, residual_linear_s) = eval_runs_mad(&runs, slope)?;
    if residual_linear_s > COARSE_MAX_LINEAR_MAD_S {
        return None;
    }
    if residual_const_s <= 1e-6
        || residual_linear_s > residual_const_s * COARSE_MAX_MAD_RATIO
        || (residual_const_s - residual_linear_s) < COARSE_MIN_MAD_REDUCTION_S
    {
        return None;
    }

    let ratio = 1.0 / (1.0 + slope);
    if !ratio.is_finite() || ratio <= 0.0 {
        return None;
    }

    Some((
        LinearDriftEstimate {
            slope,
            ratio,
            anchors_used,
            runs_used: runs.len(),
            span_s: total_span_s,
            residual_const_s,
            residual_linear_s,
        },
        runs,
    ))
}

fn detect_fine_linear_drift_internal(
    kept: &[AnchorPoint],
) -> Option<(LinearDriftEstimate, Vec<Vec<AnchorPoint>>)> {
    // Stage 1: short-lag local Theil-Sen median slope (immune to commercial-break
    // and extended-scene step jumps, even on sparse cross-language anchors).
    let mut local_slopes = Vec::with_capacity(kept.len() * 5);
    let mut fallback_local_slopes = Vec::with_capacity(kept.len() * 5);
    for i in 0..kept.len() {
        let max_j = (i + 5).min(kept.len() - 1);
        for j in (i + 1)..=max_j {
            let dt = f64::from(kept[j].master_time_s) - f64::from(kept[i].master_time_s);
            if dt <= 1e-6 {
                continue;
            }
            let doff = f64::from(kept[j].offset_s) - f64::from(kept[i].offset_s);
            let s = doff / dt;
            if doff.abs() <= LOCAL_PAIR_MAX_DOFF_S && s.abs() <= LOCAL_PAIR_MAX_SLOPE {
                fallback_local_slopes.push(s);
                if (15.0..=LOCAL_PAIR_MAX_DT_S).contains(&dt) {
                    local_slopes.push(s);
                }
            }
        }
    }
    let s_local = if local_slopes.len() >= 3 {
        median_f64(&mut local_slopes)?
    } else if !fallback_local_slopes.is_empty() {
        median_f64(&mut fallback_local_slopes)?
    } else {
        return None;
    }
    .clamp(-LOCAL_PAIR_MAX_SLOPE, LOCAL_PAIR_MAX_SLOPE);

    // For coarse slopes (`>= 1.5%`), `LOCAL_PAIR_MAX_DOFF_S = 3.0` censors pairs
    // with `dt > 70 s` and biases `s_local` downward; hand off cleanly to the
    // dedicated uncensored coarse-ramp estimator.
    if s_local.abs() >= COARSE_DRIFT_MIN_SLOPE {
        return None;
    }

    // Split into continuous runs whenever consecutive anchors jump away from `s_local`.
    // Tolerance is strictly capped at 0.60 s so sparse anchors across a real cut
    // (e.g. -6.662 s across a 1400 s gap) NEVER merge into a single run, while
    // isolated 1-anchor outliers are skipped without fragmenting a true drift run.
    let jump_tol_for_dt = |dt: f64| (0.25 + 0.0005 * dt.max(0.0)).min(0.60);
    let mut runs: Vec<Vec<AnchorPoint>> = Vec::new();
    let mut current_run: Vec<AnchorPoint> = vec![kept[0]];
    for k in 1..kept.len() {
        let a = kept[k];
        let prev = *current_run.last().unwrap();
        let dt = f64::from(a.master_time_s) - f64::from(prev.master_time_s);
        let doff = f64::from(a.offset_s) - f64::from(prev.offset_s);
        let jump_tol = jump_tol_for_dt(dt);
        if dt > 0.0 && (doff - s_local * dt).abs() <= jump_tol {
            current_run.push(a);
        } else {
            let is_isolated_outlier = kept.get(k + 1).is_some_and(|&next| {
                let dt_next = f64::from(next.master_time_s) - f64::from(prev.master_time_s);
                let doff_next = f64::from(next.offset_s) - f64::from(prev.offset_s);
                dt_next > 0.0 && (doff_next - s_local * dt_next).abs() <= jump_tol_for_dt(dt_next)
            });
            if is_isolated_outlier {
                continue;
            }
            if current_run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT {
                runs.push(current_run);
            }
            current_run = vec![a];
        }
    }
    if current_run.len() >= MIN_RUN_ANCHORS_FOR_DRIFT {
        runs.push(current_run);
    }

    let anchors_used: usize = runs.iter().map(Vec::len).sum();
    let total_span_s: f64 = runs
        .iter()
        .map(|r| {
            f64::from(r.last().unwrap().master_time_s) - f64::from(r.first().unwrap().master_time_s)
        })
        .sum();
    if anchors_used < MIN_VALID_ANCHORS_FOR_DRIFT || total_span_s < MIN_DRIFT_SPAN_S {
        return None;
    }

    // Stage 2: intra-run Theil-Sen median slope, preferring long-baseline pairs
    // (`dt >= 60 s`) for ppm-level precision.
    let mut long_pair_slopes = Vec::new();
    let mut all_pair_slopes = Vec::new();
    for run in &runs {
        let step = (run.len() / MAX_RUN_POINTS_FOR_PAIRS).max(1);
        let sampled: Vec<AnchorPoint> = run.iter().step_by(step).copied().collect();
        for i in 0..sampled.len() {
            for j in (i + 1)..sampled.len() {
                let dt = f64::from(sampled[j].master_time_s) - f64::from(sampled[i].master_time_s);
                if dt > 1e-6 {
                    let doff = f64::from(sampled[j].offset_s) - f64::from(sampled[i].offset_s);
                    let s = doff / dt;
                    all_pair_slopes.push(s);
                    if dt >= 60.0 {
                        long_pair_slopes.push(s);
                    }
                }
            }
        }
    }

    let active_slopes = if long_pair_slopes.len() >= 10 {
        &mut long_pair_slopes
    } else {
        &mut all_pair_slopes
    };
    let slope = median_f64(active_slopes)?;
    if !slope.is_finite()
        || slope.abs() < LINEAR_DRIFT_MIN_SLOPE
        || slope.abs() >= COARSE_DRIFT_MIN_SLOPE
    {
        return None;
    }
    if slope.abs() * total_span_s < MIN_CUMULATIVE_DRIFT_S {
        return None;
    }

    let sign = slope.signum();
    let same_sign_count = active_slopes
        .iter()
        .filter(|&&s| s * sign > 0.0)
        .count();
    let sign_agreement = same_sign_count as f64 / active_slopes.len().max(1) as f64;
    if sign_agreement < MIN_SLOPE_SIGN_AGREEMENT {
        return None;
    }

    // Stage 3: strict consistency check — linear drift must fit tightly and clearly
    // beat a piecewise-constant offset model across the continuous runs.
    let (residual_const_s, residual_linear_s) = eval_runs_mad(&runs, slope)?;
    if residual_linear_s > MAX_LINEAR_RESIDUAL_MAD_S {
        return None;
    }
    if residual_const_s <= 1e-6
        || residual_linear_s > residual_const_s * MIN_RESIDUAL_IMPROVEMENT_FACTOR
        || (residual_const_s - residual_linear_s) < MIN_RESIDUAL_MAD_REDUCTION_S
    {
        return None;
    }

    let ratio = 1.0 / (1.0 + slope);
    if !ratio.is_finite() || ratio <= 0.0 {
        return None;
    }

    Some((
        LinearDriftEstimate {
            slope,
            ratio,
            anchors_used,
            runs_used: runs.len(),
            span_s: total_span_s,
            residual_const_s,
            residual_linear_s,
        },
        runs,
    ))
}

fn detect_linear_drift_internal(
    anchors: &[AnchorPoint],
    min_confidence: f32,
) -> Option<(LinearDriftEstimate, Vec<Vec<AnchorPoint>>)> {
    let mut kept: Vec<AnchorPoint> = anchors
        .iter()
        .copied()
        .filter(|&a| anchor_passes_quality(a, min_confidence))
        .collect();
    if kept.len() < MIN_VALID_ANCHORS_FOR_DRIFT {
        return None;
    }
    kept.sort_by(|a, b| a.master_time_s.total_cmp(&b.master_time_s));

    if let Some(fine) = detect_fine_linear_drift_internal(&kept) {
        return Some(fine);
    }
    detect_coarse_linear_drift_internal(&kept)
}

/// Detect consistent linear drift in valid `(master_time, donor_offset)` anchors
/// using a two-regime robust Theil-Sen median estimator.
///
/// - Fine/medium drift (`0.025% <= |slope| < 1.5%`): filtered short-lag Theil-Sen
///   (`1 <= j - i <= 5`) with capped `0.60 s` run-break tolerance so step cuts
///   (commercial breaks / extended scenes) never merge into a fake drift.
/// - Coarse PAL/NTSC drift (`1.5% <= |slope| <= 5.0%`): uncensored mode-seeded
///   RANSAC + long-baseline (`dt >= 90 s`) Theil-Sen with a strict flat-plateau
///   step-function shield.
pub fn detect_linear_drift(
    anchors: &[AnchorPoint],
    min_confidence: f32,
) -> Option<LinearDriftEstimate> {
    detect_linear_drift_internal(anchors, min_confidence).map(|(est, _)| est)
}

/// Detect linear drift on `anchors` and, when within tolerance of a standard
/// cinema/broadcast rational (`±50 ppm` for fine/medium drift `< 1.5%`, `±400 ppm`
/// for coarse PAL/NTSC ramps `>= 1.5%`) without worsening the anchor MAD, snap to
/// that exact rational.
pub fn detect_linear_drift_with_snap(
    anchors: &[AnchorPoint],
    min_confidence: f32,
    initial_ratio: f64,
) -> Option<SnappedDriftEstimate> {
    let (raw, runs) = detect_linear_drift_internal(anchors, min_confidence)?;
    let is_coarse = raw.slope.abs() >= COARSE_DRIFT_MIN_SLOPE;
    let snap_tol = if is_coarse {
        COARSE_RATIONAL_SNAP_TOL_REL
    } else {
        RATIONAL_SNAP_TOL_REL
    };
    if let Some((label, snapped_res, snapped_final)) =
        snap_standard_fps_ratio_with_tol(initial_ratio, raw.ratio, snap_tol)
    {
        let cand_slope = (1.0 / snapped_res) - 1.0;
        if let Some((_, cand_mad)) = eval_runs_mad(&runs, cand_slope) {
            let mad_ceiling = if is_coarse {
                (raw.residual_linear_s * 1.25).max(raw.residual_linear_s + 0.050)
            } else {
                (raw.residual_linear_s * 1.15).max(raw.residual_linear_s + 0.003)
            };
            if cand_mad <= mad_ceiling {
                return Some(SnappedDriftEstimate {
                    raw,
                    residual_factor: snapped_res,
                    final_ratio: snapped_final,
                    snap_label: Some(label),
                    snapped_residual_mad_s: cand_mad,
                });
            }
        }
    }
    Some(SnappedDriftEstimate {
        raw,
        residual_factor: raw.ratio,
        final_ratio: initial_ratio * raw.ratio,
        snap_label: None,
        snapped_residual_mad_s: raw.residual_linear_s,
    })
}

/// Mathematically transform previously computed anchor offsets to match a donor
/// resampled by `ratio` (`t_donor_new = t_donor_old * ratio`), without repeating
/// correlation:
///
///   `t_donor_old = master_time + offset_old`
///   `t_donor_new = (master_time + offset_old) * ratio`
///   `offset_new  = t_donor_new - master_time`
pub fn correct_anchors_for_drift(anchors: &mut [AnchorPoint], ratio: f64) {
    for a in anchors.iter_mut() {
        let t_m = f64::from(a.master_time_s);
        let t_d_old = t_m + f64::from(a.offset_s);
        let t_d_new = t_d_old * ratio;
        a.offset_s = (t_d_new - t_m) as f32;
    }
}

/// Record of a window whose offset jump was rejected for exceeding `max_jump_s`.
/// Tracked so adjacent short runs that suffer window-length aliasing or unstable
/// edge contamination from the same bad region can be suppressed.
#[derive(Debug, Clone, Copy)]
struct SuppressedJump {
    idx: usize,
    master_time_s: f32,
    proposed_offset_s: f32,
    jump_s: f32,
}

/// Mutual offset agreement tolerance (seconds) for coherent outlier clusters
/// and suppressed-jump coalescing.
const OUTLIER_CLUSTER_TOL_S: f32 = 0.25;

/// Minimum consecutive agreeing outlier windows required to flag a coherent
/// suppressed jump candidate above `--max-segment-jump-s`.
const OUTLIER_CLUSTER_MIN_WINDOWS: usize = 3;

fn active_segment_offset_at(segments: &[Segment], master_time_s: f32) -> Option<f32> {
    if segments.is_empty() {
        return None;
    }
    if let Some(seg) = segments
        .iter()
        .find(|s| master_time_s >= s.master_start_s && master_time_s <= s.master_end_s)
    {
        return Some(seg.donor_offset_s);
    }
    if master_time_s < segments[0].master_start_s {
        Some(segments[0].donor_offset_s)
    } else {
        segments.last().map(|s| s.donor_offset_s)
    }
}

fn matches_any_overlapping_segment(
    segments: &[Segment],
    win_start_s: f32,
    win_end_s: f32,
    offset_s: f32,
    tol_s: f32,
) -> bool {
    let mut overlapped = false;
    for seg in segments {
        if seg.master_end_s >= win_start_s && seg.master_start_s <= win_end_s {
            overlapped = true;
            if (offset_s - seg.donor_offset_s).abs() <= tol_s {
                return true;
            }
        }
    }
    if !overlapped {
        if let Some(seg_off) = active_segment_offset_at(segments, win_start_s) {
            return (offset_s - seg_off).abs() <= tol_s;
        }
    }
    false
}

/// Coalesce consecutive raw `suppressed_log` entries belonging to the same
/// blocked offset transition into compact [`SuppressedJumpDiag`] events.
fn coalesce_direct_suppressed_jumps(
    suppressed_log: &[SuppressedJump],
    max_jump_s: f32,
) -> Vec<SuppressedJumpDiag> {
    let mut out: Vec<SuppressedJumpDiag> = Vec::new();
    let mut cur: Option<(usize, SuppressedJumpDiag)> = None;
    for &e in suppressed_log {
        if let Some((last_idx, ref mut diag)) = cur {
            let contiguous = e.idx <= last_idx + 2;
            let same_plateau =
                (e.proposed_offset_s - diag.proposed_offset_s).abs() <= OUTLIER_CLUSTER_TOL_S;
            let same_dir = e.jump_s.signum() == diag.delta_s.signum();
            if contiguous && same_plateau && same_dir {
                diag.window_count += 1;
                if e.jump_s.abs() > diag.delta_s.abs() {
                    diag.delta_s = e.jump_s;
                }
                cur = Some((e.idx, *diag));
                continue;
            }
            out.push(*diag);
        }
        cur = Some((
            e.idx,
            SuppressedJumpDiag {
                master_time_s: e.master_time_s,
                delta_s: e.jump_s,
                proposed_offset_s: e.proposed_offset_s,
                max_segment_jump_s: max_jump_s,
                window_count: 1,
                source: SuppressedJumpSource::TransitionLimit,
            },
        ));
    }
    if let Some((_, diag)) = cur {
        out.push(diag);
    }
    out
}

/// Maximum index distance (in kept anchors) to consider a suppressed jump a
/// direct neighbor of a candidate short run or symmetric island.
const SUPPRESSED_NEIGHBOR_MAX_IDX_DIST: usize = 3;

/// Maximum time distance (in multiples of `correlation_window_s`) to consider
/// a suppressed jump a neighbor of a candidate short run or symmetric island.
const SUPPRESSED_NEIGHBOR_MAX_WIN_MULT: f32 = 2.5;

/// Tolerance (seconds) for matching `|suppressed_jump_s - jump_s|` to an integer
/// multiple of `0.5 * correlation_window_s` (including `1.0 * correlation_window_s`)
/// with the same sub-second phase.
const ALIAS_WINDOW_MATCH_TOL_S: f32 = 0.20;

/// Maximum consecutive suppressed-magnitude smoothed anchors skipped during
/// Defense 1 lookahead when checking whether a short unstable jump returns to
/// the prior plateau.
const ALIAS_RETURN_LOOKAHEAD_MAX_SKIP: usize = 12;

/// Maximum offset difference `|offset_C - offset_A|` (seconds) for segments `A`
/// and `C` in a round-trip excursion (`A -> B_1..B_m -> C`) to belong to the same
/// alignment plateau.
const SYMMETRIC_ISLAND_PLATEAU_TOL_S: f32 = 0.25;

/// Duration threshold (in multiples of effective `correlation_window_s`, e.g.
/// `36.25 s` for a `25 s` window) below which a single-segment symmetric island `B`
/// is too short to represent a reliable real edit.
const SYMMETRIC_ISLAND_MIN_DUR_WIN_MULT: f32 = 1.45;

/// Jump magnitude threshold (seconds) above which a `<= 3`-anchor single-segment
/// symmetric island is treated as spurious even if its span slightly exceeds `1.45 * W`.
const SYMMETRIC_ISLAND_LARGE_JUMP_S: f32 = 5.0;

/// Maximum number of contiguous intermediate segments collapsed by the monotonic
/// short round-trip excursion guard (covers 1-segment islands and 2..=8-segment
/// step/zigzag excursions returning to the prior plateau).
const SYMMETRIC_EXCURSION_MAX_SEGMENTS: usize = 8;

/// Maximum total duration (in multiples of effective correlation window) for a
/// multi-segment round-trip excursion where every sub-segment has `<= 1` raw anchor
/// (e.g. a long cross-language dialog stretch with no real anchors between two
/// confirmed segments on the same plateau).
const SYMMETRIC_MULTI_WEAK_EXCURSION_MAX_DUR_WIN_MULT: f32 = 8.0;

/// Maximum total duration (in multiples of effective correlation window) for a
/// multi-segment round-trip excursion where every sub-segment has `<= 2` raw anchors.
const SYMMETRIC_MULTI_EXCURSION_MAX_DUR_WIN_MULT: f32 = 4.0;

/// Maximum total duration (in multiples of effective correlation window) for a
/// multi-segment zigzag / large-deviation excursion where every sub-segment has `<= 3`
/// raw anchors.
const SYMMETRIC_MULTI_ZIGZAG_MAX_DUR_WIN_MULT: f32 = 3.2;

/// Step or excursion magnitude above which a `<= 3`-raw-anchor multi-segment
/// round-trip excursion is classified as unstable.
const SYMMETRIC_MULTI_SIGNIFICANT_JUMP_S: f32 = 3.0;

/// Maximum raw agreeing anchors for an isolated terminal segment to be discarded
/// when its jump exceeds `TERMINAL_ISOLATED_ANCHOR_MIN_JUMP_S`.
const TERMINAL_ISOLATED_ANCHOR_MAX_RAW: usize = 1;

/// Minimum `|delta_s|` required before discarding an isolated 1-anchor terminal jump.
/// Small terminal adjustments (`|delta| <= 1.0 s`) are always preserved.
const TERMINAL_ISOLATED_ANCHOR_MIN_JUMP_S: f32 = 1.0;

/// Lookback indices (half-width of the 5-wide median kernel) when counting raw
/// agreeing anchors for the terminal segment so genuine 2-anchor negative cuts whose
/// first index was absorbed by the 4-wide edge median are never misclassified as 1-anchor.
const TERMINAL_MEDIAN_LOOKBACK: usize = 2;

/// Offset clustering tolerance (seconds) used to identify the file's global
/// dominant alignment plateau before sequential `--max-segment-jump-s` locking.
const DOMINANT_PLATEAU_CLUSTER_TOL_S: f32 = 0.25;

/// Donor initial intro/bumper incompatibility audit constants (Rule 2).
const DONOR_INTRO_MAX_SCAN_S: f32 = 30.0;
const DONOR_INTRO_PHAT_VALID: f32 = 10.0;
const DONOR_INTRO_FINE_PHAT_VALID: f32 = 8.5;
const DONOR_INTRO_PRE_MED_MAX: f32 = 6.0;
const DONOR_INTRO_POST_MED_MIN: f32 = 12.0;
const DONOR_INTRO_STEP_MIN_DELTA: f32 = 6.0;

#[derive(Debug, Clone, Copy)]
struct GlobalDominantPlateau {
    offset_s: f32,
    anchor_count: usize,
    covered_duration_s: f32,
    is_clearly_dominant: bool,
}

/// Compute the total union duration (seconds) covered by a list of `[start, end]`
/// master-time intervals (sorts a small scratch copy; O(K log K)).
fn union_interval_duration_s(intervals: &mut [(f32, f32)]) -> f32 {
    if intervals.is_empty() {
        return 0.0;
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut total = 0.0_f32;
    let mut cur_lo = intervals[0].0;
    let mut cur_hi = intervals[0].1;
    for &(lo, hi) in &intervals[1..] {
        if lo <= cur_hi {
            if hi > cur_hi {
                cur_hi = hi;
            }
        } else {
            total += (cur_hi - cur_lo).max(0.0);
            cur_lo = lo;
            cur_hi = hi;
        }
    }
    total += (cur_hi - cur_lo).max(0.0);
    total
}

/// Identify the file's global dominant offset plateau across all kept anchors
/// within `DOMINANT_PLATEAU_CLUSTER_TOL_S` (`0.25 s`), ranked by total covered
/// master duration (union of window intervals) and anchor count.
fn find_global_dominant_plateau(
    kept: &[AnchorPoint],
    correlation_window_s: f32,
) -> Option<GlobalDominantPlateau> {
    if kept.len() < 4 {
        return None;
    }

    let mut all_intervals: Vec<(f32, f32)> = kept
        .iter()
        .map(|a| (a.master_time_s, a.master_time_s + a.effective_window_s(correlation_window_s)))
        .collect();
    let total_kept_duration_s = union_interval_duration_s(&mut all_intervals).max(1e-3);

    let mut by_off: Vec<(f32, usize)> = kept
        .iter()
        .enumerate()
        .map(|(i, a)| (a.offset_s, i))
        .collect();
    by_off.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_l = 0usize;
    let mut best_r = 0usize;
    let mut best_dur = -1.0_f32;
    let mut best_cnt = 0usize;
    let mut scratch_intervals: Vec<(f32, f32)> = Vec::with_capacity(kept.len());

    let mut l = 0usize;
    for r in 0..by_off.len() {
        while by_off[r].0 - by_off[l].0 > DOMINANT_PLATEAU_CLUSTER_TOL_S {
            l += 1;
        }
        let cnt = r - l + 1;
        if cnt < 4 {
            continue;
        }
        scratch_intervals.clear();
        for &(_, orig_i) in &by_off[l..=r] {
            let a = kept[orig_i];
            scratch_intervals.push((
                a.master_time_s,
                a.master_time_s + a.effective_window_s(correlation_window_s),
            ));
        }
        let dur = union_interval_duration_s(&mut scratch_intervals);
        let better = dur > best_dur + 1e-3 || ((dur - best_dur).abs() <= 1e-3 && cnt > best_cnt);
        if better {
            best_dur = dur;
            best_cnt = cnt;
            best_l = l;
            best_r = r;
        }
    }

    if best_cnt < 4 {
        return None;
    }
    let mid = (best_l + best_r) / 2;
    let offset_s = if best_cnt % 2 == 1 {
        by_off[mid].0
    } else {
        0.5 * (by_off[mid].0 + by_off[mid + 1].0)
    };
    let is_clearly_dominant = best_cnt >= 4
        && best_dur >= (correlation_window_s * 1.5).min(total_kept_duration_s * 0.5)
        && (best_dur >= total_kept_duration_s * 0.35 || best_cnt >= 8);

    Some(GlobalDominantPlateau {
        offset_s,
        anchor_count: best_cnt,
        covered_duration_s: best_dur,
        is_clearly_dominant,
    })
}

/// Check whether `curr_offset_s` at `idx` enters the file's unvisited global
/// dominant plateau, clearly dominating every micro-plateau seen earlier in the
/// sequential scan (preventing a short false recap run from locking out the main
/// episode under `--max-segment-jump-s`).
#[allow(clippy::too_many_arguments)]
fn check_entering_global_dominant_plateau(
    kept: &[AnchorPoint],
    idx: usize,
    curr_offset_s: f32,
    global_dom: Option<GlobalDominantPlateau>,
    visited_global_dom: bool,
    correlation_window_s: f32,
    max_prev_plateau_count: usize,
    max_prev_plateau_span_s: f32,
) -> (bool, usize, f32) {
    let Some(dom) = global_dom else {
        return (false, 0, 0.0);
    };
    if !dom.is_clearly_dominant || visited_global_dom {
        return (false, 0, 0.0);
    }
    if (curr_offset_s - dom.offset_s).abs() > DOMINANT_PLATEAU_CLUSTER_TOL_S {
        return (false, 0, 0.0);
    }
    // Count remaining raw anchors from `idx..` belonging to the global dominant plateau
    // (and verify at least 2 of the immediate next 4 raw anchors agree with `dom`).
    let near_hi = (idx + 4).min(kept.len());
    let near_agree = kept[idx..near_hi]
        .iter()
        .filter(|a| (a.offset_s - dom.offset_s).abs() <= DOMINANT_PLATEAU_CLUSTER_TOL_S)
        .count();
    if near_agree < 2 {
        return (false, 0, 0.0);
    }
    let mut rem_intervals: Vec<(f32, f32)> = Vec::new();
    for a in &kept[idx..] {
        if (a.offset_s - dom.offset_s).abs() <= DOMINANT_PLATEAU_CLUSTER_TOL_S {
            rem_intervals.push((
                a.master_time_s,
                a.master_time_s + a.effective_window_s(correlation_window_s),
            ));
        }
    }
    let rem_count = rem_intervals.len();
    let rem_span_s = union_interval_duration_s(&mut rem_intervals);
    let dominates_prior = rem_count >= 4
        && rem_count > max_prev_plateau_count
        && max_prev_plateau_count < dom.anchor_count
        && rem_span_s > max_prev_plateau_span_s
        && max_prev_plateau_span_s < dom.covered_duration_s * 0.5;
    (dominates_prior, rem_count, rem_span_s)
}

/// Maximum single extended-cut jump (seconds) accepted by coherent-plateau rescue
/// when `--fill-extended-scenes` is active.
pub const EXTENDED_CUT_MAX_JUMP_S: f32 = 180.0;
const EXTENDED_PLATEAU_MIN_WINDOWS: usize = 3;
const EXTENDED_PLATEAU_TOL_S: f32 = 0.25;

/// Verify whether `kept[idx..]` starts a genuine coherent extended-cut plateau:
/// at least `3` consecutive raw kept windows agreeing within `<= 0.25 s` of each
/// other and `target_offset_s`, with strong correlation confidence (rejecting
/// isolated 1–2 window noise spikes).
fn check_extended_cut_plateau(
    kept: &[AnchorPoint],
    idx: usize,
    target_offset_s: f32,
    min_confidence: f32,
) -> Option<usize> {
    if idx >= kept.len() {
        return None;
    }
    // Because `smoothed` is 5-wide median-filtered, the first raw anchor matching
    // `target_offset_s` is at `idx` (or at most `idx + 1` if `idx` is transitional).
    let start = if (kept[idx].offset_s - target_offset_s).abs() <= EXTENDED_PLATEAU_TOL_S {
        idx
    } else if idx + 1 < kept.len()
        && (kept[idx + 1].offset_s - target_offset_s).abs() <= EXTENDED_PLATEAU_TOL_S
    {
        idx + 1
    } else {
        return None;
    };

    let mut run_count = 0usize;
    let mut min_off = f32::INFINITY;
    let mut max_off = f32::NEG_INFINITY;
    let mut conf_sum = 0.0_f64;

    for a in &kept[start..] {
        if (a.offset_s - target_offset_s).abs() > EXTENDED_PLATEAU_TOL_S {
            break;
        }
        let next_min = min_off.min(a.offset_s);
        let next_max = max_off.max(a.offset_s);
        if next_max - next_min > EXTENDED_PLATEAU_TOL_S {
            break;
        }
        min_off = next_min;
        max_off = next_max;
        conf_sum += f64::from(a.confidence);
        run_count += 1;
    }

    if run_count < EXTENDED_PLATEAU_MIN_WINDOWS {
        return None;
    }
    let mean_conf = (conf_sum / run_count as f64) as f32;
    let req_conf = if run_count >= 4 {
        min_confidence
    } else {
        min_confidence.max(7.5)
    };
    if mean_conf < req_conf {
        return None;
    }
    Some(run_count)
}

#[allow(clippy::too_many_arguments)]
fn check_dominant_opening_plateau_with_span(
    smoothed: &[AnchorPoint],
    kept: &[AnchorPoint],
    idx: usize,
    plateau_tol: f32,
    correlation_window_s: f32,
    max_prev_plateau_count: usize,
    max_prev_plateau_span_s: f32,
) -> (bool, usize, f32) {
    let curr = smoothed[idx];
    let mut new_run_count = 0usize;
    let mut new_run_first_t: Option<f32> = None;
    let mut new_run_last_end_t = curr.master_time_s;
    for k in idx..smoothed.len() {
        if (smoothed[k].offset_s - curr.offset_s).abs() <= plateau_tol {
            if (kept[k].offset_s - curr.offset_s).abs() <= plateau_tol {
                new_run_count += 1;
                if new_run_first_t.is_none() {
                    new_run_first_t = Some(kept[k].master_time_s);
                }
                let end_t =
                    kept[k].master_time_s + kept[k].effective_window_s(correlation_window_s);
                if end_t > new_run_last_end_t {
                    new_run_last_end_t = end_t;
                }
            }
        } else {
            break;
        }
    }
    let new_run_span_s = new_run_first_t
        .map(|t0| (new_run_last_end_t - t0).max(0.0))
        .unwrap_or(0.0);
    let is_dominant = (curr.master_time_s <= 240.0 || max_prev_plateau_count < 4)
        && new_run_count >= 4
        && new_run_count > max_prev_plateau_count
        && new_run_span_s > max_prev_plateau_span_s;
    (is_dominant, new_run_count, new_run_span_s)
}

#[allow(clippy::too_many_arguments)]
fn check_dominant_opening_plateau(
    smoothed: &[AnchorPoint],
    kept: &[AnchorPoint],
    idx: usize,
    plateau_tol: f32,
    correlation_window_s: f32,
    max_prev_plateau_count: usize,
    max_prev_plateau_span_s: f32,
) -> (bool, usize) {
    let (ok, cnt, _) = check_dominant_opening_plateau_with_span(
        smoothed,
        kept,
        idx,
        plateau_tol,
        correlation_window_s,
        max_prev_plateau_count,
        max_prev_plateau_span_s,
    );
    (ok, cnt)
}

/// Returns `true` when `|suppressed_jump_s - proposed_jump_s|` is an integer
/// multiple `k >= 1` of `0.5 * window_s` (including `1.0 * window_s`) within
/// `ALIAS_WINDOW_MATCH_TOL_S`, indicating window-boundary aliasing from the
/// same unstable correlation peak (preserving the sub-second phase).
fn is_window_alias_jump(suppressed_jump_s: f32, proposed_jump_s: f32, window_s: f32) -> bool {
    if !suppressed_jump_s.is_finite() || !proposed_jump_s.is_finite() || window_s <= 1.0 {
        return false;
    }
    let half_w = 0.5 * window_s;
    let diff = (suppressed_jump_s - proposed_jump_s).abs();
    if diff < half_w - ALIAS_WINDOW_MATCH_TOL_S {
        return false;
    }
    let mult = (diff / half_w).round();
    mult >= 1.0 && (diff - mult * half_w).abs() <= ALIAS_WINDOW_MATCH_TOL_S
}

fn count_agreeing_raw_anchors(slice: &[AnchorPoint], target_offset_s: f32, tol: f32) -> usize {
    slice
        .iter()
        .filter(|a| (a.offset_s - target_offset_s).abs() <= tol)
        .count()
}

/// Defense 1: detect short runs (`<= 2` RAW anchors) adjacent to suppressed
/// (`> max_jump_s`) jumps that are window-boundary aliases of a neighboring
/// suppressed jump or isolated unstable edge/sandwiched jumps returning to the
/// prior plateau.
#[allow(clippy::too_many_arguments)]
fn detect_suppressed_neighbor_aliasing(
    smoothed: &[AnchorPoint],
    kept: &[AnchorPoint],
    idx: usize,
    current_offset: f32,
    jump: f32,
    plateau_tol: f32,
    correlation_window_s: f32,
    max_jump_s: f32,
    max_prev_plateau_count: usize,
    max_prev_plateau_span_s: f32,
    suppressed_log: &[SuppressedJump],
) -> Option<(usize, usize, SuppressedJump, &'static str)> {
    let curr = smoothed[idx];
    let mut run_end = idx + 1;
    while run_end < smoothed.len()
        && (smoothed[run_end].offset_s - curr.offset_s).abs() <= plateau_tol
    {
        run_end += 1;
    }
    let raw_run_count = count_agreeing_raw_anchors(&kept[idx..run_end], curr.offset_s, plateau_tol);
    if raw_run_count > 2 {
        return None;
    }

    let eff_win_s = curr.effective_window_s(correlation_window_s);
    let max_neighbor_dt = SUPPRESSED_NEIGHBOR_MAX_WIN_MULT * eff_win_s.max(correlation_window_s);
    let run_start_t = smoothed[idx].master_time_s;
    let run_end_t = smoothed[run_end - 1].master_time_s;

    let mut neighbors: Vec<SuppressedJump> = Vec::new();

    // 1. Prior suppressed jumps already rejected in this scan.
    for &sup in suppressed_log.iter().rev() {
        if idx.saturating_sub(sup.idx) > SUPPRESSED_NEIGHBOR_MAX_IDX_DIST {
            break;
        }
        if (run_start_t - sup.master_time_s).abs() <= max_neighbor_dt {
            neighbors.push(sup);
        }
    }

    // 2. Upcoming smoothed jumps exceeding `max_jump_s` immediately after this run.
    let look_hi = (run_end + SUPPRESSED_NEIGHBOR_MAX_IDX_DIST).min(smoothed.len());
    for k in run_end..look_hi {
        let dt = (smoothed[k].master_time_s - run_end_t).abs();
        if dt > max_neighbor_dt {
            break;
        }
        let next_jump = smoothed[k].offset_s - current_offset;
        if next_jump.abs() > max_jump_s
            && !check_dominant_opening_plateau(
                smoothed,
                kept,
                k,
                plateau_tol,
                correlation_window_s,
                max_prev_plateau_count,
                max_prev_plateau_span_s,
            )
            .0
        {
            neighbors.push(SuppressedJump {
                idx: k,
                master_time_s: smoothed[k].master_time_s,
                proposed_offset_s: smoothed[k].offset_s,
                jump_s: next_jump,
            });
        }
    }

    // 3. Raw `kept` outliers exceeding `max_jump_s` inside or directly flanking this
    //    run (catches cases where the 5-wide median filter blended `> max_jump_s`
    //    anchors with an intermediate aliased anchor).
    let raw_lo = idx.saturating_sub(SUPPRESSED_NEIGHBOR_MAX_IDX_DIST);
    let raw_hi = (run_end + SUPPRESSED_NEIGHBOR_MAX_IDX_DIST).min(kept.len());
    for k in raw_lo..raw_hi {
        let raw_jump = kept[k].offset_s - current_offset;
        if raw_jump.abs() <= max_jump_s {
            continue;
        }
        let t = kept[k].master_time_s;
        let dist_t = if t < run_start_t {
            run_start_t - t
        } else if t > run_end_t {
            t - run_end_t
        } else {
            0.0
        };
        if dist_t > max_neighbor_dt {
            continue;
        }
        if check_dominant_opening_plateau(
            smoothed,
            kept,
            k,
            plateau_tol,
            correlation_window_s,
            max_prev_plateau_count,
            max_prev_plateau_span_s,
        )
        .0
        {
            continue;
        }
        neighbors.push(SuppressedJump {
            idx: k,
            master_time_s: t,
            proposed_offset_s: kept[k].offset_s,
            jump_s: raw_jump,
        });
    }

    if neighbors.is_empty() {
        return None;
    }

    // Criterion 1A: window-boundary aliasing (`|suppressed_jump - jump| ≈ k * 0.5 * W`).
    if let Some(&sup) = neighbors.iter().find(|sup| {
        is_window_alias_jump(sup.jump_s, jump, eff_win_s)
            || is_window_alias_jump(sup.jump_s, jump, correlation_window_s)
    }) {
        return Some((
            run_end,
            raw_run_count,
            sup,
            "window-aliased jump adjacent to suppressed jump",
        ));
    }

    // Criterion 1B: 1-2 isolated anchors jumping on the edge/middle of a suppressed
    // block and immediately returning to the prior plateau once the block clears.
    let mut k = run_end;
    let mut skipped = 0usize;
    while k < smoothed.len()
        && skipped < ALIAS_RETURN_LOOKAHEAD_MAX_SKIP
        && (smoothed[k].offset_s - current_offset).abs() > max_jump_s
    {
        k += 1;
        skipped += 1;
    }
    if k < smoothed.len()
        && (smoothed[k].offset_s - current_offset).abs() <= SYMMETRIC_ISLAND_PLATEAU_TOL_S
    {
        return Some((
            run_end,
            raw_run_count,
            neighbors[0],
            "short unstable jump adjacent to suppressed region returning to prior plateau",
        ));
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn is_range_adjacent_to_suppressed(
    b_lo: usize,
    b_hi: usize,
    b_start_s: f32,
    b_end_s: f32,
    plateau_offset_s: f32,
    eff_window_s: f32,
    max_jump_s: f32,
    kept: &[AnchorPoint],
    suppressed_log: &[SuppressedJump],
) -> bool {
    let max_dt = SUPPRESSED_NEIGHBOR_MAX_WIN_MULT * eff_window_s;
    let idx_lo = b_lo.saturating_sub(SUPPRESSED_NEIGHBOR_MAX_IDX_DIST);
    let idx_hi = b_hi.saturating_add(SUPPRESSED_NEIGHBOR_MAX_IDX_DIST);

    if suppressed_log.iter().any(|sup| {
        sup.idx >= idx_lo
            && sup.idx < idx_hi
            && sup.master_time_s >= b_start_s - max_dt
            && sup.master_time_s <= b_end_s + max_dt
    }) {
        return true;
    }

    let raw_hi = idx_hi.min(kept.len());
    kept[idx_lo..raw_hi].iter().any(|a| {
        (a.offset_s - plateau_offset_s).abs() > max_jump_s
            && a.master_time_s >= b_start_s - max_dt
            && a.master_time_s <= b_end_s + max_dt
    })
}

fn merged_plateau_offset(
    kept_a: &[AnchorPoint],
    off_a: f32,
    kept_c: &[AnchorPoint],
    off_c: f32,
    plateau_tol: f32,
    a_raw_anchors: usize,
    c_raw_anchors: usize,
) -> f32 {
    let mut agreeing: Vec<f64> = Vec::with_capacity(a_raw_anchors + c_raw_anchors);
    for a in kept_a {
        if (a.offset_s - off_a).abs() <= plateau_tol {
            agreeing.push(f64::from(a.offset_s));
        }
    }
    for c in kept_c {
        if (c.offset_s - off_c).abs() <= plateau_tol {
            agreeing.push(f64::from(c.offset_s));
        }
    }
    if let Some(med) = median_f64(&mut agreeing) {
        med as f32
    } else {
        let total = (a_raw_anchors + c_raw_anchors).max(1) as f64;
        ((f64::from(off_a) * a_raw_anchors as f64 + f64::from(off_c) * c_raw_anchors as f64)
            / total) as f32
    }
}

/// Defense 2: post-segmentation filter for spurious short round-trip excursions
/// (`A -> B_1..B_m -> C`, `1 <= m <= 4`) where `A` and `C` belong to the same
/// established alignment plateau (`|offset_C - offset_A| <= 0.25 s`) and the
/// intermediate excursion is too short / weakly supported to be a real sustained edit.
///
/// Fuses `A + B_1..B_m + C` into one continuous segment without cut boundaries or
/// silence insertion, while preserving sustained real compensated micro-edits
/// (`>= 4–5` consistent anchors), progressive drift steps, and permanent cuts (`A -> B`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn filter_spurious_symmetric_islands(
    segments: &mut Vec<Segment>,
    run_ranges: &mut Vec<(usize, usize)>,
    kept: &[AnchorPoint],
    suppressed_log: &[SuppressedJump],
    plateau_tol: f32,
    correlation_window_s: f32,
    max_jump_s: f32,
) -> usize {
    filter_spurious_symmetric_islands_inner(
        segments,
        run_ranges,
        kept,
        suppressed_log,
        plateau_tol,
        correlation_window_s,
        max_jump_s,
        SYMMETRIC_EXCURSION_MAX_SEGMENTS,
    )
}

#[allow(clippy::too_many_arguments)]
fn filter_spurious_symmetric_islands_inner(
    segments: &mut Vec<Segment>,
    run_ranges: &mut Vec<(usize, usize)>,
    kept: &[AnchorPoint],
    suppressed_log: &[SuppressedJump],
    plateau_tol: f32,
    correlation_window_s: f32,
    max_jump_s: f32,
    max_excursion_segments: usize,
) -> usize {
    let max_m = max_excursion_segments.max(1);
    let mut suppressed_boundaries = 0usize;

    loop {
        let mut merged_any = false;

        // Try shorter excursions first (`m = 1`, then `m = 2`, ...) so inner
        // islands collapse before any outer plateau pair is considered, preventing
        // an outer drift plateau from swallowing a legitimate intervening drift step.
        for excursion_len in 1..=max_m {
            let mut i = 0usize;
            while i + excursion_len + 1 < segments.len() {
                let j = i + excursion_len + 1;
                let seg_a = segments[i];
                let seg_c = segments[j];

                if (seg_c.donor_offset_s - seg_a.donor_offset_s).abs()
                    > SYMMETRIC_ISLAND_PLATEAU_TOL_S
                {
                    i += 1;
                    continue;
                }

                let (a_lo, a_hi) = run_ranges[i];
                let (c_lo, c_hi) = run_ranges[j];
                let a_raw_anchors = count_agreeing_raw_anchors(
                    &kept[a_lo..a_hi],
                    seg_a.donor_offset_s,
                    plateau_tol,
                );
                let c_raw_anchors = count_agreeing_raw_anchors(
                    &kept[c_lo..c_hi],
                    seg_c.donor_offset_s,
                    plateau_tol,
                );
                let flanks_strong = a_raw_anchors >= 2 && c_raw_anchors >= 2;
                let flanks_asymmetric_ok = a_raw_anchors >= 1
                    && c_raw_anchors >= 1
                    && a_raw_anchors + c_raw_anchors >= 3;
                if !flanks_strong && !flanks_asymmetric_ok {
                    i += 1;
                    continue;
                }

                let exc_start_s = segments[i + 1].master_start_s;
                let exc_end_s = segments[j - 1].master_end_s;
                let exc_duration_s = (exc_end_s - exc_start_s).max(0.0);
                let exc_lo = run_ranges[i + 1].0;
                let exc_hi = run_ranges[j - 1].1;
                let exc_eff_window_s = kept[exc_lo..exc_hi]
                    .iter()
                    .map(|a| a.effective_window_s(correlation_window_s))
                    .fold(0.0_f32, f32::max);
                let exc_eff_window_s = if exc_eff_window_s > 0.0 {
                    exc_eff_window_s
                } else {
                    correlation_window_s
                };
                let exc_adjacent_suppressed = is_range_adjacent_to_suppressed(
                    exc_lo,
                    exc_hi,
                    exc_start_s,
                    exc_end_s,
                    seg_a.donor_offset_s,
                    exc_eff_window_s,
                    max_jump_s,
                    kept,
                    suppressed_log,
                );

                let (is_spurious, total_raw_anchors, max_step_jump_s) = if excursion_len == 1 {
                    let seg_b = segments[i + 1];
                    let (b_lo, b_hi) = run_ranges[i + 1];
                    let b_raw_anchors = count_agreeing_raw_anchors(
                        &kept[b_lo..b_hi],
                        seg_b.donor_offset_s,
                        plateau_tol,
                    );
                    let delta_ab = seg_b.donor_offset_s - seg_a.donor_offset_s;
                    let delta_bc = seg_c.donor_offset_s - seg_b.donor_offset_s;
                    let min_reliable_dur_s = SYMMETRIC_ISLAND_MIN_DUR_WIN_MULT * exc_eff_window_s;
                    let spurious = if !flanks_strong {
                        // Asymmetric flank (`1` + `2+`): only collapse clearly weaker `0..1`-anchor blips.
                        b_raw_anchors <= 1
                    } else {
                        b_raw_anchors <= 2
                            || exc_duration_s < min_reliable_dur_s
                            || (b_raw_anchors <= 3
                                && (delta_ab.abs() >= SYMMETRIC_ISLAND_LARGE_JUMP_S
                                    || exc_adjacent_suppressed))
                    };
                    (spurious, b_raw_anchors, delta_ab.abs().max(delta_bc.abs()))
                } else {
                    // Multi-segment round-trip excursion (`m >= 2`):
                    // 1. Must be irreducible wrt established intermediate plateaus (`raw_k >= 2`
                    //    sitting on `A` or `C`); a stray 0–1 anchor touch of `A`/`C` inside a
                    //    noisy zigzag must NOT deadlock the outer collapse.
                    let mut irreducible = true;
                    let mut max_raw = 0usize;
                    let mut sum_raw = 0usize;
                    let mut max_dev_s = 0.0_f32;
                    let mut has_pos_dev = false;
                    let mut has_neg_dev = false;
                    for k in (i + 1)..j {
                        let off_k = segments[k].donor_offset_s;
                        let (lo_k, hi_k) = run_ranges[k];
                        let raw_k = count_agreeing_raw_anchors(&kept[lo_k..hi_k], off_k, plateau_tol);
                        if raw_k >= 2
                            && ((off_k - seg_a.donor_offset_s).abs() <= plateau_tol
                                || (off_k - seg_c.donor_offset_s).abs() <= plateau_tol)
                        {
                            irreducible = false;
                            break;
                        }
                        max_raw = max_raw.max(raw_k);
                        sum_raw += raw_k;
                        let dev = off_k - seg_a.donor_offset_s;
                        max_dev_s = max_dev_s.max(dev.abs());
                        if dev > plateau_tol {
                            has_pos_dev = true;
                        } else if dev < -plateau_tol {
                            has_neg_dev = true;
                        }
                    }

                    let mut max_step = 0.0_f32;
                    let mut sign_reversals = 0usize;
                    let mut prev_sign = 0i8;
                    for k in i..j {
                        let step = segments[k + 1].donor_offset_s - segments[k].donor_offset_s;
                        max_step = max_step.max(step.abs());
                        let sign = if step > plateau_tol {
                            1
                        } else if step < -plateau_tol {
                            -1
                        } else {
                            0
                        };
                        if sign != 0 {
                            if prev_sign != 0 && sign != prev_sign {
                                sign_reversals += 1;
                            }
                            prev_sign = sign;
                        }
                    }

                    let has_zigzag = (has_pos_dev && has_neg_dev) || sign_reversals >= 2;
                    let min_reliable_dur_s = SYMMETRIC_ISLAND_MIN_DUR_WIN_MULT * exc_eff_window_s;
                    let spurious = irreducible
                        && if !flanks_strong {
                            max_raw <= 1
                                && exc_duration_s
                                    <= SYMMETRIC_MULTI_WEAK_EXCURSION_MAX_DUR_WIN_MULT
                                        * exc_eff_window_s
                        } else {
                            max_raw <= 3
                                && ((max_raw <= 1
                                    && exc_duration_s
                                        <= SYMMETRIC_MULTI_WEAK_EXCURSION_MAX_DUR_WIN_MULT
                                            * exc_eff_window_s)
                                    || (max_raw <= 2
                                        && exc_duration_s
                                            <= SYMMETRIC_MULTI_EXCURSION_MAX_DUR_WIN_MULT
                                                * exc_eff_window_s)
                                    || (exc_duration_s
                                        <= SYMMETRIC_MULTI_ZIGZAG_MAX_DUR_WIN_MULT
                                            * exc_eff_window_s
                                        && (has_zigzag
                                            || max_step >= SYMMETRIC_MULTI_SIGNIFICANT_JUMP_S
                                            || max_dev_s >= SYMMETRIC_MULTI_SIGNIFICANT_JUMP_S
                                            || exc_adjacent_suppressed
                                            || exc_duration_s < min_reliable_dur_s)))
                        };
                    (spurious, sum_raw, max_step)
                };

                if !is_spurious {
                    i += 1;
                    continue;
                }

                let merged_offset = merged_plateau_offset(
                    &kept[a_lo..a_hi],
                    seg_a.donor_offset_s,
                    &kept[c_lo..c_hi],
                    seg_c.donor_offset_s,
                    plateau_tol,
                    a_raw_anchors,
                    c_raw_anchors,
                );

                tracing::warn!(
                    excursion_segments = excursion_len,
                    excursion_start_s = format!("{:.3}", exc_start_s),
                    excursion_end_s = format!("{:.3}", exc_end_s),
                    excursion_duration_s = format!("{:.2}", exc_duration_s),
                    excursion_raw_anchors = total_raw_anchors,
                    max_step_jump_s = format!("{:.4}", max_step_jump_s),
                    plateau_a_offset_s = format!("{:+.4}", seg_a.donor_offset_s),
                    plateau_c_offset_s = format!("{:+.4}", seg_c.donor_offset_s),
                    merged_offset_s = format!("{:+.4}", merged_offset),
                    adjacent_suppressed = exc_adjacent_suppressed,
                    "suppressing spurious short round-trip offset excursion — merging into continuous plateau"
                );

                segments[i] = Segment {
                    master_start_s: seg_a.master_start_s,
                    master_end_s: seg_c.master_end_s,
                    donor_offset_s: merged_offset,
                };
                run_ranges[i] = (a_lo, c_hi);
                segments.drain((i + 1)..=j);
                run_ranges.drain((i + 1)..=j);
                suppressed_boundaries += excursion_len + 1;
                merged_any = true;
            }
        }

        if !merged_any {
            break;
        }
    }

    suppressed_boundaries
}

/// Defense 3: discard an isolated terminal anchor jump at the end of the episode
/// (last segment, where no subsequent plateau exists to confirm or refute the shift).
///
/// Only triggers when:
/// - `|delta_s| > 1.0 s` relative to the previous segment (small terminal adjustments
///   `<= 1.0 s` are always preserved);
/// - the terminal segment is backed by `<= 1` raw agreeing anchor (accounting for the
///   5-wide median kernel lookback so genuine `>= 2`-anchor cuts near the end are
///   always preserved);
/// - at least one earlier segment is a stable plateau (`>= 2` raw agreeing anchors).
///
/// Extends the prior segment to `master_duration_s` without altering `suppressed_jumps`
/// diagnostics or blocking post-EOF tail filling under `--fill-extended-scenes`.
fn filter_isolated_terminal_anchor_jump(
    segments: &mut Vec<Segment>,
    run_ranges: &mut Vec<(usize, usize)>,
    kept: &[AnchorPoint],
    plateau_tol: f32,
) -> usize {
    let mut discarded = 0usize;
    while segments.len() >= 2 {
        let last_idx = segments.len() - 1;
        let prev_idx = last_idx - 1;
        let seg_prev = segments[prev_idx];
        let seg_last = segments[last_idx];
        let delta = seg_last.donor_offset_s - seg_prev.donor_offset_s;

        if delta.abs() <= TERMINAL_ISOLATED_ANCHOR_MIN_JUMP_S {
            break;
        }

        let has_stable_prior_plateau = (0..last_idx).any(|k| {
            let (lo, hi) = run_ranges[k];
            count_agreeing_raw_anchors(&kept[lo..hi], segments[k].donor_offset_s, plateau_tol) >= 2
        });
        if !has_stable_prior_plateau {
            break;
        }

        let prev_lo = run_ranges[prev_idx].0;
        let (last_lo, last_hi) = run_ranges[last_idx];
        let scan_lo = last_lo.saturating_sub(TERMINAL_MEDIAN_LOOKBACK).max(prev_lo);
        let terminal_raw_anchors = count_agreeing_raw_anchors(
            &kept[scan_lo..last_hi],
            seg_last.donor_offset_s,
            plateau_tol,
        );

        if terminal_raw_anchors > TERMINAL_ISOLATED_ANCHOR_MAX_RAW {
            break;
        }

        tracing::warn!(
            terminal_start_s = format!("{:.3}", seg_last.master_start_s),
            terminal_end_s = format!("{:.3}", seg_last.master_end_s),
            terminal_offset_s = format!("{:+.4}", seg_last.donor_offset_s),
            prev_offset_s = format!("{:+.4}", seg_prev.donor_offset_s),
            delta_s = format!("{:+.4}", delta),
            terminal_raw_anchors,
            "discarding isolated terminal anchor jump — extending prior stable plateau to end of master"
        );

        segments[prev_idx].master_end_s = seg_last.master_end_s;
        run_ranges[prev_idx].1 = last_hi;
        segments.pop();
        run_ranges.pop();
        discarded += 1;
    }
    discarded
}

/// Minimum master-silence width (seconds) required to shield a post-refinement
/// symmetric island from PCM auditing (prevents incidental micro-pauses under
/// `--silence-min-ms 30` from shielding noise blips).
const POST_REFINE_SHIELD_MIN_SILENCE_S: f64 = 0.25;

/// Maximum distance (seconds) from a refined boundary for a master silence to
/// count as a post-refinement shield against PCM auditing.
const POST_REFINE_SHIELD_MAX_DIST_S: f64 = 10.0;

/// Maximum excursion duration (in multiples of `eff_window_s`) eligible for
/// post-refinement full collapse when unanchored in master silences.
const POST_REFINE_UNANCHORED_MAX_DUR_WIN_MULT: f32 = 2.0;

/// Maximum refined duration (seconds) of a 1-segment micro-island eligible for
/// neighbor absorption when flanking offsets differ by `(plateau_tol, 0.25 s]`.
const POST_REFINE_MICRO_ISLAND_MAX_DUR_S: f32 = 15.0;

/// Minimum median waveform correlation margin over the outer plateau required
/// to confirm an unanchored post-refinement island via PCM.
const POST_REFINE_PCM_WAVE_MARGIN: f64 = 0.08;

/// Maximum allowed envelope correlation drop (`audit_seg.env_r - audit_ref.env_r`)
/// when confirming an unanchored post-refinement island via `wave_wins`.
/// Guards against periodicity/phase false positives where waveform correlation rises
/// slightly while the macro amplitude envelope degrades sharply against the reference.
const POST_REFINE_PCM_WAVE_MAX_ENV_DROP: f32 = 0.05;

/// Minimum envelope correlation margin over the outer plateau required to
/// confirm an unanchored post-refinement island under phase-dispersed codecs.
const POST_REFINE_PCM_ENV_MARGIN: f64 = 0.15;

fn compute_post_refine_merged_offset(
    anchors: &[AnchorPoint],
    min_confidence: f32,
    seg_a: Segment,
    seg_c: Segment,
    default_window_s: f32,
    plateau_tol: f32,
) -> f32 {
    if !anchors.is_empty() {
        let mut kept_a = Vec::new();
        let mut kept_c = Vec::new();
        for &a in anchors {
            if !anchor_passes_quality(a, min_confidence) {
                continue;
            }
            let center = a.master_time_s + a.effective_window_s(default_window_s) * 0.5;
            if center >= seg_a.master_start_s
                && center <= seg_a.master_end_s
                && (a.offset_s - seg_a.donor_offset_s).abs() <= plateau_tol
            {
                kept_a.push(a);
            } else if center >= seg_c.master_start_s
                && center <= seg_c.master_end_s
                && (a.offset_s - seg_c.donor_offset_s).abs() <= plateau_tol
            {
                kept_c.push(a);
            }
        }
        if !kept_a.is_empty() || !kept_c.is_empty() {
            return merged_plateau_offset(
                &kept_a,
                seg_a.donor_offset_s,
                &kept_c,
                seg_c.donor_offset_s,
                plateau_tol,
                kept_a.len(),
                kept_c.len(),
            );
        }
    }
    let dur_a = (seg_a.master_end_s - seg_a.master_start_s).max(0.5);
    let dur_c = (seg_c.master_end_s - seg_c.master_start_s).max(0.5);
    (seg_a.donor_offset_s * dur_a + seg_c.donor_offset_s * dur_c) / (dur_a + dur_c)
}

#[derive(Debug, Clone, Copy)]
struct PcmConfirmDiag {
    audit_seg: SegmentPcmAudit,
    audit_ref: SegmentPcmAudit,
    wave_wins: bool,
    env_wins: bool,
    confirmed: bool,
}

impl PcmConfirmDiag {
    fn summary(&self) -> String {
        format!(
            "confirmed={}(wave={},env={}) seg[act={},med={:.3},p75={:.3},hi={:.2},env={:.3},fast={},envp={}] ref[act={},med={:.3},p75={:.3},env={:.3}] d_med={:+.3} d_env={:+.3}",
            self.confirmed,
            self.wave_wins,
            self.env_wins,
            self.audit_seg.active_blocks,
            self.audit_seg.med_abs_r,
            self.audit_seg.p75_abs_r,
            self.audit_seg.frac_hi,
            self.audit_seg.env_r,
            self.audit_seg.passes_fast_pcm(),
            self.audit_seg.passes_envelope_pcm(),
            self.audit_ref.active_blocks,
            self.audit_ref.med_abs_r,
            self.audit_ref.p75_abs_r,
            self.audit_ref.env_r,
            self.audit_seg.med_abs_r - self.audit_ref.med_abs_r,
            self.audit_seg.env_r - self.audit_ref.env_r,
        )
    }
}

fn eval_pcm_confirms_segment_over_ref<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    seg: Segment,
    ref_offset_s: f32,
    donor_scale_ratio: f64,
) -> PcmConfirmDiag {
    let audit_seg = audit_segment_pcm(master, donor, sample_rate, seg, donor_scale_ratio);
    let audit_ref = audit_segment_pcm(
        master,
        donor,
        sample_rate,
        Segment {
            donor_offset_s: ref_offset_s,
            ..seg
        },
        donor_scale_ratio,
    );

    let env_not_degraded = if audit_seg.active_blocks >= 6 && audit_ref.active_blocks >= 6 {
        (audit_seg.env_r - audit_ref.env_r) >= -f64::from(POST_REFINE_PCM_WAVE_MAX_ENV_DROP)
    } else {
        true
    };
    let wave_wins = audit_seg.passes_fast_pcm()
        && audit_seg.med_abs_r >= audit_ref.med_abs_r + POST_REFINE_PCM_WAVE_MARGIN
        && env_not_degraded;
    let env_wins = audit_seg.passes_envelope_pcm()
        && audit_seg.env_r >= audit_ref.env_r + POST_REFINE_PCM_ENV_MARGIN;
    PcmConfirmDiag {
        audit_seg,
        audit_ref,
        wave_wins,
        env_wins,
        confirmed: wave_wins || env_wins,
    }
}

fn post_refine_neighbor_pcm_score(audit: &SegmentPcmAudit) -> f64 {
    if audit.active_blocks == 0 {
        return -1.0;
    }
    audit.med_abs_r + 0.35 * audit.p75_abs_r + 0.25 * audit.env_r.max(0.0)
}

fn prune_accepted_extended_jumps(
    accepted: &mut Vec<AcceptedExtendedJumpDiag>,
    removed_boundary_times: &[f32],
) {
    if accepted.is_empty() || removed_boundary_times.is_empty() {
        return;
    }
    accepted.retain(|ext| {
        !removed_boundary_times
            .iter()
            .any(|&bt| (ext.master_time_s - bt).abs() <= 1.0)
    });
}

/// Suppress short unconfirmed symmetric offset islands (`A -> B -> C`) in non-linear
/// active-interval mode where `A` and `C` share the exact same plateau offset
/// (`<= 0.18 s`), `B` is a short (`< 6.0 s`) small-excursion (`0.18..3.0 s`) blip
/// directly bridging `A` and `C` (`gap_ab < 2.0 s`, `gap_bc < 2.0 s`), and `B` fails
/// continuous full-rate GCC-PHAT waveform verification.
///
/// Merging `A + B + C` into one continuous segment eliminates false micro-splices and
/// negative-delta digital-silence holes created when a fade-out ramp briefly aliases an
/// adjacent offset before returning to the true plateau (e.g. `05:14..05:18`).
fn suppress_unconfirmed_non_linear_symmetric_islands<S: AnchorSample>(
    segments: &mut Vec<Segment>,
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    donor_scale_ratio: f64,
) -> usize {
    const PLATEAU_TOL_S: f32 = 0.18;
    const MAX_ISLAND_JUMP_S: f32 = 3.0;
    const MAX_ISLAND_DUR_S: f32 = 6.0;
    const MAX_FLANK_GAP_S: f32 = 5.0;
    const MAX_TOTAL_SPAN_S: f32 = 8.5;

    let mut merged_count = 0usize;
    let mut i = 0usize;
    while i + 2 < segments.len() {
        let seg_a = segments[i];
        let seg_b = segments[i + 1];
        let seg_c = segments[i + 2];

        let plateau_diff = (seg_c.donor_offset_s - seg_a.donor_offset_s).abs();
        let jump_ab = (seg_b.donor_offset_s - seg_a.donor_offset_s).abs();
        let dur_b = (seg_b.master_end_s - seg_b.master_start_s).max(0.0);
        let gap_ab = (seg_b.master_start_s - seg_a.master_end_s).max(0.0);
        let gap_bc = (seg_c.master_start_s - seg_b.master_end_s).max(0.0);
        let total_span = (seg_c.master_start_s - seg_a.master_end_s).max(0.0);

        if plateau_diff <= PLATEAU_TOL_S
            && jump_ab > PLATEAU_TOL_S
            && jump_ab <= MAX_ISLAND_JUMP_S
            && dur_b < MAX_ISLAND_DUR_S
            && gap_ab < MAX_FLANK_GAP_S
            && gap_bc < MAX_FLANK_GAP_S
            && total_span <= MAX_TOTAL_SPAN_S
            && !super::global_map::verify_segment_gcc_phat_continuous(
                master,
                donor,
                sample_rate,
                donor_scale_ratio,
                seg_b,
            )
        {
            let dur_a = (seg_a.master_end_s - seg_a.master_start_s).max(0.5);
            let dur_c = (seg_c.master_end_s - seg_c.master_start_s).max(0.5);
            let merged_offset =
                (seg_a.donor_offset_s * dur_a + seg_c.donor_offset_s * dur_c) / (dur_a + dur_c);

            tracing::info!(
                island_start_s = format!("{:.3}", seg_b.master_start_s),
                island_end_s = format!("{:.3}", seg_b.master_end_s),
                island_dur_s = format!("{:.2}", dur_b),
                island_offset_s = format!("{:+.4}", seg_b.donor_offset_s),
                plateau_offset_s = format!("{:+.4}", merged_offset),
                gap_ab_s = format!("{:.3}", gap_ab),
                gap_bc_s = format!("{:.3}", gap_bc),
                "suppressing unconfirmed non-linear symmetric offset island — merging A + B + C"
            );

            segments[i] = Segment {
                master_start_s: seg_a.master_start_s,
                master_end_s: seg_c.master_end_s,
                donor_offset_s: merged_offset,
            };
            segments.drain((i + 1)..=(i + 2));
            merged_count += 1;
            continue;
        }
        i += 1;
    }
    merged_count
}

fn median_filter_offsets(anchors: &[AnchorPoint], k: usize) -> Vec<AnchorPoint> {
    let half = k / 2;
    let n = anchors.len();
    let mut out = Vec::with_capacity(n);
    let mut buf = Vec::with_capacity(k);
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        buf.clear();
        buf.extend(anchors[lo..hi].iter().map(|a| a.offset_s));
        buf.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = buf[buf.len() / 2];
        out.push(AnchorPoint {
            master_time_s: anchors[i].master_time_s,
            offset_s: median,
            confidence: anchors[i].confidence,
            window_s: anchors[i].window_s,
            peak_to_second_ratio: anchors[i].peak_to_second_ratio,
        });
    }
    out
}

/// Normalized Pearson cross-correlation of `master[master_start..+window]` against
/// `donor` at `offset_s` (supporting optional linear drift scale `donor_scale_ratio`,
/// decimation `step`, and small micro-lag tolerance `±2` samples when `|r| < 0.35`).
/// Returns `(signed_corr, master_msq)` where `signed_corr` is `NEG_INFINITY` when
/// the donor slice falls outside its buffer.
#[allow(clippy::too_many_arguments)]
fn corr_at_lag_with_energy<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    master_start: usize,
    offset_s: f32,
    sample_rate: u32,
    is_scaled: bool,
    donor_scale_ratio: f64,
    window: usize,
    step: usize,
) -> (f32, f64) {
    if master_start + window > master.len() || donor.len() < 2 || window == 0 {
        return (f32::NEG_INFINITY, 0.0);
    }
    let step = step.max(1);
    let count = (window + step - 1) / step;
    if count == 0 {
        return (f32::NEG_INFINITY, 0.0);
    }
    let saa = S::sum_sq_strided(&master[master_start..], window, step);
    let m_msq = saa / count as f64;

    let eval_lag = |dlag: i64| -> Option<f32> {
        if is_scaled {
            let inv_ratio = 1.0 / donor_scale_ratio;
            let off_samps = f64::from(offset_s) * f64::from(sample_rate) + dlag as f64;
            let start_d = (master_start as f64 + off_samps) * inv_ratio;
            let end_d = ((master_start + window - 1) as f64 + off_samps) * inv_ratio;
            if start_d < 0.0 || end_d < 0.0 || (end_d.ceil() as usize) >= donor.len() {
                return None;
            }
            let mut sab = 0.0_f64;
            let mut sbb = 0.0_f64;
            let mut j = 0usize;
            while j < window {
                let a = master[master_start + j].to_f32() as f64;
                let d = ((master_start + j) as f64 + off_samps) * inv_ratio;
                let idx = d.floor() as usize;
                let frac = d - idx as f64;
                let b = donor[idx].to_f32() as f64 * (1.0 - frac)
                    + donor[idx + 1].to_f32() as f64 * frac;
                sab += a * b;
                sbb += b * b;
                j += step;
            }
            let denom = (saa * sbb).sqrt();
            Some(if denom < 1e-12 {
                0.0
            } else {
                (sab / denom) as f32
            })
        } else {
            let lag_samps = (f64::from(offset_s) * f64::from(sample_rate)).round() as i64 + dlag;
            let d_start_i = master_start as i64 + lag_samps;
            if d_start_i < 0 {
                return None;
            }
            let d_start = d_start_i as usize;
            if d_start + window > donor.len() {
                return None;
            }
            let (sbb, sab) =
                S::sum_bb_ab_strided(&master[master_start..], &donor[d_start..], window, step);
            let denom = (saa * sbb).sqrt();
            Some(if denom < 1e-12 {
                0.0
            } else {
                (sab / denom) as f32
            })
        }
    };

    let Some(mut best_r) = eval_lag(0) else {
        return (f32::NEG_INFINITY, m_msq);
    };
    if best_r.abs() < 0.35 && saa > 1e-12 {
        for dlag in [-2_i64, 2_i64] {
            if let Some(r) = eval_lag(dlag) {
                if r.abs() > best_r.abs() {
                    best_r = r;
                }
            }
        }
    }
    (best_r, m_msq)
}

// Coarse-to-fine local GCC-PHAT probe parameters: evaluates 4..6 short
// sub-windows (~4s–6s) across the uncertain transition interval between
// adjacent confirmed anchors. Phase-invariant and broadband (speech + SFX).
const LOCAL_PHAT_WIN_MIN_S: f32 = 4.0;
const LOCAL_PHAT_WIN_MAX_S: f32 = 6.0;
const LOCAL_PHAT_PROBE_MARGIN_S: f32 = 0.08;
const LOCAL_PHAT_MIN_CONF: f32 = 4.5;
const LOCAL_PHAT_WIN_RATIO: f32 = 1.15;
const LOCAL_PHAT_DISAGREEMENT_LIMIT_S: f32 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeSide {
    A,
    B,
}

#[derive(Debug, Default)]
struct LocalPhatResult {
    refined_s: Option<f32>,
    last_a_center: Option<f32>,
    first_b_center: Option<f32>,
}

/// Reusable FFT scratch buffers for `local_phat_coarse_to_fine_with_scratch` so
/// Pass 1, Pass 2, and subsequent boundaries on the same thread avoid allocating
/// ~3.1 MiB of fresh zeroed vectors per call.
#[derive(Default)]
struct LocalPhatScratch {
    time_buf: Vec<f32>,
    master_spec: Vec<Complex<f32>>,
    donor_spec: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    scaled_buf: Vec<f32>,
}

impl LocalPhatScratch {
    fn prepare(&mut self, fft_len: usize, spec_len: usize, scratch_len: usize) {
        let zero = Complex::new(0.0_f32, 0.0);
        if self.time_buf.len() != fft_len {
            self.time_buf.clear();
            self.time_buf.resize(fft_len, 0.0);
        }
        if self.master_spec.len() != spec_len {
            self.master_spec.clear();
            self.master_spec.resize(spec_len, zero);
        }
        if self.donor_spec.len() != spec_len {
            self.donor_spec.clear();
            self.donor_spec.resize(spec_len, zero);
        }
        if self.scratch.len() != scratch_len {
            self.scratch.clear();
            self.scratch.resize(scratch_len, zero);
        }
    }
}

/// Evaluate 4 to 6 short (~4s–6s) GCC-PHAT sub-windows inside the uncertain
/// interval between the last reliable anchor of `seg[i]` and the first reliable
/// anchor of `seg[i+1]`. Works equally well on dialog and broadband SFX/explosions
/// and is invariant to codec phase shifts.
#[allow(clippy::too_many_arguments)]
fn local_phat_coarse_to_fine_with_scratch<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    original: f32,
    half_hop_s: f32,
    scaled_lo: f32,
    scaled_hi: f32,
    seg_lo_bound: f32,
    seg_hi_bound: f32,
    guard: Option<BoundaryAnchorGuard>,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    phat_scratch: &mut LocalPhatScratch,
) -> LocalPhatResult {
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let hi_cap = seg_hi_bound.min(master_dur_s);
    if hi_cap <= seg_lo_bound + 2.0 {
        return LocalPhatResult::default();
    }

    // Choose sub-window duration in [4s, 6s] when interval permits (gracefully
    // shrinking on short synthetic signals).
    let raw_span = match guard {
        Some(g) => (g.next_anchor_center_s() - g.prev_anchor_center_s()).max(0.0),
        None => half_hop_s * 2.0,
    }
    .max(scaled_hi - scaled_lo);
    let mut sub_win_s = if raw_span >= 18.0 {
        LOCAL_PHAT_WIN_MAX_S
    } else if raw_span >= 12.0 {
        5.0
    } else {
        LOCAL_PHAT_WIN_MIN_S
    };

    let (uncertain_lo, uncertain_hi) = match guard {
        Some(g) => {
            let lo = (g.prev_anchor_center_s().min(original) - sub_win_s)
                .min(scaled_lo)
                .max(seg_lo_bound);
            let hi = (g.next_anchor_center_s().max(original) + sub_win_s)
                .max(scaled_hi)
                .min(hi_cap);
            (lo, hi)
        }
        None => {
            let lo = (original - half_hop_s - sub_win_s)
                .min(scaled_lo)
                .max(seg_lo_bound);
            let hi = (original + half_hop_s + sub_win_s)
                .max(scaled_hi)
                .min(hi_cap);
            (lo, hi)
        }
    };

    let span = (uncertain_hi - uncertain_lo).max(0.0);
    if span < 3.0 {
        return LocalPhatResult::default();
    }
    sub_win_s = sub_win_s.min(span * 0.45).max(1.5);
    let pass1_probes = ((span / sub_win_s).ceil() as usize).clamp(6, 12);

    let pass1 = run_local_phat_probes(
        master,
        donor,
        sample_rate,
        uncertain_lo,
        uncertain_hi,
        sub_win_s,
        pass1_probes,
        off_a,
        off_b,
        donor_scale_ratio,
        phat_scratch,
    );

    // If pass 1 found a clean transition whose bracket is still wider than 3s
    // (e.g. a wide gap between anchors), run one quick 4-probe local refinement
    // with 4s sub-windows to tighten precision to ~1–2s.
    if let (Some(la), Some(fb)) = (pass1.last_a_center, pass1.first_b_center) {
        if fb - la > 3.0 {
            let fine_win = LOCAL_PHAT_WIN_MIN_S.min((hi_cap - seg_lo_bound) * 0.4).max(1.5);
            let r_lo = (la - fine_win * 0.5).max(seg_lo_bound);
            let r_hi = (fb + fine_win * 0.5).min(hi_cap);
            if r_hi - r_lo > fine_win + 0.5 {
                let pass2 = run_local_phat_probes(
                    master,
                    donor,
                    sample_rate,
                    r_lo,
                    r_hi,
                    fine_win,
                    4,
                    off_a,
                    off_b,
                    donor_scale_ratio,
                    phat_scratch,
                );
                if pass2.refined_s.is_some() {
                    return pass2;
                }
            }
        }
    }

    pass1
}

#[allow(clippy::too_many_arguments)]
fn run_local_phat_probes<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    lo_s: f32,
    hi_s: f32,
    sub_win_s: f32,
    num_probes: usize,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    phat_scratch: &mut LocalPhatScratch,
) -> LocalPhatResult {
    let sr = sample_rate as f32;
    let win_samps = (sub_win_s * sr).round() as usize;
    if win_samps < 64 || master.len() < win_samps || donor.len() < win_samps {
        return LocalPhatResult::default();
    }

    let max_start_s = (hi_s - sub_win_s).min((master.len() - win_samps) as f32 / sr);
    let min_start_s = lo_s.max(0.0);
    if max_start_s <= min_start_s {
        return LocalPhatResult::default();
    }

    let count = num_probes.clamp(4, 12);
    let probe_margin_samps = (LOCAL_PHAT_PROBE_MARGIN_S * sr).round() as usize;
    let donor_probe_len = win_samps + 2 * probe_margin_samps;
    let lag_tol_s = ((off_b - off_a).abs() * 0.4).clamp(0.005, 0.04);
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;

    let engine = PhatEngine::new(win_samps, donor_probe_len, sample_rate);
    phat_scratch.prepare(engine.fft_len(), engine.spectrum_len(), engine.scratch_len());
    let LocalPhatScratch {
        time_buf,
        master_spec,
        donor_spec,
        scratch,
        scaled_buf,
    } = phat_scratch;

    let mut classified: Vec<(f32, ProbeSide)> = Vec::with_capacity(count);

    for k in 0..count {
        let frac = if count > 1 {
            k as f32 / (count - 1) as f32
        } else {
            0.5
        };
        let start_s = min_start_s + frac * (max_start_s - min_start_s);
        let master_start = (start_s * sr).round() as usize;
        if master_start + win_samps > master.len() {
            continue;
        }
        let center_s = (master_start as f32 + win_samps as f32 * 0.5) / sr;
        let master_slice = &master[master_start..master_start + win_samps];

        engine.prepare_master_spectrum(master_slice, time_buf, master_spec, scratch);

        let score_a = score_probe_offset(
            &engine,
            win_samps,
            master_spec,
            donor,
            master_start,
            off_a,
            probe_margin_samps,
            donor_probe_len,
            lag_tol_s,
            sr,
            is_scaled,
            donor_scale_ratio,
            scaled_buf,
            time_buf,
            donor_spec,
            scratch,
        );
        let score_b = score_probe_offset(
            &engine,
            win_samps,
            master_spec,
            donor,
            master_start,
            off_b,
            probe_margin_samps,
            donor_probe_len,
            lag_tol_s,
            sr,
            is_scaled,
            donor_scale_ratio,
            scaled_buf,
            time_buf,
            donor_spec,
            scratch,
        );

        if score_a >= LOCAL_PHAT_MIN_CONF && score_a >= score_b * LOCAL_PHAT_WIN_RATIO {
            classified.push((center_s, ProbeSide::A));
        } else if score_b >= LOCAL_PHAT_MIN_CONF && score_b >= score_a * LOCAL_PHAT_WIN_RATIO {
            classified.push((center_s, ProbeSide::B));
        }
    }

    if classified.is_empty() {
        return LocalPhatResult::default();
    }

    let has_a = classified.iter().any(|&(_, s)| s == ProbeSide::A);
    let has_b = classified.iter().any(|&(_, s)| s == ProbeSide::B);
    if !has_a {
        return LocalPhatResult {
            refined_s: None,
            last_a_center: None,
            first_b_center: classified.first().map(|&(t, _)| t),
        };
    }
    if !has_b {
        return LocalPhatResult {
            refined_s: None,
            last_a_center: classified.last().map(|&(t, _)| t),
            first_b_center: None,
        };
    }

    // Pick the split index `split` (1..classified.len()) maximizing A's on the left
    // and B's on the right, making the transition immune to an isolated noisy probe.
    let mut best_split = 1usize;
    let mut best_score = 0usize;
    for split in 1..classified.len() {
        let a_left = classified[..split]
            .iter()
            .filter(|&&(_, s)| s == ProbeSide::A)
            .count();
        let b_right = classified[split..]
            .iter()
            .filter(|&&(_, s)| s == ProbeSide::B)
            .count();
        let score = a_left + b_right;
        if score > best_score {
            best_score = score;
            best_split = split;
        }
    }

    let last_a = classified[..best_split]
        .iter()
        .rev()
        .find(|&&(_, s)| s == ProbeSide::A)
        .map(|&(t, _)| t);
    let first_b = classified[best_split..]
        .iter()
        .find(|&&(_, s)| s == ProbeSide::B)
        .map(|&(t, _)| t);
    let refined_s = match (last_a, first_b) {
        (Some(a), Some(b)) if b >= a => Some((a + b) * 0.5),
        _ => None,
    };

    LocalPhatResult {
        refined_s,
        last_a_center: last_a,
        first_b_center: first_b,
    }
}

#[allow(clippy::too_many_arguments)]
fn score_probe_offset<S: AnchorSample>(
    engine: &PhatEngine,
    win_samps: usize,
    master_spec: &[Complex<f32>],
    donor: &[S],
    master_start: usize,
    expected_offset_s: f32,
    probe_margin_samps: usize,
    donor_probe_len: usize,
    lag_tol_s: f32,
    sr: f32,
    is_scaled: bool,
    donor_scale_ratio: f64,
    scaled_buf: &mut Vec<f32>,
    time_buf: &mut Vec<f32>,
    donor_spec: &mut Vec<Complex<f32>>,
    scratch: &mut Vec<Complex<f32>>,
) -> f32 {
    let off_samps = (f64::from(expected_offset_s) * f64::from(sr)).round() as i64;
    let target_start = master_start as i64 + off_samps - probe_margin_samps as i64;
    let donor_start = target_start.max(0) as usize;

    let res = if is_scaled {
        let inv_ratio = 1.0 / donor_scale_ratio;
        let max_scaled_len = ((donor.len().saturating_sub(1) as f64) * donor_scale_ratio).floor();
        if max_scaled_len <= donor_start as f64 + win_samps as f64 {
            return 0.0;
        }
        let avail_end = (donor_start + donor_probe_len).min(max_scaled_len as usize);
        if avail_end <= donor_start + win_samps {
            return 0.0;
        }
        let len = avail_end - donor_start;
        scaled_buf.resize(len, 0.0_f32);
        for (i, dst) in scaled_buf.iter_mut().enumerate() {
            let d = (donor_start + i) as f64 * inv_ratio;
            let idx = d.floor() as usize;
            let frac = (d - idx as f64) as f32;
            *dst = donor[idx].to_f32() * (1.0 - frac) + donor[idx + 1].to_f32() * frac;
        }
        engine.locate_with_master_spectrum(
            win_samps,
            master_spec,
            scaled_buf.as_slice(),
            time_buf,
            donor_spec,
            scratch,
        )
    } else {
        let donor_end = (donor_start + donor_probe_len).min(donor.len());
        if donor_end <= donor_start + win_samps {
            return 0.0;
        }
        engine.locate_with_master_spectrum(
            win_samps,
            master_spec,
            &donor[donor_start..donor_end],
            time_buf,
            donor_spec,
            scratch,
        )
    };
    let measured_offset_s =
        ((donor_start as f64 + f64::from(res.donor_offset_exact) - master_start as f64)
            / f64::from(sr)) as f32;
    if (measured_offset_s - expected_offset_s).abs() <= lag_tol_s {
        res.confidence
    } else {
        0.0
    }
}

const FINE_WINDOW_MAX_S: f32 = 4.0;
const FINE_WINDOW_MIN_S: f32 = 0.5;
const FINE_HOP_S: f32 = 0.25;
const QUIET_SUBWIN_S: f32 = 1.5;
const DEFAULT_REFINE_SILENCE_DB: f32 = -45.0;
const QUIET_FOLEY_FLOOR_MAX_DB: f32 = -48.0;
const MIN_SCALED_HALF_BRACKET_S: f32 = 15.0;
const NEUTRAL_GAP_MIN_S: f32 = 1.0;
const VALLEY_SEARCH_PAD_S: f32 = 1.5;
const VALLEY_BIN_S: f32 = 0.10;
const FINE_MIN_CORR: f32 = 0.12;
const FINE_WIN_RATIO: f32 = 1.30;
const FINE_MIN_MARGIN: f32 = 0.05;

// Sub-frame second-pass parameters: tighter window + 5x finer hop, called inside the
// narrow [last_a_center, first_b_center] subrange that the coarse pass identified.
const SUBFRAME_WINDOW_S: f32 = 1.0;
const SUBFRAME_HOP_S: f32 = 0.05;
const SUBFRAME_PAD_S: f32 = 0.5;
/// If sub-frame disagrees with coarse refinement by more than this, the transition
/// zone is structurally ambiguous (multiple cuts, intermediate offset) — keep coarse.
const SUBFRAME_DISAGREEMENT_LIMIT_S: f32 = 1.0;

// Bracket-extension parameters: when a coarse pass returns inconclusive because one
// side never won inside the bracket, the true cut is *past* the bracket. The W/2
// midpoint can be pulled wildly off by PHAT energy bias when one side of the cut has
// dramatically louder content than the other — the anchor offset flips at a different
// crossover than the 50%-content rule predicts. Adaptive extension finds the actual
// cut without trusting the midpoint.
const BRACKET_EXTEND_STEP_S: f32 = 5.0;
const BRACKET_EXTEND_MAX_S: f32 = 30.0;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TracePoint {
    pub master_t_s: f32,
    pub s_a: f32,
    pub s_b: f32,
}

/// Full diagnostic record of one boundary refinement: the coarse-pass trace, the
/// sub-frame pass result, and the bracket geometry. Dumped to `transition_traces.json`
/// when --keep-temp is on, so we can read what the algorithm "saw" at each transition.
#[derive(Debug, Clone, Serialize)]
pub struct BoundaryTrace {
    pub boundary_idx: usize,
    pub coarse_boundary_s: f32,
    pub bracket_s: (f32, f32),
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refined_local_phat_s: Option<f32>,
    pub refined_coarse_s: Option<f32>,
    pub refined_subframe_s: Option<f32>,
    pub last_a_center_s: Option<f32>,
    pub first_b_center_s: Option<f32>,
    pub trace: Vec<TracePoint>,
    pub subframe_trace: Vec<TracePoint>,
}

#[derive(Debug, Default)]
struct RefineResult {
    refined_s: Option<f32>,
    last_a_center: Option<f32>,
    first_b_center: Option<f32>,
    trace: Vec<TracePoint>,
}

/// Parametrized fine sweep over `[bracket_start_s, bracket_end_s]` performing direct
/// 2-hypothesis (`offset_a_s` vs `offset_b_s`) normalized correlation down to
/// `quiet_floor_db` (never gated by `--speech-db`), requiring a clear safety margin
/// between the two lag scores and selecting the globally optimal A->B split.
/// Exact `i64` per-hop block sums for `refine_one_boundary_with_cache` when
/// `!is_scaled` and anchor PCM is `i16`, enabling O(1) window evaluation across
/// `window / hop` overlaps (16x–20x) and O(new blocks) incremental bracket extensions.
#[derive(Clone, Copy, Default)]
struct HopBlockSums {
    aa: i64,
    // For each side (a, b) and each dlag in [0, -2, +2]: (sbb, sab) when valid.
    a_bb: [i64; 3],
    a_ab: [i64; 3],
    a_ok: [bool; 3],
    b_bb: [i64; 3],
    b_ab: [i64; 3],
    b_ok: [bool; 3],
}

#[derive(Default)]
struct BracketHopCache {
    hop: usize,
    step: usize,
    lag_a: i64,
    lag_b: i64,
    blocks: std::collections::HashMap<usize, HopBlockSums>,
}

impl BracketHopCache {
    fn reset_if_needed(&mut self, hop: usize, step: usize, lag_a: i64, lag_b: i64) {
        if self.hop != hop || self.step != step || self.lag_a != lag_a || self.lag_b != lag_b {
            self.hop = hop;
            self.step = step;
            self.lag_a = lag_a;
            self.lag_b = lag_b;
            self.blocks.clear();
        }
    }

    fn get_or_compute(
        &mut self,
        master: &[i16],
        donor: &[i16],
        pos: usize,
    ) -> HopBlockSums {
        if let Some(&cached) = self.blocks.get(&pos) {
            return cached;
        }
        let hop = self.hop;
        let step = self.step;
        let mut blk = HopBlockSums::default();
        blk.aa = crate::audio::i16_sum_sq_strided(&master[pos..], hop, step);
        const DLAGS: [i64; 3] = [0, -2, 2];
        for (di, &dlag) in DLAGS.iter().enumerate() {
            let da_i = pos as i64 + self.lag_a + dlag;
            if da_i >= 0 && (da_i as usize) + hop <= donor.len() {
                let (sbb, sab) = crate::audio::i16_sum_bb_ab_strided(
                    &master[pos..],
                    &donor[da_i as usize..],
                    hop,
                    step,
                );
                blk.a_bb[di] = sbb;
                blk.a_ab[di] = sab;
                blk.a_ok[di] = true;
            }
            let db_i = pos as i64 + self.lag_b + dlag;
            if db_i >= 0 && (db_i as usize) + hop <= donor.len() {
                let (sbb, sab) = crate::audio::i16_sum_bb_ab_strided(
                    &master[pos..],
                    &donor[db_i as usize..],
                    hop,
                    step,
                );
                blk.b_bb[di] = sbb;
                blk.b_ab[di] = sab;
                blk.b_ok[di] = true;
            }
        }
        self.blocks.insert(pos, blk);
        blk
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_one_boundary<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    bracket_start_s: f32,
    bracket_end_s: f32,
    offset_a_s: f32,
    offset_b_s: f32,
    min_window_s: f32,
    max_window_s: f32,
    hop_s: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
) -> RefineResult {
    refine_one_boundary_with_cache(
        master,
        donor,
        sample_rate,
        bracket_start_s,
        bracket_end_s,
        offset_a_s,
        offset_b_s,
        min_window_s,
        max_window_s,
        hop_s,
        donor_scale_ratio,
        quiet_floor_db,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn refine_one_boundary_with_cache<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    bracket_start_s: f32,
    bracket_end_s: f32,
    offset_a_s: f32,
    offset_b_s: f32,
    min_window_s: f32,
    max_window_s: f32,
    hop_s: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    mut ext_cache: Option<&mut BracketHopCache>,
) -> RefineResult {
    let sr = sample_rate as f32;
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;

    let bracket_width_s = (bracket_end_s - bracket_start_s).max(0.0);
    let fine_window_s = max_window_s.min(bracket_width_s * 0.5).max(min_window_s);
    let window = (fine_window_s * sr).round() as usize;
    let hop = (hop_s * sr).round().max(1.0) as usize;
    if window == 0 {
        return RefineResult::default();
    }

    let lo_samp = (bracket_start_s * sr).round() as usize;
    let hi_samp = (bracket_end_s * sr).round() as usize;
    let hi_limit = hi_samp.min(master.len());
    if lo_samp + window > hi_limit {
        return RefineResult::default();
    }

    let step = if fine_window_s >= 1.5 {
        (sample_rate / 8_000).max(1) as usize
    } else {
        1
    };
    let quiet_floor_msq = 10_f64.powf(f64::from(quiet_floor_db) / 10.0);

    let num_windows = (hi_limit - lo_samp - window) / hop + 1;
    let mut classified: Vec<(f32, ProbeSide)> = Vec::with_capacity(num_windows);
    let mut trace = Vec::with_capacity(num_windows);

    let use_hop_prefix = !is_scaled
        && window >= hop
        && window % hop == 0
        && hop % step == 0
        && donor.len() >= 2
        && S::as_i16_slice(master).is_some()
        && S::as_i16_slice(donor).is_some();

    if use_hop_prefix {
        let m_i16 = S::as_i16_slice(master).unwrap();
        let d_i16 = S::as_i16_slice(donor).unwrap();
        let m_blocks = window / hop;
        let total_blocks = num_windows + m_blocks - 1;
        let lag_a = (f64::from(offset_a_s) * f64::from(sample_rate)).round() as i64;
        let lag_b = (f64::from(offset_b_s) * f64::from(sample_rate)).round() as i64;

        let mut local_cache = BracketHopCache::default();
        let cache = match ext_cache.as_deref_mut() {
            Some(c) => c,
            None => &mut local_cache,
        };
        cache.reset_if_needed(hop, step, lag_a, lag_b);

        // Prefix sums over the `total_blocks` hop blocks spanning `[lo_samp .. lo_samp + total_blocks * hop]`.
        let mut p_aa = vec![0_i64; total_blocks + 1];
        let mut p_a_bb = [
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
        ];
        let mut p_a_ab = [
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
        ];
        let mut p_a_ok = [
            vec![0_u32; total_blocks + 1],
            vec![0_u32; total_blocks + 1],
            vec![0_u32; total_blocks + 1],
        ];
        let mut p_b_bb = [
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
        ];
        let mut p_b_ab = [
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
            vec![0_i64; total_blocks + 1],
        ];
        let mut p_b_ok = [
            vec![0_u32; total_blocks + 1],
            vec![0_u32; total_blocks + 1],
            vec![0_u32; total_blocks + 1],
        ];

        for b in 0..total_blocks {
            let blk = cache.get_or_compute(m_i16, d_i16, lo_samp + b * hop);
            p_aa[b + 1] = p_aa[b] + blk.aa;
            for di in 0..3 {
                p_a_bb[di][b + 1] = p_a_bb[di][b] + blk.a_bb[di];
                p_a_ab[di][b + 1] = p_a_ab[di][b] + blk.a_ab[di];
                p_a_ok[di][b + 1] = p_a_ok[di][b] + u32::from(blk.a_ok[di]);
                p_b_bb[di][b + 1] = p_b_bb[di][b] + blk.b_bb[di];
                p_b_ab[di][b + 1] = p_b_ab[di][b] + blk.b_ab[di];
                p_b_ok[di][b + 1] = p_b_ok[di][b] + u32::from(blk.b_ok[di]);
            }
        }

        let count_f = ((window + step - 1) / step) as f64;
        let m_blocks_u32 = m_blocks as u32;
        let scale = crate::audio::S16_SQ_TO_F64_SCALE;

        let eval_side = |k: usize,
                         saa: f64,
                         p_bb: &[Vec<i64>; 3],
                         p_ab: &[Vec<i64>; 3],
                         p_ok: &[Vec<u32>; 3]|
         -> f32 {
            let k1 = k + m_blocks;
            let eval_di = |di: usize| -> Option<f32> {
                if p_ok[di][k1] - p_ok[di][k] != m_blocks_u32 {
                    return None;
                }
                let sbb = (p_bb[di][k1] - p_bb[di][k]) as f64 * scale;
                let sab = (p_ab[di][k1] - p_ab[di][k]) as f64 * scale;
                let denom = (saa * sbb).sqrt();
                Some(if denom < 1e-12 {
                    0.0
                } else {
                    (sab / denom) as f32
                })
            };
            let Some(mut best_r) = eval_di(0) else {
                return f32::NEG_INFINITY;
            };
            if best_r.abs() < 0.35 && saa > 1e-12 {
                for di in [1usize, 2usize] {
                    if let Some(r) = eval_di(di) {
                        if r.abs() > best_r.abs() {
                            best_r = r;
                        }
                    }
                }
            }
            best_r
        };

        for k in 0..num_windows {
            let pos = lo_samp + k * hop;
            let center_s = (pos as f32 + window as f32 * 0.5) / sr;
            let saa = (p_aa[k + m_blocks] - p_aa[k]) as f64 * scale;
            let m_msq = saa / count_f;
            let s_a = eval_side(k, saa, &p_a_bb, &p_a_ab, &p_a_ok);
            let s_b = eval_side(k, saa, &p_b_bb, &p_b_ab, &p_b_ok);
            trace.push(TracePoint {
                master_t_s: center_s,
                s_a,
                s_b,
            });
            if m_msq >= quiet_floor_msq && (s_a.is_finite() || s_b.is_finite()) {
                let abs_a = if s_a.is_finite() { s_a.abs() } else { 0.0 };
                let abs_b = if s_b.is_finite() { s_b.abs() } else { 0.0 };
                if abs_a >= FINE_MIN_CORR
                    && abs_a >= abs_b * FINE_WIN_RATIO
                    && (abs_a - abs_b) >= FINE_MIN_MARGIN
                {
                    classified.push((center_s, ProbeSide::A));
                } else if abs_b >= FINE_MIN_CORR
                    && abs_b >= abs_a * FINE_WIN_RATIO
                    && (abs_b - abs_a) >= FINE_MIN_MARGIN
                {
                    classified.push((center_s, ProbeSide::B));
                }
            }
        }
    } else {
        let mut pos = lo_samp;
        while pos + window <= hi_limit {
            let center_s = (pos as f32 + window as f32 * 0.5) / sr;
            let (s_a, m_msq) = corr_at_lag_with_energy(
                master,
                donor,
                pos,
                offset_a_s,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                window,
                step,
            );
            let (s_b, _) = corr_at_lag_with_energy(
                master,
                donor,
                pos,
                offset_b_s,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                window,
                step,
            );
            trace.push(TracePoint {
                master_t_s: center_s,
                s_a,
                s_b,
            });
            // Skip deeply silent windows (< quiet_floor_db) so mute commercial gaps stay
            // strictly neutral instead of spuriously advancing `last_a_center`.
            if m_msq >= quiet_floor_msq && (s_a.is_finite() || s_b.is_finite()) {
                // Compare absolute correlation so phase-inverted codec downmixes
                // (e.g. 5.1 EAC3 vs 2.0 AAC yielding r ≈ -0.7) classify the true side
                // instead of losing to near-zero uncorrelated noise (+0.02).
                let abs_a = if s_a.is_finite() { s_a.abs() } else { 0.0 };
                let abs_b = if s_b.is_finite() { s_b.abs() } else { 0.0 };
                if abs_a >= FINE_MIN_CORR
                    && abs_a >= abs_b * FINE_WIN_RATIO
                    && (abs_a - abs_b) >= FINE_MIN_MARGIN
                {
                    classified.push((center_s, ProbeSide::A));
                } else if abs_b >= FINE_MIN_CORR
                    && abs_b >= abs_a * FINE_WIN_RATIO
                    && (abs_b - abs_a) >= FINE_MIN_MARGIN
                {
                    classified.push((center_s, ProbeSide::B));
                }
            }
            pos += hop;
        }
    }

    if classified.is_empty() {
        return RefineResult {
            refined_s: None,
            last_a_center: None,
            first_b_center: None,
            trace,
        };
    }

    let has_a = classified.iter().any(|&(_, s)| s == ProbeSide::A);
    let has_b = classified.iter().any(|&(_, s)| s == ProbeSide::B);
    if !has_a {
        return RefineResult {
            refined_s: None,
            last_a_center: None,
            first_b_center: classified.first().map(|&(t, _)| t),
            trace,
        };
    }
    if !has_b {
        return RefineResult {
            refined_s: None,
            last_a_center: classified.last().map(|&(t, _)| t),
            first_b_center: None,
            trace,
        };
    }

    // Pick optimal split maximizing A's on the left and B's on the right so an
    // isolated noisy window inside Segment B can never drag `last_a` past `first_b`.
    let n = classified.len();
    let total_b = classified
        .iter()
        .filter(|&&(_, s)| s == ProbeSide::B)
        .count();
    let mut best_split = 1usize;
    let mut best_score = 0usize;
    let mut a_left = 0usize;
    let mut b_right = total_b;
    for split in 1..n {
        match classified[split - 1].1 {
            ProbeSide::A => a_left += 1,
            ProbeSide::B => b_right -= 1,
        }
        let score = a_left + b_right;
        if score > best_score {
            best_score = score;
            best_split = split;
        }
    }

    let last_a_center = classified[..best_split]
        .iter()
        .rev()
        .find(|&&(_, s)| s == ProbeSide::A)
        .map(|&(t, _)| t);
    let first_b_center = classified[best_split..]
        .iter()
        .find(|&&(_, s)| s == ProbeSide::B)
        .map(|&(t, _)| t);

    let refined_s = match (last_a_center, first_b_center) {
        (Some(a), Some(b)) if b >= a => Some((a + b) * 0.5),
        _ => None,
    };
    RefineResult {
        refined_s,
        last_a_center,
        first_b_center,
        trace,
    }
}

/// Locate the center of the best silence / minimum-RMS valley inside a neutral
/// transition zone `[last_a_s .. first_b_s]` (expanded by `±1.5s`, clamped to
/// neighboring segment bounds). When `delta_s < 0`, prefers a silence valley wide
/// enough to accommodate `|delta_s|`. Returns `None` on flat active uncorrelated
/// stretches (e.g. an active exclusive recap) so the caller keeps the zone midpoint.
#[allow(clippy::too_many_arguments)]
fn find_silence_valley_in_zone<S: AnchorSample>(
    master: &[S],
    sample_rate: u32,
    last_a_s: f32,
    first_b_s: f32,
    delta_s: f32,
    silence_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
    seg_lo_bound: f32,
    seg_hi_bound: f32,
) -> Option<f32> {
    if sample_rate == 0 || master.is_empty() {
        return None;
    }
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let hi_cap = seg_hi_bound.min(master_dur_s);
    let zone_lo = last_a_s.min(first_b_s).clamp(seg_lo_bound, hi_cap);
    let zone_hi = last_a_s.max(first_b_s).clamp(seg_lo_bound, hi_cap);
    let zone_mid = (zone_lo + zone_hi) * 0.5;
    let search_lo = (zone_lo - VALLEY_SEARCH_PAD_S)
        .max(seg_lo_bound)
        .max(0.15);
    let search_hi = (zone_hi + VALLEY_SEARCH_PAD_S).min(hi_cap);
    if search_hi <= search_lo + 0.25 {
        return None;
    }

    let needed = delta_s.abs();
    let is_neg_delta = delta_s < -1e-4;
    let step = (sample_rate / 4_000).max(1) as usize;

    let slice_rms_db = |a_s: f32, b_s: f32| -> f64 {
        let s0 = ((a_s.max(0.0) * sr).round() as usize).min(master.len());
        let s1 = ((b_s.max(0.0) * sr).round() as usize).min(master.len());
        if s1 <= s0 {
            return -120.0;
        }
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        let mut idx = s0;
        while idx < s1 {
            let v = master[idx].to_f32() as f64;
            sum += v * v;
            cnt += 1;
            idx += step;
        }
        regime_msq_to_db(sum / cnt.max(1) as f64)
    };

    // Helper: inside a candidate silence interval `[lo, hi]`, if it is much wider than
    // `needed` (e.g. a commercial silence merged with `-42 dB` quiet foley under `-35 dB`
    // threshold), pick the deepest quiet sub-window of width `win_w` instead of letting
    // the higher-level foley tail pull the center out of the true black screen.
    let deepest_center_in_span = |lo: f32, hi: f32, win_w: f32| -> f32 {
        let span = hi - lo;
        if span <= win_w + 1.0 || span < 1.0 {
            return (lo + hi) * 0.5;
        }
        let bin_s = VALLEY_BIN_S;
        let nb = ((span / bin_s).floor() as usize).max(1);
        let w_bins = ((win_w / bin_s).round() as usize).clamp(1, nb);
        let mut b_db = Vec::with_capacity(nb);
        for k in 0..nb {
            let t0 = lo + k as f32 * bin_s;
            let t1 = (t0 + bin_s).min(hi);
            b_db.push(slice_rms_db(t0, t1));
        }
        let mut min_db = f64::INFINITY;
        let mut max_db = f64::NEG_INFINITY;
        for &d in &b_db {
            min_db = min_db.min(d);
            max_db = max_db.max(d);
        }
        if max_db - min_db < 4.0 {
            return (lo + hi) * 0.5;
        }
        let mut prefix = Vec::with_capacity(nb + 1);
        prefix.push(0.0_f64);
        for &d in &b_db {
            prefix.push(prefix.last().unwrap() + d);
        }
        let mut best_mean = f64::INFINITY;
        let mut best_lo_k = 0usize;
        let mut best_hi_k = 0usize;
        for k in 0..=(nb - w_bins) {
            let mean = (prefix[k + w_bins] - prefix[k]) / w_bins as f64;
            if mean < best_mean - 0.5 {
                best_mean = mean;
                best_lo_k = k;
                best_hi_k = k;
            } else if (mean - best_mean).abs() <= 0.5 {
                best_hi_k = k;
            }
        }
        let mid_k = (best_lo_k + best_hi_k) as f32 * 0.5;
        lo + (mid_k + w_bins as f32 * 0.5) * bin_s
    };

    // Pass A: check precomputed `master_silences` intervals intersecting `[search_lo, search_hi]`
    // with their FULL duration (no edge amputation).
    let mut best_ms: Option<(u8, f64, f32, f32)> = None; // (tier, score, width, center)
    for s in master_silences {
        if s.start_s <= 0.15 {
            continue;
        }
        if s.end_s < search_lo || s.start_s > search_hi {
            continue;
        }
        let full_w = s.end_s - s.start_s;
        if full_w < 0.30 {
            continue;
        }
        // Respect confirmed `zone_lo` / `zone_hi` if the detected silence merged into
        // quiet post-cut foley (e.g. `-42 dB` under `--silence-db=-35`) while the part
        // inside `[zone_lo, zone_hi]` already fits `needed`.
        let eff_lo = if s.start_s < zone_lo - 0.5 && s.end_s - zone_lo >= needed.max(0.5) {
            zone_lo
        } else {
            s.start_s
        };
        let eff_hi = if s.end_s > zone_hi + 0.5 && zone_hi - eff_lo >= needed.max(0.5) {
            zone_hi
        } else {
            s.end_s
        };
        let (use_lo, use_hi) = if eff_hi > eff_lo + 0.25 {
            (eff_lo, eff_hi)
        } else {
            (s.start_s, s.end_s)
        };
        let center = deepest_center_in_span(use_lo, use_hi, needed.max(1.0))
            .clamp(seg_lo_bound.max(0.15), hi_cap);
        let rms_db = slice_rms_db(use_lo, use_hi);
        let tier = if is_neg_delta {
            if full_w >= needed && (use_hi - use_lo) >= needed * 0.95 {
                2
            } else if full_w >= needed * 0.75 {
                1
            } else {
                0
            }
        } else if full_w >= 0.5 {
            1
        } else {
            0
        };
        let dist = (center - zone_mid).abs() as f64;
        // Lower score is better: prefer lower RMS, closer to zone center, wider interval.
        let score = rms_db * 0.15 + dist * 0.5 - f64::from(full_w.min(needed.max(4.0))) * 0.4;
        let better = match best_ms {
            None => true,
            Some((bt, bs, bw, _)) => {
                tier > bt
                    || (tier == bt && score < bs - 1e-6)
                    || (tier == bt && (score - bs).abs() <= 1e-6 && full_w > bw)
            }
        };
        if better {
            best_ms = Some((tier, score, full_w, center));
        }
    }
    if let Some((_, _, _, center)) = best_ms {
        return Some(center);
    }

    // Pass B: direct O(N) 100 ms RMS bin scan on `master` over `[search_lo, search_hi]`.
    let span = search_hi - search_lo;
    let nb = ((span / VALLEY_BIN_S).floor() as usize).max(1);
    let mut bin_db = Vec::with_capacity(nb);
    for k in 0..nb {
        let t0 = search_lo + k as f32 * VALLEY_BIN_S;
        let t1 = (t0 + VALLEY_BIN_S).min(search_hi);
        bin_db.push(slice_rms_db(t0, t1));
    }

    // B1: contiguous silence runs below `silence_db` (>= 0.30s).
    let sil_thresh = f64::from(silence_db);
    let mut best_run: Option<(u8, f64, f32, f32)> = None;
    let mut run_start: Option<usize> = None;
    for k in 0..=nb {
        let is_sil = k < nb && bin_db[k] <= sil_thresh;
        if is_sil {
            if run_start.is_none() {
                run_start = Some(k);
            }
        } else if let Some(rs) = run_start.take() {
            let len = k - rs;
            if len >= 3 {
                let r_lo = search_lo + rs as f32 * VALLEY_BIN_S;
                let r_hi = (search_lo + k as f32 * VALLEY_BIN_S).min(search_hi);
                let w = r_hi - r_lo;
                let center = deepest_center_in_span(r_lo, r_hi, needed.max(1.0))
                    .clamp(seg_lo_bound.max(0.15), hi_cap);
                let mean_db: f64 = bin_db[rs..k].iter().sum::<f64>() / len as f64;
                let tier = if is_neg_delta {
                    if w >= needed {
                        2
                    } else if w >= needed * 0.75 {
                        1
                    } else {
                        0
                    }
                } else {
                    1
                };
                let dist = (center - zone_mid).abs() as f64;
                let score = mean_db * 0.15 + dist * 0.5 - f64::from(w.min(needed.max(4.0))) * 0.4;
                let better = match best_run {
                    None => true,
                    Some((bt, bs, bw, _)) => {
                        tier > bt
                            || (tier == bt && score < bs - 1e-6)
                            || (tier == bt && (score - bs).abs() <= 1e-6 && w > bw)
                    }
                };
                if better {
                    best_run = Some((tier, score, w, center));
                }
            }
        }
    }
    if let Some((_, _, _, center)) = best_run {
        return Some(center);
    }

    // B2: no run below `silence_db` (e.g. Dark Winds black screen with -28 dB ambience).
    // Only snap to the lowest-RMS window when it is a genuine valley (>= 6 dB quieter
    // than the zone's 75th-percentile RMS, or within +3 dB of `silence_db`) so flat
    // active uncorrelated recaps keep their centered midpoint.
    let mut sorted_db = bin_db.clone();
    sorted_db.sort_by(|a, b| a.total_cmp(b));
    let p75_db = sorted_db[(sorted_db.len() * 3) / 4];

    let win_s = if is_neg_delta {
        needed.clamp(0.5, 4.0)
    } else {
        1.0
    };
    let w_bins = ((win_s / VALLEY_BIN_S).round() as usize).clamp(1, nb);
    let mut prefix = Vec::with_capacity(nb + 1);
    prefix.push(0.0_f64);
    for &d in &bin_db {
        prefix.push(prefix.last().unwrap() + d);
    }
    let mut min_win_db = f64::INFINITY;
    let mut best_lo_k = 0usize;
    let mut best_hi_k = 0usize;
    for k in 0..=(nb - w_bins) {
        let mean = (prefix[k + w_bins] - prefix[k]) / w_bins as f64;
        if mean < min_win_db - 0.5 {
            min_win_db = mean;
            best_lo_k = k;
            best_hi_k = k;
        } else if (mean - min_win_db).abs() <= 0.5 {
            best_hi_k = k;
        }
    }
    if min_win_db <= sil_thresh + 3.0 || (p75_db - min_win_db) >= 6.0 {
        let mid_k = (best_lo_k + best_hi_k) as f32 * 0.5;
        let center = (search_lo + (mid_k + w_bins as f32 * 0.5) * VALLEY_BIN_S)
            .clamp(seg_lo_bound.max(0.15), hi_cap);
        Some(center)
    } else {
        None
    }
}

// Fast O(N) post-segmentation regime-change sweep parameters.
const REGIME_BLOCK_S: f32 = 0.25;
const REGIME_ZONE_WINDOW_FRAC: f32 = 0.85;
const REGIME_LEVEL_WEIGHT: f64 = 0.30;
const REGIME_MIN_GAIN: f64 = 0.45;
const REGIME_AGREEMENT_TOL_S: f32 = 0.75;

#[derive(Debug, Clone, Copy)]
struct RegimeChangeResult {
    refined_s: f32,
    last_a_s: f32,
    first_b_s: f32,
}

fn regime_msq_to_db(msq: f64) -> f64 {
    if msq <= 1e-12 {
        -120.0
    } else {
        10.0 * msq.log10()
    }
}

/// Evaluate `max(|corr|)` over small micro-lags (`0`, then `±2` samples if `< 0.35`)
/// together with block mean-squared energies of `master` and `donor` in a single
/// decimated pass (O(block_len / step)). Phase-inversion and sub-millisecond jitter
/// invariant.
#[allow(clippy::too_many_arguments)]
fn block_abs_corr_and_energy<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    master_start: usize,
    offset_s: f32,
    sample_rate: u32,
    is_scaled: bool,
    donor_scale_ratio: f64,
    win: usize,
    step: usize,
) -> (f64, f64, f64, bool) {
    if master_start + win > master.len() || donor.len() < 2 {
        return (0.0, 0.0, 0.0, false);
    }
    let mut saa = 0.0_f64;
    let mut count = 0usize;
    let mut i = 0usize;
    while i < win {
        let a = master[master_start + i].to_f32() as f64;
        saa += a * a;
        count += 1;
        i += step;
    }
    if count == 0 {
        return (0.0, 0.0, 0.0, false);
    }
    let m_msq = saa / count as f64;

    let eval_lag = |dlag: i64| -> (f64, f64, bool) {
        if is_scaled {
            let inv_ratio = 1.0 / donor_scale_ratio;
            let off_samps = f64::from(offset_s) * f64::from(sample_rate) + dlag as f64;
            let start_d = (master_start as f64 + off_samps) * inv_ratio;
            let end_d = ((master_start + win - 1) as f64 + off_samps) * inv_ratio;
            if start_d < 0.0 || end_d < 0.0 || (end_d.ceil() as usize) >= donor.len() {
                return (0.0, 0.0, false);
            }
            let mut sab = 0.0_f64;
            let mut sbb = 0.0_f64;
            let mut j = 0usize;
            while j < win {
                let a = master[master_start + j].to_f32() as f64;
                let d = ((master_start + j) as f64 + off_samps) * inv_ratio;
                let idx = d.floor() as usize;
                let frac = d - idx as f64;
                let b = donor[idx].to_f32() as f64 * (1.0 - frac)
                    + donor[idx + 1].to_f32() as f64 * frac;
                sab += a * b;
                sbb += b * b;
                j += step;
            }
            let d_msq = sbb / count as f64;
            let denom = (saa * sbb).sqrt();
            let c = if denom > 1e-12 {
                (sab / denom).abs()
            } else {
                0.0
            };
            (c, d_msq, true)
        } else {
            let lag_samps = (f64::from(offset_s) * f64::from(sample_rate)).round() as i64 + dlag;
            let d_start_i = master_start as i64 + lag_samps;
            if d_start_i < 0 {
                return (0.0, 0.0, false);
            }
            let d_start = d_start_i as usize;
            if d_start + win > donor.len() {
                return (0.0, 0.0, false);
            }
            let mut sab = 0.0_f64;
            let mut sbb = 0.0_f64;
            let mut j = 0usize;
            while j < win {
                let a = master[master_start + j].to_f32() as f64;
                let b = donor[d_start + j].to_f32() as f64;
                sab += a * b;
                sbb += b * b;
                j += step;
            }
            let d_msq = sbb / count as f64;
            let denom = (saa * sbb).sqrt();
            let c = if denom > 1e-12 {
                (sab / denom).abs()
            } else {
                0.0
            };
            (c, d_msq, true)
        }
    };

    let (mut best_c, d_msq0, valid0) = eval_lag(0);
    if !valid0 {
        return (0.0, m_msq, 0.0, false);
    }
    if best_c < 0.35 && saa > 1e-12 {
        for dlag in [-2_i64, 2_i64] {
            let (c, _, ok) = eval_lag(dlag);
            if ok && c > best_c {
                best_c = c;
            }
        }
    }
    (best_c, m_msq, d_msq0, true)
}

/// Fast O(N) regime-change refinement across `[prev_anchor - 0.85*W, next_anchor + 0.85*W]`
/// in 0.25s blocks on the in-RAM anchor PCM. Maximizes cumulative normalized similarity
/// `sum_{k < split} sim_A[k] + sum_{k >= split} sim_B[k]` where `sim` combines phase-invariant
/// `|corr|` and RMS envelope level tracking.
#[derive(Debug, Clone, Copy)]
struct DualEdgeSeamResult {
    t_in_s: f32,
    t_out_s: f32,
    score: f32,
    corr_pre: f32,
    corr_post: f32,
    wave_pre: f32,
    wave_post: f32,
    d_pre: f32,
    d_post: f32,
    corr_in_left: f32,
    corr_in_right: f32,
    inside_p85_db: f32,
    in_master_silence: bool,
}

const DUAL_EDGE_OUTER_W_S: f32 = 2.0;
const DUAL_EDGE_NEAR_W_S: f32 = 0.50;
const DUAL_EDGE_INNER_MAX_W_S: f32 = 1.0;
const DUAL_EDGE_COARSE_BIN_S: f32 = 0.010;
const DUAL_EDGE_FINE_STEP_S: f32 = 0.005;
const DUAL_EDGE_FINE_RADIUS_S: f32 = 0.150;
const DUAL_EDGE_ENV_DB_FLOOR: f64 = -65.0;

/// Compute normalized Pearson correlation between two equal-length positive envelopes.
fn env_pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 4 {
        return 0.0;
    }
    let mut ma = 0.0_f64;
    let mut mb = 0.0_f64;
    for i in 0..n {
        ma += f64::from(a[i]);
        mb += f64::from(b[i]);
    }
    ma /= n as f64;
    mb /= n as f64;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for i in 0..n {
        let xa = f64::from(a[i]) - ma;
        let xb = f64::from(b[i]) - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Compute normalized Pearson correlation between two equal-length linear-RMS
/// envelopes mapped to clamped log-dB (`floor = -65 dB`) with zero heap allocation.
fn env_db_pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 4 {
        return 0.0;
    }
    let to_db = |v: f32| -> f64 {
        let lin = f64::from(v).max(1e-6);
        (20.0 * lin.log10()).max(DUAL_EDGE_ENV_DB_FLOOR)
    };
    let mut ma = 0.0_f64;
    let mut mb = 0.0_f64;
    for i in 0..n {
        ma += to_db(a[i]);
        mb += to_db(b[i]);
    }
    ma /= n as f64;
    mb /= n as f64;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for i in 0..n {
        let xa = to_db(a[i]) - ma;
        let xb = to_db(b[i]) - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Measure the 85th-percentile short-frame (`20 ms`) RMS in dBFS inside
/// `[t_in_s + margin .. t_out_s - margin]` (trimming `150 ms` on each side when
/// the span exceeds `350 ms` so boundary fade edges never taint the interior).
fn measure_interior_p85_db<S: AnchorSample>(
    master: &[S],
    sample_rate: u32,
    t_in_s: f32,
    t_out_s: f32,
) -> f32 {
    let mut scratch = Vec::new();
    measure_interior_p85_db_with_scratch(master, sample_rate, t_in_s, t_out_s, &mut scratch)
}

fn measure_interior_p85_db_with_scratch<S: AnchorSample>(
    master: &[S],
    sample_rate: u32,
    t_in_s: f32,
    t_out_s: f32,
    rms_vals: &mut Vec<f32>,
) -> f32 {
    if sample_rate == 0 || master.is_empty() || t_out_s <= t_in_s {
        return -120.0;
    }
    let span = t_out_s - t_in_s;
    let trim = if span > 0.35 {
        0.15
    } else if span > 0.12 {
        0.05
    } else {
        0.0
    };
    let sr = f64::from(sample_rate);
    let s0 = ((f64::from(t_in_s + trim) * sr).round().max(0.0) as usize).min(master.len());
    let s1 = ((f64::from(t_out_s - trim) * sr).round().max(0.0) as usize).min(master.len());
    if s1 <= s0 {
        return -120.0;
    }
    let frame_samps = ((0.020 * sr).round().max(16.0) as usize).min(s1 - s0);
    let n_frames = (s1 - s0) / frame_samps;
    if n_frames == 0 {
        let msq = S::sum_sq_strided(&master[s0..], s1 - s0, 1) / (s1 - s0) as f64;
        return (10.0 * msq.max(1e-12).log10()) as f32;
    }
    rms_vals.clear();
    if rms_vals.capacity() < n_frames {
        rms_vals.reserve(n_frames - rms_vals.capacity());
    }
    let inv_frame = 1.0 / frame_samps as f64;
    for f in 0..n_frames {
        let a = s0 + f * frame_samps;
        let msq = S::sum_sq_strided(&master[a..], frame_samps, 1) * inv_frame;
        rms_vals.push(msq.sqrt() as f32);
    }
    let idx = ((rms_vals.len() - 1) * 85) / 100;
    let (_, p85, _) = rms_vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    20.0 * (*p85).max(1e-6).log10()
}

/// O(1) prefix-sum engine for `env_pearson` across zero and `±1..=max_shift`
/// bin shifts in `dual_edge_seam_lock_impl`, eliminating O(N * W * S) sweeps.
struct EnvPearsonPrefix {
    pm: Vec<f64>,
    pm2: Vec<f64>,
    pt_a: Vec<f64>,
    pt2_a: Vec<f64>,
    pt_b: Vec<f64>,
    pt2_b: Vec<f64>,
    p_zero_a: Vec<f64>,
    p_zero_b: Vec<f64>,
    p_pos_a: Vec<Vec<f64>>,
    p_pos_b: Vec<Vec<f64>>,
    p_neg_a: Vec<Vec<f64>>,
    p_neg_b: Vec<Vec<f64>>,
}

impl EnvPearsonPrefix {
    fn build(m_env: &[f32], da_env: &[f32], db_env: &[f32], max_shift: usize) -> Self {
        let nb = m_env.len();
        let mut pm = vec![0.0_f64; nb + 1];
        let mut pm2 = vec![0.0_f64; nb + 1];
        let mut pt_a = vec![0.0_f64; nb + 1];
        let mut pt2_a = vec![0.0_f64; nb + 1];
        let mut pt_b = vec![0.0_f64; nb + 1];
        let mut pt2_b = vec![0.0_f64; nb + 1];
        let mut p_zero_a = vec![0.0_f64; nb + 1];
        let mut p_zero_b = vec![0.0_f64; nb + 1];
        for k in 0..nb {
            let m = f64::from(m_env[k]);
            let a = f64::from(da_env[k]);
            let b = f64::from(db_env[k]);
            pm[k + 1] = pm[k] + m;
            pm2[k + 1] = pm2[k] + m * m;
            pt_a[k + 1] = pt_a[k] + a;
            pt2_a[k + 1] = pt2_a[k] + a * a;
            pt_b[k + 1] = pt_b[k] + b;
            pt2_b[k + 1] = pt2_b[k] + b * b;
            p_zero_a[k + 1] = p_zero_a[k] + m * a;
            p_zero_b[k + 1] = p_zero_b[k] + m * b;
        }
        let mut p_pos_a = Vec::with_capacity(max_shift);
        let mut p_pos_b = Vec::with_capacity(max_shift);
        let mut p_neg_a = Vec::with_capacity(max_shift);
        let mut p_neg_b = Vec::with_capacity(max_shift);
        for s in 1..=max_shift {
            let mut pa = vec![0.0_f64; nb + 1];
            let mut pb = vec![0.0_f64; nb + 1];
            let mut na = vec![0.0_f64; nb + 1];
            let mut nbv = vec![0.0_f64; nb + 1];
            for k in 0..nb {
                let m = f64::from(m_env[k]);
                if k + s < nb {
                    pa[k + 1] = pa[k] + m * f64::from(da_env[k + s]);
                    pb[k + 1] = pb[k] + m * f64::from(db_env[k + s]);
                } else {
                    pa[k + 1] = pa[k];
                    pb[k + 1] = pb[k];
                }
                if k >= s {
                    na[k + 1] = na[k] + m * f64::from(da_env[k - s]);
                    nbv[k + 1] = nbv[k] + m * f64::from(db_env[k - s]);
                } else {
                    na[k + 1] = na[k];
                    nbv[k + 1] = nbv[k];
                }
            }
            p_pos_a.push(pa);
            p_pos_b.push(pb);
            p_neg_a.push(na);
            p_neg_b.push(nbv);
        }
        Self {
            pm,
            pm2,
            pt_a,
            pt2_a,
            pt_b,
            pt2_b,
            p_zero_a,
            p_zero_b,
            p_pos_a,
            p_pos_b,
            p_neg_a,
            p_neg_b,
        }
    }

    #[inline]
    fn pearson_at_shift(
        &self,
        k0: usize,
        k1: usize,
        use_a: bool,
        shift: isize,
        m_env: &[f32],
        target: &[f32],
    ) -> f32 {
        let len = k1.saturating_sub(k0);
        if len < 4 {
            return 0.0;
        }
        let n = len as f64;
        let sm = self.pm[k1] - self.pm[k0];
        let sm2 = self.pm2[k1] - self.pm2[k0];
        let t0 = (k0 as isize + shift) as usize;
        let t1 = (k1 as isize + shift) as usize;
        let (pt, pt2, p_cross) = if use_a {
            let pc = if shift == 0 {
                &self.p_zero_a
            } else if shift > 0 {
                &self.p_pos_a[(shift - 1) as usize]
            } else {
                &self.p_neg_a[((-shift) - 1) as usize]
            };
            (&self.pt_a, &self.pt2_a, pc)
        } else {
            let pc = if shift == 0 {
                &self.p_zero_b
            } else if shift > 0 {
                &self.p_pos_b[(shift - 1) as usize]
            } else {
                &self.p_neg_b[((-shift) - 1) as usize]
            };
            (&self.pt_b, &self.pt2_b, pc)
        };
        let st = pt[t1] - pt[t0];
        let st2 = pt2[t1] - pt2[t0];
        let smt = p_cross[k1] - p_cross[k0];
        let da = (sm2 - (sm * sm) / n).max(0.0);
        let db = (st2 - (st * st) / n).max(0.0);
        // Guard against catastrophic cancellation on near-constant envelopes by
        // falling back to exact two-pass `env_pearson`.
        if da <= 1e-11 * sm2 || db <= 1e-11 * st2 {
            return env_pearson(&m_env[k0..k1], &target[t0..t1]);
        }
        let num = smt - (sm * st) / n;
        let denom = (da * db).sqrt();
        if denom < 1e-12 {
            0.0
        } else {
            (num / denom).clamp(-1.0, 1.0) as f32
        }
    }
}

/// Exact `i64` parity-separated prefix sums over a local Stage-2 peak window
/// (`step ∈ {1, 2}`) for O(1) `corr_at_lag_with_energy` evaluation across all
/// 61 5 ms fine steps and `dlag ∈ {0, -2, +2}`.
#[derive(Default)]
struct Stage2ParitySlot {
    start_idx: usize,
    count_pts: usize,
    pad: usize,
    aa: Vec<i64>,
    ba_ext: Vec<i64>,
    bb_ext: Vec<i64>,
    aba_0: Vec<i64>,
    aba_m2: Vec<i64>,
    aba_p2: Vec<i64>,
    abb_0: Vec<i64>,
    abb_m2: Vec<i64>,
    abb_p2: Vec<i64>,
}

#[derive(Default)]
struct Stage2LocalPrefix {
    range_lo: usize,
    range_hi: usize,
    step: usize,
    lag_a: i64,
    lag_b: i64,
    donor_len: usize,
    slots: [Stage2ParitySlot; 2],
}

impl Stage2LocalPrefix {
    fn build(
        &mut self,
        master: &[i16],
        donor: &[i16],
        range_lo: usize,
        range_hi: usize,
        step: usize,
        lag_a: i64,
        lag_b: i64,
    ) {
        self.range_lo = range_lo;
        self.range_hi = range_hi.min(master.len());
        self.step = step;
        self.lag_a = lag_a;
        self.lag_b = lag_b;
        self.donor_len = donor.len();
        if (step != 1 && step != 2) || self.range_hi <= self.range_lo {
            self.range_hi = self.range_lo;
            return;
        }
        let d_len_i = donor.len() as i64;
        let pad = 2 / step; // 2 when step=1, 1 when step=2
        let num_parities = step;
        for p in 0..num_parities {
            let slot = &mut self.slots[p];
            let rem = self.range_lo % step;
            let start_idx = if rem == p {
                self.range_lo
            } else {
                self.range_lo + ((p + step - rem) % step)
            };
            let count_pts = if self.range_hi > start_idx {
                (self.range_hi - start_idx + step - 1) / step
            } else {
                0
            };
            slot.start_idx = start_idx;
            slot.count_pts = count_pts;
            slot.pad = pad;

            let n1 = count_pts + 1;
            let n_ext = count_pts + 2 * pad + 1;
            slot.aa.clear();
            slot.aa.resize(n1, 0);
            slot.ba_ext.clear();
            slot.ba_ext.resize(n_ext, 0);
            slot.bb_ext.clear();
            slot.bb_ext.resize(n_ext, 0);
            slot.aba_0.clear();
            slot.aba_0.resize(n1, 0);
            slot.aba_m2.clear();
            slot.aba_m2.resize(n1, 0);
            slot.aba_p2.clear();
            slot.aba_p2.resize(n1, 0);
            slot.abb_0.clear();
            slot.abb_0.resize(n1, 0);
            slot.abb_m2.clear();
            slot.abb_m2.resize(n1, 0);
            slot.abb_p2.clear();
            slot.abb_p2.resize(n1, 0);

            // Extended donor squared-energy sums covering [k = -pad .. count_pts + pad).
            let ext_total = count_pts + 2 * pad;
            let pad_i = pad as i64;
            let step_i = step as i64;
            for e in 0..ext_total {
                let m_i = start_idx as i64 + (e as i64 - pad_i) * step_i;
                let da_i = m_i + lag_a;
                let va = if da_i >= 0 && da_i < d_len_i {
                    let v = donor[da_i as usize] as i64;
                    v * v
                } else {
                    0
                };
                slot.ba_ext[e + 1] = slot.ba_ext[e] + va;
                let db_i = m_i + lag_b;
                let vb = if db_i >= 0 && db_i < d_len_i {
                    let v = donor[db_i as usize] as i64;
                    v * v
                } else {
                    0
                };
                slot.bb_ext[e + 1] = slot.bb_ext[e] + vb;
            }

            // Master energy and cross-products at dlag in {0, -2, +2}.
            for k in 0..count_pts {
                let m_idx = start_idx + k * step;
                let a = master[m_idx] as i64;
                slot.aa[k + 1] = slot.aa[k] + a * a;

                let da0 = m_idx as i64 + lag_a;
                let pa0 = if da0 >= 0 && da0 < d_len_i {
                    a * (donor[da0 as usize] as i64)
                } else {
                    0
                };
                let pam2 = if da0 - 2 >= 0 && da0 - 2 < d_len_i {
                    a * (donor[(da0 - 2) as usize] as i64)
                } else {
                    0
                };
                let pap2 = if da0 + 2 >= 0 && da0 + 2 < d_len_i {
                    a * (donor[(da0 + 2) as usize] as i64)
                } else {
                    0
                };
                slot.aba_0[k + 1] = slot.aba_0[k] + pa0;
                slot.aba_m2[k + 1] = slot.aba_m2[k] + pam2;
                slot.aba_p2[k + 1] = slot.aba_p2[k] + pap2;

                let db0 = m_idx as i64 + lag_b;
                let pb0 = if db0 >= 0 && db0 < d_len_i {
                    a * (donor[db0 as usize] as i64)
                } else {
                    0
                };
                let pbm2 = if db0 - 2 >= 0 && db0 - 2 < d_len_i {
                    a * (donor[(db0 - 2) as usize] as i64)
                } else {
                    0
                };
                let pbp2 = if db0 + 2 >= 0 && db0 + 2 < d_len_i {
                    a * (donor[(db0 + 2) as usize] as i64)
                } else {
                    0
                };
                slot.abb_0[k + 1] = slot.abb_0[k] + pb0;
                slot.abb_m2[k + 1] = slot.abb_m2[k] + pbm2;
                slot.abb_p2[k + 1] = slot.abb_p2[k] + pbp2;
            }
        }
    }

    /// Exact O(1) equivalent of `corr_at_lag_with_energy` (`!is_scaled`, `i16`)
    /// returning `None` if `(start, win)` lies outside the precomputed local span.
    #[inline]
    fn query(&self, start: usize, win: usize, use_a: bool) -> Option<(f32, f64)> {
        if (self.step != 1 && self.step != 2)
            || win == 0
            || start < self.range_lo
            || start + win > self.range_hi
        {
            return None;
        }
        let p = start % self.step;
        let slot = &self.slots[p];
        if start < slot.start_idx {
            return None;
        }
        let k0 = (start - slot.start_idx) / self.step;
        let cnt = (win + self.step - 1) / self.step;
        let k1 = k0 + cnt;
        if cnt == 0 || k1 > slot.count_pts {
            return None;
        }
        let scale = crate::audio::S16_SQ_TO_F64_SCALE;
        let saa = (slot.aa[k1] - slot.aa[k0]) as f64 * scale;
        let m_msq = saa / cnt as f64;
        let lag_base = if use_a { self.lag_a } else { self.lag_b };
        let pad = slot.pad;
        let (b_ext, ab0, abm2, abp2) = if use_a {
            (&slot.ba_ext, &slot.aba_0, &slot.aba_m2, &slot.aba_p2)
        } else {
            (&slot.bb_ext, &slot.abb_0, &slot.abb_m2, &slot.abb_p2)
        };

        let eval_dlag = |dlag: i64, b_off: usize, ab: &[i64]| -> Option<f32> {
            let d_start_i = start as i64 + lag_base + dlag;
            if d_start_i < 0 || (d_start_i as usize) + win > self.donor_len {
                return None;
            }
            let sbb = (b_ext[k1 + b_off] - b_ext[k0 + b_off]) as f64 * scale;
            let sab = (ab[k1] - ab[k0]) as f64 * scale;
            let denom = (saa * sbb).sqrt();
            Some(if denom < 1e-12 {
                0.0
            } else {
                (sab / denom) as f32
            })
        };

        let Some(mut best_r) = eval_dlag(0, pad, ab0) else {
            return Some((f32::NEG_INFINITY, m_msq));
        };
        if best_r.abs() < 0.35 && saa > 1e-12 {
            if let Some(r) = eval_dlag(-2, 0, abm2) {
                if r.abs() > best_r.abs() {
                    best_r = r;
                }
            }
            if let Some(r) = eval_dlag(2, 2 * pad, abp2) {
                if r.abs() > best_r.abs() {
                    best_r = r;
                }
            }
        }
        Some((best_r, m_msq))
    }
}

/// Detect whether Master `[t_start_s .. t_end_s]` contains genuine active vocal speech
/// (as opposed to silence, steady room tone, or unmodulated low-frequency ambient/music).
///
/// Uses a fast 1-pole vocal bandpass (`~300..3400 Hz`, clamped below Nyquist) over `50 ms`
/// frames (calibrated on native `-downmix mono` 5.1->1.0 anchor PCM), requiring:
/// - Relevant fraction of frames `>= speech_db` (`>= 10%` and `>= 200 ms`),
/// - Vocal-band active frames (`rms_db >= speech_db && voc_ratio >= 0.25`, `>= 8%`),
/// - Peak vocal-band energy `voc_max_db >= speech_db + 1.0 dB`, AND
/// - Syllabic vocal envelope modulation (`p90(voc_db) - p10(voc_db) >= 9.0 dB`).
pub(crate) fn interval_has_active_speech<S: AnchorSample>(
    master: &[S],
    sample_rate: u32,
    t_start_s: f32,
    t_end_s: f32,
    speech_db: f32,
) -> bool {
    if sample_rate == 0 || master.is_empty() || t_end_s - t_start_s < 0.25 {
        return false;
    }
    let sr = f64::from(sample_rate);
    let s0 = ((f64::from(t_start_s) * sr).round().max(0.0) as usize).min(master.len());
    let s1 = ((f64::from(t_end_s) * sr).round().max(0.0) as usize).min(master.len());
    let frame_samps = (0.050 * sr).round().max(32.0) as usize;
    if s1 <= s0 + frame_samps {
        return false;
    }

    // 1-pole HP (~300 Hz) + 1-pole LP (~3400 Hz, clamped to 0.42*sr for low-rate tests).
    let hp_fc = 300.0_f64.min(0.15 * sr);
    let lp_fc = 3400.0_f64.min(0.42 * sr);
    let hp_alpha = 1.0 / (1.0 + std::f64::consts::TAU * hp_fc / sr);
    let lp_dt = std::f64::consts::TAU * lp_fc / sr;
    let lp_alpha = lp_dt / (1.0 + lp_dt);

    let mut hp_y = 0.0_f64;
    let mut prev_x = 0.0_f64;
    let mut lp_y = 0.0_f64;

    let n_frames = (s1 - s0) / frame_samps;
    let mut speech_frames = 0usize;
    let mut voc_speech_frames = 0usize;
    let mut voc_dbs = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let a = s0 + f * frame_samps;
        let b = a + frame_samps;
        let mut tot_sq = 0.0_f64;
        let mut voc_sq = 0.0_f64;
        for &raw in &master[a..b] {
            let x = f64::from(raw.to_f32());
            tot_sq += x * x;
            hp_y = hp_alpha * (hp_y + x - prev_x);
            prev_x = x;
            lp_y += lp_alpha * (hp_y - lp_y);
            voc_sq += lp_y * lp_y;
        }
        let inv_n = 1.0 / frame_samps as f64;
        let tot_msq = tot_sq * inv_n;
        let voc_msq = voc_sq * inv_n;
        let rms_db = 10.0 * tot_msq.max(1e-12).log10();
        let voc_db = 10.0 * voc_msq.max(1e-12).log10();
        let voc_ratio = voc_msq / tot_msq.max(1e-12);
        if rms_db >= f64::from(speech_db) {
            speech_frames += 1;
            if voc_ratio >= 0.25 {
                voc_speech_frames += 1;
            }
        }
        voc_dbs.push(voc_db as f32);
    }

    if voc_dbs.len() < 3 {
        return false;
    }
    let nf = n_frames as f64;
    let speech_frac = speech_frames as f64 / nf;
    let voc_speech_frac = voc_speech_frames as f64 / nf;
    voc_dbs.sort_by(|a, b| a.total_cmp(b));
    let p10 = voc_dbs[((voc_dbs.len() - 1) * 10) / 100];
    let p90 = voc_dbs[((voc_dbs.len() - 1) * 90) / 100];
    let voc_max = *voc_dbs.last().unwrap_or(&-120.0);
    let voc_dyn_db = p90 - p10;

    speech_frac >= 0.10
        && speech_frames >= 4
        && voc_speech_frac >= 0.08
        && voc_max >= speech_db + 1.0
        && voc_dyn_db >= 9.0
}

/// Dual-Edge Seam Lock for a negative-delta Master gap `[t_in, t_in + L]`
/// (`L = off_a - off_b > 0.15`) with continuous Donor.
#[allow(clippy::too_many_arguments)]
fn dual_edge_seam_lock<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    t_in_lo_req: f32,
    t_in_hi_req: f32,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    silence_db: f32,
    speech_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
    require_silent_interior: bool,
) -> Option<DualEdgeSeamResult> {
    dual_edge_seam_lock_with_edge_cap(
        master,
        donor,
        sample_rate,
        t_in_lo_req,
        t_in_hi_req,
        off_a,
        off_b,
        donor_scale_ratio,
        quiet_floor_db,
        silence_db,
        speech_db,
        master_silences,
        require_silent_interior,
        DUAL_EDGE_OUTER_W_S,
    )
}

#[allow(clippy::too_many_arguments)]
fn dual_edge_seam_lock_with_edge_cap<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    t_in_lo_req: f32,
    t_in_hi_req: f32,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    silence_db: f32,
    speech_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
    require_silent_interior: bool,
    edge_w_cap_s: f32,
) -> Option<DualEdgeSeamResult> {
    let l_s = off_a - off_b;
    if l_s <= 0.15 {
        return None;
    }
    dual_edge_seam_lock_impl(
        master,
        donor,
        sample_rate,
        t_in_lo_req,
        t_in_hi_req,
        off_a,
        off_b,
        l_s,
        false,
        donor_scale_ratio,
        quiet_floor_db,
        silence_db,
        speech_db,
        master_silences,
        require_silent_interior,
        edge_w_cap_s,
    )
}

/// Symmetric Dual-Edge Seam Lock for a positive-delta Donor extra/bumper
/// (`L = off_b - off_a >= 0.06`) where Master is continuous across `t_cut`:
/// pins the exact `t_cut` where active audio before `t_cut` correlates strongly at
/// `off_a` (with positive directional contrast `d_pre = score_pre(A) - score_pre(B)`)
/// and active audio after `t_cut` correlates strongly at `off_b` (with positive
/// directional contrast `d_post = score_post(B) - score_post(A)`).
#[allow(clippy::too_many_arguments)]
fn dual_edge_seam_lock_positive<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    t_cut_lo_req: f32,
    t_cut_hi_req: f32,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    silence_db: f32,
    speech_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
) -> Option<DualEdgeSeamResult> {
    if off_b - off_a < 0.06 {
        return None;
    }
    dual_edge_seam_lock_impl(
        master,
        donor,
        sample_rate,
        t_cut_lo_req,
        t_cut_hi_req,
        off_a,
        off_b,
        0.0,
        true,
        donor_scale_ratio,
        quiet_floor_db,
        silence_db,
        speech_db,
        master_silences,
        false,
        DUAL_EDGE_OUTER_W_S,
    )
}

/// Shared O(N) 10 ms prefix-sum + 5 ms fine Dual-Edge Seam Lock combining
/// band-filtered waveform primacy for sub-second jumps (`|delta_s| < 2.0 s`),
/// calibrated `10 ms` RMS envelope fallback for phase-dispersed codecs,
/// mandatory signed directional contrast (`d_pre`, `d_post`), and explicit
/// Master silence candidate probing.
#[allow(clippy::too_many_arguments)]
fn dual_edge_seam_lock_impl<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    t_in_lo_req: f32,
    t_in_hi_req: f32,
    off_a: f32,
    off_b: f32,
    l_s: f32,
    is_positive: bool,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    silence_db: f32,
    speech_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
    require_silent_interior: bool,
    edge_w_cap_s: f32,
) -> Option<DualEdgeSeamResult> {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return None;
    }
    if !is_positive && l_s <= 0.15 {
        return None;
    }
    let abs_delta = (off_b - off_a).abs();
    let is_subsecond = abs_delta < 2.0;

    let sr_f64 = f64::from(sample_rate);
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let donor_dur_scaled_s = ((donor.len() as f64 / sr_f64) * donor_scale_ratio) as f32;

    let edge_w_s = DUAL_EDGE_OUTER_W_S.min(edge_w_cap_s).max(0.80);
    let near_w_s = DUAL_EDGE_NEAR_W_S;
    let span_for_inner = if is_positive {
        off_b - off_a
    } else {
        l_s
    };
    let inner_w_s = DUAL_EDGE_INNER_MAX_W_S
        .min(span_for_inner * 0.40)
        .max(0.05);

    // Enforce full in-bounds coverage for both outer 2 s windows on Master AND Donor.
    let valid_lo = edge_w_s.max(edge_w_s - off_a);
    let valid_hi = if is_positive {
        (master_dur_s - edge_w_s).min(donor_dur_scaled_s - edge_w_s - off_b)
    } else {
        (master_dur_s - l_s - edge_w_s).min(donor_dur_scaled_s - edge_w_s - off_a)
    };
    let t_in_lo = t_in_lo_req.max(valid_lo);
    let t_in_hi = t_in_hi_req.min(valid_hi);
    if t_in_hi <= t_in_lo + 0.05 {
        return None;
    }

    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let inv_ratio = 1.0 / donor_scale_ratio;
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);

    // Quick micro-lag polish (±6 samples = ±0.375 ms at 16 kHz) on strictly outer
    // matching regions so minor fractional lag or codec filter group-delay jitter
    // never depresses signed waveform correlation.
    let step_coarse = (sample_rate / 8_000).max(1) as usize;
    let edge_samps = (edge_w_s * sr).round() as usize;
    let eval_polish_corr = |m0: usize, off: f32| -> (f32, f64) {
        if is_subsecond {
            let (r_hp, hp_msq, raw_msq) = corr_at_lag_hp_with_energy(
                master,
                donor,
                m0,
                off,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                edge_samps,
                step_coarse,
            );
            if raw_msq >= quiet_msq && hp_msq >= quiet_msq * 0.15 && r_hp.is_finite() {
                return (r_hp, raw_msq);
            }
        }
        corr_at_lag_with_energy(
            master,
            donor,
            m0,
            off,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            edge_samps,
            step_coarse,
        )
    };
    let polish_lag_multi = |probes: &[f32], base_off: f32| -> (i64, f32) {
        let mut best_dlag = 0i64;
        let mut best_r = 0.0_f32;
        for &probe_m_s in probes {
            if probe_m_s < 0.0 {
                continue;
            }
            let m0 = (probe_m_s * sr).round() as usize;
            if m0 + edge_samps > master.len() {
                continue;
            }
            let (r0, msq0) = eval_polish_corr(m0, base_off);
            if msq0 < quiet_msq {
                continue;
            }
            if r0.is_finite() && r0.abs() > best_r {
                best_r = r0.abs();
                best_dlag = 0;
            }
            if best_r >= 0.85 {
                continue;
            }
            for dlag in [-1_i64, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6] {
                let off_adj = base_off + (dlag as f64 / sr_f64) as f32;
                let (r, msq) = eval_polish_corr(m0, off_adj);
                if msq >= quiet_msq && r.is_finite() && r.abs() > best_r + 0.02 {
                    best_r = r.abs();
                    best_dlag = dlag;
                }
            }
        }
        (best_dlag, best_r)
    };
    let probes_a = [
        (t_in_lo - edge_w_s).max(0.0),
        (t_in_lo - 2.5 * edge_w_s).max(0.0),
        (t_in_lo - 5.0 * edge_w_s).max(0.0),
        t_in_lo.min((master_dur_s - edge_w_s).max(0.0)),
    ];
    let probes_b = [
        (t_in_hi + l_s).min((master_dur_s - edge_w_s).max(0.0)),
        (t_in_hi + l_s + 1.5 * edge_w_s).min((master_dur_s - edge_w_s).max(0.0)),
        (t_in_hi + l_s + 4.0 * edge_w_s).min((master_dur_s - edge_w_s).max(0.0)),
        (t_in_hi + l_s - edge_w_s)
            .max(t_in_lo + l_s)
            .min((master_dur_s - edge_w_s).max(0.0)),
    ];
    let (dlag_a, probe_ra) = polish_lag_multi(&probes_a, off_a);
    let (dlag_b, probe_rb) = polish_lag_multi(&probes_b, off_b);
    let off_a_eff = off_a + (dlag_a as f64 / sr_f64) as f32;
    let off_b_eff = off_b + (dlag_b as f64 / sr_f64) as f32;

    // Stage 1: Single O(N) prefix-sum pass at 10 ms bin resolution over
    // `[t_in_lo - edge_w_s .. t_in_hi + L + edge_w_s]`.
    let bin_samps = (DUAL_EDGE_COARSE_BIN_S * sr).round().max(16.0) as usize;
    let bin_s = bin_samps as f32 / sr;
    let region_lo_s = (t_in_lo - edge_w_s).max(0.0);
    let region_hi_s = (t_in_hi + l_s + edge_w_s).min(master_dur_s);
    let region_lo_samp = (region_lo_s * sr).floor().max(0.0) as usize;
    let region_hi_samp = ((region_hi_s * sr).ceil() as usize).min(master.len());
    let nb = region_hi_samp.saturating_sub(region_lo_samp) / bin_samps;
    let edge_bins = (edge_w_s / bin_s).round().max(4.0) as usize;
    let near_bins = (near_w_s / bin_s).round().max(2.0) as usize;
    let inner_bins = (inner_w_s / bin_s).round().max(4.0) as usize;
    let l_bins = if is_positive {
        0usize
    } else {
        (l_s / bin_s).round().max(1.0) as usize
    };
    if nb <= 2 * edge_bins + l_bins + 2 {
        return None;
    }

    let mut p_aa = vec![0.0_f64; nb + 1];
    let mut p_ba = vec![0.0_f64; nb + 1];
    let mut p_aba = vec![0.0_f64; nb + 1];
    let mut p_bb = vec![0.0_f64; nb + 1];
    let mut p_abb = vec![0.0_f64; nb + 1];
    let mut p_aa_hp = if is_subsecond {
        vec![0.0_f64; nb + 1]
    } else {
        Vec::new()
    };
    let mut p_ba_hp = if is_subsecond {
        vec![0.0_f64; nb + 1]
    } else {
        Vec::new()
    };
    let mut p_aba_hp = if is_subsecond {
        vec![0.0_f64; nb + 1]
    } else {
        Vec::new()
    };
    let mut p_bb_hp = if is_subsecond {
        vec![0.0_f64; nb + 1]
    } else {
        Vec::new()
    };
    let mut p_abb_hp = if is_subsecond {
        vec![0.0_f64; nb + 1]
    } else {
        Vec::new()
    };
    let mut m_env = vec![0.0_f32; nb];
    let mut da_env = vec![0.0_f32; nb];
    let mut db_env = vec![0.0_f32; nb];

    let off_a_samps_f = f64::from(off_a_eff) * sr_f64;
    let off_b_samps_f = f64::from(off_b_eff) * sr_f64;
    let lag_a_i = off_a_samps_f.round() as i64;
    let lag_b_i = off_b_samps_f.round() as i64;
    let pts_per_bin = (bin_samps + step_coarse - 1) / step_coarse;
    let inv_pts = 1.0 / pts_per_bin.max(1) as f64;
    let donor_len_i = donor.len() as i64;

    let eff_sr = sr_f64 / step_coarse as f64;
    let hp_fc = 220.0_f64.min(0.08 * eff_sr);
    let hp_alpha = 1.0 / (1.0 + std::f64::consts::TAU * hp_fc / eff_sr);
    let mut m_hp_y = 0.0_f64;
    let mut m_prev_x = 0.0_f64;
    let mut da_hp_y = 0.0_f64;
    let mut da_prev_x = 0.0_f64;
    let mut db_hp_y = 0.0_f64;
    let mut db_prev_x = 0.0_f64;

    for k in 0..nb {
        let s0 = region_lo_samp + k * bin_samps;
        let mut aa = 0.0_f64;
        let mut ba = 0.0_f64;
        let mut aba = 0.0_f64;
        let mut bb = 0.0_f64;
        let mut abb = 0.0_f64;
        let mut aa_hp = 0.0_f64;
        let mut ba_hp = 0.0_f64;
        let mut aba_hp = 0.0_f64;
        let mut bb_hp = 0.0_f64;
        let mut abb_hp = 0.0_f64;
        let mut j = 0usize;
        if is_scaled {
            while j < bin_samps {
                let m_idx = s0 + j;
                let a = f64::from(master[m_idx].to_f32());
                aa += a * a;
                let a_hp = if is_subsecond {
                    m_hp_y = hp_alpha * (m_hp_y + a - m_prev_x);
                    m_prev_x = a;
                    aa_hp += m_hp_y * m_hp_y;
                    m_hp_y
                } else {
                    0.0
                };
                let da_pos = (m_idx as f64 + off_a_samps_f) * inv_ratio;
                if da_pos >= 0.0 {
                    let di = da_pos.floor() as usize;
                    if di + 1 < donor.len() {
                        let frac = da_pos - di as f64;
                        let v = f64::from(donor[di].to_f32()) * (1.0 - frac)
                            + f64::from(donor[di + 1].to_f32()) * frac;
                        ba += v * v;
                        aba += a * v;
                        if is_subsecond {
                            da_hp_y = hp_alpha * (da_hp_y + v - da_prev_x);
                            da_prev_x = v;
                            ba_hp += da_hp_y * da_hp_y;
                            aba_hp += a_hp * da_hp_y;
                        }
                    } else if is_subsecond {
                        da_hp_y = 0.0;
                        da_prev_x = 0.0;
                    }
                } else if is_subsecond {
                    da_hp_y = 0.0;
                    da_prev_x = 0.0;
                }
                let db_pos = (m_idx as f64 + off_b_samps_f) * inv_ratio;
                if db_pos >= 0.0 {
                    let di = db_pos.floor() as usize;
                    if di + 1 < donor.len() {
                        let frac = db_pos - di as f64;
                        let v = f64::from(donor[di].to_f32()) * (1.0 - frac)
                            + f64::from(donor[di + 1].to_f32()) * frac;
                        bb += v * v;
                        abb += a * v;
                        if is_subsecond {
                            db_hp_y = hp_alpha * (db_hp_y + v - db_prev_x);
                            db_prev_x = v;
                            bb_hp += db_hp_y * db_hp_y;
                            abb_hp += a_hp * db_hp_y;
                        }
                    } else if is_subsecond {
                        db_hp_y = 0.0;
                        db_prev_x = 0.0;
                    }
                } else if is_subsecond {
                    db_hp_y = 0.0;
                    db_prev_x = 0.0;
                }
                j += step_coarse;
            }
        } else {
            while j < bin_samps {
                let m_idx = s0 + j;
                let a = f64::from(master[m_idx].to_f32());
                aa += a * a;
                let a_hp = if is_subsecond {
                    m_hp_y = hp_alpha * (m_hp_y + a - m_prev_x);
                    m_prev_x = a;
                    aa_hp += m_hp_y * m_hp_y;
                    m_hp_y
                } else {
                    0.0
                };
                let da_i = m_idx as i64 + lag_a_i;
                if da_i >= 0 && da_i < donor_len_i {
                    let v = f64::from(donor[da_i as usize].to_f32());
                    ba += v * v;
                    aba += a * v;
                    if is_subsecond {
                        da_hp_y = hp_alpha * (da_hp_y + v - da_prev_x);
                        da_prev_x = v;
                        ba_hp += da_hp_y * da_hp_y;
                        aba_hp += a_hp * da_hp_y;
                    }
                } else if is_subsecond {
                    da_hp_y = 0.0;
                    da_prev_x = 0.0;
                }
                let db_i = m_idx as i64 + lag_b_i;
                if db_i >= 0 && db_i < donor_len_i {
                    let v = f64::from(donor[db_i as usize].to_f32());
                    bb += v * v;
                    abb += a * v;
                    if is_subsecond {
                        db_hp_y = hp_alpha * (db_hp_y + v - db_prev_x);
                        db_prev_x = v;
                        bb_hp += db_hp_y * db_hp_y;
                        abb_hp += a_hp * db_hp_y;
                    }
                } else if is_subsecond {
                    db_hp_y = 0.0;
                    db_prev_x = 0.0;
                }
                j += step_coarse;
            }
        }
        p_aa[k + 1] = p_aa[k] + aa;
        p_ba[k + 1] = p_ba[k] + ba;
        p_aba[k + 1] = p_aba[k] + aba;
        p_bb[k + 1] = p_bb[k] + bb;
        p_abb[k + 1] = p_abb[k] + abb;
        if is_subsecond {
            p_aa_hp[k + 1] = p_aa_hp[k] + aa_hp;
            p_ba_hp[k + 1] = p_ba_hp[k] + ba_hp;
            p_aba_hp[k + 1] = p_aba_hp[k] + aba_hp;
            p_bb_hp[k + 1] = p_bb_hp[k] + bb_hp;
            p_abb_hp[k + 1] = p_abb_hp[k] + abb_hp;
        }
        m_env[k] = (aa * inv_pts).sqrt() as f32;
        da_env[k] = (ba * inv_pts).sqrt() as f32;
        db_env[k] = (bb * inv_pts).sqrt() as f32;
    }

    let prefer_env = !is_subsecond && (probe_ra < 0.25 || probe_rb < 0.25);

    let wave_corr_range_raw = |k0: usize, k1: usize, use_a: bool| -> f32 {
        if k1 <= k0 || k1 > nb {
            return 0.0;
        }
        let saa_raw = p_aa[k1] - p_aa[k0];
        let total_pts = ((k1 - k0) * pts_per_bin).max(1) as f64;
        if saa_raw / total_pts < quiet_msq {
            return 0.0;
        }
        let (sbb, sab) = if use_a {
            (p_ba[k1] - p_ba[k0], p_aba[k1] - p_aba[k0])
        } else {
            (p_bb[k1] - p_bb[k0], p_abb[k1] - p_abb[k0])
        };
        let denom = (saa_raw * sbb).sqrt();
        if denom < 1e-12 {
            0.0
        } else {
            (sab / denom).abs().min(1.0) as f32
        }
    };

    let wave_corr_range_hp = |k0: usize, k1: usize, use_a: bool| -> f32 {
        if !is_subsecond || k1 <= k0 || k1 > nb {
            return wave_corr_range_raw(k0, k1, use_a);
        }
        let saa_raw = p_aa[k1] - p_aa[k0];
        let total_pts = ((k1 - k0) * pts_per_bin).max(1) as f64;
        if saa_raw / total_pts < quiet_msq {
            return 0.0;
        }
        let saa_hp = p_aa_hp[k1] - p_aa_hp[k0];
        if saa_hp / total_pts >= quiet_msq * 0.15 {
            let (sbb, sab) = if use_a {
                (p_ba_hp[k1] - p_ba_hp[k0], p_aba_hp[k1] - p_aba_hp[k0])
            } else {
                (p_bb_hp[k1] - p_bb_hp[k0], p_abb_hp[k1] - p_abb_hp[k0])
            };
            let denom = (saa_hp * sbb).sqrt();
            return if denom < 1e-12 {
                0.0
            } else {
                (sab / denom).abs().min(1.0) as f32
            };
        }
        wave_corr_range_raw(k0, k1, use_a)
    };

    // Allow up to ±50 ms (~±1.2 frames @ 23.976 fps, capped at 25% of |delta_s|)
    // of envelope-lag tolerance when waveform correlation drops out (`wa, wb < 0.22`)
    // due to a 1-frame pre-commercial-break micro-shift (e.g. +42 ms right before a
    // +1.5 s act break), without affecting normal waveform-locked seams.
    let max_env_jitter_bins = (((abs_delta * 0.25) / bin_s).floor().max(0.0) as usize).min(5);
    let env_prefix = EnvPearsonPrefix::build(&m_env, &da_env, &db_env, max_env_jitter_bins);
    let env_corr_cal = |k0: usize, k1: usize, use_a: bool| -> f32 {
        if k1 <= k0 + 3 || k1 > nb {
            return 0.0;
        }
        let saa = p_aa[k1] - p_aa[k0];
        let total_pts = ((k1 - k0) * pts_per_bin).max(1) as f64;
        if saa / total_pts < quiet_msq {
            return 0.0;
        }
        let full_target = if use_a { &da_env[..] } else { &db_env[..] };
        let mut best_r = env_prefix.pearson_at_shift(k0, k1, use_a, 0, &m_env, full_target);
        if best_r < 0.65 && max_env_jitter_bins > 0 && k1 - k0 >= 12 {
            for shift in 1..=max_env_jitter_bins {
                if k1 + shift <= nb {
                    let r_pos = env_prefix.pearson_at_shift(
                        k0,
                        k1,
                        use_a,
                        shift as isize,
                        &m_env,
                        full_target,
                    );
                    if r_pos > best_r {
                        best_r = r_pos;
                    }
                }
                if k0 >= shift {
                    let r_neg = env_prefix.pearson_at_shift(
                        k0,
                        k1,
                        use_a,
                        -(shift as isize),
                        &m_env,
                        full_target,
                    );
                    if r_neg > best_r {
                        best_r = r_neg;
                    }
                }
            }
        }
        ((best_r - 0.30).max(0.0) * 1.15).min(1.0)
    };

    // Apples-to-apples `(score_a, score_b)` evaluation:
    // - For sub-second jumps (`|delta_s| < 2.0 s`), high-passed (`220 Hz`) waveform
    //   correlation suppresses periodic bass/LFE drones; if full-band raw waveform has
    //   decisively stronger directional contrast WITHOUT bass-drone ambiguity
    //   (`raw_min < 0.20`), prefer full-band raw so low-level room tone (< 220 Hz) still
    //   tracks Scene A cleanly right up to the real scene cut.
    // - For larger jumps (`|delta_s| >= 2.0 s`), combines waveform and calibrated envelope.
    let side_pair_bins = |k0: usize, k1: usize| -> (f32, f32) {
        if is_subsecond {
            let ha = wave_corr_range_hp(k0, k1, true);
            let hb = wave_corr_range_hp(k0, k1, false);
            let ra = wave_corr_range_raw(k0, k1, true);
            let rb = wave_corr_range_raw(k0, k1, false);
            let (wa, wb) = if ra.max(rb) >= 0.22
                && ra.min(rb) < 0.20
                && (ra - rb).abs() > (ha - hb).abs() + 0.08
            {
                (ra, rb)
            } else {
                (ha, hb)
            };
            if wa.max(wb) >= 0.22 {
                return (wa, wb);
            }
            let ea = env_corr_cal(k0, k1, true);
            let eb = env_corr_cal(k0, k1, false);
            if ea.max(eb) >= 0.30 {
                (ea, eb)
            } else {
                (wa, wb)
            }
        } else {
            let wa = wave_corr_range_raw(k0, k1, true);
            let wb = wave_corr_range_raw(k0, k1, false);
            (
                wa.max(env_corr_cal(k0, k1, true)),
                wb.max(env_corr_cal(k0, k1, false)),
            )
        }
    };

    // For `!is_subsecond`, the two sides in `side_pair_bins` are strictly independent,
    // so `corr_range` computes only the requested side (`use_a`).
    let corr_range = |k0: usize, k1: usize, use_a: bool| -> f32 {
        if !is_subsecond {
            wave_corr_range_raw(k0, k1, use_a).max(env_corr_cal(k0, k1, use_a))
        } else {
            let (sa, sb) = side_pair_bins(k0, k1);
            if use_a { sa } else { sb }
        }
    };

    let k_lo = (((t_in_lo - region_lo_s) / bin_s).ceil().max(edge_bins as f32)) as usize;
    let k_hi = (((t_in_hi - region_lo_s) / bin_s)
        .floor()
        .min((nb.saturating_sub(l_bins + edge_bins)) as f32)) as usize;
    if k_hi < k_lo {
        return None;
    }

    let sil_gate_db = silence_db + 3.0;
    // Conservative O(1) prefix-sum fast-reject table for `require_silent_interior`:
    // any bin strictly above `10^((sil_gate_db + 1e-4) / 20)` is guaranteed to have
    // `20*log10(v) > sil_gate_db`; if at least `len - idx` bins exceed it, `p85_db`
    // is mathematically guaranteed to fail `p85_db > sil_gate_db` without running
    // quickselect.
    let p_above_sil_gate: Vec<u32> = if require_silent_interior && !is_positive {
        let sil_gate_fast_lin = 10.0_f32.powf((sil_gate_db + 1e-4) / 20.0);
        let mut p = vec![0_u32; nb + 1];
        for b in 0..nb {
            p[b + 1] = p[b] + u32::from(m_env[b] > sil_gate_fast_lin);
        }
        p
    } else {
        Vec::new()
    };
    let mut p85_scratch: Vec<f32> = Vec::with_capacity(l_bins.max(32));
    let mut inside_p85_bins = |k_in: usize, k_out: usize| -> Option<f32> {
        if is_positive || k_out <= k_in || k_out > nb {
            return Some(-120.0);
        }
        let span = k_out - k_in;
        let trim = if span > 35 {
            15
        } else if span > 12 {
            5
        } else {
            0
        };
        let lo = (k_in + trim).min(k_out);
        let hi = k_out.saturating_sub(trim).max(lo);
        let (s_lo, s_hi) = if hi > lo { (lo, hi) } else { (k_in, k_out) };
        let slice_len = s_hi - s_lo;
        if slice_len == 0 {
            return Some(-120.0);
        }
        let idx = ((slice_len - 1) * 85) / 100;
        if !p_above_sil_gate.is_empty() {
            let count_gt = (p_above_sil_gate[s_hi] - p_above_sil_gate[s_lo]) as usize;
            if count_gt >= slice_len - idx {
                return None;
            }
        }
        p85_scratch.clear();
        p85_scratch.extend_from_slice(&m_env[s_lo..s_hi]);
        let (_, p85, _) = p85_scratch.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        Some(20.0 * (*p85).max(1e-6).log10())
    };

    let directional_passes = |d_pre: f32, d_post: f32, strict: bool| -> bool {
        if is_subsecond {
            if strict {
                (d_pre >= 0.06 && d_post >= 0.06)
                    || (d_pre >= -0.02 && d_post >= -0.02 && (d_pre + d_post) >= 0.35)
            } else {
                (d_pre >= 0.03 && d_post >= 0.03)
                    || (d_pre >= -0.03 && d_post >= -0.03 && (d_pre + d_post) >= 0.25)
            }
        } else if strict {
            (d_pre >= 0.04 && d_post >= 0.04)
                || (d_pre >= -0.03 && d_post >= -0.03 && (d_pre + d_post) >= 0.25)
        } else {
            d_pre >= -0.05 && d_post >= -0.05 && (d_pre + d_post) >= 0.12
        }
    };

    // Sweep every 10 ms bin in true O(1), keeping the top 5 distinct local peaks (>= 1.0 s apart)
    // so Stage-4 per-candidate vetoes can fall through from a spurious #1 peak to a valid #2+.
    let mut top_peaks: Vec<(f32, usize)> = Vec::with_capacity(6);
    let sep_bins = (1.0 / bin_s).round() as usize;

    for k in k_lo..=k_hi {
        let k_out = k + l_bins;
        let (c_pre_a, c_pre_b) = side_pair_bins(k - edge_bins, k);
        let (c_post_a, c_post_b) = side_pair_bins(k_out, k_out + edge_bins);
        let c_pre = c_pre_a;
        let c_post = c_post_b;
        if c_pre < 0.15 || c_post < 0.15 {
            continue;
        }
        let d_pre = c_pre_a - c_pre_b;
        let d_post = c_post_b - c_post_a;
        if !directional_passes(d_pre, d_post, false) {
            continue;
        }
        let p85_db = if require_silent_interior {
            let Some(v) = inside_p85_bins(k, k_out) else {
                continue;
            };
            if v > sil_gate_db {
                continue;
            }
            v
        } else {
            -120.0
        };
        let (c_near_pre_a, c_near_pre_b) = side_pair_bins(k - near_bins, k);
        let (c_near_post_a, c_near_post_b) = side_pair_bins(k_out, k_out + near_bins);
        let d_near_pre = c_near_pre_a - c_near_pre_b;
        let d_near_post = c_near_post_b - c_near_post_a;
        let near_wrong_floor = if is_positive { -0.20 } else { -0.15 };
        if d_near_pre < near_wrong_floor || d_near_post < near_wrong_floor {
            continue;
        }
        let (in_l_hi, in_r_lo) = if is_positive {
            ((k + inner_bins).min(nb), k_out.saturating_sub(inner_bins))
        } else {
            ((k + inner_bins).min(k_out), k_out.saturating_sub(inner_bins).max(k))
        };
        let c_in_l = corr_range(k, in_l_hi, true);
        let c_in_r = corr_range(in_r_lo, k_out, false);
        let sil_bonus = if require_silent_interior {
            0.55 + ((sil_gate_db - p85_db).clamp(0.0, 24.0) / 24.0) * 0.25
        } else {
            0.0
        };
        let contrast_bonus = if is_subsecond {
            0.75 * (d_pre + d_post)
        } else {
            0.25 * (d_pre + d_post)
        };
        let near_contrast_w = if is_positive { 0.35 } else { 0.55 };
        let score = (c_pre + c_post)
            + contrast_bonus
            + 0.45 * (c_near_pre_a + c_near_post_b)
            + near_contrast_w * (d_near_pre + d_near_post)
            - 0.60 * (c_in_l + c_in_r)
            + sil_bonus;

        if let Some(existing) = top_peaks.iter_mut().find(|(_, pk)| k.abs_diff(*pk) < sep_bins) {
            if score > existing.0 {
                *existing = (score, k);
            }
        } else if top_peaks.len() < 5 {
            top_peaks.push((score, k));
        } else if let Some((min_idx, &(min_s, _))) = top_peaks
            .iter()
            .enumerate()
            .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
        {
            if score > min_s {
                top_peaks[min_idx] = (score, k);
            }
        }
    }

    // Stage 2: Fine 5 ms refinement around each top Stage-1 peak, retaining per-peak
    // winners in `candidates` so Stage 4 evaluates and vetoes each candidate independently.
    let mut candidates: Vec<DualEdgeSeamResult> = Vec::with_capacity(top_peaks.len() + 4);
    let near_samps = (near_w_s * sr).round().max(16.0) as usize;
    let inner_samps = (inner_w_s * sr).round().max(16.0) as usize;

    let mut pre_prefix = Stage2LocalPrefix::default();
    let mut post_prefix = Stage2LocalPrefix::default();
    let mut m_hp_scratch: Vec<f64> = Vec::new();
    let mut fine_p85_scratch: Vec<f32> = Vec::new();
    let can_use_stage2_prefix = !is_scaled
        && (step_coarse == 1 || step_coarse == 2)
        && S::as_i16_slice(master).is_some()
        && S::as_i16_slice(donor).is_some();

    top_peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(_, peak_k) in &top_peaks {
        let center_s = region_lo_s + peak_k as f32 * bin_s;
        let f_lo = (center_s - DUAL_EDGE_FINE_RADIUS_S).max(t_in_lo);
        let f_hi = (center_s + DUAL_EDGE_FINE_RADIUS_S).min(t_in_hi);
        let steps = ((f_hi - f_lo) / DUAL_EDGE_FINE_STEP_S).round().max(1.0) as usize;

        if can_use_stage2_prefix {
            let m_i16 = S::as_i16_slice(master).unwrap();
            let d_i16 = S::as_i16_slice(donor).unwrap();
            let m_in_min = (f_lo * sr).round().max(0.0) as usize;
            let m_in_max = (f_hi * sr).round().max(0.0) as usize;
            let m_out_min = ((f_lo + l_s) * sr).round().max(0.0) as usize;
            let m_out_max = ((f_hi + l_s) * sr).round().max(0.0) as usize;
            let pre_lo = m_in_min.saturating_sub(edge_samps);
            let pre_hi = (m_in_max + inner_samps).min(master.len());
            let post_lo = m_out_min.saturating_sub(inner_samps);
            let post_hi = (m_out_max + edge_samps).min(master.len());
            if post_lo <= pre_hi {
                pre_prefix.build(
                    m_i16,
                    d_i16,
                    pre_lo.min(post_lo),
                    pre_hi.max(post_hi),
                    step_coarse,
                    lag_a_i,
                    lag_b_i,
                );
                post_prefix.range_lo = 0;
                post_prefix.range_hi = 0;
            } else {
                pre_prefix.build(m_i16, d_i16, pre_lo, pre_hi, step_coarse, lag_a_i, lag_b_i);
                post_prefix.build(
                    m_i16,
                    d_i16,
                    post_lo,
                    post_hi,
                    step_coarse,
                    lag_a_i,
                    lag_b_i,
                );
            }
        }

        let mut peak_best: Option<DualEdgeSeamResult> = None;
        for s in 0..=steps {
            let t_in_s = (f_lo + s as f32 * DUAL_EDGE_FINE_STEP_S).min(f_hi);
            let t_out_s = t_in_s + l_s;
            let m_in = (t_in_s * sr).round() as usize;
            let m_out = (t_out_s * sr).round() as usize;
            if m_in < edge_samps || m_out + edge_samps > master.len() {
                continue;
            }
            if !is_positive && m_out <= m_in {
                continue;
            }
            let p85_db = if is_positive {
                -120.0
            } else {
                measure_interior_p85_db_with_scratch(
                    master,
                    sample_rate,
                    t_in_s,
                    t_out_s,
                    &mut fine_p85_scratch,
                )
            };
            if require_silent_interior && p85_db > sil_gate_db {
                continue;
            }

            let eval_win_wave_raw = |start: usize, win: usize, use_a: bool| -> f32 {
                let (r, msq) = if can_use_stage2_prefix {
                    if let Some(res) = pre_prefix.query(start, win, use_a) {
                        res
                    } else if let Some(res) = post_prefix.query(start, win, use_a) {
                        res
                    } else {
                        let off = if use_a { off_a_eff } else { off_b_eff };
                        corr_at_lag_with_energy(
                            master,
                            donor,
                            start,
                            off,
                            sample_rate,
                            is_scaled,
                            donor_scale_ratio,
                            win,
                            step_coarse,
                        )
                    }
                } else {
                    let off = if use_a { off_a_eff } else { off_b_eff };
                    corr_at_lag_with_energy(
                        master,
                        donor,
                        start,
                        off,
                        sample_rate,
                        is_scaled,
                        donor_scale_ratio,
                        win,
                        step_coarse,
                    )
                };
                if msq < quiet_msq || !r.is_finite() {
                    0.0
                } else {
                    r.abs().min(1.0)
                }
            };

            let k = ((t_in_s - region_lo_s) / bin_s)
                .round()
                .clamp(edge_bins as f32, nb.saturating_sub(edge_bins) as f32) as usize;
            let k_out = ((t_out_s - region_lo_s) / bin_s)
                .round()
                .clamp(edge_bins as f32, nb.saturating_sub(edge_bins) as f32) as usize;

            let mut eval_fine_pair_with_wave =
                |start: usize, win: usize, b0: usize, b1: usize| -> (f32, f32, f32, f32) {
                    if is_subsecond {
                        let ra = eval_win_wave_raw(start, win, true);
                        let rb = eval_win_wave_raw(start, win, false);
                        let (r_hp_a, r_hp_b, hp_msq, raw_msq) = corr_at_lag_hp_pair_with_energy(
                            master,
                            donor,
                            start,
                            off_a_eff,
                            off_b_eff,
                            sample_rate,
                            is_scaled,
                            donor_scale_ratio,
                            win,
                            step_coarse,
                            &mut m_hp_scratch,
                        );
                        let (ha, hb) = if raw_msq < quiet_msq {
                            (0.0, 0.0)
                        } else if hp_msq >= quiet_msq * 0.15 {
                            (
                                if r_hp_a.is_finite() {
                                    r_hp_a.abs().min(1.0)
                                } else {
                                    ra
                                },
                                if r_hp_b.is_finite() {
                                    r_hp_b.abs().min(1.0)
                                } else {
                                    rb
                                },
                            )
                        } else {
                            (ra, rb)
                        };
                        let (wa, wb) = if ra.max(rb) >= 0.22
                            && ra.min(rb) < 0.20
                            && (ra - rb).abs() > (ha - hb).abs() + 0.08
                        {
                            (ra, rb)
                        } else {
                            (ha, hb)
                        };
                        if wa.max(wb) >= 0.22 {
                            return (wa, wb, wa, wb);
                        }
                        let ea = env_corr_cal(b0, b1, true);
                        let eb = env_corr_cal(b0, b1, false);
                        if ea.max(eb) >= 0.30 {
                            (ea, eb, wa, wb)
                        } else {
                            (wa, wb, wa, wb)
                        }
                    } else {
                        let wa = eval_win_wave_raw(start, win, true);
                        let wb = eval_win_wave_raw(start, win, false);
                        if prefer_env || wa.max(wb) < 0.30 {
                            (
                                wa.max(env_corr_cal(b0, b1, true)),
                                wb.max(env_corr_cal(b0, b1, false)),
                                wa,
                                wb,
                            )
                        } else {
                            (wa, wb, wa, wb)
                        }
                    }
                };

            let (c_pre_a, c_pre_b, wave_pre, _) =
                eval_fine_pair_with_wave(m_in - edge_samps, edge_samps, k - edge_bins, k);
            let (c_post_a, c_post_b, _, wave_post) =
                eval_fine_pair_with_wave(m_out, edge_samps, k_out, k_out + edge_bins);
            let c_pre = c_pre_a;
            let c_post = c_post_b;
            let d_pre = c_pre_a - c_pre_b;
            let d_post = c_post_b - c_post_a;
            if !directional_passes(d_pre, d_post, true) {
                continue;
            }

            let (c_near_pre_a, c_near_pre_b, _, _) = eval_fine_pair_with_wave(
                m_in - near_samps,
                near_samps,
                k.saturating_sub(near_bins),
                k,
            );
            let (c_near_post_a, c_near_post_b, _, _) = eval_fine_pair_with_wave(
                m_out,
                near_samps,
                k_out,
                (k_out + near_bins).min(nb),
            );
            let d_near_pre = c_near_pre_a - c_near_pre_b;
            let d_near_post = c_near_post_b - c_near_post_a;
            let near_wrong_floor = if is_positive { -0.20 } else { -0.15 };
            if d_near_pre < near_wrong_floor || d_near_post < near_wrong_floor {
                continue;
            }
            let eff_in = if is_positive {
                inner_samps.min(master.len() - m_in).min(m_in)
            } else {
                inner_samps.min(m_out - m_in)
            };
            let (in_l_hi, in_r_lo) = if is_positive {
                ((k + inner_bins).min(nb), k_out.saturating_sub(inner_bins))
            } else {
                ((k + inner_bins).min(k_out), k_out.saturating_sub(inner_bins).max(k))
            };
            let (c_in_l, _, _, _) = eval_fine_pair_with_wave(m_in, eff_in, k, in_l_hi);
            let (_, c_in_r, _, _) = eval_fine_pair_with_wave(m_out - eff_in, eff_in, in_r_lo, k_out);

            let sil_bonus = if require_silent_interior {
                0.55 + ((sil_gate_db - p85_db).clamp(0.0, 24.0) / 24.0) * 0.25
            } else {
                0.0
            };
            let contrast_bonus = if is_subsecond {
                0.75 * (d_pre + d_post)
            } else {
                0.25 * (d_pre + d_post)
            };
            let near_contrast_w = if is_positive { 0.35 } else { 0.55 };
            let score = (c_pre + c_post)
                + contrast_bonus
                + 0.45 * (c_near_pre_a + c_near_post_b)
                + near_contrast_w * (d_near_pre + d_near_post)
                - 0.60 * (c_in_l + c_in_r)
                + sil_bonus;
            let res = DualEdgeSeamResult {
                t_in_s,
                t_out_s,
                score,
                corr_pre: c_pre,
                corr_post: c_post,
                wave_pre,
                wave_post,
                d_pre,
                d_post,
                corr_in_left: c_in_l,
                corr_in_right: c_in_r,
                inside_p85_db: p85_db,
                in_master_silence: false,
            };
            if peak_best.map_or(true, |b| res.score > b.score) {
                peak_best = Some(res);
            }
        }
        if let Some(res) = peak_best {
            candidates.push(res);
        }
    }

    // Stage 3: Explicit Master silence candidate evaluation for BOTH:
    // - Standard-mode wide negative-delta black screens (`require_silent_interior`), AND
    // - Positive-delta cuts (`is_positive`, including sub-second commercial breaks where
    //   an act-break silence separates Scene A and Scene B by > 2 s so Stage 1/2 fixed
    //   windows fall inside silence).
    let speech_msq = 10.0_f64.powf(f64::from(speech_db) / 10.0);
    let edge_has_speech = |t_s: f32, half_win_s: f32| -> bool {
        let lo = ((t_s - half_win_s).max(0.0) * sr).round() as usize;
        let hi = (((t_s + half_win_s) * sr).round() as usize).min(master.len());
        if hi <= lo {
            return false;
        }
        let sum_sq: f64 = master[lo..hi]
            .iter()
            .map(|&x| {
                let v = f64::from(x.to_f32());
                v * v
            })
            .sum();
        sum_sq / (hi - lo) as f64 >= speech_msq
    };

    if require_silent_interior {
        for iv in master_silences {
            let w = iv.end_s - iv.start_s;
            if w < l_s - 0.25 || w > l_s + 15.0 {
                continue;
            }
            if iv.start_s < t_in_lo - 1.5 || iv.end_s > t_in_hi + l_s + 1.5 {
                continue;
            }
            let excess = (w - l_s).max(0.0);
            let t_in_cand = (iv.start_s + 0.5 * excess).clamp(t_in_lo, t_in_hi);
            let t_out_cand = t_in_cand + l_s;
            if t_in_cand < iv.start_s - 0.25 || t_out_cand > iv.end_s + 0.25 {
                continue;
            }
            if edge_has_speech(t_in_cand, 0.25) || edge_has_speech(t_out_cand, 0.25) {
                continue;
            }
            let p85_db = measure_interior_p85_db(master, sample_rate, t_in_cand, t_out_cand);
            if p85_db > sil_gate_db {
                continue;
            }
            let pre_t = iv.start_s - edge_w_s;
            let post_t = iv.end_s;
            if pre_t < 0.0 || post_t + edge_w_s > master_dur_s {
                continue;
            }
            let (c_pre, c_pre_wrong) = eval_directional_pair_at(
                master,
                donor,
                sample_rate,
                pre_t,
                edge_w_s,
                off_a_eff,
                off_b_eff,
                is_subsecond,
                donor_scale_ratio,
                quiet_msq,
            )
            .unwrap_or((0.0, 0.0));
            let (c_post_wrong, c_post) = eval_directional_pair_at(
                master,
                donor,
                sample_rate,
                post_t,
                edge_w_s,
                off_a_eff,
                off_b_eff,
                is_subsecond,
                donor_scale_ratio,
                quiet_msq,
            )
            .unwrap_or((0.0, 0.0));
            let d_pre = c_pre - c_pre_wrong;
            let d_post = c_post - c_post_wrong;
            if c_pre < 0.25 || c_post < 0.25 || d_pre <= 0.10 || d_post <= 0.10 {
                continue;
            }
            let sil_bonus = 0.55 + ((sil_gate_db - p85_db).clamp(0.0, 24.0) / 24.0) * 0.25;
            let contrast_bonus = if is_subsecond {
                0.75 * (d_pre + d_post)
            } else {
                0.25 * (d_pre + d_post)
            };
            let cand_score = (c_pre + c_post) + contrast_bonus + 0.25 * (c_pre + c_post) + sil_bonus;
            let cand = DualEdgeSeamResult {
                t_in_s: t_in_cand,
                t_out_s: t_out_cand,
                score: cand_score,
                corr_pre: c_pre,
                corr_post: c_post,
                wave_pre: c_pre,
                wave_post: c_post,
                d_pre,
                d_post,
                corr_in_left: 0.0,
                corr_in_right: 0.0,
                inside_p85_db: p85_db,
                in_master_silence: true,
            };
            candidates.push(cand);
        }
    } else if is_positive {
        let probe_w_s = if is_subsecond { 2.5_f32 } else { edge_w_s };
        let active_db = quiet_floor_db.max(silence_db - 6.0);
        let active_msq = 10.0_f64.powf(f64::from(active_db) / 10.0);

        for iv in master_silences {
            if iv.start_s <= 0.15 {
                continue;
            }
            let w = iv.end_s - iv.start_s;
            if w < 0.12 || w > 45.0 {
                continue;
            }
            if iv.end_s < t_in_lo - 1.5 || iv.start_s > t_in_hi + 1.5 {
                continue;
            }

            let valley_win = abs_delta.clamp(0.25, 1.50).min(w * 0.65).max(0.10);
            let (raw_valley_s, valley_db) =
                deepest_silence_valley_in_span(master, sample_rate, iv.start_s, iv.end_s, valley_win);
            let t_cut_cand = raw_valley_s.clamp(t_in_lo, t_in_hi);
            if t_cut_cand < iv.start_s - 0.15 || t_cut_cand > iv.end_s + 0.15 {
                continue;
            }
            let speech_half = (w * 0.35).clamp(0.03, 0.05);
            if edge_has_speech(t_cut_cand, speech_half) {
                continue;
            }

            let Some((c_pre_a, c_pre_b)) = probe_active_directional_pair(
                master,
                donor,
                sample_rate,
                iv.start_s,
                probe_w_s,
                true,
                6.0,
                off_a_eff,
                off_b_eff,
                is_subsecond,
                donor_scale_ratio,
                active_msq,
                quiet_msq,
            ) else {
                continue;
            };
            let Some((c_post_a, c_post_b)) = probe_active_directional_pair(
                master,
                donor,
                sample_rate,
                iv.end_s,
                probe_w_s,
                false,
                6.0,
                off_a_eff,
                off_b_eff,
                is_subsecond,
                donor_scale_ratio,
                active_msq,
                quiet_msq,
            ) else {
                continue;
            };
            let c_pre = c_pre_a;
            let c_post = c_post_b;
            let d_pre = c_pre_a - c_pre_b;
            let d_post = c_post_b - c_post_a;
            if c_pre < 0.25 || c_post < 0.25 || !directional_passes(d_pre, d_post, true) {
                continue;
            }

            let depth_bonus =
                ((f64::from(silence_db) - valley_db).clamp(0.0, 40.0) / 40.0) as f32 * 0.25;
            let sil_bonus = 0.55 + depth_bonus;
            let contrast_bonus = if is_subsecond {
                0.75 * (d_pre + d_post)
            } else {
                0.40 * (d_pre + d_post)
            };
            let cand_score = (c_pre + c_post) + contrast_bonus + 0.30 * (c_pre + c_post) + sil_bonus;
            let cand = DualEdgeSeamResult {
                t_in_s: t_cut_cand,
                t_out_s: t_cut_cand,
                score: cand_score,
                corr_pre: c_pre,
                corr_post: c_post,
                wave_pre: c_pre,
                wave_post: c_post,
                d_pre,
                d_post,
                corr_in_left: 0.0,
                corr_in_right: 0.0,
                inside_p85_db: valley_db as f32,
                in_master_silence: true,
            };
            candidates.push(cand);
        }
    }

    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Stage 4: Per-candidate acceptance gate — evaluate candidates in descending
    // score order so a vetoed spurious #1 peak cleanly falls through to a valid #2+.
    let quiet_rms = quiet_msq.sqrt() as f32;
    let far_pad_bins = (2.0 / bin_s).round() as usize;
    let far_span_bins = (6.0 / bin_s).round() as usize;
    let far_min_bins = (2.0 / bin_s).round() as usize;

    for mut chosen in candidates {
        if chosen.corr_pre < 0.25 || chosen.corr_post < 0.25 || chosen.score < 0.55 {
            continue;
        }
        if !directional_passes(chosen.d_pre, chosen.d_post, true) {
            continue;
        }
        let left_diverges =
            chosen.corr_in_left < chosen.corr_pre - 0.08 && chosen.corr_in_left < 0.65;
        let right_diverges =
            chosen.corr_in_right < chosen.corr_post - 0.08 && chosen.corr_in_right < 0.65;
        if !(left_diverges && right_diverges) {
            continue;
        }

        // Check whether `[t_in, t_out]` sits cleanly inside an act-break master silence
        // with zero active speech (`>= speech_db`) across the edges.
        if is_positive {
            let covering = master_silences.iter().find(|iv| {
                iv.start_s > 0.15
                    && iv.start_s <= chosen.t_in_s + 0.15
                    && iv.end_s >= chosen.t_in_s - 0.15
            });
            chosen.in_master_silence = covering.is_some_and(|iv| {
                let half = ((iv.end_s - iv.start_s) * 0.35).clamp(0.03, 0.05);
                !edge_has_speech(chosen.t_in_s, half)
            });
        } else {
            let covered_by_silence = master_silences.iter().any(|iv| {
                iv.start_s <= chosen.t_in_s + 0.25 && iv.end_s >= chosen.t_out_s - 0.25
            });
            // In `--fill-extended-scenes` (`!require_silent_interior`), distinguish real
            // scene ambience (`> -62 dBFS`, e.g. `-39 dBFS` room tone under `--silence-db=-35`)
            // from true deep black-screen silence (`<= -62 dBFS`), so wide ambient pauses
            // never pull a locked seam away from the exact acoustic scene cut.
            let deep_black_screen = require_silent_interior || chosen.inside_p85_db <= -62.0;
            chosen.in_master_silence = covered_by_silence
                && deep_black_screen
                && !edge_has_speech(chosen.t_in_s, 0.25)
                && !edge_has_speech(chosen.t_out_s, 0.25);
        }

        // Standard-mode internal energy gate (`!fill_extended_scenes` and `delta_s < -0.15`):
        // Prohibit marking `seam_locked = true` on a candidate whose interior contains active
        // Master audio (`inside_p85_db > silence_db + 3.0`, or outside Master silence with active
        // interior energy). This guarantees Speech Guard never pins a mute hole into an active scene.
        if require_silent_interior
            && (chosen.inside_p85_db > sil_gate_db
                || (!chosen.in_master_silence && chosen.inside_p85_db > silence_db))
        {
            continue;
        }

        // Veto A (full-interior already-matched check): for negative-delta extra scenes
        // (`L >= 2.0 s`, not inside deep act-break silence), reject any candidate whose
        // full interior `[t_in..t_out]` still correlates strongly with `off_a` or `off_b`
        // (linear or log-dB envelope without `quiet_msq` blindfold). Prevents quiet 1 s
        // edge pockets from hiding an interior that already belongs to Segment A or B.
        if !is_positive && l_s >= 2.0 && !chosen.in_master_silence {
            let k_in = ((chosen.t_in_s - region_lo_s) / bin_s)
                .round()
                .clamp(0.0, nb as f32) as usize;
            let k_out = ((chosen.t_out_s - region_lo_s) / bin_s)
                .round()
                .clamp(0.0, nb as f32) as usize;
            if k_out >= k_in + 20 && k_out <= nb {
                let int_lin_a = env_pearson(&m_env[k_in..k_out], &da_env[k_in..k_out]);
                let int_lin_b = env_pearson(&m_env[k_in..k_out], &db_env[k_in..k_out]);
                let int_db_a = env_db_pearson(&m_env[k_in..k_out], &da_env[k_in..k_out]);
                let int_db_b = env_db_pearson(&m_env[k_in..k_out], &db_env[k_in..k_out]);
                if int_lin_a.max(int_lin_b) >= 0.55 || int_db_a.max(int_db_b) >= 0.60 {
                    tracing::debug!(
                        t_in_s = format!("{:.3}", chosen.t_in_s),
                        t_out_s = format!("{:.3}", chosen.t_out_s),
                        int_lin_a = format!("{:+.2}", int_lin_a),
                        int_lin_b = format!("{:+.2}", int_lin_b),
                        int_db_a = format!("{:+.2}", int_db_a),
                        int_db_b = format!("{:+.2}", int_db_b),
                        "dual-edge seam vetoed: interior already matches segment A or B"
                    );
                    continue;
                }
            }
        }

        // Veto B (macroscopic far-context corroboration for pure-envelope locks):
        // when neither outer edge has real waveform correlation (`wave_pre < 0.15 && wave_post < 0.15`),
        // a 2 s step-drop into silence can produce a spurious high envelope correlation inside
        // the wrong segment. Require `FAR_PRE [t_in - 8s .. t_in - 2s]` to corroborate A and
        // `FAR_POST [t_out + 2s .. t_out + 8s]` to corroborate B whenever in-bounds and active.
        if !is_positive
            && !chosen.in_master_silence
            && chosen.wave_pre < 0.15
            && chosen.wave_post < 0.15
        {
            let k_in = ((chosen.t_in_s - region_lo_s) / bin_s)
                .round()
                .clamp(0.0, nb as f32) as usize;
            let k_out = ((chosen.t_out_s - region_lo_s) / bin_s)
                .round()
                .clamp(0.0, nb as f32) as usize;
            if k_in >= far_pad_bins + far_min_bins {
                let pre_hi = k_in - far_pad_bins;
                let pre_lo = pre_hi.saturating_sub(far_span_bins);
                let pre_active = m_env[pre_lo..pre_hi].iter().any(|&v| v >= quiet_rms);
                if pre_active {
                    let pre_a = env_db_pearson(&m_env[pre_lo..pre_hi], &da_env[pre_lo..pre_hi]);
                    let pre_b = env_db_pearson(&m_env[pre_lo..pre_hi], &db_env[pre_lo..pre_hi]);
                    if pre_b > pre_a + 0.05 || pre_a < 0.15 {
                        tracing::debug!(
                            t_in_s = format!("{:.3}", chosen.t_in_s),
                            far_pre_a = format!("{:+.2}", pre_a),
                            far_pre_b = format!("{:+.2}", pre_b),
                            "dual-edge pure-envelope seam vetoed by FAR_PRE context"
                        );
                        continue;
                    }
                }
            }
            if k_out + far_pad_bins + far_min_bins <= nb {
                let post_lo = k_out + far_pad_bins;
                let post_hi = (post_lo + far_span_bins).min(nb);
                let post_active = m_env[post_lo..post_hi].iter().any(|&v| v >= quiet_rms);
                if post_active {
                    let post_a = env_db_pearson(&m_env[post_lo..post_hi], &da_env[post_lo..post_hi]);
                    let post_b = env_db_pearson(&m_env[post_lo..post_hi], &db_env[post_lo..post_hi]);
                    if post_a > post_b + 0.05 || post_b < 0.15 {
                        tracing::debug!(
                            t_out_s = format!("{:.3}", chosen.t_out_s),
                            far_post_a = format!("{:+.2}", post_a),
                            far_post_b = format!("{:+.2}", post_b),
                            "dual-edge pure-envelope seam vetoed by FAR_POST context"
                        );
                        continue;
                    }
                }
            }
        }

        return Some(chosen);
    }

    None
}

/// 1-pole high-pass (`fc ~ 220 Hz`) normalized waveform cross-correlation of
/// `master[master_start..+window]` against `donor` at `offset_s`. Suppresses
/// LFE/bass downmix phase mismatch and low-frequency periodic drones so sub-second
/// cuts discriminate cleanly between `off_a` and `off_b`.
/// Returns `(signed_corr, hp_master_msq, raw_master_msq)`.
/// 1-pole high-pass (`fc ~ 220 Hz`) normalized waveform cross-correlation of
/// `master[master_start..+window]` against `donor` at BOTH `offset_a_s` and
/// `offset_b_s`, computing the master HP filter strictly ONCE into `m_hp_buf`
/// (instead of up to 8x across two offsets × three micro-lags).
/// Returns `(signed_corr_a, signed_corr_b, hp_master_msq, raw_master_msq)`.
#[allow(clippy::too_many_arguments)]
fn corr_at_lag_hp_pair_with_energy<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    master_start: usize,
    offset_a_s: f32,
    offset_b_s: f32,
    sample_rate: u32,
    is_scaled: bool,
    donor_scale_ratio: f64,
    window: usize,
    step: usize,
    m_hp_buf: &mut Vec<f64>,
) -> (f32, f32, f64, f64) {
    if master_start + window > master.len() || donor.len() < 2 || window == 0 {
        return (f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0);
    }
    let step = step.max(1);
    let eff_sr = f64::from(sample_rate) / step as f64;
    let hp_fc = 220.0_f64.min(0.08 * eff_sr);
    let hp_alpha = 1.0 / (1.0 + std::f64::consts::TAU * hp_fc / eff_sr);

    let count = (window + step - 1) / step;
    if count == 0 {
        return (f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0);
    }
    m_hp_buf.clear();
    if m_hp_buf.capacity() < count {
        m_hp_buf.reserve(count - m_hp_buf.capacity());
    }

    let mut saa_raw = 0.0_f64;
    let mut saa_hp = 0.0_f64;
    let mut m_hp_y = 0.0_f64;
    let mut m_prev_x = 0.0_f64;
    let mut i = 0usize;
    while i < window {
        let a = f64::from(master[master_start + i].to_f32());
        saa_raw += a * a;
        m_hp_y = hp_alpha * (m_hp_y + a - m_prev_x);
        m_prev_x = a;
        saa_hp += m_hp_y * m_hp_y;
        m_hp_buf.push(m_hp_y);
        i += step;
    }
    let raw_msq = saa_raw / count as f64;
    let hp_msq = saa_hp / count as f64;
    if saa_hp <= 1e-12 {
        return (0.0, 0.0, hp_msq, raw_msq);
    }

    let m_hp = &m_hp_buf[..count];
    let eval_offset = |offset_s: f32| -> f32 {
        let eval_lag = |dlag: i64| -> Option<f32> {
            let mut dh = 0.0_f64;
            let mut dp = 0.0_f64;
            let mut sab = 0.0_f64;
            let mut sbb = 0.0_f64;
            if is_scaled {
                let inv_ratio = 1.0 / donor_scale_ratio;
                let off_samps = f64::from(offset_s) * f64::from(sample_rate) + dlag as f64;
                let start_d = (master_start as f64 + off_samps) * inv_ratio;
                let end_d = ((master_start + window - 1) as f64 + off_samps) * inv_ratio;
                if start_d < 0.0 || end_d < 0.0 || (end_d.ceil() as usize) >= donor.len() {
                    return None;
                }
                let mut j = 0usize;
                for &mh in m_hp {
                    let d = ((master_start + j) as f64 + off_samps) * inv_ratio;
                    let idx = d.floor() as usize;
                    let frac = d - idx as f64;
                    let b = f64::from(donor[idx].to_f32()) * (1.0 - frac)
                        + f64::from(donor[idx + 1].to_f32()) * frac;
                    dh = hp_alpha * (dh + b - dp);
                    dp = b;
                    sab += mh * dh;
                    sbb += dh * dh;
                    j += step;
                }
            } else {
                let lag_samps =
                    (f64::from(offset_s) * f64::from(sample_rate)).round() as i64 + dlag;
                let d_start_i = master_start as i64 + lag_samps;
                if d_start_i < 0 {
                    return None;
                }
                let d_start = d_start_i as usize;
                if d_start + window > donor.len() {
                    return None;
                }
                let mut j = 0usize;
                for &mh in m_hp {
                    let b = f64::from(donor[d_start + j].to_f32());
                    dh = hp_alpha * (dh + b - dp);
                    dp = b;
                    sab += mh * dh;
                    sbb += dh * dh;
                    j += step;
                }
            }
            let denom = (saa_hp * sbb).sqrt();
            Some(if denom < 1e-12 {
                0.0
            } else {
                (sab / denom) as f32
            })
        };

        let Some(mut best_r) = eval_lag(0) else {
            return f32::NEG_INFINITY;
        };
        if best_r.abs() < 0.35 {
            for dlag in [-2_i64, 2_i64] {
                if let Some(r) = eval_lag(dlag) {
                    if r.abs() > best_r.abs() {
                        best_r = r;
                    }
                }
            }
        }
        best_r
    };

    (eval_offset(offset_a_s), eval_offset(offset_b_s), hp_msq, raw_msq)
}

#[allow(clippy::too_many_arguments)]
fn corr_at_lag_hp_with_energy<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    master_start: usize,
    offset_s: f32,
    sample_rate: u32,
    is_scaled: bool,
    donor_scale_ratio: f64,
    window: usize,
    step: usize,
) -> (f32, f64, f64) {
    if master_start + window > master.len() || donor.len() < 2 || window == 0 {
        return (f32::NEG_INFINITY, 0.0, 0.0);
    }
    let step = step.max(1);
    let eff_sr = f64::from(sample_rate) / step as f64;
    let hp_fc = 220.0_f64.min(0.08 * eff_sr);
    let hp_alpha = 1.0 / (1.0 + std::f64::consts::TAU * hp_fc / eff_sr);

    let count = (window + step - 1) / step;
    if count == 0 {
        return (f32::NEG_INFINITY, 0.0, 0.0);
    }
    let mut m_hp = Vec::with_capacity(count);
    let mut saa_raw = 0.0_f64;
    let mut saa_hp = 0.0_f64;
    let mut m_hp_y = 0.0_f64;
    let mut m_prev_x = 0.0_f64;
    let mut i = 0usize;
    while i < window {
        let a = f64::from(master[master_start + i].to_f32());
        saa_raw += a * a;
        m_hp_y = hp_alpha * (m_hp_y + a - m_prev_x);
        m_prev_x = a;
        saa_hp += m_hp_y * m_hp_y;
        m_hp.push(m_hp_y);
        i += step;
    }
    let raw_msq = saa_raw / count as f64;
    let hp_msq = saa_hp / count as f64;
    if saa_hp <= 1e-12 {
        return (0.0, hp_msq, raw_msq);
    }

    let eval_lag = |dlag: i64| -> Option<f32> {
        let mut dh = 0.0_f64;
        let mut dp = 0.0_f64;
        let mut sab = 0.0_f64;
        let mut sbb = 0.0_f64;
        if is_scaled {
            let inv_ratio = 1.0 / donor_scale_ratio;
            let off_samps = f64::from(offset_s) * f64::from(sample_rate) + dlag as f64;
            let start_d = (master_start as f64 + off_samps) * inv_ratio;
            let end_d = ((master_start + window - 1) as f64 + off_samps) * inv_ratio;
            if start_d < 0.0 || end_d < 0.0 || (end_d.ceil() as usize) >= donor.len() {
                return None;
            }
            let mut j = 0usize;
            for &mh in &m_hp {
                let d = ((master_start + j) as f64 + off_samps) * inv_ratio;
                let idx = d.floor() as usize;
                let frac = d - idx as f64;
                let b = f64::from(donor[idx].to_f32()) * (1.0 - frac)
                    + f64::from(donor[idx + 1].to_f32()) * frac;
                dh = hp_alpha * (dh + b - dp);
                dp = b;
                sab += mh * dh;
                sbb += dh * dh;
                j += step;
            }
        } else {
            let lag_samps = (f64::from(offset_s) * f64::from(sample_rate)).round() as i64 + dlag;
            let d_start_i = master_start as i64 + lag_samps;
            if d_start_i < 0 {
                return None;
            }
            let d_start = d_start_i as usize;
            if d_start + window > donor.len() {
                return None;
            }
            let mut j = 0usize;
            for &mh in &m_hp {
                let b = f64::from(donor[d_start + j].to_f32());
                dh = hp_alpha * (dh + b - dp);
                dp = b;
                sab += mh * dh;
                sbb += dh * dh;
                j += step;
            }
        }
        let denom = (saa_hp * sbb).sqrt();
        Some(if denom < 1e-12 {
            0.0
        } else {
            (sab / denom) as f32
        })
    };

    let Some(mut best_r) = eval_lag(0) else {
        return (f32::NEG_INFINITY, hp_msq, raw_msq);
    };
    if best_r.abs() < 0.35 {
        for dlag in [-2_i64, 2_i64] {
            if let Some(r) = eval_lag(dlag) {
                if r.abs() > best_r.abs() {
                    best_r = r;
                }
            }
        }
    }
    (best_r, hp_msq, raw_msq)
}

/// Evaluate `(score_a, score_b)` on Master `[t_s .. t_s + win_s]` using an
/// apples-to-apples modality:
/// - For `is_subsecond` (`|delta_s| < 2.0 s`), gives strict primacy to vocal-band
///   high-passed waveform correlation whenever either offset achieves `>= 0.22`,
///   using calibrated `10 ms` RMS envelope correlation strictly as a secondary
///   tie-breaker when waveform correlation is weak on BOTH offsets.
/// - For larger jumps (`>= 2.0 s`), combines waveform and calibrated envelope.
#[allow(clippy::too_many_arguments)]
fn eval_directional_pair_at<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    t_s: f32,
    win_s: f32,
    off_a: f32,
    off_b: f32,
    is_subsecond: bool,
    donor_scale_ratio: f64,
    quiet_msq: f64,
) -> Option<(f32, f32)> {
    let sr = f64::from(sample_rate);
    let win_samps = (f64::from(win_s) * sr).round() as usize;
    let m0 = (f64::from(t_s) * sr).round() as usize;
    if win_samps < 160 || m0 + win_samps > master.len() || donor.len() < 2 {
        return None;
    }
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let step = (sample_rate / 8_000).max(1) as usize;

    let (wa, wb, raw_msq) = if is_subsecond {
        let (ra_hp, hp_msq, r_msq) = corr_at_lag_hp_with_energy(
            master,
            donor,
            m0,
            off_a,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win_samps,
            step,
        );
        if r_msq < quiet_msq {
            return None;
        }
        if hp_msq >= quiet_msq * 0.15 {
            let (rb_hp, _, _) = corr_at_lag_hp_with_energy(
                master,
                donor,
                m0,
                off_b,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                win_samps,
                step,
            );
            let sa = if ra_hp.is_finite() {
                ra_hp.abs().min(1.0)
            } else {
                0.0
            };
            let sb = if rb_hp.is_finite() {
                rb_hp.abs().min(1.0)
            } else {
                0.0
            };
            (sa, sb, r_msq)
        } else {
            let (ra, _) = corr_at_lag_with_energy(
                master,
                donor,
                m0,
                off_a,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                win_samps,
                step,
            );
            let (rb, _) = corr_at_lag_with_energy(
                master,
                donor,
                m0,
                off_b,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                win_samps,
                step,
            );
            (
                if ra.is_finite() { ra.abs().min(1.0) } else { 0.0 },
                if rb.is_finite() { rb.abs().min(1.0) } else { 0.0 },
                r_msq,
            )
        }
    } else {
        let (ra, r_msq) = corr_at_lag_with_energy(
            master,
            donor,
            m0,
            off_a,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win_samps,
            step,
        );
        if r_msq < quiet_msq {
            return None;
        }
        let (rb, _) = corr_at_lag_with_energy(
            master,
            donor,
            m0,
            off_b,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win_samps,
            step,
        );
        (
            if ra.is_finite() { ra.abs().min(1.0) } else { 0.0 },
            if rb.is_finite() { rb.abs().min(1.0) } else { 0.0 },
            r_msq,
        )
    };
    if raw_msq < quiet_msq {
        return None;
    }

    if is_subsecond && wa.max(wb) >= 0.22 {
        return Some((wa, wb));
    }
    if !is_subsecond && wa >= 0.45 && wb >= 0.45 {
        return Some((wa, wb));
    }

    // 10 ms RMS envelope Pearson fallback (evaluated identically for both offsets).
    let bin_samps = (0.010 * sr).round().max(16.0) as usize;
    let nb = win_samps / bin_samps;
    if nb < 8 {
        return Some((wa, wb));
    }
    let inv_ratio = 1.0 / donor_scale_ratio;
    let off_a_samps = f64::from(off_a) * sr;
    let off_b_samps = f64::from(off_b) * sr;
    let mut m_e = Vec::with_capacity(nb);
    let mut da_e = Vec::with_capacity(nb);
    let mut db_e = Vec::with_capacity(nb);
    let mut a_ok = true;
    let mut b_ok = true;
    for b in 0..nb {
        let s0 = m0 + b * bin_samps;
        let mut ms = 0.0_f64;
        let mut das = 0.0_f64;
        let mut dbs = 0.0_f64;
        let mut cnt = 0usize;
        let mut j = 0usize;
        while j < bin_samps {
            let a = f64::from(master[s0 + j].to_f32());
            ms += a * a;
            if a_ok {
                let d_pos = ((s0 + j) as f64 + off_a_samps) * inv_ratio;
                if d_pos < 0.0 || (d_pos as usize) + 1 >= donor.len() {
                    a_ok = false;
                } else {
                    let d_idx = d_pos as usize;
                    let frac = d_pos - d_idx as f64;
                    let dv = f64::from(donor[d_idx].to_f32()) * (1.0 - frac)
                        + f64::from(donor[d_idx + 1].to_f32()) * frac;
                    das += dv * dv;
                }
            }
            if b_ok {
                let d_pos = ((s0 + j) as f64 + off_b_samps) * inv_ratio;
                if d_pos < 0.0 || (d_pos as usize) + 1 >= donor.len() {
                    b_ok = false;
                } else {
                    let d_idx = d_pos as usize;
                    let frac = d_pos - d_idx as f64;
                    let dv = f64::from(donor[d_idx].to_f32()) * (1.0 - frac)
                        + f64::from(donor[d_idx + 1].to_f32()) * frac;
                    dbs += dv * dv;
                }
            }
            cnt += 1;
            j += step;
        }
        let inv_c = 1.0 / cnt.max(1) as f64;
        m_e.push((ms * inv_c).sqrt() as f32);
        da_e.push((das * inv_c).sqrt() as f32);
        db_e.push((dbs * inv_c).sqrt() as f32);
    }
    let cal_env = |env: &[f32], ok: bool| -> f32 {
        if !ok {
            return 0.0;
        }
        let r = env_pearson(&m_e, env);
        if is_subsecond {
            ((r - 0.35).max(0.0) * 1.25).min(1.0)
        } else {
            ((r - 0.45).max(0.0) * 1.40).min(1.0)
        }
    };
    let ea = cal_env(&da_e, a_ok);
    let eb = cal_env(&db_e, b_ok);
    if is_subsecond {
        if ea.max(eb) >= 0.30 {
            Some((ea, eb))
        } else {
            Some((wa, wb))
        }
    } else {
        Some((wa.max(ea), wb.max(eb)))
    }
}

/// Probe active audio immediately outside a silence edge (`edge_s`), skipping any
/// immediately-adjacent quiet stretch (up to `max_skip_s`) so directional contrast
/// is measured on genuinely active audio on both sides of the candidate cut.
#[allow(clippy::too_many_arguments)]
fn probe_active_directional_pair<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    edge_s: f32,
    probe_w_s: f32,
    search_left: bool,
    max_skip_s: f32,
    off_a: f32,
    off_b: f32,
    is_subsecond: bool,
    donor_scale_ratio: f64,
    active_msq: f64,
    quiet_msq: f64,
) -> Option<(f32, f32)> {
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let win_s = probe_w_s.clamp(1.2, 3.5);
    let step_s = 0.5_f32;
    let mut skip = 0.0_f32;
    let mut best_quiet: Option<(f64, f32)> = None;

    while skip <= max_skip_s + 1e-4 {
        let t0 = if search_left {
            edge_s - skip - win_s
        } else {
            edge_s + skip
        };
        if t0 < 0.0 || t0 + win_s > master_dur_s {
            break;
        }
        let s0 = (t0 * sr).round() as usize;
        let s1 = ((t0 + win_s) * sr).round().min(master.len() as f32) as usize;
        if s1 <= s0 + 32 {
            break;
        }
        let dec = (sample_rate / 4_000).max(1) as usize;
        let mut sq = 0.0_f64;
        let mut cnt = 0usize;
        let mut j = s0;
        while j < s1 {
            let v = f64::from(master[j].to_f32());
            sq += v * v;
            cnt += 1;
            j += dec;
        }
        let msq = sq / cnt.max(1) as f64;
        if msq >= active_msq {
            return eval_directional_pair_at(
                master,
                donor,
                sample_rate,
                t0,
                win_s,
                off_a,
                off_b,
                is_subsecond,
                donor_scale_ratio,
                quiet_msq,
            );
        }
        if msq >= quiet_msq && best_quiet.map_or(true, |(prev_msq, _)| msq > prev_msq) {
            best_quiet = Some((msq, t0));
        }
        skip += step_s;
    }

    let (_, best_t0) = best_quiet?;
    eval_directional_pair_at(
        master,
        donor,
        sample_rate,
        best_t0,
        win_s,
        off_a,
        off_b,
        is_subsecond,
        donor_scale_ratio,
        quiet_msq,
    )
}

/// Find the deepest contiguous RMS valley center inside `[lo_s, hi_s]` at `50 ms`
/// bin resolution. For flat silences (`max_db - min_db < 4 dB`), returns the exact
/// midpoint; for wide silences containing a deeper digital black screen, returns the
/// center of the longest contiguous minimum-dB plateau so two separated dips never
/// average onto an active hump between them.
fn deepest_silence_valley_in_span<S: AnchorSample>(
    master: &[S],
    sample_rate: u32,
    lo_s: f32,
    hi_s: f32,
    win_s: f32,
) -> (f32, f64) {
    let mid = 0.5 * (lo_s + hi_s);
    if sample_rate == 0 || master.is_empty() || hi_s <= lo_s + 0.05 {
        return (mid, -120.0);
    }
    let sr = f64::from(sample_rate);
    let bin_s = 0.05_f32;
    let span = hi_s - lo_s;
    let nb = ((span / bin_s).floor() as usize).max(1);
    let w_bins = ((win_s / bin_s).round() as usize).clamp(1, nb);
    let mut b_db = Vec::with_capacity(nb);
    let mut min_db = f64::INFINITY;
    let mut max_db = f64::NEG_INFINITY;
    for k in 0..nb {
        let a = ((f64::from(lo_s + k as f32 * bin_s) * sr).round().max(0.0) as usize)
            .min(master.len());
        let b = ((f64::from((lo_s + (k + 1) as f32 * bin_s).min(hi_s)) * sr)
            .round()
            .max(0.0) as usize)
            .min(master.len());
        let db = if b > a {
            let msq: f64 = master[a..b]
                .iter()
                .map(|&x| {
                    let v = f64::from(x.to_f32());
                    v * v
                })
                .sum::<f64>()
                / (b - a) as f64;
            10.0 * msq.max(1e-12).log10()
        } else {
            -120.0
        };
        min_db = min_db.min(db);
        max_db = max_db.max(db);
        b_db.push(db);
    }
    if max_db - min_db < 4.0 || nb <= w_bins {
        let mean = b_db.iter().sum::<f64>() / b_db.len().max(1) as f64;
        return (mid, mean);
    }
    let mut prefix = Vec::with_capacity(nb + 1);
    prefix.push(0.0_f64);
    for &d in &b_db {
        prefix.push(prefix.last().unwrap() + d);
    }
    let n_win = nb - w_bins + 1;
    let mut win_means = Vec::with_capacity(n_win);
    let mut best_mean = f64::INFINITY;
    for k in 0..n_win {
        let m = (prefix[k + w_bins] - prefix[k]) / w_bins as f64;
        if m < best_mean {
            best_mean = m;
        }
        win_means.push(m);
    }
    // Select the longest contiguous plateau within `best_mean + 0.5 dB`.
    let mut best_run = (0usize, 0usize); // (lo, hi) inclusive
    let mut cur_lo: Option<usize> = None;
    for (k, &m) in win_means.iter().enumerate() {
        if m <= best_mean + 0.5 {
            if cur_lo.is_none() {
                cur_lo = Some(k);
            }
            if let Some(lo) = cur_lo {
                if (k - lo) >= (best_run.1 - best_run.0) && (k - lo > best_run.1 - best_run.0 || best_run == (0, 0) && win_means[0] > best_mean + 0.5) {
                    best_run = (lo, k);
                }
            }
        } else {
            cur_lo = None;
        }
    }
    let mid_k = 0.5 * (best_run.0 + best_run.1) as f32;
    let center = (lo_s + (mid_k + 0.5 * w_bins as f32) * bin_s).clamp(lo_s, hi_s);
    (center, best_mean)
}

/// Unlocked fallback for positive-delta cuts (`seam_locked == false`): searches
/// Master silences inside `[lo_s, hi_s]` and selects the strongest candidate that
/// satisfies strictly positive directional contrast (`d_pre > 0` and `d_post > 0`),
/// preventing fallback snaps from ever choosing a late decoy pause where `d_pre < 0`.
#[allow(clippy::too_many_arguments)]
fn find_directional_positive_silence_fallback<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    lo_s: f32,
    hi_s: f32,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    silence_db: f32,
    speech_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
) -> Option<(f32, f32, f32)> {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 || off_b <= off_a {
        return None;
    }
    let abs_delta = off_b - off_a;
    let is_subsecond = abs_delta < 2.0;
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let active_msq = 10.0_f64.powf(f64::from(quiet_floor_db.max(silence_db - 6.0)) / 10.0);
    let speech_msq = 10.0_f64.powf(f64::from(speech_db) / 10.0);
    let sr = sample_rate as f32;
    let probe_w_s = if is_subsecond { 2.5_f32 } else { DUAL_EDGE_OUTER_W_S };

    let mut best: Option<(f32, f32, f32, f32)> = None; // (score, t_cut, s0, s1)
    for iv in master_silences {
        if iv.start_s <= 0.15 {
            continue;
        }
        let w = iv.end_s - iv.start_s;
        if w < 0.12 || w > 45.0 {
            continue;
        }
        if iv.end_s < lo_s || iv.start_s > hi_s {
            continue;
        }
        let valley_win = abs_delta.clamp(0.25, 1.50).min(w * 0.65).max(0.10);
        let (raw_t, valley_db) =
            deepest_silence_valley_in_span(master, sample_rate, iv.start_s, iv.end_s, valley_win);
        let t_cut = raw_t.clamp(lo_s, hi_s);
        let half = (w * 0.35).clamp(0.03, 0.05);
        let s0_idx = ((t_cut - half).max(0.0) * sr).round() as usize;
        let s1_idx = (((t_cut + half) * sr).round() as usize).min(master.len());
        if s1_idx > s0_idx {
            let msq: f64 = master[s0_idx..s1_idx]
                .iter()
                .map(|&x| {
                    let v = f64::from(x.to_f32());
                    v * v
                })
                .sum::<f64>()
                / (s1_idx - s0_idx) as f64;
            if msq >= speech_msq {
                continue;
            }
        }
        let Some((pa, pb)) = probe_active_directional_pair(
            master,
            donor,
            sample_rate,
            iv.start_s,
            probe_w_s,
            true,
            6.0,
            off_a,
            off_b,
            is_subsecond,
            donor_scale_ratio,
            active_msq,
            quiet_msq,
        ) else {
            continue;
        };
        let Some((qa, qb)) = probe_active_directional_pair(
            master,
            donor,
            sample_rate,
            iv.end_s,
            probe_w_s,
            false,
            6.0,
            off_a,
            off_b,
            is_subsecond,
            donor_scale_ratio,
            active_msq,
            quiet_msq,
        ) else {
            continue;
        };
        let d_pre = pa - pb;
        let d_post = qb - qa;
        if d_pre <= 0.02 || d_post <= 0.02 {
            continue;
        }
        let depth_bonus =
            ((f64::from(silence_db) - valley_db).clamp(0.0, 40.0) / 40.0) as f32 * 0.25;
        let score = (pa + qb) + 0.75 * (d_pre + d_post) + depth_bonus;
        if best.map_or(true, |(bs, _, _, _)| score > bs) {
            best = Some((score, t_cut, iv.start_s, iv.end_s));
        }
    }
    best.map(|(_, t_cut, s0, s1)| (t_cut, s0, s1))
}

/// Evaluate combined local waveform + `10 ms` RMS envelope correlation at
/// `(master_t_s, offset_s)` over a `win_s` window. Robust to phase jitter across
/// lossy codecs (e.g. EAC3 5.1 vs AC3 2.0) while returning `None` on silence.
#[allow(clippy::too_many_arguments)]
fn eval_edge_match_score<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    t_s: f32,
    win_s: f32,
    offset_s: f32,
    donor_scale_ratio: f64,
    quiet_msq: f64,
) -> Option<f32> {
    let sr = sample_rate as f64;
    let win_samps = (f64::from(win_s) * sr).round() as usize;
    let m0 = (f64::from(t_s) * sr).round() as usize;
    if win_samps < 160 || m0 + win_samps > master.len() || donor.len() < 2 {
        return None;
    }
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let step = (sample_rate / 8_000).max(1) as usize;
    let (r_wave, m_msq) = corr_at_lag_with_energy(
        master,
        donor,
        m0,
        offset_s,
        sample_rate,
        is_scaled,
        donor_scale_ratio,
        win_samps,
        step,
    );
    if m_msq < quiet_msq {
        return None;
    }
    let wave_score = if r_wave.is_finite() {
        r_wave.abs().min(1.0)
    } else {
        0.0
    };
    if wave_score >= 0.45 {
        return Some(wave_score);
    }

    // 10 ms RMS envelope Pearson fallback (guards against sub-ms codec phase jitter).
    let bin_samps = (0.010 * sr).round().max(16.0) as usize;
    let nb = win_samps / bin_samps;
    if nb < 8 {
        return Some(wave_score);
    }
    let inv_ratio = 1.0 / donor_scale_ratio;
    let off_samps = f64::from(offset_s) * sr;
    let mut sum_m = 0.0_f64;
    let mut sum_d = 0.0_f64;
    let mut m_e = Vec::with_capacity(nb);
    let mut d_e = Vec::with_capacity(nb);
    for b in 0..nb {
        let s0 = m0 + b * bin_samps;
        let mut ms = 0.0_f64;
        let mut ds = 0.0_f64;
        let mut cnt = 0usize;
        let mut j = 0usize;
        while j < bin_samps {
            let a = f64::from(master[s0 + j].to_f32());
            ms += a * a;
            let d_pos = ((s0 + j) as f64 + off_samps) * inv_ratio;
            if d_pos < 0.0 || (d_pos as usize) + 1 >= donor.len() {
                return Some(wave_score);
            }
            let d_idx = d_pos as usize;
            let frac = d_pos - d_idx as f64;
            let dv = f64::from(donor[d_idx].to_f32()) * (1.0 - frac)
                + f64::from(donor[d_idx + 1].to_f32()) * frac;
            ds += dv * dv;
            cnt += 1;
            j += step;
        }
        let me = (ms / cnt.max(1) as f64).sqrt();
        let de = (ds / cnt.max(1) as f64).sqrt();
        sum_m += me;
        sum_d += de;
        m_e.push(me);
        d_e.push(de);
    }
    let mean_m = sum_m / nb as f64;
    let mean_d = sum_d / nb as f64;
    let mut num = 0.0_f64;
    let mut dm = 0.0_f64;
    let mut dd = 0.0_f64;
    for b in 0..nb {
        let x = m_e[b] - mean_m;
        let y = d_e[b] - mean_d;
        num += x * y;
        dm += x * x;
        dd += y * y;
    }
    let denom = (dm * dd).sqrt();
    let env_score = if denom > 1e-12 {
        (num / denom).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    // Calibrate envelope fallback so short-window chance correlation (<= 0.45)
    // never masquerades as a match while real codec-jittered audio (>= 0.65)
    // scores cleanly above the edge threshold.
    let env_calibrated = ((env_score - 0.45).max(0.0) * 1.40).min(1.0);
    Some(wave_score.max(env_calibrated))
}

/// Peek across a brief quiet/non-speech pause (`<= 2.5 s`) beyond `edge_s` toward
/// `limit_s` to see if `offset_s` reconnects with strong matching audio (`>= 0.30`
/// over `>= 0.80 s`). Returns the reconnected timestamp or `edge_s` if not found.
#[allow(clippy::too_many_arguments)]
fn grow_across_brief_pause<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    offset_s: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    speech_db: f32,
    edge_s: f32,
    limit_s: f32,
    grow_forward: bool,
) -> f32 {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return edge_s;
    }
    let max_pause_s = 2.5_f32;
    let probe_win_s = 1.20_f32;
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let step_s = 0.25_f32;
    let mut skip = 0.50_f32;
    while skip <= max_pause_s {
        let cand_t = if grow_forward {
            edge_s + skip
        } else {
            edge_s - skip
        };
        if (grow_forward && cand_t + probe_win_s > limit_s)
            || (!grow_forward && cand_t - probe_win_s < limit_s)
        {
            break;
        }
        let (p0, p1) = if grow_forward {
            (edge_s, cand_t)
        } else {
            (cand_t, edge_s)
        };
        // Never skip across active unmatched speech.
        if interval_has_active_speech(master, sample_rate, p0, p1, speech_db) {
            break;
        }
        let win_start = if grow_forward {
            cand_t
        } else {
            cand_t - probe_win_s
        };
        if let Some(score) = eval_edge_match_score(
            master,
            donor,
            sample_rate,
            win_start,
            probe_win_s,
            offset_s,
            donor_scale_ratio,
            quiet_msq,
        ) {
            if score >= 0.45 {
                return if grow_forward {
                    cand_t + probe_win_s
                } else {
                    cand_t - probe_win_s
                };
            }
        }
        skip += step_s;
    }
    edge_s
}

/// Outward Region Growing (`50 ms` step, `0.85 s` combined waveform + `10 ms` envelope
/// sliding window): expands `initial_edge_s` outward toward `limit_s` as long as Master
/// continues matching Donor at `offset_s`, recovering 2..4 s truncated at scene edges by
/// Stage-B half-windows.
#[allow(clippy::too_many_arguments)]
fn grow_segment_edge_outward<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    offset_s: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    initial_edge_s: f32,
    limit_s: f32,
    grow_forward: bool,
) -> f32 {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return initial_edge_s;
    }
    if grow_forward && limit_s <= initial_edge_s + 0.05 {
        return initial_edge_s;
    }
    if !grow_forward && initial_edge_s <= limit_s + 0.05 {
        return initial_edge_s;
    }

    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let win_s = 0.85_f32;
    let step_s = 0.05_f32;
    let mut cur = initial_edge_s;
    let mut last_good = initial_edge_s;
    let mut bad_active_s = 0.0_f32;
    let mut silent_s = 0.0_f32;

    loop {
        cur = if grow_forward {
            (cur + step_s).min(limit_s)
        } else {
            (cur - step_s).max(limit_s)
        };
        let t_win = if grow_forward {
            (cur - 0.25).max(0.0)
        } else {
            (cur - 0.60).max(0.0)
        };
        match eval_edge_match_score(
            master,
            donor,
            sample_rate,
            t_win,
            win_s,
            offset_s,
            donor_scale_ratio,
            quiet_msq,
        ) {
            Some(score) if score >= 0.24 => {
                last_good = cur;
                bad_active_s = (bad_active_s - step_s * 0.5).max(0.0);
                silent_s = 0.0;
            }
            Some(_) => {
                bad_active_s += step_s;
                if bad_active_s > 0.45 {
                    break;
                }
            }
            None => {
                silent_s += step_s;
                if silent_s > 0.80 {
                    break;
                }
            }
        }
        if (grow_forward && cur >= limit_s) || (!grow_forward && cur <= limit_s) {
            break;
        }
    }
    last_good
}

/// Independently locate where a single segment's correlation drops (`is_end = true`)
/// or rises (`is_end = false`) within `[search_lo, search_hi]`, using a global
/// cumulative step-change objective at `0.10 s` resolution followed by a `0.02 s`
/// local refinement pass.
#[allow(clippy::too_many_arguments)]
fn refine_single_segment_edge<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    offset_s: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    search_lo: f32,
    search_hi: f32,
    is_end: bool,
) -> Option<f32> {
    if search_hi - search_lo < 0.5 || sample_rate == 0 {
        return None;
    }
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let step_s = 0.10_f32;
    let win_s = 0.60_f32;
    let n_bins = ((search_hi - search_lo) / step_s).floor() as usize;
    if n_bins < 4 {
        return None;
    }

    let thr = 0.28_f32;
    let mut weights = vec![0.0_f32; n_bins];
    let mut matched_bins = 0usize;
    let mut unmatched_bins = 0usize;
    for b in 0..n_bins {
        let center_t = search_lo + (b as f32 + 0.5) * step_s;
        let t_win = (center_t - 0.5 * win_s).max(0.0);
        if let Some(score) = eval_edge_match_score(
            master,
            donor,
            sample_rate,
            t_win,
            win_s,
            offset_s,
            donor_scale_ratio,
            quiet_msq,
        ) {
            weights[b] = score - thr;
            if score >= thr {
                matched_bins += 1;
            } else {
                unmatched_bins += 1;
            }
        } else {
            // Silent bin: tiny negative bias so silence falls outside the dubbed active
            // region rather than clipping into active dialogue.
            weights[b] = -0.02;
        }
    }
    if matched_bins == 0 {
        return None;
    }
    if unmatched_bins == 0 {
        // Entire search bracket still matches -> edge is at the outer limit.
        return Some(if is_end { search_hi } else { search_lo });
    }

    // Prefix sum maximization:
    // - is_end: maximize sum_{b < k} weights[b] (MATCH on left, NO_MATCH on right)
    // - !is_end: minimize sum_{b < k} weights[b] (NO_MATCH on left, MATCH on right)
    let mut pref = 0.0_f32;
    let mut best_k = 0usize;
    let mut best_val = 0.0_f32;
    for k in 0..=n_bins {
        if k > 0 {
            pref += weights[k - 1];
        }
        let better = if is_end {
            pref > best_val
        } else {
            pref < best_val
        };
        if better {
            best_val = pref;
            best_k = k;
        }
    }
    let coarse_edge_s = (search_lo + best_k as f32 * step_s).clamp(search_lo, search_hi);

    // Fine 20 ms pass within ±0.40 s around `coarse_edge_s` using a 0.30 s window.
    let f_lo = (coarse_edge_s - 0.40).max(search_lo);
    let f_hi = (coarse_edge_s + 0.40).min(search_hi);
    let f_step = 0.02_f32;
    let f_win = 0.30_f32;
    let fn_bins = ((f_hi - f_lo) / f_step).floor() as usize;
    if fn_bins < 4 {
        return Some(coarse_edge_s);
    }
    let mut f_pref = 0.0_f32;
    let mut f_best_k = 0usize;
    let mut f_best_val = 0.0_f32;
    for k in 0..=fn_bins {
        if k > 0 {
            let center_t = f_lo + ((k - 1) as f32 + 0.5) * f_step;
            let t_win = (center_t - 0.5 * f_win).max(0.0);
            let w = eval_edge_match_score(
                master,
                donor,
                sample_rate,
                t_win,
                f_win,
                offset_s,
                donor_scale_ratio,
                quiet_msq,
            )
            .map(|s| s - thr)
            .unwrap_or(-0.02);
            f_pref += w;
        }
        let better = if is_end {
            f_pref > f_best_val
        } else {
            f_pref < f_best_val
        };
        if better {
            f_best_val = f_pref;
            f_best_k = k;
        }
    }
    Some((f_lo + f_best_k as f32 * f_step).clamp(search_lo, search_hi))
}

#[derive(Debug, Clone, Copy)]
struct RescuedMonotonicSubseg {
    offset_s: f32,
    core_start_s: f32,
    core_end_s: f32,
}

/// Search an unlocked wide negative-delta transition `[edge_a .. edge_b]` (where
/// `(edge_b - edge_a) - (off_a - off_b) >= 0.80 s`, proving unmapped Donor audio
/// exists between `seg_a` and `seg_b`) for short strictly-monotonic intermediate
/// sub-segments (`off_b + 0.08 <= off_mid <= off_a - 0.08`) that were too short to
/// dominate wide sliding correlation windows.
///
/// Uses a single precomputed Donor band FFT (`prepare_donor_spectrum`) followed by
/// `locate_with_donor_spectrum_in_range` over `1.25 s` windows (`0.25 s` hop), direct
/// waveform/contrast verification, median offset clustering, and O(C²) DP selection
/// of the highest-weight strictly monotonic chain (both Master and Donor time
/// non-decreasing, offset strictly decreasing).
#[allow(clippy::too_many_arguments)]
fn find_intermediate_monotonic_subsegments<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    edge_a: f32,
    edge_b: f32,
    seg_a: Segment,
    seg_b: Segment,
    donor_scale_ratio: f64,
    silence_db: f32,
    quiet_floor_db: f32,
) -> Vec<RescuedMonotonicSubseg> {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return Vec::new();
    }
    let off_a = seg_a.donor_offset_s;
    let off_b = seg_b.donor_offset_s;
    let l_s = off_a - off_b;
    if l_s < 0.80 || edge_b <= edge_a + l_s + 0.80 {
        return Vec::new();
    }

    let sr_f64 = f64::from(sample_rate);
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let donor_dur_scaled_s = ((donor.len() as f64 / sr_f64) * donor_scale_ratio) as f32;
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;

    let scan_lo = (edge_a - 0.50).max(seg_a.master_start_s).max(0.0);
    let scan_hi = (edge_b + 0.50).min(seg_b.master_end_s).min(master_dur_s);
    if scan_hi - scan_lo < 1.25 {
        return Vec::new();
    }

    let d_reg_lo = (edge_a + off_a - 0.60).max(0.0);
    let d_reg_hi = (edge_b + off_b + 0.60).min(donor_dur_scaled_s);
    let d_reg_dur_s = d_reg_hi - d_reg_lo;
    if d_reg_dur_s < 1.10 || d_reg_dur_s > 95.0 {
        return Vec::new();
    }

    let win_s = 1.25_f32.min(d_reg_dur_s * 0.55).max(0.75);
    let hop_s = 0.25_f32;
    let win_samps = (win_s * sr).round() as usize;
    let d_reg_len = (d_reg_dur_s * sr).round() as usize;
    if win_samps < 128 || d_reg_len <= win_samps + 32 {
        return Vec::new();
    }

    // Extract the small Donor band `[d_reg_lo .. d_reg_hi]` once (handles FPS scaling).
    let mut donor_reg = Vec::with_capacity(d_reg_len);
    if is_scaled {
        let inv_ratio = 1.0 / donor_scale_ratio;
        let d_start_samps = f64::from(d_reg_lo) * sr_f64;
        for k in 0..d_reg_len {
            let pos = (d_start_samps + k as f64) * inv_ratio;
            let idx = pos.floor().max(0.0) as usize;
            if idx + 1 < donor.len() {
                let frac = (pos - idx as f64) as f32;
                let v = donor[idx].to_f32() * (1.0 - frac) + donor[idx + 1].to_f32() * frac;
                donor_reg.push(v);
            } else {
                donor_reg.push(0.0);
            }
        }
    } else {
        let d0 = (f64::from(d_reg_lo) * sr_f64).round().max(0.0) as usize;
        let d1 = (d0 + d_reg_len).min(donor.len());
        donor_reg.extend(donor[d0..d1].iter().map(|&s| s.to_f32()));
        if donor_reg.len() < d_reg_len {
            donor_reg.resize(d_reg_len, 0.0);
        }
    }

    let engine = PhatEngine::new(win_samps, donor_reg.len(), sample_rate);
    let mut time_buf = vec![0.0_f32; engine.fft_len()];
    let mut donor_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
    let mut work_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0); engine.scratch_len()];
    engine.prepare_donor_spectrum(&donor_reg, &mut time_buf, &mut donor_spec, &mut scratch);

    let step_corr = (sample_rate / 8_000).max(1) as usize;
    let active_db_floor = f64::from(quiet_floor_db.max(silence_db - 6.0));
    let active_msq_floor = 10.0_f64.powf(active_db_floor / 10.0);
    let max_lag = donor_reg.len() - win_samps;

    #[derive(Clone, Copy)]
    struct ProbeHit {
        t_start: f32,
        t_end: f32,
        offset_s: f32,
        conf: f32,
        p2s: f32,
        wc: f32,
    }

    let mut hits: Vec<ProbeHit> = Vec::new();
    let mut t_m = scan_lo;
    while t_m + win_s <= scan_hi + 0.01 {
        let m0 = (f64::from(t_m) * sr_f64).round().max(0.0) as usize;
        if m0 + win_samps > master.len() {
            break;
        }
        let m_slice = &master[m0..m0 + win_samps];

        // Skip silent probe windows.
        let mut m_sq = 0.0_f64;
        let mut m_cnt = 0usize;
        let mut j = 0usize;
        while j < win_samps {
            let v = f64::from(m_slice[j].to_f32());
            m_sq += v * v;
            m_cnt += 1;
            j += step_corr;
        }
        if m_sq / (m_cnt.max(1) as f64) < active_msq_floor {
            t_m += hop_s;
            continue;
        }

        // Restrict lag range to `[off_b - 0.10 .. off_a + 0.10]` so audio belonging to
        // `off_a` or `off_b` peaks on the outer offset and gets rejected cleanly.
        let lag_lo_f = (f64::from(t_m + off_b - 0.10 - d_reg_lo) * sr_f64).floor();
        let lag_hi_f = (f64::from(t_m + off_a + 0.10 - d_reg_lo) * sr_f64).ceil();
        if lag_hi_f <= 0.0 || lag_lo_f >= max_lag as f64 {
            t_m += hop_s;
            continue;
        }
        let lag_lo = (lag_lo_f.max(0.0) as usize).min(max_lag);
        let lag_hi = (lag_hi_f.min(max_lag as f64) as usize).min(max_lag);
        if lag_hi <= lag_lo + 16 {
            t_m += hop_s;
            continue;
        }

        let res = engine.locate_with_donor_spectrum_in_range(
            m_slice,
            donor_reg.len(),
            &donor_spec,
            lag_lo,
            lag_hi,
            &mut time_buf,
            &mut work_spec,
            &mut scratch,
        );
        let off_m = d_reg_lo + res.donor_offset_exact / sr - t_m;
        if res.confidence >= 14.0
            && res.peak_to_second_ratio >= 1.60
            && off_m >= off_b + 0.08
            && off_m <= off_a - 0.08
        {
            // Direct waveform correlation at `off_m` (±2 samples micro-jitter) vs `off_a`/`off_b`.
            let d_idx_c = res.donor_offset_in_slice;
            let mut best_wc = 0.0_f32;
            for dl in [-2_isize, -1, 0, 1, 2] {
                let di = d_idx_c as isize + dl;
                if di < 0 || (di as usize) + win_samps > donor_reg.len() {
                    continue;
                }
                let du = di as usize;
                let mut sab = 0.0_f64;
                let mut sbb = 0.0_f64;
                let mut jj = 0usize;
                while jj < win_samps {
                    let a = f64::from(m_slice[jj].to_f32());
                    let b = f64::from(donor_reg[du + jj]);
                    sab += a * b;
                    sbb += b * b;
                    jj += step_corr;
                }
                let den = (m_sq * sbb).sqrt();
                if den > 1e-12 {
                    let c = (sab / den).abs().min(1.0) as f32;
                    if c > best_wc {
                        best_wc = c;
                    }
                }
            }
            let (wc_a_raw, _) = corr_at_lag_with_energy(
                master,
                donor,
                m0,
                off_a,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                win_samps,
                step_corr,
            );
            let (wc_b_raw, _) = corr_at_lag_with_energy(
                master,
                donor,
                m0,
                off_b,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
                win_samps,
                step_corr,
            );
            let wc_a = if wc_a_raw.is_finite() { wc_a_raw.abs() } else { 0.0 };
            let wc_b = if wc_b_raw.is_finite() { wc_b_raw.abs() } else { 0.0 };
            let outer_max = wc_a.max(wc_b);

            let wave_confirmed = best_wc >= 0.25 && best_wc >= outer_max + 0.12;
            let phat_confirmed =
                res.confidence >= 22.0 && res.peak_to_second_ratio >= 2.20 && outer_max < 0.20;
            if wave_confirmed || phat_confirmed {
                hits.push(ProbeHit {
                    t_start: t_m,
                    t_end: t_m + win_s,
                    offset_s: off_m,
                    conf: res.confidence,
                    p2s: res.peak_to_second_ratio,
                    wc: best_wc,
                });
            }
        }
        t_m += hop_s;
    }

    if hits.is_empty() {
        return Vec::new();
    }

    // Cluster nearby probe hits sharing an intermediate offset within 60 ms.
    let mut raw_clusters: Vec<Vec<ProbeHit>> = Vec::new();
    for h in hits {
        let mut placed = false;
        for c in raw_clusters.iter_mut().rev() {
            let mut offs: Vec<f64> = c.iter().map(|x| f64::from(x.offset_s)).collect();
            let med = median_f64(&mut offs).unwrap_or(f64::from(c[0].offset_s)) as f32;
            let last_end = c.last().map_or(0.0, |x| x.t_end);
            if (h.offset_s - med).abs() <= 0.06 && h.t_start <= last_end + 0.75 {
                c.push(h);
                placed = true;
                break;
            }
        }
        if !placed {
            raw_clusters.push(vec![h]);
        }
    }

    struct ClusterSummary {
        offset_s: f32,
        core_start_s: f32,
        core_end_s: f32,
        center_s: f32,
        weight: f32,
    }

    let mut clusters: Vec<ClusterSummary> = Vec::new();
    for c in raw_clusters {
        let max_conf = c.iter().map(|x| x.conf).fold(0.0_f32, f32::max);
        let max_p2s = c.iter().map(|x| x.p2s).fold(0.0_f32, f32::max);
        let max_wc = c.iter().map(|x| x.wc).fold(0.0_f32, f32::max);
        let qualifies = (c.len() >= 2 && max_conf >= 16.0)
            || (c.len() == 1 && max_conf >= 30.0 && max_p2s >= 2.50 && max_wc >= 0.45);
        if !qualifies {
            continue;
        }

        // Sub-ms median offset from the stronger half of hits in this cluster.
        let mut by_conf = c.clone();
        by_conf.sort_by(|a, b| b.conf.total_cmp(&a.conf));
        let top_n = (by_conf.len() + 1) / 2;
        let mut top_offs: Vec<f64> = by_conf[..top_n]
            .iter()
            .map(|x| f64::from(x.offset_s))
            .collect();
        let offset_s = median_f64(&mut top_offs).unwrap_or(f64::from(by_conf[0].offset_s)) as f32;

        // Estimate active core span from high-confidence hits (shrinking the outer
        // 1.25 s window overhang so split midpoints land cleanly in the pauses).
        let strong: Vec<&ProbeHit> = c
            .iter()
            .filter(|x| x.wc >= 0.30 || x.conf >= 20.0)
            .collect();
        let (first_t, last_t) = if !strong.is_empty() {
            (strong[0].t_start, strong.last().unwrap().t_end)
        } else {
            (c[0].t_start, c.last().unwrap().t_end)
        };
        let overhang = (0.35 * win_s).min(0.35 * (last_t - first_t));
        let core_start_s = (first_t + overhang).min(last_t - 0.25);
        let core_end_s = (last_t - overhang).max(core_start_s + 0.25);
        let weight: f32 = c.iter().map(|x| x.conf.min(80.0)).sum();
        clusters.push(ClusterSummary {
            offset_s,
            core_start_s,
            core_end_s,
            center_s: 0.5 * (core_start_s + core_end_s),
            weight,
        });
    }

    if clusters.is_empty() {
        return Vec::new();
    }

    // Select highest-weight strictly monotonic chain (increasing Master & Donor time,
    // strictly decreasing offset in `(off_b, off_a)`).
    clusters.sort_by(|a, b| a.center_s.total_cmp(&b.center_s));
    let m = clusters.len();
    let mut dp = vec![0.0_f32; m];
    let mut prev = vec![None::<usize>; m];
    for q in 0..m {
        dp[q] = clusters[q].weight;
        for p in 0..q {
            let off_step = clusters[p].offset_s - clusters[q].offset_s;
            let master_ok = clusters[q].center_s > clusters[p].center_s + 0.25;
            let donor_p = clusters[p].center_s + clusters[p].offset_s;
            let donor_q = clusters[q].center_s + clusters[q].offset_s;
            let donor_ok = donor_q >= donor_p - 0.15;
            if off_step >= 0.08 && master_ok && donor_ok {
                let cand = dp[p] + clusters[q].weight;
                if cand > dp[q] {
                    dp[q] = cand;
                    prev[q] = Some(p);
                }
            }
        }
    }

    let mut best_end = 0usize;
    for q in 1..m {
        if dp[q] > dp[best_end] {
            best_end = q;
        }
    }
    let mut chain_idxs = Vec::new();
    let mut cur = Some(best_end);
    while let Some(idx) = cur {
        chain_idxs.push(idx);
        cur = prev[idx];
    }
    chain_idxs.reverse();

    chain_idxs
        .into_iter()
        .map(|idx| {
            let c = &clusters[idx];
            RescuedMonotonicSubseg {
                offset_s: c.offset_s,
                core_start_s: c.core_start_s,
                core_end_s: c.core_end_s,
            }
        })
        .collect()
}

/// Bilateral fallback selector for a still-unlocked wide negative-delta boundary
/// (`edge_b - edge_a >= L + 0.25`): sweeps candidate centers `c` strictly inside
/// `[edge_a + 0.5 * L, edge_b - 0.5 * L]` (so `[t_in, t_out] = [c - L/2, c + L/2]`
/// never invades confirmed Segment A or confirmed Segment B) and maximizes outer-edge
/// correlation (`pre(off_a)` before `t_in` + `post(off_b)` after `t_out`) minus
/// interior match correlation.
#[allow(clippy::too_many_arguments)]
fn select_bilateral_unlocked_center<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    edge_a: f32,
    edge_b: f32,
    off_a: f32,
    off_b: f32,
    l_s: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
) -> f32 {
    let safe_lo = edge_a + 0.5 * l_s;
    let safe_hi = edge_b - 0.5 * l_s;
    if safe_hi <= safe_lo + 0.05 || sample_rate == 0 {
        return 0.5 * (edge_a + edge_b);
    }
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let edge_w = 1.50_f32;
    let in_w = 1.00_f32.min(l_s * 0.40).max(0.25);
    let step_s = 0.10_f32;
    let n_steps = ((safe_hi - safe_lo) / step_s).round().max(1.0) as usize;

    let mut best_c = safe_hi;
    let mut best_score = f32::NEG_INFINITY;
    for k in 0..=n_steps {
        let c = (safe_lo + k as f32 * step_s).min(safe_hi);
        let t_in = c - 0.5 * l_s;
        let t_out = c + 0.5 * l_s;
        let pre_a = eval_edge_match_score(
            master,
            donor,
            sample_rate,
            (t_in - edge_w).max(0.0),
            edge_w,
            off_a,
            donor_scale_ratio,
            quiet_msq,
        )
        .unwrap_or(0.0);
        let post_b = eval_edge_match_score(
            master,
            donor,
            sample_rate,
            t_out,
            edge_w,
            off_b,
            donor_scale_ratio,
            quiet_msq,
        )
        .unwrap_or(0.0);
        let in_a = eval_edge_match_score(
            master,
            donor,
            sample_rate,
            t_in,
            in_w,
            off_a,
            donor_scale_ratio,
            quiet_msq,
        )
        .unwrap_or(0.0);
        let in_b = eval_edge_match_score(
            master,
            donor,
            sample_rate,
            (t_out - in_w).max(t_in),
            in_w,
            off_b,
            donor_scale_ratio,
            quiet_msq,
        )
        .unwrap_or(0.0);
        let score = pre_a + post_b - 0.50 * (in_a + in_b);
        if score > best_score {
            best_score = score;
            best_c = c;
        }
    }
    best_c
}

/// Resolve an overlapping direct cut between `off_a` (left) and `off_b` (right)
/// by maximizing `sum_{b < k} (score_a - score_b)` over `0.05 s` bins.
#[allow(clippy::too_many_arguments)]
fn refine_crossing_two_hypothesis<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    quiet_floor_db: f32,
    lo_s: f32,
    hi_s: f32,
) -> Option<f32> {
    if hi_s - lo_s < 0.25 || sample_rate == 0 {
        return None;
    }
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let step_s = 0.05_f32;
    let win_s = 0.40_f32;
    let n_bins = ((hi_s - lo_s) / step_s).floor() as usize;
    if n_bins < 3 {
        return None;
    }
    let mut pref = 0.0_f32;
    let mut best_k = n_bins / 2;
    let mut best_val = f32::NEG_INFINITY;
    for k in 0..=n_bins {
        if k > 0 {
            let center_t = lo_s + ((k - 1) as f32 + 0.5) * step_s;
            let t_win = (center_t - 0.5 * win_s).max(0.0);
            let sa = eval_edge_match_score(
                master,
                donor,
                sample_rate,
                t_win,
                win_s,
                off_a,
                donor_scale_ratio,
                quiet_msq,
            )
            .unwrap_or(0.0);
            let sb = eval_edge_match_score(
                master,
                donor,
                sample_rate,
                t_win,
                win_s,
                off_b,
                donor_scale_ratio,
                quiet_msq,
            )
            .unwrap_or(0.0);
            pref += sa - sb;
        }
        if pref > best_val {
            best_val = pref;
            best_k = k;
        }
    }
    Some((lo_s + best_k as f32 * step_s).clamp(lo_s, hi_s))
}

/// Micro-snap `center_s` within `±radius_s` (e.g. `±200 ms`) onto the local
/// `20 ms` minimum-RMS valley so direct or independent edges land between
/// syllables instead of cutting mid-phoneme.
fn local_rms_valley_micro_snap<S: AnchorSample>(
    samples: &[S],
    sample_rate: u32,
    center_s: f32,
    radius_s: f32,
    clamp_lo_s: f32,
    clamp_hi_s: f32,
) -> f32 {
    if sample_rate == 0 || samples.is_empty() || clamp_hi_s <= clamp_lo_s {
        return center_s;
    }
    let lo_s = (center_s - radius_s).max(clamp_lo_s).max(0.0);
    let hi_s = (center_s + radius_s).min(clamp_hi_s);
    if hi_s <= lo_s + 0.02 {
        return center_s.clamp(clamp_lo_s, clamp_hi_s);
    }
    let sr = f64::from(sample_rate);
    let win_samps = (0.020 * sr).round().max(16.0) as usize;
    let step_samps = (0.005 * sr).round().max(8.0) as usize;
    let lo_idx = (f64::from(lo_s) * sr).round() as usize;
    let hi_idx = ((f64::from(hi_s) * sr).round() as usize).min(samples.len());
    if hi_idx <= lo_idx + win_samps {
        return center_s.clamp(clamp_lo_s, clamp_hi_s);
    }
    let mut best_t = center_s.clamp(clamp_lo_s, clamp_hi_s);
    let mut best_msq = f64::INFINITY;
    let mut idx = lo_idx;
    while idx + win_samps <= hi_idx {
        let mut sq = 0.0_f64;
        for &s in &samples[idx..idx + win_samps] {
            let v = f64::from(s.to_f32());
            sq += v * v;
        }
        let msq = sq / win_samps as f64;
        // Slight quadratic preference for staying close to `center_s` on flat ties.
        let t = (idx + win_samps / 2) as f64 / sr;
        let dist = (t - f64::from(center_s)).abs();
        let penalized = msq * (1.0 + 0.05 * dist / f64::from(radius_s.max(0.05)));
        if penalized < best_msq {
            best_msq = penalized;
            best_t = t as f32;
        }
        idx += step_samps;
    }
    best_t.clamp(clamp_lo_s, clamp_hi_s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeadWindowClass {
    Matched,
    SharedSilence,
    Divergent,
    Ambiguous,
}

fn slice_rms_dbfs<S: AnchorSample>(slice: &[S]) -> f32 {
    if slice.is_empty() {
        return -120.0;
    }
    let mut sum_sq = 0.0_f64;
    for &s in slice {
        let v = f64::from(s.to_f32());
        sum_sq += v * v;
    }
    let msq = sum_sq / slice.len() as f64;
    if msq <= 1e-12 {
        -120.0
    } else {
        (10.0 * msq.log10()) as f32
    }
}

fn donor_window_rms_dbfs<S: AnchorSample>(
    donor: &[S],
    donor_start_s: f64,
    win_samps: usize,
    sample_rate: u32,
    is_scaled: bool,
    donor_scale_ratio: f64,
) -> Option<f32> {
    if win_samps == 0 || sample_rate == 0 || donor.len() < 2 {
        return None;
    }
    let sr = f64::from(sample_rate);
    if !is_scaled {
        let d0 = (donor_start_s * sr).round() as i64;
        if d0 < 0 {
            return None;
        }
        let d0 = d0 as usize;
        if d0 + win_samps > donor.len() {
            return None;
        }
        return Some(slice_rms_dbfs(&donor[d0..d0 + win_samps]));
    }
    let inv_ratio = 1.0 / donor_scale_ratio;
    let d_start_logical = donor_start_s * sr;
    if d_start_logical < 0.0 {
        return None;
    }
    let mut sum_sq = 0.0_f64;
    for i in 0..win_samps {
        let pos = (d_start_logical + i as f64) * inv_ratio;
        let idx = pos.floor() as usize;
        if idx + 1 >= donor.len() {
            return None;
        }
        let frac = pos - idx as f64;
        let v = f64::from(donor[idx].to_f32()) * (1.0 - frac)
            + f64::from(donor[idx + 1].to_f32()) * frac;
        sum_sq += v * v;
    }
    let msq = sum_sq / win_samps as f64;
    if msq <= 1e-12 {
        Some(-120.0)
    } else {
        Some((10.0 * msq.log10()) as f32)
    }
}

/// Evidence-backed backward walk from `seg0.master_start_s` toward `min_target_start_s`
/// (`max(0.0, -off)` or `donor_intro_end_master_s`) before extending the opening edge of
/// segment `#00` in `--reordered-scenes` mode.
///
/// Reuses one small `PhatEngine` and scratch buffers (zero large audio allocations) across
/// short backward windows (`<= 1.5 s` at `0.5 s` hop):
/// - **Matched** (`phat >= 6.5` or `edge >= 0.28`): confirms correlation and keeps backing up.
/// - **Shared silence** (both Master and Donor quiet): never blocks reaching `donor = 0.0 s`
///   so brief shared opening silence (`~1–2 s`) before the first line is preserved intact.
/// - **Divergent** (uncorrelated active audio, or strong energy asymmetry such as active
///   Master exclusive opening vs. Donor post-logo silence): stops the backward walk and
///   refines the exact correlation onset with clean silence/RMS-valley snap.
#[allow(clippy::too_many_arguments)]
fn refine_reordered_head_start_with_audio<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    seg0: Segment,
    min_target_start_s: f32,
    donor_scale_ratio: f64,
    silence_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
) -> f32 {
    let anchor_start_s = seg0.master_start_s;
    let gap_s = anchor_start_s - min_target_start_s;
    if sample_rate == 0
        || master.is_empty()
        || donor.len() < 2
        || gap_s <= REORDERED_GAP_MIN_OPEN_S
    {
        return anchor_start_s;
    }

    let sr = sample_rate as f32;
    let off = seg0.donor_offset_s;
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let quiet_floor_db = (silence_db - 10.0).min(QUIET_FOLEY_FLOOR_MAX_DB);
    let quiet_msq = 10.0_f64.powf(f64::from(quiet_floor_db) / 10.0);
    let active_floor_db = (silence_db - 3.0).clamp(-45.0, -32.0);
    let silent_asym_db = active_floor_db - 8.0;
    let ambient_asym_floor_db = (quiet_floor_db + 4.0).min(active_floor_db);
    let dead_silence_db = quiet_floor_db - 15.0;
    const ASYM_DELTA_DB: f32 = 12.0;
    const AMBIENT_ASYM_DELTA_DB: f32 = 20.0;

    let is_energy_asymmetric = |m_db: f32, d_db: f32| -> bool {
        (m_db >= active_floor_db && d_db < silent_asym_db && m_db - d_db >= ASYM_DELTA_DB)
            || (d_db >= active_floor_db && m_db < silent_asym_db && d_db - m_db >= ASYM_DELTA_DB)
            || (m_db >= ambient_asym_floor_db
                && d_db < dead_silence_db
                && m_db - d_db >= AMBIENT_ASYM_DELTA_DB)
            || (d_db >= ambient_asym_floor_db
                && m_db < dead_silence_db
                && d_db - m_db >= AMBIENT_ASYM_DELTA_DB)
    };

    // Tiny residual head gap (< 0.50 s): check once for obvious energy asymmetry, otherwise
    // allow reaching `min_target_start_s` so we never chop the opening attack of a scene.
    if gap_s < 0.50 {
        let m0 = (min_target_start_s * sr).round() as usize;
        let win_samps = (gap_s * sr).round().max(16.0) as usize;
        if m0 + win_samps <= master.len() {
            let m_db = slice_rms_dbfs(&master[m0..m0 + win_samps]);
            if let Some(d_db) = donor_window_rms_dbfs(
                donor,
                f64::from(min_target_start_s) + f64::from(off),
                win_samps,
                sample_rate,
                is_scaled,
                donor_scale_ratio,
            ) {
                if is_energy_asymmetric(m_db, d_db) {
                    return anchor_start_s;
                }
            }
        }
        return min_target_start_s;
    }

    let eff_win_s = gap_s.min(1.5_f32);
    let step_s = 0.5_f32;
    let win_samps = (eff_win_s * sr).round() as usize;
    if win_samps < 64 || master.len() < win_samps || donor.len() < win_samps {
        return anchor_start_s;
    }

    let probe_margin_samps = (LOCAL_PHAT_PROBE_MARGIN_S * sr).round() as usize;
    let donor_probe_len = win_samps + 2 * probe_margin_samps;
    let lag_tol_s = 0.045_f32;

    let engine = PhatEngine::new(win_samps, donor_probe_len, sample_rate);
    let mut time_buf = vec![0.0_f32; engine.fft_len()];
    let mut master_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
    let mut donor_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0); engine.scratch_len()];
    let mut scaled_buf: Vec<f32> = Vec::new();

    const HEAD_PHAT_MATCH_MIN: f32 = 6.5;
    const HEAD_PHAT_DIV_MAX: f32 = 5.0;
    const HEAD_EDGE_MATCH_MIN: f32 = 0.28;
    const HEAD_EDGE_DIV_MAX: f32 = 0.18;

    let mut earliest_match_s: Option<f32> = None;
    let mut first_div_end_s: Option<f32> = None;
    let mut last_div_start_s: Option<f32> = None;
    let mut divergent_steps: usize = 0;
    let mut energy_asym_steps: usize = 0;
    let mut ambiguous_steps: usize = 0;
    let mut stopped_on_divergence = false;

    let mut w0 = (anchor_start_s - eff_win_s).max(min_target_start_s);
    loop {
        let m_start = (w0 * sr).round() as usize;
        if m_start + win_samps > master.len() {
            break;
        }
        let m_slice = &master[m_start..m_start + win_samps];
        let m_db = slice_rms_dbfs(m_slice);
        let d_db = donor_window_rms_dbfs(
            donor,
            f64::from(w0) + f64::from(off),
            win_samps,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
        )
        .unwrap_or(-120.0);

        let energy_asymmetric = is_energy_asymmetric(m_db, d_db);
        let both_quiet = m_db < active_floor_db && d_db < active_floor_db;

        let cls = if energy_asymmetric {
            HeadWindowClass::Divergent
        } else if m_db < quiet_floor_db && d_db < quiet_floor_db {
            HeadWindowClass::SharedSilence
        } else {
            engine.prepare_master_spectrum(m_slice, &mut time_buf, &mut master_spec, &mut scratch);
            let phat = score_probe_offset(
                &engine,
                win_samps,
                &master_spec,
                donor,
                m_start,
                off,
                probe_margin_samps,
                donor_probe_len,
                lag_tol_s,
                sr,
                is_scaled,
                donor_scale_ratio,
                &mut scaled_buf,
                &mut time_buf,
                &mut donor_spec,
                &mut scratch,
            );
            let edge = eval_edge_match_score(
                master,
                donor,
                sample_rate,
                w0,
                eff_win_s,
                off,
                donor_scale_ratio,
                quiet_msq,
            )
            .unwrap_or(0.0);

            if phat >= HEAD_PHAT_MATCH_MIN || edge >= HEAD_EDGE_MATCH_MIN {
                HeadWindowClass::Matched
            } else if both_quiet {
                HeadWindowClass::SharedSilence
            } else if phat < HEAD_PHAT_DIV_MAX && edge < HEAD_EDGE_DIV_MAX {
                HeadWindowClass::Divergent
            } else {
                HeadWindowClass::Ambiguous
            }
        };

        match cls {
            HeadWindowClass::Matched => {
                earliest_match_s = Some(w0);
                first_div_end_s = None;
                last_div_start_s = None;
                divergent_steps = 0;
                energy_asym_steps = 0;
                ambiguous_steps = 0;
            }
            HeadWindowClass::SharedSilence => {}
            HeadWindowClass::Divergent => {
                if first_div_end_s.is_none() {
                    first_div_end_s = Some(w0 + eff_win_s);
                }
                last_div_start_s = Some(w0);
                divergent_steps += 1;
                if energy_asymmetric {
                    energy_asym_steps += 1;
                }
                let div_span_s = first_div_end_s.unwrap() - w0;
                if divergent_steps >= 4 && div_span_s >= 3.0 {
                    stopped_on_divergence = true;
                    break;
                }
            }
            HeadWindowClass::Ambiguous => {
                if first_div_end_s.is_none() {
                    first_div_end_s = Some(w0 + eff_win_s);
                }
                last_div_start_s = Some(w0);
                ambiguous_steps += 1;
                let div_span_s = first_div_end_s.unwrap() - w0;
                if divergent_steps + (ambiguous_steps / 2) >= 4 && div_span_s >= 3.0 {
                    stopped_on_divergence = true;
                    break;
                }
            }
        }

        if w0 <= min_target_start_s + 1e-4 {
            break;
        }
        w0 = (w0 - step_s).max(min_target_start_s);
    }

    let div_span_s = match (first_div_end_s, last_div_start_s) {
        (Some(hi), Some(lo)) => (hi - lo).max(0.0),
        _ => 0.0,
    };
    let sustained_divergence = stopped_on_divergence
        || (divergent_steps >= 2 && div_span_s >= 1.8)
        || (earliest_match_s.is_none()
            && divergent_steps >= 1
            && div_span_s >= 1.2
            && (gap_s < 2.0 || (energy_asym_steps >= 1 && gap_s <= 2.5)));

    if !sustained_divergence {
        return min_target_start_s;
    }

    // Stopped due to uncorrelated/divergent preceding audio: refine the exact transition
    // onset without pulling `#00` back into the uncorrelated Donor intro.
    let base_s = earliest_match_s.unwrap_or(anchor_start_s);
    let div_right_s = first_div_end_s.unwrap_or(base_s);

    let refined_start_s = if base_s > div_right_s + 0.15 {
        // Quiet pause `[div_right_s .. base_s]` separates the incompatible Donor intro from
        // the first shared scene: snap inside a Master silence close to `base_s` (preferring
        // the end of the silence right before `base_s` so we never eat into quiet Master audio).
        let mut sil_pick: Option<f32> = None;
        for s in master_silences {
            let lo = s.start_s.max(div_right_s);
            let hi = s.end_s.min(base_s);
            if hi > lo + 0.05 {
                let cand = (base_s - 0.15).clamp(lo, hi);
                sil_pick = Some(match sil_pick {
                    Some(prev) if (base_s - prev).abs() <= (base_s - cand).abs() => prev,
                    _ => cand,
                });
            }
        }
        sil_pick
            .unwrap_or_else(|| {
                let fallback_lo = (base_s - 0.25).max(div_right_s).max(min_target_start_s);
                local_rms_valley_micro_snap(
                    master,
                    sample_rate,
                    base_s,
                    0.20,
                    fallback_lo,
                    base_s.min(anchor_start_s),
                )
            })
            .clamp(min_target_start_s, anchor_start_s)
    } else {
        let bracket_lo = (div_right_s - eff_win_s)
            .min(base_s - 2.0)
            .max(min_target_start_s);
        let bracket_hi = (base_s + 1.5).min(seg0.master_end_s - 1.0);
        let raw_edge_s = if bracket_hi - bracket_lo >= 0.5 {
            if let Some(refined) = refine_single_segment_edge(
                master,
                donor,
                sample_rate,
                off,
                donor_scale_ratio,
                quiet_floor_db,
                bracket_lo,
                bracket_hi,
                false,
            ) {
                grow_segment_edge_outward(
                    master,
                    donor,
                    sample_rate,
                    off,
                    donor_scale_ratio,
                    quiet_floor_db,
                    refined,
                    bracket_lo,
                    false,
                )
            } else {
                base_s
            }
        } else {
            base_s
        };
        let edge_s = raw_edge_s.clamp(bracket_lo, anchor_start_s);

        if earliest_match_s.is_none() && edge_s >= anchor_start_s - 0.02 {
            // Segment `#00` is already pinned right at the correlation onset; avoid
            // pulling it backward into uncorrelated Donor silence.
            anchor_start_s
        } else {
            // Snap cleanly onto a nearby transition silence right before `edge_s` (without
            // moving forward over the first syllable), or fall back to local RMS valley snap.
            let mut sil_snap: Option<f32> = None;
            let sil_lo_lim = (edge_s - 0.50).max(bracket_lo);
            let sil_hi_lim = (edge_s + 0.05).min(anchor_start_s);
            for s in master_silences {
                let lo = s.start_s.max(sil_lo_lim);
                let hi = s.end_s.min(sil_hi_lim);
                if hi > lo + 0.04 {
                    let cand = hi.min(edge_s);
                    sil_snap = Some(match sil_snap {
                        Some(prev) if (edge_s - prev).abs() <= (edge_s - cand).abs() => prev,
                        _ => cand,
                    });
                }
            }
            sil_snap.unwrap_or_else(|| {
                local_rms_valley_micro_snap(
                    master,
                    sample_rate,
                    edge_s,
                    0.20,
                    bracket_lo,
                    edge_s.min(anchor_start_s),
                )
            })
        }
    }
    .clamp(min_target_start_s, anchor_start_s);

    tracing::info!(
        orig_start_s = format!("{:.3}", anchor_start_s),
        target_donor0_s = format!("{:.3}", min_target_start_s),
        refined_start_s = format!("{:.3}", refined_start_s),
        donor_entry_s = format!("{:.3}", (refined_start_s + off).max(0.0)),
        divergent_steps,
        div_span_s = format!("{:.2}", div_span_s),
        "stopped reordered head extension at real correlation onset (uncorrelated Donor opening excluded)"
    );

    refined_start_s
}

#[allow(clippy::too_many_arguments)]
fn regime_change_sweep<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    original: f32,
    half_hop_s: f32,
    scaled_lo: f32,
    scaled_hi: f32,
    seg_lo_bound: f32,
    seg_hi_bound: f32,
    guard: Option<BoundaryAnchorGuard>,
    off_a: f32,
    off_b: f32,
    donor_scale_ratio: f64,
    silence_db: f32,
    quiet_floor_db: f32,
    master_silences: &[crate::audio::vad::SilenceInterval],
) -> Option<RegimeChangeResult> {
    if sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return None;
    }
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let delta_s = off_b - off_a;
    let abs_delta = delta_s.abs();
    let window_s = guard
        .map(|g| g.prev_anchor_window_s.max(g.next_anchor_window_s))
        .unwrap_or(half_hop_s * 4.0)
        .max(half_hop_s * 4.0);
    let (prev_ref, next_ref) = match guard {
        Some(g) => (
            g.prev_anchor_center_s().min(original),
            g.next_anchor_center_s().max(original),
        ),
        None => (original - half_hop_s, original + half_hop_s),
    };
    let large_jump = abs_delta > 5.0;
    let margin_s = MIN_SCALED_HALF_BRACKET_S
        .max(window_s * REGIME_ZONE_WINDOW_FRAC + abs_delta);
    let zone_lo = (prev_ref - margin_s)
        .min(scaled_lo)
        .max(seg_lo_bound)
        .max(0.0);
    let zone_hi = (next_ref + margin_s)
        .max(scaled_hi)
        .min(seg_hi_bound)
        .min(master_dur_s);
    if zone_hi <= zone_lo + REGIME_BLOCK_S * 4.0 {
        return None;
    }

    let win = (REGIME_BLOCK_S * sr).round() as usize;
    if win < 32 {
        return None;
    }
    let lo_samp = (zone_lo * sr).round() as usize;
    let hi_samp = ((zone_hi * sr).round() as usize).min(master.len());
    let nb = hi_samp.saturating_sub(lo_samp) / win;
    if nb < 4 {
        return None;
    }

    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let step = (sample_rate / 8_000).max(1) as usize;

    let mut ca = Vec::with_capacity(nb);
    let mut cb = Vec::with_capacity(nb);
    let mut m_db = Vec::with_capacity(nb);
    let mut da_db = Vec::with_capacity(nb);
    let mut db_db = Vec::with_capacity(nb);
    let mut da_ok = Vec::with_capacity(nb);
    let mut db_ok = Vec::with_capacity(nb);

    for k in 0..nb {
        let s0 = lo_samp + k * win;
        let (corr_a, m_msq, da_msq, ok_a) = block_abs_corr_and_energy(
            master,
            donor,
            s0,
            off_a,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win,
            step,
        );
        let (corr_b, _, db_msq, ok_b) = block_abs_corr_and_energy(
            master,
            donor,
            s0,
            off_b,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win,
            step,
        );
        ca.push(corr_a);
        cb.push(corr_b);
        m_db.push(regime_msq_to_db(m_msq));
        da_db.push(regime_msq_to_db(da_msq));
        db_db.push(regime_msq_to_db(db_msq));
        da_ok.push(ok_a);
        db_ok.push(ok_b);
    }

    // Estimate global master-vs-donor level offset (dB) from outer quarters of the zone.
    let q = (nb / 4).max(2).min(nb);
    let mut gains = Vec::with_capacity(2 * q);
    for k in 0..q {
        if da_ok[k] && m_db[k] > -55.0 && da_db[k] > -60.0 {
            gains.push(m_db[k] - da_db[k]);
        }
    }
    for k in (nb - q)..nb {
        if db_ok[k] && m_db[k] > -55.0 && db_db[k] > -60.0 {
            gains.push(m_db[k] - db_db[k]);
        }
    }
    let g_db = median_f64(&mut gains).unwrap_or(0.0);

    let q_floor = f64::from(quiet_floor_db);
    let sil_db = f64::from(silence_db);
    let mut sim_a = Vec::with_capacity(nb);
    let mut sim_b = Vec::with_capacity(nb);
    let mut active_blocks = 0usize;
    let mut valid_wave_blocks = 0usize;
    for k in 0..nb {
        if m_db[k] <= q_floor {
            // Truly silent commercial / black-screen block: strictly neutral.
            sim_a.push(0.0);
            sim_b.push(0.0);
        } else if m_db[k] <= sil_db {
            active_blocks += 1;
            // Quiet foley / low-ambience band (`quiet_floor_db < m_db <= silence_db`):
            // evaluate direct 2-hypothesis correlation (`offset_a` vs `offset_b`) with a
            // clear margin, WITHOUT letting room-tone level similarity bias silent gaps.
            if ca[k] >= f64::from(FINE_MIN_CORR)
                && ca[k] >= cb[k] * f64::from(FINE_WIN_RATIO)
                && (ca[k] - cb[k]) >= f64::from(FINE_MIN_MARGIN)
            {
                sim_a.push(ca[k]);
                sim_b.push(0.0);
                valid_wave_blocks += 1;
            } else if cb[k] >= f64::from(FINE_MIN_CORR)
                && cb[k] >= ca[k] * f64::from(FINE_WIN_RATIO)
                && (cb[k] - ca[k]) >= f64::from(FINE_MIN_MARGIN)
            {
                sim_a.push(0.0);
                sim_b.push(cb[k]);
                valid_wave_blocks += 1;
            } else {
                sim_a.push(0.0);
                sim_b.push(0.0);
            }
        } else if large_jump && ca[k] < 0.20 && cb[k] < 0.20 {
            active_blocks += 1;
            sim_a.push(0.0);
            sim_b.push(0.0);
        } else {
            active_blocks += 1;
            valid_wave_blocks += 1;
            let allow_lvl_a = da_ok[k] && da_db[k] > -70.0 && (db_ok[k] || ca[k] >= 0.20);
            let allow_lvl_b = db_ok[k] && db_db[k] > -70.0 && (da_ok[k] || cb[k] >= 0.20);
            let lvl_a = if allow_lvl_a {
                (-((m_db[k] - da_db[k]) - g_db).abs() / 5.0).exp()
            } else {
                0.0
            };
            let lvl_b = if allow_lvl_b {
                (-((m_db[k] - db_db[k]) - g_db).abs() / 5.0).exp()
            } else {
                0.0
            };
            sim_a.push(ca[k] + REGIME_LEVEL_WEIGHT * lvl_a);
            sim_b.push(cb[k] + REGIME_LEVEL_WEIGHT * lvl_b);
        }
    }

    let only_a: f64 = sim_a.iter().sum();
    let only_b: f64 = sim_b.iter().sum();

    let mut best_score = f64::NEG_INFINITY;
    let mut cur_a = 0.0_f64;
    let mut cur_b = only_b;
    let mut scores = Vec::with_capacity(nb.saturating_sub(1));
    for split in 1..nb {
        cur_a += sim_a[split - 1];
        cur_b -= sim_b[split - 1];
        let s = cur_a + cur_b;
        if s > best_score {
            best_score = s;
        }
        scores.push(s);
    }

    let gain = best_score - only_a.max(only_b);

    // Cross-language / large-jump O(N) log-dB envelope fallback:
    // when `large_jump` (`|delta| > 5.0`) leaves waveform blocks sparse (`< 8%` active)
    // or produces weak waveform gain (`< 5.0`), sweep 2.0 s log-dB envelopes (10 ms bins,
    // floor -65 dB, ±200 ms micro-jitter in 100 ms steps, strict margin `r >= 0.50 && r > r_other + 0.15`).
    let wave_sparse = active_blocks > 0 && valid_wave_blocks * 100 < active_blocks * 8;
    if large_jump && (wave_sparse || !gain.is_finite() || gain < 5.0) {
        if let Some((env_lo, env_hi, env_gain)) = regime_log_env_fallback(
            master,
            donor,
            sample_rate,
            lo_samp,
            nb,
            win,
            &m_db,
            off_a,
            off_b,
            is_scaled,
            donor_scale_ratio,
            step,
        ) {
            if env_gain >= 2.0 && (!gain.is_finite() || gain < REGIME_MIN_GAIN || env_gain > gain) {
                let last_a_s = ((lo_samp as f32 + env_lo as f32 * win as f32) / sr)
                    .clamp(seg_lo_bound, seg_hi_bound);
                let first_b_s = ((lo_samp as f32 + env_hi as f32 * win as f32) / sr)
                    .clamp(seg_lo_bound, seg_hi_bound);
                let split_mid = (env_lo + env_hi) as f32 * 0.5;
                let mut refined_s = ((lo_samp as f32 + split_mid * win as f32) / sr)
                    .clamp(seg_lo_bound, seg_hi_bound);
                if first_b_s - last_a_s >= NEUTRAL_GAP_MIN_S {
                    if let Some(valley_s) = find_silence_valley_in_zone(
                        master,
                        sample_rate,
                        last_a_s,
                        first_b_s,
                        delta_s,
                        silence_db,
                        master_silences,
                        seg_lo_bound,
                        seg_hi_bound,
                    ) {
                        if valley_s >= last_a_s && valley_s <= first_b_s {
                            refined_s = valley_s;
                        }
                    }
                }
                tracing::debug!(
                    last_a_s = format!("{:.2}", last_a_s),
                    first_b_s = format!("{:.2}", first_b_s),
                    refined_s = format!("{:.2}", refined_s),
                    env_gain = format!("{:.2}", env_gain),
                    wave_gain = format!("{:.2}", gain),
                    valid_wave_blocks,
                    active_blocks,
                    "regime_change_sweep used O(N) 2s log-dB envelope fallback for sparse large_jump"
                );
                return Some(RegimeChangeResult {
                    refined_s,
                    last_a_s,
                    first_b_s,
                });
            }
        }
    }

    if !gain.is_finite() || gain < REGIME_MIN_GAIN {
        return None;
    }

    // Center across any tied-score plateau (e.g. a silent break between Scene A and Scene B).
    let tol = 1e-4;
    let mut k_lo = None;
    let mut k_hi = 0usize;
    for (idx, &s) in scores.iter().enumerate() {
        let split = idx + 1;
        if s >= best_score - tol {
            if k_lo.is_none() {
                k_lo = Some(split);
            }
            k_hi = split;
        }
    }
    let k_lo = k_lo?;
    let last_a_s = ((lo_samp as f32 + k_lo as f32 * win as f32) / sr).clamp(seg_lo_bound, seg_hi_bound);
    let first_b_s = ((lo_samp as f32 + k_hi as f32 * win as f32) / sr).clamp(seg_lo_bound, seg_hi_bound);
    let split_mid = (k_lo + k_hi) as f32 * 0.5;
    let mut refined_s = ((lo_samp as f32 + split_mid * win as f32) / sr).clamp(seg_lo_bound, seg_hi_bound);
    if first_b_s - last_a_s >= NEUTRAL_GAP_MIN_S {
        if let Some(valley_s) = find_silence_valley_in_zone(
            master,
            sample_rate,
            last_a_s,
            first_b_s,
            delta_s,
            silence_db,
            master_silences,
            seg_lo_bound,
            seg_hi_bound,
        ) {
            refined_s = valley_s;
        }
    }
    Some(RegimeChangeResult {
        refined_s,
        last_a_s,
        first_b_s,
    })
}

/// O(N) 2.0 s log-dB envelope regime-change fallback for `large_jump` (`|delta| > 5.0`)
/// boundaries where cross-language waveform blocks are sparse (`< 8%` active or weak gain).
///
/// Builds 10 ms log-dB RMS bins (floor `-65 dB`) over `[zone_lo - 2.5s .. zone_hi + 2.5s]`
/// in one decimated pass, scores each 0.25 s block via `max` 2.0 s envelope Pearson across
/// `±200 ms` micro-jitter (`100 ms` steps) with strict margin (`r >= 0.50 && r > r_other + 0.15`),
/// and returns the optimal tied-plateau split `(k_lo, k_hi, gain)`.
#[allow(clippy::too_many_arguments)]
fn regime_log_env_fallback<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    lo_samp: usize,
    nb: usize,
    win: usize,
    m_db: &[f64],
    off_a: f32,
    off_b: f32,
    is_scaled: bool,
    donor_scale_ratio: f64,
    step: usize,
) -> Option<(usize, usize, f64)> {
    if nb < 8 || sample_rate == 0 || master.is_empty() || donor.len() < 2 {
        return None;
    }
    let sr_f64 = f64::from(sample_rate);
    let bin_samps = (0.010 * sr_f64).round().max(16.0) as usize; // 10 ms bin
    let bins_per_block = (win as f64 / bin_samps as f64).round().max(1.0) as usize; // 25 bins = 0.25 s
    let env_win_bins = (2.0 / 0.010_f64).round() as usize; // 200 bins = 2.0 s
    let half_env_bins = env_win_bins / 2; // 100 bins = 1.0 s
    let max_shift_bins = 20usize; // ±200 ms
    let pad_bins = half_env_bins + max_shift_bins + 10; // 130 bins = 1.3 s
    let pad_samps = pad_bins * bin_samps;

    let env_lo_samp = lo_samp.saturating_sub(pad_samps);
    let zone_end_samp = lo_samp.saturating_add(nb * win);
    let env_hi_samp = zone_end_samp.saturating_add(pad_samps).min(master.len());
    let n_env_bins = env_hi_samp.saturating_sub(env_lo_samp) / bin_samps;
    if n_env_bins <= env_win_bins + 2 * max_shift_bins {
        return None;
    }

    let step = step.max(1);
    let pts_per_bin = (bin_samps + step - 1) / step;
    let inv_pts = 1.0 / pts_per_bin.max(1) as f64;
    let inv_ratio = 1.0 / donor_scale_ratio;
    let off_a_samps = f64::from(off_a) * sr_f64;
    let off_b_samps = f64::from(off_b) * sr_f64;
    let lag_a_i = off_a_samps.round() as i64;
    let lag_b_i = off_b_samps.round() as i64;
    let donor_len_i = donor.len() as i64;
    let msq_to_clamped_db = |msq: f64| -> f32 {
        let db = if msq <= 1e-12 {
            -120.0
        } else {
            10.0 * msq.log10()
        };
        db.max(DUAL_EDGE_ENV_DB_FLOOR) as f32
    };

    let mut m_env_db = vec![DUAL_EDGE_ENV_DB_FLOOR as f32; n_env_bins];
    let mut da_env_db = vec![DUAL_EDGE_ENV_DB_FLOOR as f32; n_env_bins];
    let mut db_env_db = vec![DUAL_EDGE_ENV_DB_FLOOR as f32; n_env_bins];
    let mut da_valid = vec![false; n_env_bins];
    let mut db_valid = vec![false; n_env_bins];

    for b in 0..n_env_bins {
        let s0 = env_lo_samp + b * bin_samps;
        let mut aa = 0.0_f64;
        let mut ba = 0.0_f64;
        let mut bb = 0.0_f64;
        let mut cnt_a = 0usize;
        let mut cnt_b = 0usize;
        let mut j = 0usize;
        if is_scaled {
            while j < bin_samps {
                let m_idx = s0 + j;
                let a = f64::from(master[m_idx].to_f32());
                aa += a * a;
                let da_pos = (m_idx as f64 + off_a_samps) * inv_ratio;
                if da_pos >= 0.0 {
                    let di = da_pos.floor() as usize;
                    if di + 1 < donor.len() {
                        let frac = da_pos - di as f64;
                        let v = f64::from(donor[di].to_f32()) * (1.0 - frac)
                            + f64::from(donor[di + 1].to_f32()) * frac;
                        ba += v * v;
                        cnt_a += 1;
                    }
                }
                let db_pos = (m_idx as f64 + off_b_samps) * inv_ratio;
                if db_pos >= 0.0 {
                    let di = db_pos.floor() as usize;
                    if di + 1 < donor.len() {
                        let frac = db_pos - di as f64;
                        let v = f64::from(donor[di].to_f32()) * (1.0 - frac)
                            + f64::from(donor[di + 1].to_f32()) * frac;
                        bb += v * v;
                        cnt_b += 1;
                    }
                }
                j += step;
            }
        } else {
            while j < bin_samps {
                let m_idx = s0 + j;
                let a = f64::from(master[m_idx].to_f32());
                aa += a * a;
                let da_i = m_idx as i64 + lag_a_i;
                if da_i >= 0 && da_i < donor_len_i {
                    let v = f64::from(donor[da_i as usize].to_f32());
                    ba += v * v;
                    cnt_a += 1;
                }
                let db_i = m_idx as i64 + lag_b_i;
                if db_i >= 0 && db_i < donor_len_i {
                    let v = f64::from(donor[db_i as usize].to_f32());
                    bb += v * v;
                    cnt_b += 1;
                }
                j += step;
            }
        }
        m_env_db[b] = msq_to_clamped_db(aa * inv_pts);
        if cnt_a == pts_per_bin {
            da_env_db[b] = msq_to_clamped_db(ba * inv_pts);
            da_valid[b] = true;
        }
        if cnt_b == pts_per_bin {
            db_env_db[b] = msq_to_clamped_db(bb * inv_pts);
            db_valid[b] = true;
        }
    }

    let base_bin = (lo_samp - env_lo_samp) / bin_samps;
    let shifts: [isize; 5] = [-20, -10, 0, 10, 20]; // ±200 ms in 100 ms steps
    let mut ea = vec![0.0_f64; nb];
    let mut eb = vec![0.0_f64; nb];

    for k in 0..nb {
        if m_db[k] <= -55.0 {
            continue;
        }
        let c_bin = base_bin + k * bins_per_block;
        if c_bin < half_env_bins + max_shift_bins
            || c_bin + half_env_bins + max_shift_bins > n_env_bins
        {
            continue;
        }
        let lo_b = c_bin - half_env_bins;
        let hi_b = c_bin + half_env_bins;
        let mv = &m_env_db[lo_b..hi_b];

        let mut best_ra = 0.0_f32;
        let mut best_rb = 0.0_f32;
        for &sh in &shifts {
            let s_lo = (lo_b as isize + sh) as usize;
            let s_hi = (hi_b as isize + sh) as usize;
            if da_valid[s_lo] && da_valid[s_hi - 1] {
                let ra = env_pearson(mv, &da_env_db[s_lo..s_hi]);
                if ra > best_ra {
                    best_ra = ra;
                }
            }
            if db_valid[s_lo] && db_valid[s_hi - 1] {
                let rb = env_pearson(mv, &db_env_db[s_lo..s_hi]);
                if rb > best_rb {
                    best_rb = rb;
                }
            }
        }
        if best_ra >= 0.50 && best_ra > best_rb + 0.15 {
            ea[k] = f64::from(best_ra);
        } else if best_rb >= 0.50 && best_rb > best_ra + 0.15 {
            eb[k] = f64::from(best_rb);
        }
    }

    let only_a: f64 = ea.iter().sum();
    let only_b: f64 = eb.iter().sum();
    let mut best_score = f64::NEG_INFINITY;
    let mut cur_a = 0.0_f64;
    let mut cur_b = only_b;
    let mut scores = Vec::with_capacity(nb.saturating_sub(1));
    for split in 1..nb {
        cur_a += ea[split - 1];
        cur_b -= eb[split - 1];
        let s = cur_a + cur_b;
        if s > best_score {
            best_score = s;
        }
        scores.push(s);
    }
    let env_gain = best_score - only_a.max(only_b);
    if !env_gain.is_finite() || env_gain <= 0.0 {
        return None;
    }

    let tol = 1e-4;
    let mut k_lo = None;
    let mut k_hi = 0usize;
    for (idx, &s) in scores.iter().enumerate() {
        let split = idx + 1;
        if s >= best_score - tol {
            if k_lo.is_none() {
                k_lo = Some(split);
            }
            k_hi = split;
        }
    }
    Some((k_lo?, k_hi, env_gain))
}

// Lead-in staircase PCM audit constants (O(1) RAM, < 2 ms CPU).
const LEADIN_AUDIT_BLOCK_S: f32 = 0.25;
const LEADIN_AUDIT_MAX_BLOCKS: usize = 48;
const LEADIN_AUDIT_MAX_SPAN_S: f32 = 60.0;
const LEADIN_AUDIT_ACTIVE_MASTER_MSQ: f64 = 3.162_277_660_168_379_5e-6; // -55 dBFS
const LEADIN_AUDIT_ACTIVE_DONOR_MSQ: f64 = 1.0e-6; // -60 dBFS
const LEADIN_FAST_EXIT_SEG0_DUR_S: f32 = 25.0;
const LEADIN_MAIN_MIN_DUR_S: f32 = 20.0;
const LEADIN_WAVE_MED_PASS: f64 = 0.22;
const LEADIN_WAVE_P75_PASS: f64 = 0.30;
const LEADIN_WAVE_HI_FRAC_PASS: f64 = 0.25;
const LEADIN_ENV_R_PASS: f64 = 0.65;
const LEADIN_ENV_P75_MIN: f64 = 0.12;
const LEADIN_PHAT_MIN_CONF: f32 = 12.0;
const LEADIN_PHAT_MIN_P2S: f32 = 2.0;
const LEADIN_PHAT_REUSE_CONF: f32 = 15.0;
const LEADIN_PHAT_REUSE_P2S: f32 = 2.5;

#[derive(Debug, Clone, Copy, Default)]
struct SegmentPcmAudit {
    valid_blocks: usize,
    active_blocks: usize,
    med_abs_r: f64,
    p75_abs_r: f64,
    frac_hi: f64,
    env_r: f64,
}

impl SegmentPcmAudit {
    fn passes_fast_pcm(&self) -> bool {
        self.active_blocks >= 4
            && (self.med_abs_r >= LEADIN_WAVE_MED_PASS
                || (self.p75_abs_r >= LEADIN_WAVE_P75_PASS
                    && self.frac_hi >= LEADIN_WAVE_HI_FRAC_PASS))
    }

    fn passes_envelope_pcm(&self) -> bool {
        self.active_blocks >= 8
            && self.env_r >= LEADIN_ENV_R_PASS
            && self.p75_abs_r >= LEADIN_ENV_P75_MIN
    }
}

/// Compute the master-time `[start_s, end_s]` interval where `seg` actually
/// overlaps valid donor audio (`0 <= t_m + donor_offset_s <= donor_dur_s`),
/// accounting for `donor_scale_ratio`.
fn segment_donor_overlap_bounds(
    seg: Segment,
    master_len: usize,
    donor_len: usize,
    sample_rate: u32,
    donor_scale_ratio: f64,
) -> (f32, f32) {
    if sample_rate == 0 || master_len == 0 || donor_len < 2 {
        return (0.0, 0.0);
    }
    let sr = sample_rate as f32;
    let master_dur_s = master_len as f32 / sr;
    let donor_dur_s = if (donor_scale_ratio - 1.0).abs() >= 1e-9 {
        ((donor_len.saturating_sub(1) as f64 * donor_scale_ratio) / f64::from(sr)) as f32
    } else {
        donor_len as f32 / sr
    };
    let start_s = seg
        .master_start_s
        .max((-seg.donor_offset_s).max(0.0))
        .max(0.0)
        .min(master_dur_s);
    let end_s = seg
        .master_end_s
        .min(donor_dur_s - seg.donor_offset_s)
        .min(master_dur_s);
    (start_s, end_s)
}

/// Fast O(1)-RAM decimated 0.25 s block PCM audit of a single segment's claimed
/// `donor_offset_s` against the in-RAM 16 kHz anchor buffers.
fn audit_segment_pcm<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    seg: Segment,
    donor_scale_ratio: f64,
) -> SegmentPcmAudit {
    let sr = sample_rate as f32;
    let (start_s, overlap_end_s) = segment_donor_overlap_bounds(
        seg,
        master.len(),
        donor.len(),
        sample_rate,
        donor_scale_ratio,
    );
    let end_s = overlap_end_s.min(start_s + LEADIN_AUDIT_MAX_SPAN_S);
    if end_s <= start_s {
        return SegmentPcmAudit::default();
    }
    let dur_s = end_s - start_s;
    let win = (LEADIN_AUDIT_BLOCK_S * sr).round() as usize;
    if win < 32 || dur_s < LEADIN_AUDIT_BLOCK_S {
        return SegmentPcmAudit::default();
    }

    let n_blocks = ((dur_s / LEADIN_AUDIT_BLOCK_S).floor() as usize)
        .clamp(1, LEADIN_AUDIT_MAX_BLOCKS);
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let step = (sample_rate / 8_000).max(1) as usize;

    let mut corrs = Vec::with_capacity(n_blocks);
    let mut m_env = Vec::with_capacity(n_blocks);
    let mut d_env = Vec::with_capacity(n_blocks);
    let mut valid_blocks = 0usize;

    let max_start_s = (end_s - LEADIN_AUDIT_BLOCK_S).max(start_s);
    for k in 0..n_blocks {
        let ts = if n_blocks > 1 {
            start_s + (k as f32 / (n_blocks - 1) as f32) * (max_start_s - start_s)
        } else {
            start_s
        };
        let s0 = (ts * sr).round() as usize;
        if s0 + win > master.len() {
            continue;
        }
        let (c, m_msq, d_msq, ok) = block_abs_corr_and_energy(
            master,
            donor,
            s0,
            seg.donor_offset_s,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win,
            step,
        );
        if !ok {
            continue;
        }
        valid_blocks += 1;
        if m_msq >= LEADIN_AUDIT_ACTIVE_MASTER_MSQ && d_msq >= LEADIN_AUDIT_ACTIVE_DONOR_MSQ {
            corrs.push(c);
            m_env.push(regime_msq_to_db(m_msq));
            d_env.push(regime_msq_to_db(d_msq));
        }
    }

    let active_blocks = corrs.len();
    if active_blocks == 0 {
        return SegmentPcmAudit {
            valid_blocks,
            ..SegmentPcmAudit::default()
        };
    }

    let hi_count = corrs.iter().filter(|&&c| c >= 0.25).count();
    let frac_hi = hi_count as f64 / active_blocks as f64;
    corrs.sort_by(|a, b| a.total_cmp(b));
    let med_abs_r = if active_blocks % 2 == 1 {
        corrs[active_blocks / 2]
    } else {
        0.5 * (corrs[active_blocks / 2 - 1] + corrs[active_blocks / 2])
    };
    let p75_idx = ((active_blocks - 1) * 3) / 4;
    let p75_abs_r = corrs[p75_idx];

    let env_r = if active_blocks >= 6 {
        let mean_m = m_env.iter().sum::<f64>() / active_blocks as f64;
        let mean_d = d_env.iter().sum::<f64>() / active_blocks as f64;
        let mut num = 0.0_f64;
        let mut dm2 = 0.0_f64;
        let mut dd2 = 0.0_f64;
        for i in 0..active_blocks {
            let am = m_env[i] - mean_m;
            let ad = d_env[i] - mean_d;
            num += am * ad;
            dm2 += am * am;
            dd2 += ad * ad;
        }
        let denom = (dm2 * dd2).sqrt();
        if denom > 1e-9 {
            num / denom
        } else {
            0.0
        }
    } else {
        0.0
    };

    SegmentPcmAudit {
        valid_blocks,
        active_blocks,
        med_abs_r,
        p75_abs_r,
        frac_hi,
        env_r,
    }
}

/// Phase-invariant local GCC-PHAT confirmation on a single `<= 4 s` sub-window
/// centered inside `seg` with `±0.08 s` search margin. Used only as a tie-breaker
/// when waveform/envelope correlation is borderline (e.g. heavy phase dispersion).
fn local_phat_confirm_segment<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    seg: Segment,
    donor_scale_ratio: f64,
) -> (f32, f32) {
    let sr = sample_rate as f32;
    let (start_s, end_s) = segment_donor_overlap_bounds(
        seg,
        master.len(),
        donor.len(),
        sample_rate,
        donor_scale_ratio,
    );
    if end_s <= start_s {
        return (0.0, 0.0);
    }
    let dur_s = end_s - start_s;
    if dur_s < 1.5 {
        return (0.0, 0.0);
    }

    let sub_win_s = dur_s.min(4.0).max(1.5);
    let win_samps = (sub_win_s * sr).round() as usize;
    if win_samps < 64 || master.len() < win_samps || donor.len() < win_samps {
        return (0.0, 0.0);
    }
    let center_start_s = (start_s + (dur_s - sub_win_s) * 0.5)
        .max(start_s)
        .min((master.len() - win_samps) as f32 / sr);
    let master_start = (center_start_s * sr).round() as usize;
    if master_start + win_samps > master.len() {
        return (0.0, 0.0);
    }

    let probe_margin_samps = (LOCAL_PHAT_PROBE_MARGIN_S * sr).round() as usize;
    let donor_probe_len = win_samps + 2 * probe_margin_samps;
    let off_samps = (f64::from(seg.donor_offset_s) * f64::from(sr)).round() as i64;
    let target_start = master_start as i64 + off_samps - probe_margin_samps as i64;
    let donor_start = target_start.max(0) as usize;
    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;

    let mut scaled_buf: Vec<f32> = Vec::new();
    let donor_end_unscaled = if is_scaled {
        let inv_ratio = 1.0 / donor_scale_ratio;
        let max_scaled_len = ((donor.len().saturating_sub(1) as f64) * donor_scale_ratio).floor();
        if max_scaled_len <= donor_start as f64 + win_samps as f64 {
            return (0.0, 0.0);
        }
        let avail_end = (donor_start + donor_probe_len).min(max_scaled_len as usize);
        if avail_end <= donor_start + win_samps {
            return (0.0, 0.0);
        }
        let len = avail_end - donor_start;
        scaled_buf.resize(len, 0.0_f32);
        for (i, dst) in scaled_buf.iter_mut().enumerate() {
            let d = (donor_start + i) as f64 * inv_ratio;
            let idx = d.floor() as usize;
            let frac = (d - idx as f64) as f32;
            *dst = donor[idx].to_f32() * (1.0 - frac) + donor[idx + 1].to_f32() * frac;
        }
        0usize
    } else {
        let donor_end = (donor_start + donor_probe_len).min(donor.len());
        if donor_end <= donor_start + win_samps {
            return (0.0, 0.0);
        }
        donor_end
    };

    let engine = PhatEngine::new(win_samps, donor_probe_len, sample_rate);
    let mut time_buf = vec![0.0_f32; engine.fft_len()];
    let mut master_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
    let mut donor_spec = vec![Complex::new(0.0_f32, 0.0); engine.spectrum_len()];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0); engine.scratch_len()];

    engine.prepare_master_spectrum(
        &master[master_start..master_start + win_samps],
        &mut time_buf,
        &mut master_spec,
        &mut scratch,
    );
    let res = if is_scaled {
        engine.locate_with_master_spectrum(
            win_samps,
            &master_spec,
            scaled_buf.as_slice(),
            &mut time_buf,
            &mut donor_spec,
            &mut scratch,
        )
    } else {
        engine.locate_with_master_spectrum(
            win_samps,
            &master_spec,
            &donor[donor_start..donor_end_unscaled],
            &mut time_buf,
            &mut donor_spec,
            &mut scratch,
        )
    };
    let measured_offset_s =
        ((donor_start as f64 + f64::from(res.donor_offset_exact) - master_start as f64)
            / f64::from(sr)) as f32;
    if (measured_offset_s - seg.donor_offset_s).abs() <= 0.05 {
        (res.confidence, res.peak_to_second_ratio)
    } else {
        (0.0, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn is_leadin_candidate_confirmed<S: AnchorSample>(
    cand: Segment,
    audit: &SegmentPcmAudit,
    seg_main: Segment,
    main_audit: &SegmentPcmAudit,
    prev_kept_donor_end: Option<f32>,
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    anchors: &[AnchorPoint],
    default_window_s: f32,
    min_confidence: f32,
    tol: f32,
    donor_scale_ratio: f64,
) -> bool {
    let anchor_tol = tol.max(0.25);
    let t_entry_master = anchors
        .iter()
        .filter(|a| {
            a.confidence >= min_confidence
                && (a.offset_s - seg_main.donor_offset_s).abs() <= anchor_tol
        })
        .map(|a| a.master_time_s)
        .fold(f32::INFINITY, f32::min);
    let t_entry_master = if t_entry_master.is_finite() {
        t_entry_master
    } else {
        seg_main.master_start_s
    };
    let t_entry_donor = (t_entry_master + seg_main.donor_offset_s).max(0.0);
    let main_d_hi = (seg_main.master_end_s + seg_main.donor_offset_s).max(t_entry_donor);

    let mut cand_anchor_starts: Vec<f32> = Vec::new();
    let mut cand_anchor_centers: Vec<f32> = Vec::new();
    let mut cand_center_anchors: usize = 0;
    for a in anchors {
        if a.confidence >= min_confidence
            && a.master_time_s >= cand.master_start_s - default_window_s
            && a.master_time_s <= cand.master_end_s
            && (a.offset_s - cand.donor_offset_s).abs() <= anchor_tol
        {
            let w = a.effective_window_s(default_window_s);
            let center_m = a.master_time_s + 0.5 * w;
            if center_m >= cand.master_start_s && center_m <= cand.master_end_s {
                cand_center_anchors += 1;
            }
            cand_anchor_starts.push(a.master_time_s + cand.donor_offset_s);
            cand_anchor_centers.push(center_m + cand.donor_offset_s);
        }
    }
    let cand_seg_d_lo = cand.master_start_s + cand.donor_offset_s;
    let cand_seg_d_mid = 0.5 * (cand.master_start_s + cand.master_end_s) + cand.donor_offset_s;
    let cand_d_lo = cand_anchor_starts
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let cand_d_lo = if cand_d_lo.is_finite() {
        cand_d_lo
    } else {
        cand_seg_d_lo
    };
    let cand_d_lo_eff = if cand_center_anchors >= 3 {
        cand_seg_d_lo
    } else {
        cand_d_lo
    };
    let cand_d_med = if !cand_anchor_centers.is_empty() {
        cand_anchor_centers.sort_by(|a, b| a.total_cmp(b));
        cand_anchor_centers[cand_anchor_centers.len() / 2]
    } else {
        cand_seg_d_mid
    };
    let cand_d_hi = cand.master_end_s + cand.donor_offset_s;

    // 1. Discard segments that map entirely before donor t = 0.
    if cand_d_hi <= 0.5 {
        return false;
    }

    // 2. Discard pre-episode recap matches that collide with / duplicate donor audio
    //    belonging to the body of the dominant episode plateau (`donor_t >= T_entry_donor`,
    //    e.g. a false `+142.9 s` match during a Blu-ray recap before entering `-195.08 s`).
    //    Real cold opens / earlier acts strictly map into `0 <= donor_t < T_entry_donor`.
    let collides_episode_body = cand_d_lo_eff < main_d_hi
        && (cand_d_lo_eff >= t_entry_donor - 0.5 || cand_d_med >= t_entry_donor + 2.0);
    if collides_episode_body && (t_entry_donor <= 45.0 || seg_main.donor_offset_s < -2.0) {
        return false;
    }

    // 3. Enforce monotonic donor timeline among kept pre-episode segments / earlier acts.
    //    Compare using the segment's actual donor bounds (`cand_seg_d_lo`, `cand_d_hi`,
    //    `cand_d_med`) rather than the earliest sliding-window start (`cand_d_lo`, which
    //    starts up to `default_window_s` earlier), and tolerate commercial-break steps
    //    (`delta < 0`, e.g. `-37.96 s -> -39.04 s`) where the next act genuinely advances
    //    into new donor timeline (`cand_d_hi > prev_end + 1.0`).
    if let Some(prev_end) = prev_kept_donor_end {
        let cand_advances_donor =
            cand_d_hi > prev_end + 1.0 && cand_d_med.max(cand_seg_d_mid) >= prev_end - 2.0;
        if cand_d_hi <= prev_end + 0.5 || (cand_seg_d_lo < prev_end - 2.0 && !cand_advances_donor) {
            return false;
        }
    }

    let reuses_main_donor = if seg_main.donor_offset_s < -2.0 {
        let t_onset = -seg_main.donor_offset_s;
        cand.master_start_s < t_onset + 2.0
            && cand_d_hi > 0.0
            && cand_d_lo < main_d_hi
            && main_audit.med_abs_r > 0.35
            && audit.med_abs_r < main_audit.med_abs_r * 0.30
    } else {
        false
    };

    let has_strong_anchor = || {
        anchors.iter().any(|a| {
            let w = a.effective_window_s(default_window_s);
            let center = a.master_time_s + w * 0.5;
            a.confidence >= min_confidence.max(15.0)
                && center >= cand.master_start_s
                && center <= cand.master_end_s
                && (a.offset_s - cand.donor_offset_s).abs() <= tol
        })
    };

    if audit.active_blocks >= 4 {
        if audit.passes_fast_pcm() {
            return true;
        }
        if !reuses_main_donor && audit.passes_envelope_pcm() {
            return true;
        }
        // Fast reject blatantly uncorrelated noise steps (< 0.2 ms, zero FFT work)
        // when waveform, envelope, and sliding anchors all lack evidence.
        if audit.p75_abs_r < 0.15 && audit.env_r < 0.40 && !has_strong_anchor() {
            return false;
        }
        let (phat_conf, phat_p2s) =
            local_phat_confirm_segment(master, donor, sample_rate, cand, donor_scale_ratio);
        if reuses_main_donor {
            phat_conf >= LEADIN_PHAT_REUSE_CONF && phat_p2s >= LEADIN_PHAT_REUSE_P2S
        } else {
            phat_conf >= LEADIN_PHAT_MIN_CONF && phat_p2s >= LEADIN_PHAT_MIN_P2S
        }
    } else {
        if audit.valid_blocks == 0 {
            return false;
        }
        if audit.active_blocks >= 1 && audit.med_abs_r >= 0.35 {
            return true;
        }
        // Mostly silent lead-in segment: preserve only if backed by a genuinely
        // high-confidence anchor agreeing with its offset.
        has_strong_anchor()
    }
}

/// Locate a clean transition boundary between a confirmed cold-open segment `prev`
/// and the following confirmed segment `next` (typically separated by an exclusive
/// recap whose spurious intermediate steps were dropped).
///
/// For both master-exclusive recaps (`off_b < off_a`, where `applier.rs` centers
/// `|off_b - off_a|` of silence around `B`) and donor-exclusive recaps (`off_b > off_a`),
/// placing `B = (t_end_prev + t_start_next) * 0.5` maps `prev` to `[0 .. t_end_prev]`
/// and `next` to `[t_start_next .. end]`.
fn find_clean_gap_boundary<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    prev: Segment,
    next: Segment,
    donor_scale_ratio: f64,
) -> f32 {
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let scan_lo = prev.master_start_s.max(0.0).min(master_dur_s);
    let scan_hi = (next.master_start_s + 20.0)
        .min(next.master_end_s)
        .min(master_dur_s);
    let fallback = ((prev.master_end_s + next.master_start_s) * 0.5)
        .clamp(prev.master_start_s + 0.25, next.master_end_s - 0.25);

    let win = (LEADIN_AUDIT_BLOCK_S * sr).round() as usize;
    if win < 32 || scan_hi <= scan_lo + LEADIN_AUDIT_BLOCK_S * 2.0 {
        return fallback;
    }

    let is_scaled = (donor_scale_ratio - 1.0).abs() >= 1e-9;
    let step = (sample_rate / 8_000).max(1) as usize;
    let lo_samp = (scan_lo * sr).round() as usize;
    let hi_samp = ((scan_hi * sr).round() as usize).min(master.len());
    let nb = hi_samp.saturating_sub(lo_samp) / win;
    if nb < 2 {
        return fallback;
    }

    let mut last_a_end: Option<f32> = None;
    let mut first_b_start: Option<f32> = None;

    for k in 0..nb {
        let s0 = lo_samp + k * win;
        let (ca, m_msq, da_msq, ok_a) = block_abs_corr_and_energy(
            master,
            donor,
            s0,
            prev.donor_offset_s,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win,
            step,
        );
        let (cb, _, db_msq, ok_b) = block_abs_corr_and_energy(
            master,
            donor,
            s0,
            next.donor_offset_s,
            sample_rate,
            is_scaled,
            donor_scale_ratio,
            win,
            step,
        );
        if m_msq < LEADIN_AUDIT_ACTIVE_MASTER_MSQ {
            continue;
        }
        let block_start_s = s0 as f32 / sr;
        let block_end_s = (s0 + win) as f32 / sr;
        if ok_a && da_msq >= LEADIN_AUDIT_ACTIVE_DONOR_MSQ && ca >= 0.22 && ca > cb + 0.05 {
            last_a_end = Some(block_end_s);
        } else if ok_b
            && db_msq >= LEADIN_AUDIT_ACTIVE_DONOR_MSQ
            && cb >= 0.22
            && cb > ca + 0.05
            && first_b_start.is_none()
        {
            first_b_start = Some(block_start_s);
        }
    }

    match (last_a_end, first_b_start) {
        (Some(a_end), Some(b_start)) if b_start >= a_end - 0.5 => {
            ((a_end + b_start) * 0.5).clamp(prev.master_start_s + 0.25, next.master_end_s - 0.25)
        }
        _ => fallback,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_single_jump() {
        // anchors at t = 0, 15, ..., 285 with W=30. The offset flips between the
        // anchor at t=135 (offset 0.5) and t=150 (offset 1.7), so the true transition
        // sits in (135 + W/2, 150 + W/2) = (150, 165). Midpoint estimate = 157.5.
        let mut anchors = Vec::new();
        for i in 0..20 {
            anchors.push(AnchorPoint {
                master_time_s: i as f32 * 15.0,
                offset_s: if i < 10 { 0.5 } else { 1.7 },
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let map = OffsetMap::build(&anchors, 25.0, 300.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(map.segments.len(), 2);
        assert!((map.segments[0].donor_offset_s - 0.5).abs() < 1e-3);
        assert!((map.segments[1].donor_offset_s - 1.7).abs() < 1e-3);
        let b = map.segments[0].master_end_s;
        assert!(
            b > 150.0 && b < 165.0,
            "boundary {b} not inside the window-corrected range (150, 165)"
        );
    }

    #[test]
    fn suppresses_jump_above_max_threshold() {
        // Reproduces the user-reported credits failure: the GCC-PHAT correlator picks
        // up a 58 s offset shift in the back third of an episode (typically caused by
        // repetitive credits music). With max_jump_s = 10, the jump should be
        // suppressed and the map should stay as a single segment at the original
        // offset.
        let mut anchors = Vec::new();
        for i in 0..20 {
            anchors.push(AnchorPoint {
                master_time_s: i as f32 * 15.0,
                // First half: offset 0; second half: offset -58 (simulated credits region).
                offset_s: if i < 13 { 0.0 } else { -58.0 },
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let map = OffsetMap::build(&anchors, 25.0, 300.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(
            map.segments.len(),
            1,
            "jump > max should not split segments"
        );
        assert!(
            map.segments[0].donor_offset_s.abs() < 1e-3,
            "single segment must keep the pre-jump offset"
        );
        assert!(
            map.suppressed_jumps >= 1,
            "expected at least one suppressed jump, got {}",
            map.suppressed_jumps
        );
    }

    #[test]
    fn allows_jump_within_max_threshold() {
        // Same shape as suppresses_jump_above_max_threshold but with a 5 s jump that
        // is within the default max_jump=10. Should split as before.
        let mut anchors = Vec::new();
        for i in 0..20 {
            anchors.push(AnchorPoint {
                master_time_s: i as f32 * 15.0,
                offset_s: if i < 10 { 0.0 } else { 5.0 },
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let map = OffsetMap::build(&anchors, 25.0, 300.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(
            map.segments.len(),
            2,
            "5s jump should still produce a split"
        );
        assert_eq!(map.suppressed_jumps, 0);
    }

    #[test]
    fn ignores_subframe_noise() {
        let mut anchors = Vec::new();
        for i in 0..20 {
            let jitter = if i % 2 == 0 { 0.0 } else { 0.005 };
            anchors.push(AnchorPoint {
                master_time_s: i as f32 * 15.0,
                offset_s: 0.5 + jitter,
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let map = OffsetMap::build(&anchors, 25.0, 300.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(map.segments.len(), 1);
    }

    #[test]
    fn drops_low_confidence() {
        let anchors = vec![
            AnchorPoint {
                master_time_s: 0.0,
                offset_s: 0.5,
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            },
            AnchorPoint {
                master_time_s: 15.0,
                offset_s: 100.0,
                confidence: 1.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            }, // outlier
            AnchorPoint {
                master_time_s: 30.0,
                offset_s: 0.5,
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            },
        ];
        let map = OffsetMap::build(&anchors, 25.0, 60.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(map.rejected_count, 1);
        assert_eq!(map.segments.len(), 1);
    }

    #[test]
    fn valid_range_tracks_kept_anchors() {
        let anchors = vec![
            AnchorPoint {
                master_time_s: 0.0,
                offset_s: 0.5,
                confidence: 1.0, // dropped
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            },
            AnchorPoint {
                master_time_s: 60.0,
                offset_s: 0.5,
                confidence: 50.0, // first kept
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            },
            AnchorPoint {
                master_time_s: 240.0,
                offset_s: 0.5,
                confidence: 50.0, // last kept
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            },
            AnchorPoint {
                master_time_s: 300.0,
                offset_s: 99.0,
                confidence: 0.5, // dropped
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            },
        ];
        let map = OffsetMap::build(&anchors, 25.0, 360.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(map.valid_master_start_s, 60.0);
        // last kept at 240 + window 30 = 270.
        assert!((map.valid_master_end_s - 270.0).abs() < 1e-3);
    }

    #[test]
    fn refine_finds_known_transition() {
        // Build synthetic master + donor anchor signals where the donor has been edited
        // at exactly master_time = 8.0 s: pre-transition is offset 0, post-transition is
        // offset +0.3 s (i.e. 0.3 s of extra content was inserted in donor at the cut).
        // We hand `refine_transitions` a *coarse* boundary at 7.0 s — the algorithm
        // should pull it back toward 8.0 s. The signal is long enough on both sides that
        // a 4 s fine window can land fully on either side of the cut.
        let sr = 16_000u32;
        let total_s = 16.0_f32;
        let n = (total_s * sr as f32) as usize;
        // Linear chirp 50 Hz → ~1650 Hz over the run. A pure sine would correlate equally
        // well at any offset that's a whole-cycle multiple — chirps decorrelate under any
        // shift, which is what real speech anchors do too.
        let signal: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (2.0 * std::f32::consts::PI * (50.0 + 100.0 * t) * t).sin()
            })
            .collect();

        let off_a = 0.0_f32;
        let off_b = 0.3_f32;
        let trans_s = 8.0_f32;
        let trans_samp = (trans_s * sr as f32) as usize;
        let delta_samp = (off_b * sr as f32) as usize;

        // donor = master[..trans] ++ silent_gap(delta) ++ master[trans..]
        let donor_len = n + delta_samp;
        let mut donor = vec![0.0_f32; donor_len];
        donor[..trans_samp].copy_from_slice(&signal[..trans_samp]);
        donor[trans_samp + delta_samp..trans_samp + delta_samp + (n - trans_samp)]
            .copy_from_slice(&signal[trans_samp..]);

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 7.0, // coarse boundary 1.0 s away from the truth
                    donor_offset_s: off_a,
                },
                Segment {
                    master_start_s: 7.0,
                    master_end_s: total_s,
                    donor_offset_s: off_b,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        // half_hop=2 → strict bracket [5, 9]. With the +/-FINE_WINDOW_MAX_S buffer the
        // effective bracket is [1, 13], which fully straddles the true cut at 8.0.
        map.refine_transitions(&signal, &donor, sr, 2.0);
        let refined = map.segments[0].master_end_s;
        assert!(
            (refined - 8.0).abs() < 0.6,
            "refined boundary {refined} not near true 8.0 (within fine-window tolerance)"
        );
    }

    #[test]
    fn refinement_extends_bracket_when_cut_lies_past_initial_hi() {
        // Mirror the real-world failure: the W/2-corrected midpoint was pulled forward
        // by PHAT energy bias, so the initial bracket ENDS before the actual cut. We
        // expect adaptive extension to push bracket_hi forward and find the cut.
        let sr = 16_000u32;
        let total_s = 30.0_f32;
        let n = (total_s * sr as f32) as usize;
        let signal: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (2.0 * std::f32::consts::PI * (50.0 + 100.0 * t) * t).sin()
            })
            .collect();

        let off_a = 0.0_f32;
        let off_b = 0.3_f32;
        let trans_s = 22.0_f32;
        let trans_samp = (trans_s * sr as f32) as usize;
        let delta_samp = (off_b * sr as f32) as usize;

        let donor_len = n + delta_samp;
        let mut donor = vec![0.0_f32; donor_len];
        donor[..trans_samp].copy_from_slice(&signal[..trans_samp]);
        donor[trans_samp + delta_samp..trans_samp + delta_samp + (n - trans_samp)]
            .copy_from_slice(&signal[trans_samp..]);

        // Coarse boundary deliberately placed at 12.0 — far before the true cut at 22.
        // With half_hop=2 + edge_buffer=4, initial bracket = [6, 18]. Cut at 22 is OUT.
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 12.0,
                    donor_offset_s: off_a,
                },
                Segment {
                    master_start_s: 12.0,
                    master_end_s: total_s,
                    donor_offset_s: off_b,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let traces = map.refine_transitions(&signal, &donor, sr, 2.0);
        assert_eq!(traces.len(), 1);
        let t = &traces[0];
        // Final bracket should have extended past the initial hi=18 to cover trans_s=22.
        assert!(
            t.bracket_s.1 > 22.0,
            "bracket_hi should extend past true cut 22.0, got {}",
            t.bracket_s.1
        );
        let coarse = t
            .refined_coarse_s
            .expect("coarse pass should succeed after extension");
        assert!(
            (coarse - 22.0).abs() < 1.0,
            "extended-bracket coarse {coarse} not within 1 s of true 22.0"
        );
        let sub = t
            .refined_subframe_s
            .expect("sub-frame pass should succeed after extension");
        assert!(
            (sub - 22.0).abs() < 0.1,
            "sub-frame {sub} not within 0.1 s of true 22.0"
        );
    }

    #[test]
    fn subframe_pass_improves_precision() {
        // Same setup as refine_finds_known_transition — but now we expect the sub-frame
        // pass to land within 100 ms of the true cut, much tighter than the coarse-only
        // 600 ms tolerance.
        let sr = 16_000u32;
        let total_s = 16.0_f32;
        let n = (total_s * sr as f32) as usize;
        let signal: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (2.0 * std::f32::consts::PI * (50.0 + 100.0 * t) * t).sin()
            })
            .collect();

        let off_a = 0.0_f32;
        let off_b = 0.3_f32;
        let trans_s = 8.0_f32;
        let trans_samp = (trans_s * sr as f32) as usize;
        let delta_samp = (off_b * sr as f32) as usize;

        let donor_len = n + delta_samp;
        let mut donor = vec![0.0_f32; donor_len];
        donor[..trans_samp].copy_from_slice(&signal[..trans_samp]);
        donor[trans_samp + delta_samp..trans_samp + delta_samp + (n - trans_samp)]
            .copy_from_slice(&signal[trans_samp..]);

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 7.0,
                    donor_offset_s: off_a,
                },
                Segment {
                    master_start_s: 7.0,
                    master_end_s: total_s,
                    donor_offset_s: off_b,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let traces = map.refine_transitions(&signal, &donor, sr, 2.0);
        assert_eq!(traces.len(), 1);
        let t = &traces[0];
        let sub = t.refined_subframe_s.expect("sub-frame pass should succeed");
        assert!(
            (sub - 8.0).abs() < 0.1,
            "sub-frame boundary {sub} not within 0.1 s of true 8.0"
        );
        // Sub-frame should also have populated its trace.
        assert!(
            !t.subframe_trace.is_empty(),
            "subframe_trace should not be empty when sub-frame pass succeeded"
        );
    }

    #[test]
    fn detect_linear_drift_recovers_24_to_23976_ratio() {
        // Donor at 24.000 fps vs master at 23.976024 fps:
        // true ratio = 24 / (24000/1001) = 1.001, so t_d = 1.5 + t_m / 1.001
        // and offset_s = 1.5 + (1/1.001 - 1) * t_m.
        let true_ratio = 1.001_f64;
        let mut anchors = Vec::new();
        for i in 0..80 {
            let t_m = i as f64 * 15.0;
            let t_d = 1.5 + t_m / true_ratio;
            anchors.push(AnchorPoint {
                master_time_s: t_m as f32,
                offset_s: (t_d - t_m) as f32,
                confidence: 40.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let est = detect_linear_drift(&anchors, 6.0).expect("should detect 24->23.976 drift");
        assert!(
            (est.ratio - true_ratio).abs() < 1e-5,
            "expected ratio {true_ratio:.6}, got {:.6}",
            est.ratio
        );

        correct_anchors_for_drift(&mut anchors, est.ratio);
        let map = OffsetMap::build(&anchors, 23.976, 1200.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(
            map.segments.len(),
            1,
            "corrected anchors should collapse into 1 clean segment"
        );
        let expected_offset = (1.5 * true_ratio) as f32;
        assert!(
            (map.segments[0].donor_offset_s - expected_offset).abs() < 0.005,
            "offset {:.4} != expected {expected_offset:.4}",
            map.segments[0].donor_offset_s
        );
    }

    #[test]
    fn detect_linear_drift_recovers_pal_drift_across_commercial_breaks() {
        // PAL donor (25 fps) vs Film master (23.976 fps): true ratio = 25 / (24000/1001) ≈ 1.0427083,
        // PLUS two commercial-break jumps (+4.0 s at t=450 s and -3.0 s at t=900 s).
        let true_ratio = 25.0_f64 / (24_000.0 / 1001.0);
        let mut anchors = Vec::new();
        for i in 0..90 {
            let t_m = i as f64 * 15.0;
            let base = if t_m < 450.0 {
                2.0
            } else if t_m < 900.0 {
                6.0
            } else {
                3.0
            };
            let t_d = base + t_m / true_ratio;
            anchors.push(AnchorPoint {
                master_time_s: t_m as f32,
                offset_s: (t_d - t_m) as f32,
                confidence: 45.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }

        let est = detect_linear_drift(&anchors, 6.0)
            .expect("should detect PAL drift despite commercial breaks");
        assert!(
            (est.ratio - true_ratio).abs() < 1e-4,
            "expected ratio {true_ratio:.6}, got {:.6}",
            est.ratio
        );
        assert_eq!(est.runs_used, 3);

        correct_anchors_for_drift(&mut anchors, est.ratio);
        let map = OffsetMap::build(&anchors, 23.976, 1350.0, 30.0, 6.0, 10.0).expect("build");
        assert_eq!(
            map.segments.len(),
            3,
            "corrected anchors should yield 3 clean segments for the 2 breaks"
        );
        assert!((map.segments[0].donor_offset_s - (2.0 * true_ratio) as f32).abs() < 0.02);
        assert!((map.segments[1].donor_offset_s - (6.0 * true_ratio) as f32).abs() < 0.02);
        assert!((map.segments[2].donor_offset_s - (3.0 * true_ratio) as f32).abs() < 0.02);
    }

    #[test]
    fn detect_linear_drift_ignores_monotonic_commercial_breaks_without_drift() {
        // Zero FPS drift, 4 equal segments with monotonic +2.0 s commercial-break jumps.
        // A naive all-pairs Theil-Sen would falsely estimate a positive slope here;
        // our jump-aware two-stage Theil-Sen must return None.
        let mut anchors = Vec::new();
        for i in 0..160 {
            let t_m = i as f32 * 15.0;
            let seg = (i / 40) as f32;
            anchors.push(AnchorPoint {
                master_time_s: t_m,
                offset_s: seg * 2.0,
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            });
        }
        assert!(
            detect_linear_drift(&anchors, 6.0).is_none(),
            "monotonic commercial breaks with zero intra-segment drift must not trigger drift correction"
        );
    }

    #[test]
    fn detect_linear_drift_ignores_noise_and_out_of_range_slopes() {
        // Pure zero-drift jitter (±5ms)
        let noisy: Vec<AnchorPoint> = (0..60)
            .map(|i| AnchorPoint {
                master_time_s: i as f32 * 15.0,
                offset_s: 1.0 + if i % 2 == 0 { 0.005 } else { -0.005 },
                confidence: 50.0,
                window_s: 0.0,
                peak_to_second_ratio: 0.0,
            })
            .collect();
        assert!(detect_linear_drift(&noisy, 6.0).is_none());

        // Below minimum slope (0.00005 < 0.0001)
        let tiny: Vec<AnchorPoint> = (0..60)
            .map(|i| {
                let t = i as f32 * 15.0;
                AnchorPoint {
                    master_time_s: t,
                    offset_s: 0.00005 * t,
                    confidence: 50.0,
                    window_s: 0.0,
                    peak_to_second_ratio: 0.0,
                }
            })
            .collect();
        assert!(detect_linear_drift(&tiny, 6.0).is_none());

        // Above maximum slope (0.08 > 0.05)
        let huge: Vec<AnchorPoint> = (0..60)
            .map(|i| {
                let t = i as f32 * 15.0;
                AnchorPoint {
                    master_time_s: t,
                    offset_s: -0.08 * t,
                    confidence: 50.0,
                    window_s: 0.0,
                    peak_to_second_ratio: 0.0,
                }
            })
            .collect();
        assert!(detect_linear_drift(&huge, 6.0).is_none());
    }

    #[test]
    fn detect_linear_drift_with_snap_covers_23976_24_25_matrix_and_clock_drift() {
        // 1. Pillars-like +0.1% residual (1000/1001) on top of 25/24, with 10% wild outliers.
        let initial_25_24 = 25.0_f64 / 24.0;
        let true_res_down = 1000.0_f64 / 1001.0;
        let expected_24975_24 = 25_000.0_f64 / 24_024.0;
        let mut anchors_down = Vec::new();
        for i in 0..120 {
            let t_m = i as f64 * 25.0;
            let is_outlier = i % 11 == 5;
            let t_d = if is_outlier {
                t_m + 35.0
            } else {
                1.53 + t_m / true_res_down + if i % 2 == 0 { 0.004 } else { -0.004 }
            };
            anchors_down.push(AnchorPoint {
                master_time_s: t_m as f32,
                offset_s: (t_d - t_m) as f32,
                confidence: 25.0,
                window_s: 30.0,
                peak_to_second_ratio: 2.0,
            });
        }
        let snapped_down = detect_linear_drift_with_snap(&anchors_down, 6.0, initial_25_24)
            .expect("should detect +0.1% residual drift on top of 25/24");
        assert_eq!(snapped_down.snap_label, Some("25000/24024 (24.975/24)"));
        assert!((snapped_down.final_ratio - expected_24975_24).abs() < 1e-12);
        assert!((snapped_down.residual_factor - true_res_down).abs() < 1e-12);

        // 2. Inverse -0.1% residual (1001/1000) on top of 25/24 -> snaps to 25025/24000 (25/23.976).
        let true_res_up = 1001.0_f64 / 1000.0;
        let expected_25_23976 = 25_025.0_f64 / 24_000.0;
        let anchors_up: Vec<AnchorPoint> = (0..100)
            .map(|i| {
                let t_m = i as f64 * 20.0;
                let t_d = 2.0 + t_m / true_res_up;
                AnchorPoint {
                    master_time_s: t_m as f32,
                    offset_s: (t_d - t_m) as f32,
                    confidence: 30.0,
                    window_s: 30.0,
                    peak_to_second_ratio: 2.5,
                }
            })
            .collect();
        let snapped_up = detect_linear_drift_with_snap(&anchors_up, 6.0, initial_25_24)
            .expect("should detect -0.1% residual drift on top of 25/24");
        assert_eq!(snapped_up.snap_label, Some("25025/24000 (25/23.976)"));
        assert!((snapped_up.final_ratio - expected_25_23976).abs() < 1e-12);

        // 3. Non-standard clock drifts (0.06% and 0.25%) -> continuous ratio, NO snap.
        for drift in [0.0006_f64, -0.0025_f64] {
            let true_res = 1.0 / (1.0 + drift);
            let anchors_clk: Vec<AnchorPoint> = (0..100)
                .map(|i| {
                    let t_m = i as f64 * 20.0;
                    let t_d = 1.0 + t_m / true_res;
                    AnchorPoint {
                        master_time_s: t_m as f32,
                        offset_s: (t_d - t_m) as f32,
                        confidence: 30.0,
                        window_s: 30.0,
                        peak_to_second_ratio: 2.5,
                    }
                })
                .collect();
            let est = detect_linear_drift_with_snap(&anchors_clk, 6.0, 1.0)
                .expect("should detect non-standard clock drift");
            assert_eq!(
                est.snap_label, None,
                "non-standard drift {drift} must not snap to a cinema rational"
            );
            assert!(
                (est.final_ratio - true_res).abs() < 1e-5,
                "expected continuous ratio {true_res:.6}, got {:.6}",
                est.final_ratio
            );
        }

        // 4. Near-standard clock drift (0.096% = 40 ppm away from 0.1%) over 3600 s:
        //    MAD guard must reject snap to 1000/1001 because 40 ppm over 3600 s worsens MAD by ~36 ms.
        let near_drift = 0.00096_f64;
        let near_res = 1.0 / (1.0 + near_drift);
        let anchors_near: Vec<AnchorPoint> = (0..180)
            .map(|i| {
                let t_m = i as f64 * 20.0;
                let t_d = 0.5 + t_m / near_res;
                AnchorPoint {
                    master_time_s: t_m as f32,
                    offset_s: (t_d - t_m) as f32,
                    confidence: 35.0,
                    window_s: 30.0,
                    peak_to_second_ratio: 3.0,
                }
            })
            .collect();
        let est_near = detect_linear_drift_with_snap(&anchors_near, 6.0, 1.0)
            .expect("should detect 0.096% clock drift");
        assert_eq!(
            est_near.snap_label, None,
            "MAD guard must reject snap when rational worsens residuals"
        );
        assert!((est_near.final_ratio - near_res).abs() < 1e-5);
    }

    #[test]
    fn detect_linear_drift_ignores_sparse_step_cuts_like_farewell_my_concubine() {
        // Sparse anchors across 10288 s (~9.7% retention, huge 400..1400 s gaps) with
        // real cuts of -6.662 s at t=5223 s and +2.5 s at t=8200 s, zero intra-segment drift,
        // and ±15 ms cross-language jitter. Apparent global OLS slope is ~-0.65 ms/s,
        // yet robust step-immune estimator MUST return None.
        let times_s: &[f32] = &[
            120.0, 165.0, 210.0, 540.0, 585.0, 1120.0, 1165.0, 1210.0, 1850.0, 1895.0,
            2640.0, 2685.0, 2730.0, 3420.0, 3465.0, 4100.0, 4145.0, 4190.0,
            // Huge 1400 s gap straddling the -6.662 s cut at t=5223 s!
            5590.0, 5635.0, 5680.0, 6200.0, 6245.0, 6950.0, 6995.0, 7040.0, 7700.0, 7745.0,
            // +2.5 s cut at t=8200 s
            8550.0, 8595.0, 8640.0, 9100.0, 9145.0, 9800.0, 9845.0, 9890.0,
        ];
        let anchors: Vec<AnchorPoint> = times_s
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let base = if t < 5223.0 {
                    1.200_f32
                } else if t < 8200.0 {
                    1.200 - 6.662
                } else {
                    1.200 - 6.662 + 2.500
                };
                let jitter = match i % 3 {
                    0 => -0.015,
                    1 => 0.012,
                    _ => 0.003,
                };
                AnchorPoint {
                    master_time_s: t,
                    offset_s: base + jitter,
                    confidence: 14.0,
                    window_s: 45.0,
                    peak_to_second_ratio: 1.8,
                }
            })
            .collect();
        assert!(
            detect_linear_drift(&anchors, 6.0).is_none(),
            "sparse step cuts (-6.662s / +2.5s) with zero drift must NEVER trigger Level A"
        );
    }

    #[test]
    fn detect_linear_drift_with_snap_recovers_white_queen_24000_25025_coarse_ramp_with_outliers_and_overlap_locks()
    {
        // Reproduces The White Queen S01E01:
        // - Video headers lie 23.976 == 23.976 (initial_ratio = 1.0),
        // - True audio ratio is 24000/25025 ≈ 0.95904096 (slope +42.7083 ms/s),
        // - ~65% of 250 sliding windows fail confidence (`low-conf`),
        // - Surviving anchors include ~65 noisy ramp points (±0.48 s intra-window smear),
        //   overlapping `dt = 15 s` duplicate-transient locks (`doff = 0.0`!), and
        //   ~20 wild random outliers so piecewise-constant `OffsetMap::build` keeps < 10%.
        let true_ratio = 24_000.0_f64 / 25_025.0;
        let true_slope = (1.0 / true_ratio) - 1.0; // +0.0427083333...
        let mut anchors = Vec::with_capacity(250);
        let mut prev_ramp_off = -0.90_f64;
        for i in 0..250usize {
            let t_m = i as f64 * 15.0;
            // Deterministic mix: ~65 ramp points, ~20 wild outliers, ~165 low-conf.
            if i % 12 == 0 || i % 12 == 1 {
                // Overlapping pair (`dt = 15 s`) locking to the exact same transient (`doff = 0`)
                // on `i % 12 == 1` — the exact pattern that previously dragged `s_local` down!
                let off = if i % 12 == 0 {
                    let jitter = match (i / 12) % 5 {
                        0 => -0.32,
                        1 => 0.41,
                        2 => -0.18,
                        3 => 0.27,
                        _ => 0.05,
                    };
                    let o = -0.90 + true_slope * t_m + jitter;
                    prev_ramp_off = o;
                    o
                } else {
                    prev_ramp_off
                };
                anchors.push(AnchorPoint {
                    master_time_s: t_m as f32,
                    offset_s: off as f32,
                    confidence: 11.5,
                    window_s: 30.0,
                    peak_to_second_ratio: 1.7,
                });
            } else if i % 12 == 5 {
                // Additional single ramp point with ±0.45 s smear.
                let jitter = if (i / 12) % 2 == 0 { 0.44 } else { -0.42 };
                anchors.push(AnchorPoint {
                    master_time_s: t_m as f32,
                    offset_s: (-0.90 + true_slope * t_m + jitter) as f32,
                    confidence: 9.8,
                    window_s: 30.0,
                    peak_to_second_ratio: 1.5,
                });
            } else if i % 12 == 8 {
                // Wild incoherent noise outlier scattered across [-25..+145 s].
                let bogus = ((i * 73) % 170) as f64 - 25.0;
                anchors.push(AnchorPoint {
                    master_time_s: t_m as f32,
                    offset_s: bogus as f32,
                    confidence: 8.2,
                    window_s: 30.0,
                    peak_to_second_ratio: 1.35,
                });
            } else {
                // Low-confidence window rejected before drift estimation.
                anchors.push(AnchorPoint {
                    master_time_s: t_m as f32,
                    offset_s: 0.0,
                    confidence: 3.5,
                    window_s: 30.0,
                    peak_to_second_ratio: 1.05,
                });
            }
        }

        // Verify baseline piecewise-constant map collapses into mostly outliers
        // (start with a 5-anchor opening lock at +2.0 s while the 4.27% ramp climbs
        // to +155 s, matching The White Queen's 7/250 kept + 82 outliers).
        let mut baseline_anchors = anchors.clone();
        for a in baseline_anchors.iter_mut().take(5) {
            a.offset_s = 2.0;
            a.confidence = 12.0;
            a.peak_to_second_ratio = 1.8;
        }
        // Keep only the opening 5 anchors + diagonal ramp starting after t=360s
        // (offset >= +14.5 s, jump > max_jump_s = 10 s so OffsetMap suppresses the ramp).
        for a in baseline_anchors.iter_mut().skip(5).take(19) {
            a.confidence = 3.5;
            a.peak_to_second_ratio = 1.05;
        }
        let baseline_map = OffsetMap::build(&baseline_anchors, 23.976, 3750.0, 30.0, 6.0, 10.0)
            .expect("baseline map builds");
        assert!(
            baseline_map.diagnostics.rejected_breakdown.outlier >= 40,
            "expected massive outlier count on unstretched 4.27% ramp, got {}",
            baseline_map.diagnostics.rejected_breakdown.outlier
        );
        assert!(
            (baseline_map.anchor_count as f64 / baseline_anchors.len() as f64) < 0.05,
            "baseline kept ratio should be < 5%, got {}/{}",
            baseline_map.anchor_count,
            baseline_anchors.len()
        );

        let snapped = detect_linear_drift_with_snap(&baseline_anchors, 6.0, 1.0)
            .expect("coarse Level A MUST recover 24000/25025 ramp despite outliers & overlap locks");
        assert_eq!(snapped.snap_label, Some("24000/25025 (23.976/25)"));
        assert!(
            (snapped.final_ratio - true_ratio).abs() < 1e-12,
            "expected exact 24000/25025 ({true_ratio:.10}), got {:.10}",
            snapped.final_ratio
        );
    }

    #[test]
    fn detect_linear_drift_with_snap_recovers_inverse_pal_matrix_on_noisy_coarse_ramps() {
        let cases: &[(&str, f64)] = &[
            ("24000/25025 (23.976/25)", 24_000.0 / 25_025.0),
            ("25025/24000 (25/23.976)", 25_025.0 / 24_000.0),
            ("24/25", 24.0 / 25.0),
            ("25/24", 25.0 / 24.0),
        ];
        for &(expected_label, true_ratio) in cases {
            let slope = (1.0 / true_ratio) - 1.0;
            let mut anchors = Vec::new();
            let mut prev_off = 1.25_f64;
            for i in 0..220usize {
                let t_m = i as f64 * 15.0;
                if i % 10 == 0 || i % 10 == 1 {
                    let off = if i % 10 == 0 {
                        let jitter = if (i / 10) % 2 == 0 { 0.35 } else { -0.38 };
                        let o = 1.25 + slope * t_m + jitter;
                        prev_off = o;
                        o
                    } else {
                        prev_off
                    };
                    anchors.push(AnchorPoint {
                        master_time_s: t_m as f32,
                        offset_s: off as f32,
                        confidence: 12.0,
                        window_s: 30.0,
                        peak_to_second_ratio: 1.8,
                    });
                } else if i % 10 == 4 {
                    let jitter = if (i / 10) % 3 == 0 { -0.25 } else { 0.22 };
                    anchors.push(AnchorPoint {
                        master_time_s: t_m as f32,
                        offset_s: (1.25 + slope * t_m + jitter) as f32,
                        confidence: 10.5,
                        window_s: 30.0,
                        peak_to_second_ratio: 1.6,
                    });
                } else if i % 10 == 7 {
                    let bogus = (((i * 97 + 19) % 180) as f64) - 90.0;
                    anchors.push(AnchorPoint {
                        master_time_s: t_m as f32,
                        offset_s: bogus as f32,
                        confidence: 8.5,
                        window_s: 30.0,
                        peak_to_second_ratio: 1.4,
                    });
                }
            }
            let snapped = detect_linear_drift_with_snap(&anchors, 6.0, 1.0)
                .unwrap_or_else(|| panic!("should detect {expected_label}"));
            assert_eq!(
                snapped.snap_label,
                Some(expected_label),
                "wrong snap label for {expected_label}: got {:?}",
                snapped.snap_label
            );
            assert!(
                (snapped.final_ratio - true_ratio).abs() < 1e-12,
                "{expected_label}: expected {true_ratio:.10}, got {:.10}",
                snapped.final_ratio
            );
        }
    }

    #[test]
    fn detect_linear_drift_ignores_random_outliers_and_large_step_staircase_without_ramp() {
        // 1. 7 flat anchors + 82 incoherent random outliers scattered over 3600 s -> MUST return None.
        let mut random_anchors = Vec::with_capacity(240);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for i in 0..240usize {
            let t_m = i as f32 * 15.0;
            if i < 7 {
                random_anchors.push(AnchorPoint {
                    master_time_s: t_m,
                    offset_s: 1.25,
                    confidence: 14.0,
                    window_s: 30.0,
                    peak_to_second_ratio: 2.0,
                });
            } else if i % 3 == 0 {
                let u = (next_u64() % 180_000) as f32 / 1000.0 - 40.0;
                random_anchors.push(AnchorPoint {
                    master_time_s: t_m,
                    offset_s: u,
                    confidence: 8.5,
                    window_s: 30.0,
                    peak_to_second_ratio: 1.35,
                });
            } else {
                random_anchors.push(AnchorPoint {
                    master_time_s: t_m,
                    offset_s: 0.0,
                    confidence: 3.0,
                    window_s: 30.0,
                    peak_to_second_ratio: 1.05,
                });
            }
        }
        assert!(
            detect_linear_drift_with_snap(&random_anchors, 6.0, 1.0).is_none(),
            "incoherent random outliers without a ramp must NEVER trigger Level A"
        );

        // 2. Large monotonic commercial-break staircase (+15 s every 400 s, average
        //    macro-slope +37.5 ms/s ≈ 3.75%, but flat within every 400 s act!) -> MUST return None.
        let mut staircase = Vec::new();
        for i in 0..200usize {
            let t_m = i as f32 * 15.0;
            let act = (t_m / 400.0).floor();
            let jitter = if i % 2 == 0 { 0.015 } else { -0.015 };
            staircase.push(AnchorPoint {
                master_time_s: t_m,
                offset_s: act * 15.0 + jitter,
                confidence: 20.0,
                window_s: 30.0,
                peak_to_second_ratio: 2.2,
            });
        }
        assert!(
            detect_linear_drift_with_snap(&staircase, 6.0, 1.0).is_none(),
            "flat-plateau commercial-break staircase with zero intra-act drift must NEVER trigger coarse Level A"
        );
    }

    #[test]
    fn refine_transitions_with_ratio_tracks_cut_on_drifted_donor() {
        // Master is 20s chirp; donor is sped up by PAL/film ratio (ratio = 25/24)
        // AND has a +0.4s insertion at master t = 10.0s (in resampled donor coordinates).
        let sr = 8_000u32;
        let total_s = 20.0_f64;
        let ratio = 25.0_f64 / 24.0;
        let trans_s = 10.0_f64;
        let off_a = 0.0_f64;
        let off_b = 0.4_f64;

        let n_master = (total_s * sr as f64) as usize;
        let chirp = |t: f64| (2.0 * std::f64::consts::PI * (60.0 + 40.0 * t) * t).sin() as f32;
        let master: Vec<f32> = (0..n_master).map(|i| chirp(i as f64 / sr as f64)).collect();

        // Build un-resampled donor: for master time t < trans_s, donor sample at
        // t_d = (t + off_a) / ratio has value chirp(t) => at donor time t_d, t = t_d * ratio - off_a.
        // For t >= trans_s, t_d = (t + off_b) / ratio => t = t_d * ratio - off_b.
        let n_donor = (((total_s + off_b + 1.0) / ratio) * sr as f64).ceil() as usize;
        let cut_d_start = (trans_s + off_a) / ratio;
        let cut_d_end = (trans_s + off_b) / ratio;
        let donor: Vec<f32> = (0..n_donor)
            .map(|i| {
                let t_d = i as f64 / sr as f64;
                if t_d < cut_d_start {
                    chirp(t_d * ratio - off_a)
                } else if t_d < cut_d_end {
                    0.0
                } else {
                    chirp(t_d * ratio - off_b)
                }
            })
            .collect();

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 8.5, // coarse boundary 1.5s early
                    donor_offset_s: off_a as f32,
                },
                Segment {
                    master_start_s: 8.5,
                    master_end_s: total_s as f32,
                    donor_offset_s: off_b as f32,
                },
            ],
            master_duration_s: total_s as f32,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s as f32,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let traces = map.refine_transitions_with_ratio(&master, &donor, sr, 2.5, ratio);
        assert_eq!(traces.len(), 1);
        let refined = map.segments[0].master_end_s;
        assert!(
            (refined - 10.0).abs() < 0.15,
            "scaled refinement should pin cut near 10.0s, got {refined:.3}s"
        );
    }

    /// Requirement (b): End-to-end opening dense sampling + coarse-to-fine local
    /// boundary refinement on a short 18s recap followed by a +1.0s jump, even
    /// when the global `--correlation-window-s` is 28s.
    #[test]
    fn short_18s_recap_with_1s_jump_is_detected_and_refined_locally() {
        use crate::correlation::sliding::correlate_sliding;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let total_s = 120.0_f32;
        let recap_cut_s = 18.0_f32;
        let jump_s = 1.0_f32;
        let n_master = (total_s * sr as f32) as usize;
        let cut_samp = (recap_cut_s * sr as f32) as usize;
        let jump_samp = (jump_s * sr as f32) as usize;

        let mut rng = StdRng::seed_from_u64(0x1818_BEEF);
        // Broadband signal mixing speech-like band energy and impulsive action bursts.
        let mut master: Vec<f32> = (0..n_master)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();
        for sec in (1..total_s as usize).step_by(2) {
            let start = sec * sr as usize;
            for dt in 0..240 {
                if start + dt < n_master {
                    let env = (-(dt as f32) / 50.0).exp();
                    master[start + dt] += env * rng.gen_range(-0.8_f32..0.8);
                }
            }
        }

        // Donor: offset 0.0s for [0..18s], then +1.0s insertion at t=18s, offset +1.0s for [18..120s].
        let mut donor = vec![0.0_f32; n_master + jump_samp + 2 * sr as usize];
        donor[..cut_samp].copy_from_slice(&master[..cut_samp]);
        donor[cut_samp + jump_samp..cut_samp + jump_samp + (n_master - cut_samp)]
            .copy_from_slice(&master[cut_samp..]);
        for s in donor.iter_mut() {
            *s += rng.gen_range(-0.02_f32..0.02);
        }

        // Global window 28s / hop 14s — without dense opening sampling, an 18s recap
        // would be wiped out by the median filter!
        let anchors = correlate_sliding(&master, &donor, sr, 28.0, 14.0, 10.0, &|_| {});
        let mut map = OffsetMap::build(&anchors, 24.0, total_s, 28.0, 6.0, 10.0)
            .expect("offset map must build cleanly");

        assert_eq!(
            map.segments.len(),
            2,
            "18s recap + 1s jump must produce 2 segments even with 28s global window; got {:?}",
            map.segments
        );
        assert!(map.segments[0].donor_offset_s.abs() < 0.02);
        assert!((map.segments[1].donor_offset_s - jump_s).abs() < 0.02);
        assert_eq!(map.boundary_guards.len(), 1);

        let traces = map.refine_transitions(&master, &donor, sr, 7.0);
        assert_eq!(traces.len(), 1);
        let phat_r = traces[0]
            .refined_local_phat_s
            .expect("coarse-to-fine local PHAT probe should locate the 18s cut");
        assert!(
            (phat_r - recap_cut_s).abs() <= 2.0,
            "local PHAT boundary {phat_r:.3}s should be within 2s of true {recap_cut_s}s"
        );
        let final_cut = map.segments[0].master_end_s;
        assert!(
            (final_cut - recap_cut_s).abs() <= 1.0,
            "refined boundary {final_cut:.3}s should be within 1s of true {recap_cut_s}s"
        );

        map.update_boundary_guards(&anchors, 24.0, 28.0, 6.0);
        let guard = map.boundary_guards[0];
        assert!(
            guard.prev_anchor_center_s() < final_cut,
            "prev anchor center {:.2}s must precede refined cut {:.2}s",
            guard.prev_anchor_center_s(),
            final_cut
        );
        assert!(
            guard.next_anchor_center_s() > final_cut,
            "next anchor center {:.2}s must follow refined cut {:.2}s",
            guard.next_anchor_center_s(),
            final_cut
        );
    }

    /// Continuum S01E03 `18:31 -> 18:20` regression test:
    /// A 25s correlation window lags `boundary_master_s` by ~10.9s (`30.875s` instead of
    /// the true scene cut at `20.0s`) when the post-cut scene starts with 10s of quiet
    /// ambient audio (-48 dBFS vs -24 dBFS pre-cut) and the donor downmix is phase-inverted
    /// relative to the master downmix.
    /// Verifies that the O(N) 0.25s regime-change sweep pulls `boundary_master_s` back by
    /// ~11s straight onto the true cut (`~20.0s`).
    #[test]
    fn regime_change_refinement_recovers_11s_lagged_boundary_with_quiet_post_cut_and_phase_flip() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 8_000u32;
        let total_s = 50.0_f32;
        let true_cut_s = 20.0_f32;
        let lagged_boundary_s = 30.875_f32; // +10.875s lag (mirrors 18:30.88 vs 18:20.00)
        let off_a = 1.0_f32;
        let off_b = 2.5015_f32; // delta = +1.5015s
        let window_s = 25.0_f32;

        let n_master = (total_s * sr as f32) as usize;
        let cut_samp = (true_cut_s * sr as f32) as usize;
        let quiet_end_samp = ((true_cut_s + 10.0) * sr as f32) as usize;
        let off_a_samp = (off_a * sr as f32).round() as usize;
        let off_b_samp = (off_b * sr as f32).round() as usize;

        let mut rng = StdRng::seed_from_u64(0x1820_1831);
        let mut master = vec![0.0_f32; n_master];
        for (i, slot) in master.iter_mut().enumerate() {
            let amp = if i < cut_samp {
                0.20_f32 // loud pre-cut scene (-20 dBFS)
            } else if i < quiet_end_samp {
                0.006_f32 // 10s of quiet post-cut ambient (-48 dBFS)
            } else {
                0.18_f32 // louder dialogue resumes after 10s
            };
            *slot = rng.gen_range(-1.0_f32..1.0) * amp;
        }

        // Donor anchor: -5 dB level offset AND phase-inverted (`-0.56 * master`), matching
        // real 5.1 EAC3 vs 2.0 AAC downmixes where signed Pearson flips negative.
        let mut donor = vec![0.0_f32; n_master + off_b_samp + sr as usize];
        let donor_gain = -0.56_f32;
        for i in 0..cut_samp {
            donor[i + off_a_samp] = master[i] * donor_gain;
        }
        for i in cut_samp..n_master {
            donor[i + off_b_samp] = master[i] * donor_gain;
        }

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: lagged_boundary_s,
                    donor_offset_s: off_a,
                },
                Segment {
                    master_start_s: lagged_boundary_s,
                    master_end_s: total_s,
                    donor_offset_s: off_b,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: lagged_boundary_s - window_s * 0.75,
                prev_anchor_window_s: window_s,
                next_anchor_start_s: lagged_boundary_s - window_s * 0.25,
                next_anchor_window_s: window_s,
            }],
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let _traces = map.refine_transitions(&master, &donor, sr, window_s * 0.25);
        let refined = map.segments[0].master_end_s;
        assert!(
            (refined - true_cut_s).abs() <= 0.5,
            "expected regime-change refinement to recover true cut ~{true_cut_s}s from lagged {lagged_boundary_s}s, got {refined:.3}s"
        );
    }

    /// Reproduces Peaky Blinders S01E03: Master (Blu-ray) has an exclusive 67 s
    /// recap at `[0..67s]` that does not exist in Donor (WEB-DL), exceeding
    /// `max_drift_s = 60` and `max_segment_jump_s = 15`. Must lock onto `-67.0 s`
    /// and collapse any opening staircase into 1 single clean segment (0 splices).
    #[test]
    fn master_exclusive_67s_recap_collapses_staircase_to_single_segment() {
        use crate::correlation::correlate_sliding;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 2_000u32;
        let recap_s = 67.0_f32;
        let ep_s = 80.0_f32;
        let total_s = recap_s + ep_s;
        let recap_n = (recap_s * sr as f32) as usize;
        let ep_n = (ep_s * sr as f32) as usize;

        let mut rng = StdRng::seed_from_u64(0xB11D_E203);
        let mut master = Vec::with_capacity(recap_n + ep_n);
        // Exclusive Blu-ray recap [0..67s]: completely uncorrelated with donor.
        for _ in 0..recap_n {
            master.push(rng.gen_range(-0.35_f32..0.35));
        }
        // Main episode [67..147s]: shared between master and donor.
        let ep_audio: Vec<f32> = (0..ep_n).map(|_| rng.gen_range(-0.40_f32..0.40)).collect();
        master.extend_from_slice(&ep_audio);

        // Donor starts directly at the main episode with slight additive noise.
        let donor: Vec<f32> = ep_audio
            .iter()
            .map(|&s| s + rng.gen_range(-0.02_f32..0.02))
            .collect();

        let anchors = correlate_sliding(&master, &donor, sr, 30.0, 15.0, 60.0, &|_| {});
        let mut map =
            OffsetMap::build(&anchors, 25.0, total_s, 30.0, 6.0, 15.0).expect("build map");
        map.collapse_spurious_lead_in_staircase(
            &master, &donor, sr, &anchors, 25.0, 30.0, 6.0, 1.0,
        );
        let _traces = map.refine_transitions(&master, &donor, sr, 7.5);

        assert_eq!(
            map.segments.len(),
            1,
            "exclusive 67s master recap must collapse to 1 clean segment, got {:?}",
            map.segments
        );
        assert!(
            (map.segments[0].donor_offset_s - (-recap_s)).abs() < 0.05,
            "expected offset -{recap_s}s, got {}",
            map.segments[0].donor_offset_s
        );
        assert!(
            (map.valid_master_start_s - recap_s).abs() < 0.05,
            "expected valid_master_start_s ≈ {recap_s}s, got {}",
            map.valid_master_start_s
        );
    }

    /// Case 2: Shared cold-open (`[0..12s]`, offset `0.0s`) followed by a 65 s
    /// exclusive recap in Master (`[12..77s]`) and main episode (`[77..180s]`,
    /// offset `-65.0s`), with `max_drift_s = 60` and `max_segment_jump_s = 15`.
    /// Must preserve the real cold-open intact, eliminate any spurious staircase
    /// steps inside the recap, and emit exactly 1 clean transition between them.
    #[test]
    fn shared_cold_open_before_65s_exclusive_recap_preserves_cold_open_with_single_transition() {
        use crate::correlation::correlate_sliding;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 2_000u32;
        let cold_s = 12.0_f32;
        let recap_s = 65.0_f32;
        let ep_s = 103.0_f32;
        let total_s = cold_s + recap_s + ep_s;

        let cold_n = (cold_s * sr as f32) as usize;
        let recap_n = (recap_s * sr as f32) as usize;
        let ep_n = (ep_s * sr as f32) as usize;

        let mut rng = StdRng::seed_from_u64(0xC01D_09E4);
        let cold_audio: Vec<f32> = (0..cold_n)
            .map(|_| rng.gen_range(-0.40_f32..0.40))
            .collect();
        let recap_audio: Vec<f32> = (0..recap_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();
        let ep_audio: Vec<f32> = (0..ep_n).map(|_| rng.gen_range(-0.40_f32..0.40)).collect();

        // Master = cold_open (0..12s) ++ exclusive_recap (12..77s) ++ episode (77..180s)
        let mut master = Vec::with_capacity(cold_n + recap_n + ep_n);
        master.extend_from_slice(&cold_audio);
        master.extend_from_slice(&recap_audio);
        master.extend_from_slice(&ep_audio);

        // Donor = cold_open (0..12s) ++ episode (12..115s)
        let mut donor = Vec::with_capacity(cold_n + ep_n);
        for &s in cold_audio.iter().chain(ep_audio.iter()) {
            donor.push(s + rng.gen_range(-0.02_f32..0.02));
        }

        let anchors = correlate_sliding(&master, &donor, sr, 30.0, 15.0, 60.0, &|_| {});
        let mut map =
            OffsetMap::build(&anchors, 25.0, total_s, 30.0, 6.0, 15.0).expect("build map");
        map.collapse_spurious_lead_in_staircase(
            &master, &donor, sr, &anchors, 25.0, 30.0, 6.0, 1.0,
        );
        let _traces = map.refine_transitions(&master, &donor, sr, 7.5);
        map.update_boundary_guards(&anchors, 25.0, 30.0, 6.0);

        assert_eq!(
            map.segments.len(),
            2,
            "shared cold-open + 65s exclusive recap must yield exactly 2 segments (1 clean transition), got {:?}",
            map.segments
        );
        assert!(
            map.segments[0].donor_offset_s.abs() < 0.05,
            "cold-open offset should stay ~0.0s, got {}",
            map.segments[0].donor_offset_s
        );
        assert!(
            (map.segments[1].donor_offset_s - (-recap_s)).abs() < 0.05,
            "main episode offset should be -{recap_s}s, got {}",
            map.segments[1].donor_offset_s
        );
        // Applier centers the 65 s silence gap around `boundary`, so the exact
        // boundary placing silence on [12.0..77.0s] is `(12.0 + 77.0) / 2 = 44.5s`.
        let expected_mid = cold_s + recap_s * 0.5;
        assert!(
            (map.segments[0].master_end_s - expected_mid).abs() < 1.0,
            "expected centered recap boundary ~{expected_mid}s, got {:.3}s",
            map.segments[0].master_end_s
        );
    }

    /// Symmetric case: Donor has an exclusive 70 s opening recap (`offset = +70.0s`,
    /// exceeding `max_drift_s = 60`), and spurious staircase segments precede `S_main`.
    /// Must collapse to 1 single segment at `+70.0s`.
    #[test]
    fn donor_exclusive_70s_recap_collapses_spurious_opening_to_single_segment() {
        use crate::correlation::correlate_sliding;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 2_000u32;
        let donor_recap_s = 70.0_f32;
        let ep_s = 80.0_f32;
        let recap_n = (donor_recap_s * sr as f32) as usize;
        let ep_n = (ep_s * sr as f32) as usize;

        let mut rng = StdRng::seed_from_u64(0xD040_2070);
        let master: Vec<f32> = (0..ep_n).map(|_| rng.gen_range(-0.40_f32..0.40)).collect();
        let mut donor = Vec::with_capacity(recap_n + ep_n);
        for _ in 0..recap_n {
            donor.push(rng.gen_range(-0.35_f32..0.35));
        }
        for &s in &master {
            donor.push(s + rng.gen_range(-0.02_f32..0.02));
        }

        // First verify sliding correlation finds +70.0s directly despite max_drift_s = 60.0.
        let anchors = correlate_sliding(&master, &donor, sr, 30.0, 15.0, 60.0, &|_| {});
        let mut map = OffsetMap::build(&anchors, 25.0, ep_s, 30.0, 6.0, 15.0).expect("build");
        // Also simulate a spurious opening staircase before S_main and verify PCM collapse.
        let main_off = map.segments.last().unwrap().donor_offset_s;
        assert!(
            (main_off - donor_recap_s).abs() < 0.05,
            "sliding correlation should discover +{donor_recap_s}s donor recap, got {main_off}"
        );
        map.segments = vec![
            Segment {
                master_start_s: 0.0,
                master_end_s: 6.0,
                donor_offset_s: 12.0,
            },
            Segment {
                master_start_s: 6.0,
                master_end_s: 14.0,
                donor_offset_s: 34.0,
            },
            Segment {
                master_start_s: 14.0,
                master_end_s: ep_s,
                donor_offset_s: main_off,
            },
        ];
        let collapsed = map.collapse_spurious_lead_in_staircase(
            &master, &donor, sr, &anchors, 25.0, 30.0, 6.0, 1.0,
        );
        assert_eq!(collapsed, 2);
        assert_eq!(map.segments.len(), 1);
        assert!((map.segments[0].donor_offset_s - donor_recap_s).abs() < 0.05);
        assert_eq!(map.valid_master_start_s, 0.0);
    }

    /// Reproduces the real-world 18.11 s window-aliasing false positive (`window=25s`,
    /// `step=12.5s`, `max_jump=15s`): dominant plateau `-12.9635s`, suppressed jumps at
    /// `+25.1993s` (`jump = +38.162834s > 15s`), and adjacent 1–2 windows aliased by
    /// `1 * 25.0s` (`jump = +13.162834s < 15s`) returning to `-12.9641s` (`-13.163441s`).
    /// Must collapse into 1 continuous segment with zero cuts or silence insertion.
    #[test]
    fn suppresses_window_aliased_18s_island_adjacent_to_suppressed_jumps() {
        let plateau_a = -12.9635_f32;
        let plateau_c = -12.964107_f32;
        let sup_off = plateau_a + 38.162834_f32; // +25.199334s (> max_jump_s = 15)
        let alias_off = plateau_a + 13.162834_f32; // +0.199334s (38.162834 - 25.0)
        let window_s = 25.0_f32;
        let step_s = 12.5_f32;
        let base_t = 3390.0_f32;

        // Test trailing 1-anchor alias, trailing 2-anchor alias, leading alias,
        // and median-blended 2+2 alias permutations.
        let patterns: [(&str, Vec<f32>); 4] = [
            (
                "trailing_1_alias",
                vec![sup_off, sup_off, sup_off, alias_off],
            ),
            (
                "trailing_2_alias",
                vec![sup_off, sup_off, sup_off, alias_off, alias_off],
            ),
            (
                "leading_1_alias",
                vec![alias_off, sup_off, sup_off, sup_off],
            ),
            (
                "median_blended_2_sup_2_alias",
                vec![sup_off, sup_off, alias_off, alias_off],
            ),
        ];

        for (label, mid) in patterns {
            let mut anchors = Vec::new();
            let mut t = base_t;
            for _ in 0..10 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau_a,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            for &off in &mid {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: off,
                    confidence: 18.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            for _ in 0..10 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau_c,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            let total_s = t + window_s;
            let map = OffsetMap::build(&anchors, 23.976, total_s, window_s, 6.0, 15.0)
                .expect("build must succeed");
            assert_eq!(
                map.segments.len(),
                1,
                "[{label}] aliased island adjacent to suppressed jumps must collapse to 1 segment, got {:?}",
                map.segments
            );
            assert!(
                (map.segments[0].donor_offset_s - plateau_a).abs() < 0.01,
                "[{label}] expected plateau offset ~{plateau_a}, got {}",
                map.segments[0].donor_offset_s
            );
            assert!(
                map.boundary_guards.is_empty(),
                "[{label}] single segment must have 0 boundary guards"
            );
            assert!(
                map.suppressed_jumps >= 1,
                "[{label}] expected suppressed_jumps >= 1, got {}",
                map.suppressed_jumps
            );
        }

        // Also directly exercise Defense 2 on the exact 18.11 s geometry
        // (`3527.1375..3545.2500`, `delta_AB = +13.162834`, `delta_BC = -13.163441`).
        let mut kept = Vec::new();
        for i in 0..6 {
            kept.push(AnchorPoint {
                master_time_s: 3440.0 + i as f32 * step_s,
                offset_s: plateau_a,
                confidence: 40.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        kept.push(AnchorPoint {
            master_time_s: 3527.5,
            offset_s: alias_off,
            confidence: 15.0,
            window_s,
            peak_to_second_ratio: 0.0,
        });
        for i in 0..6 {
            kept.push(AnchorPoint {
                master_time_s: 3552.5 + i as f32 * step_s,
                offset_s: plateau_c,
                confidence: 40.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        let mut segments = vec![
            Segment {
                master_start_s: 0.0,
                master_end_s: 3527.1375,
                donor_offset_s: plateau_a,
            },
            Segment {
                master_start_s: 3527.1375,
                master_end_s: 3545.2500,
                donor_offset_s: alias_off,
            },
            Segment {
                master_start_s: 3545.2500,
                master_end_s: 5400.0,
                donor_offset_s: plateau_c,
            },
        ];
        let mut run_ranges = vec![(0, 6), (6, 7), (7, 13)];
        let sup_log = vec![SuppressedJump {
            idx: 5,
            master_time_s: 3515.0,
            proposed_offset_s: sup_off,
            jump_s: 38.162834,
        }];
        let fused = filter_spurious_symmetric_islands(
            &mut segments,
            &mut run_ranges,
            &kept,
            &sup_log,
            0.05,
            window_s,
            15.0,
        );
        assert_eq!(fused, 2);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].master_start_s, 0.0);
        assert_eq!(segments[0].master_end_s, 5400.0);
        assert!((segments[0].donor_offset_s - plateau_a).abs() < 0.002);
    }

    /// Generic short symmetric island (1–2 raw anchors or `< 1.45 * W` duration)
    /// with NO `> max_segment_jump_s` neighbors must collapse cleanly into 1 segment.
    #[test]
    fn suppresses_generic_short_symmetric_island_without_suppressed_neighbors() {
        let plateau = -12.9635_f32;
        let window_s = 25.0_f32;
        let step_s = 12.5_f32;

        // Case A: 2 raw anchors at `+4.0s` + 1 stray anchor at `+6.5s` (all <= max_jump_s = 15s,
        // zero `> max_jump_s` neighbors). The 5-wide median passes `+4.0s` through, leaving
        // B with only 2 raw agreeing anchors -> Defense 2 collapses A+B+C to 1 segment.
        let mut anchors_a = Vec::new();
        let mut t = 0.0_f32;
        for _ in 0..8 {
            anchors_a.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for &delta in &[4.0_f32, 4.0, 6.5] {
            anchors_a.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau + delta,
                confidence: 20.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..8 {
            anchors_a.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        let map_a = OffsetMap::build(&anchors_a, 23.976, t + window_s, window_s, 6.0, 15.0)
            .expect("build case A");
        assert_eq!(
            map_a.segments.len(),
            1,
            "2-raw-anchor symmetric island without suppressed neighbors must collapse to 1 segment, got {:?}",
            map_a.segments
        );
        assert!((map_a.segments[0].donor_offset_s - plateau).abs() < 0.005);
        assert!(map_a.boundary_guards.is_empty());

        // Case B: 3 anchors with `hop = 10s, window = 25s` -> duration 30s < 1.45 * 25s (36.25s),
        // zero `> max_jump_s` neighbors -> Defense 2 collapses to 1 segment.
        let mut anchors_b = Vec::new();
        for i in 0..19 {
            let off = if (8..11).contains(&i) {
                plateau + 2.5
            } else {
                plateau
            };
            anchors_b.push(AnchorPoint {
                master_time_s: i as f32 * 10.0,
                offset_s: off,
                confidence: 40.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        let map_b = OffsetMap::build(&anchors_b, 23.976, 220.0, window_s, 6.0, 15.0)
            .expect("build case B");
        assert_eq!(
            map_b.segments.len(),
            1,
            "30s (< 1.45*25s) symmetric island must collapse to 1 segment, got {:?}",
            map_b.segments
        );

        // Case C: 3 anchors at `hop = 12.5s` (37.5s) with large `|delta_AB| = 7.5s >= 5.0s`,
        // zero `> max_jump_s` neighbors -> Defense 2 collapses to 1 segment.
        let mut anchors_c = Vec::new();
        for i in 0..19 {
            let off = if (8..11).contains(&i) {
                plateau + 7.5
            } else {
                plateau
            };
            anchors_c.push(AnchorPoint {
                master_time_s: i as f32 * step_s,
                offset_s: off,
                confidence: 40.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        let map_c = OffsetMap::build(&anchors_c, 23.976, 280.0, window_s, 6.0, 15.0)
            .expect("build case C");
        assert_eq!(
            map_c.segments.len(),
            1,
            "3-anchor symmetric island with |delta| >= 5.0s must collapse to 1 segment, got {:?}",
            map_c.segments
        );
    }

    /// Real compensated micro-edit sustained for ~70.375 s (`+2.1394546s` / `-2.1344922s`,
    /// 5–6 consistent anchors at `window=25s`, `step=12.5s`) MUST remain intact with 3 segments.
    #[test]
    fn preserves_real_70s_compensated_micro_edit_with_three_segments() {
        let plateau_a = -5.0_f32;
        let delta_ab = 2.1394546_f32;
        let delta_bc = -2.1344922_f32;
        let offset_b = plateau_a + delta_ab;
        let plateau_c = offset_b + delta_bc;
        let window_s = 25.0_f32;
        let step_s = 12.5_f32;

        for b_anchor_count in [5usize, 6usize] {
            let mut anchors = Vec::new();
            let mut t = 3300.0_f32;
            for _ in 0..15 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau_a,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            for _ in 0..b_anchor_count {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: offset_b,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            for _ in 0..15 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau_c,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            let total_s = t + window_s;
            let map = OffsetMap::build(&anchors, 23.976, total_s, window_s, 6.0, 15.0)
                .expect("build micro-edit map");

            assert_eq!(
                map.segments.len(),
                3,
                "real compensated micro-edit with {b_anchor_count} anchors must stay 3 segments, got {:?}",
                map.segments
            );
            assert_eq!(map.boundary_guards.len(), 2);
            assert_eq!(map.suppressed_jumps, 0);
            assert!((map.segments[0].donor_offset_s - plateau_a).abs() < 1e-3);
            assert!((map.segments[1].donor_offset_s - offset_b).abs() < 1e-3);
            assert!((map.segments[2].donor_offset_s - plateau_c).abs() < 1e-3);
            let seg_b_dur = map.segments[1].master_end_s - map.segments[1].master_start_s;
            assert!(
                seg_b_dur >= 60.0,
                "expected sustained segment B duration >= 60s, got {seg_b_dur:.2}s"
            );
        }
    }

    /// Normal permanent commercial cut (`A -> B`) and opening recap (`offset <= -5s`
    /// at start of file, both single-segment lead-in and cold-open -> dominant recap
    /// plateau) must remain 100% intact.
    #[test]
    fn preserves_permanent_commercial_cut_and_opening_recap() {
        let window_s = 25.0_f32;
        let step_s = 12.5_f32;

        // 1. Normal permanent commercial cut A -> B (does not return to A).
        let mut comm_anchors = Vec::new();
        for i in 0..30 {
            comm_anchors.push(AnchorPoint {
                master_time_s: i as f32 * step_s,
                offset_s: if i < 15 { -12.9635 } else { -9.4635 },
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        let comm_map = OffsetMap::build(&comm_anchors, 23.976, 420.0, window_s, 6.0, 15.0)
            .expect("commercial cut map");
        assert_eq!(comm_map.segments.len(), 2);
        assert_eq!(comm_map.suppressed_jumps, 0);
        assert!((comm_map.segments[0].donor_offset_s - (-12.9635)).abs() < 1e-3);
        assert!((comm_map.segments[1].donor_offset_s - (-9.4635)).abs() < 1e-3);

        // 2. Opening recap single-segment (`offset = -18.5s <= -5s`).
        let mut recap_single = Vec::new();
        for i in 0..20 {
            recap_single.push(AnchorPoint {
                master_time_s: 20.0 + i as f32 * step_s,
                offset_s: -18.5,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        let recap_single_map =
            OffsetMap::build(&recap_single, 23.976, 300.0, window_s, 6.0, 15.0)
                .expect("single-segment recap map");
        assert_eq!(recap_single_map.segments.len(), 1);
        assert!((recap_single_map.segments[0].donor_offset_s - (-18.5)).abs() < 1e-3);
        assert_eq!(recap_single_map.suppressed_jumps, 0);

        // 3. Shared cold-open (`0.0s`) followed by exclusive Master recap (`offset = -22.0s`,
        // exceeding `max_jump_s = 15.0s`) transitioning into dominant episode plateau.
        let mut recap_cold = Vec::new();
        for i in 0..4 {
            recap_cold.push(AnchorPoint {
                master_time_s: i as f32 * 4.0,
                offset_s: 0.0,
                confidence: 45.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        for i in 0..16 {
            recap_cold.push(AnchorPoint {
                master_time_s: 40.0 + i as f32 * step_s,
                offset_s: -22.0,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
        }
        let recap_cold_map = OffsetMap::build(&recap_cold, 23.976, 280.0, window_s, 6.0, 15.0)
            .expect("cold-open + recap map");
        assert_eq!(
            recap_cold_map.segments.len(),
            2,
            "cold-open + dominant opening recap must preserve 2 segments, got {:?}",
            recap_cold_map.segments
        );
        assert!(recap_cold_map.segments[0].donor_offset_s.abs() < 1e-3);
        assert!((recap_cold_map.segments[1].donor_offset_s - (-22.0)).abs() < 1e-3);
        assert_eq!(recap_cold_map.suppressed_jumps, 0);
    }

    /// Part 1 real-world regression (`Peaky.Blinders.S06E01`):
    /// - Master has a 212 s exclusive recap + 600 s episode (`812 s` total).
    /// - Donor has a 17 s exclusive streaming bumper + 600 s identical episode
    ///   (`617 s` total, true episode offset = `-195.0 s`).
    /// - Run with `max_drift_s = 60` and `max_segment_jump_s = 15`:
    ///   1. Global probe in `correlate_sliding` discovers `-195.0 s` without needing
    ///      a manual `--max-drift-s` bump.
    ///   2. Even if 4 spurious opening anchors falsely lock at `+142.91 s` inside the
    ///      recap, `OffsetMap::build` accepts the global dominant `-195.0 s` plateau,
    ///      `collapse_spurious_lead_in_staircase` discards the colliding `+142.91 s`
    ///      pre-episode segment, and `detect_incompatible_donor_intro` identifies the
    ///      incompatible 17 s donor bumper (`donor_intro_end_master_s ≈ 212 s`).
    #[test]
    fn long_recap_195s_under_max_drift_60_recovers_dominant_plateau_and_discards_false_lock() {
        use crate::correlation::correlate_sliding;
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 2_000u32;
        let recap_s = 212.0_f32;
        let intro_s = 17.0_f32;
        let ep_s = 500.0_f32;
        let true_off = intro_s - recap_s; // -195.0 s
        let total_s = recap_s + ep_s;

        let mut rng = StdRng::seed_from_u64(0x5E60_01B1);
        let recap_n = (recap_s * sr as f32) as usize;
        let intro_n = (intro_s * sr as f32) as usize;
        let ep_n = (ep_s * sr as f32) as usize;

        let recap_audio: Vec<f32> = (0..recap_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();
        let intro_audio: Vec<f32> = (0..intro_n)
            .map(|_| rng.gen_range(-0.30_f32..0.30))
            .collect();
        let ep_audio: Vec<f32> = (0..ep_n).map(|_| rng.gen_range(-0.40_f32..0.40)).collect();

        let mut master = Vec::with_capacity(recap_n + ep_n);
        master.extend_from_slice(&recap_audio);
        master.extend_from_slice(&ep_audio);

        let mut donor = Vec::with_capacity(intro_n + ep_n);
        donor.extend_from_slice(&intro_audio);
        for &s in &ep_audio {
            donor.push(s + rng.gen_range(-0.02_f32..0.02));
        }

        // 1. Sliding correlation under tight `max_drift_s = 60` MUST auto-discover `-195.0 s`.
        let mut anchors = correlate_sliding(&master, &donor, sr, 25.0, 12.5, 60.0, &|_| {});
        let dom_hits = anchors
            .iter()
            .filter(|a| a.confidence >= 6.0 && (a.offset_s - true_off).abs() < 0.25)
            .count();
        assert!(
            dom_hits >= 25,
            "expected global probe to recover >= 25 anchors near {true_off}s under max_drift_s=60, got {dom_hits}"
        );

        // 2. Inject a synthetic 4-window false opening lock at +142.91 s (exact Peaky Blinders
        //    failure mode) before the real `-195.0 s` plateau and verify `OffsetMap::build` +
        //    `collapse_spurious_lead_in_staircase` reject it and land cleanly on `-195.0 s`.
        for i in 0..4 {
            anchors.push(AnchorPoint {
                master_time_s: 140.0 + i as f32 * 12.5,
                offset_s: 142.91,
                confidence: 22.0,
                window_s: 25.0,
                peak_to_second_ratio: 0.0,
            });
        }
        anchors.sort_by(|a, b| a.master_time_s.total_cmp(&b.master_time_s));

        let mut map =
            OffsetMap::build(&anchors, 25.0, total_s, 25.0, 6.0, 15.0).expect("build map");
        map.collapse_spurious_lead_in_staircase(
            &master, &donor, sr, &anchors, 25.0, 25.0, 6.0, 1.0,
        );
        assert_eq!(
            map.segments.len(),
            1,
            "false opening lock (+142.91s) must be discarded leaving 1 dominant segment, got {:?}",
            map.segments
        );
        assert!(
            (map.segments[0].donor_offset_s - true_off).abs() < 0.05,
            "expected dominant offset {true_off}s, got {}",
            map.segments[0].donor_offset_s
        );

        // 3. Rule 2 audit: incompatible 17 s donor bumper with active master recap speech
        //    MUST be detected (`donor_intro_end_master_s ≈ 212 s`).
        let detected_intro = map.detect_incompatible_donor_intro(&master, &donor, sr, -34.0, 1.0);
        assert!(
            detected_intro.is_some(),
            "incompatible 17s donor intro must be detected"
        );
        let intro_end = map
            .donor_intro_end_master_s
            .expect("donor_intro_end_master_s must be populated");
        assert!(
            (intro_end - recap_s).abs() < 1.5,
            "expected recap/episode boundary ~{recap_s}s, got {intro_end:.3}s"
        );
    }

    /// Part 2 Rule 2 dubbing-priority lock: when the master opening `[195..212 s]`
    /// corresponding to donor `[0..17 s]` is silent/quiet (`< speech_db`),
    /// `detect_incompatible_donor_intro` MUST NOT extend master fill past `donor_time = 0`,
    /// preserving the dubbing track cleanly from `donor_time = 0`.
    #[test]
    fn detect_incompatible_donor_intro_preserves_dub_when_master_opening_is_quiet() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 2_000u32;
        let pre_s = 195.0_f32;
        let intro_s = 17.0_f32;
        let ep_s = 120.0_f32;
        let total_s = pre_s + intro_s + ep_s;

        let mut rng = StdRng::seed_from_u64(0x001E_7001);
        let pre_n = (pre_s * sr as f32) as usize;
        let intro_n = (intro_s * sr as f32) as usize;
        let ep_n = (ep_s * sr as f32) as usize;

        let mut master = vec![0.0_f32; pre_n + intro_n + ep_n];
        // Active recap only before donor t=0; master [195..212s] is silent!
        for s in &mut master[..pre_n] {
            *s = rng.gen_range(-0.30_f32..0.30);
        }
        let ep_audio: Vec<f32> = (0..ep_n).map(|_| rng.gen_range(-0.40_f32..0.40)).collect();
        master[pre_n + intro_n..].copy_from_slice(&ep_audio);

        let mut donor = vec![0.0_f32; intro_n + ep_n];
        for s in &mut donor[..intro_n] {
            *s = rng.gen_range(-0.15_f32..0.15);
        }
        donor[intro_n..].copy_from_slice(&ep_audio);

        let mut map = OffsetMap {
            segments: vec![Segment {
                master_start_s: 0.0,
                master_end_s: total_s,
                donor_offset_s: -pre_s,
            }],
            master_duration_s: total_s,
            anchor_count: 20,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: pre_s + intro_s,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let detected = map.detect_incompatible_donor_intro(&master, &donor, sr, -34.0, 1.0);
        assert!(
            detected.is_none(),
            "silent master opening must NOT trigger incompatible donor intro override"
        );
        assert_eq!(map.donor_intro_end_master_s, None);
        assert!(
            (map.valid_master_start_s - pre_s).abs() < 0.05,
            "dubbing must be preserved starting at donor_time=0 (master={pre_s}s), got {}",
            map.valid_master_start_s
        );
    }

    #[test]
    fn rejected_breakdown_sum_matches_rejected_count_exactly() {
        // 16 total windows:
        // - 11 normal anchors at offset 0.0s (kept)
        // - 2 silent windows (flagged by Silence Pre-Gate)
        // - 2 low-conf windows (confidence < 6.0, not silent)
        // - 1 isolated high-conf outlier smoothed away by the 5-wide median filter (+12.0s)
        let mut anchors = Vec::new();
        let mut silent_flags = Vec::new();
        for i in 0..16 {
            let t = i as f32 * 15.0;
            let (off, conf, is_silent) = match i {
                2 | 9 => (0.0, 0.0, true),
                4 | 12 => (5.0, 2.5, false),
                7 => (12.0, 45.0, false),
                _ => (0.0, 40.0, false),
            };
            anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: off,
                confidence: conf,
                window_s: 25.0,
                peak_to_second_ratio: 0.0,
            });
            silent_flags.push(is_silent);
        }

        let map = OffsetMap::build_with_silent_flags(
            &anchors,
            &silent_flags,
            24.0,
            260.0,
            25.0,
            6.0,
            15.0,
        )
        .expect("build");

        let bd = map.diagnostics.rejected_breakdown;
        assert_eq!(bd.silent, 2);
        assert_eq!(bd.low_conf, 2);
        assert_eq!(bd.outlier, 1);
        assert_eq!(bd.silent + bd.low_conf + bd.outlier, map.rejected_count);
        assert_eq!(map.anchor_count + map.rejected_count, anchors.len());
        assert_eq!(map.diagnostics.rejected_windows.len(), map.rejected_count);

        let outlier_diag = map
            .diagnostics
            .rejected_windows
            .iter()
            .find(|w| w.reason == RejectedReason::Outlier)
            .expect("outlier window must be recorded");
        assert!((outlier_diag.master_s - 105.0).abs() < 1e-3);
        assert_eq!(outlier_diag.measured_offset_s, Some(12.0));
        assert!(
            map.diagnostics.suppressed_jumps.is_empty(),
            "single isolated outlier below jump limit must not trigger suppressed_jumps"
        );
    }

    #[test]
    fn detects_suppressed_jump_and_coherent_outlier_cluster_above_limit() {
        // Case A: Real +22.4s jump starting at 18:42 (1122s) across 6 windows,
        // blocked by max_segment_jump_s = 15.0. Must coalesce into 1 suppressed
        // jump event at 18:42 suggesting --max-segment-jump-s 28 without altering
        // the generated single-segment map.
        let mut anchors = Vec::new();
        for i in 0..16 {
            let t = 972.0 + i as f32 * 15.0; // i=10 => 1122.0s (18:42)
            anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: if i < 10 { 0.0 } else { 22.4 },
                confidence: 45.0,
                window_s: 25.0,
                peak_to_second_ratio: 0.0,
            });
        }

        let map = OffsetMap::build_with_silent_flags(
            &anchors,
            &vec![false; anchors.len()],
            24.0,
            1500.0,
            25.0,
            6.0,
            15.0,
        )
        .expect("build");

        assert_eq!(map.segments.len(), 1);
        assert_eq!(map.anchor_count, 10);
        assert_eq!(map.rejected_count, 6);
        assert_eq!(map.diagnostics.rejected_breakdown.outlier, 6);
        assert_eq!(
            map.diagnostics.rejected_breakdown.total(),
            map.rejected_count
        );
        assert_eq!(
            map.diagnostics.suppressed_jumps.len(),
            1,
            "6 consecutive blocked windows at +22.4s must coalesce into 1 suppressed jump: {:?}",
            map.diagnostics.suppressed_jumps
        );
        let ev = map.diagnostics.suppressed_jumps[0];
        assert!((ev.master_time_s - 1122.0).abs() < 1e-3);
        assert!((ev.delta_s - 22.4).abs() < 1e-3);
        assert!((ev.max_segment_jump_s - 15.0).abs() < 1e-3);
        assert_eq!(ev.window_count, 6);

        let header = crate::report::format_splice_header_diagnostics(&map);
        assert_eq!(header.len(), 2, "expected Anchors check + Jump limit lines: {header:?}");
        assert!(
            header[0].contains("10/16 kept — 6 rejected (0 silent, 0 low-conf, 6 outlier)"),
            "unexpected header[0]: {}",
            header[0]
        );
        assert!(
            header[1]
                == "! Jump limit: 1 jump suppressed (max +22.400s at 18:42 > --max-segment-jump-s 15.0 — consider --max-segment-jump-s 28)",
            "unexpected header[1]: {}",
            header[1]
        );

        // Case B: Pure OutlierCluster detection (>= 3 consecutive coherent outliers
        // agreeing within <= 0.25s and diverging by |delta_s| > max_segment_jump_s)
        // when direct_suppressed_jumps is empty (e.g. post-refinement diagnostic pass).
        let mut synth_map = OffsetMap {
            segments: vec![Segment {
                master_start_s: 0.0,
                master_end_s: 1500.0,
                donor_offset_s: 0.0,
            }],
            master_duration_s: 1500.0,
            anchor_count: 0,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 1500.0,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };
        let cluster_anchors = vec![
            AnchorPoint { master_time_s: 1092.0, offset_s: 0.0, confidence: 40.0, window_s: 25.0, peak_to_second_ratio: 0.0 },
            AnchorPoint { master_time_s: 1107.0, offset_s: 0.0, confidence: 40.0, window_s: 25.0, peak_to_second_ratio: 0.0 },
            AnchorPoint { master_time_s: 1122.0, offset_s: 22.35, confidence: 40.0, window_s: 25.0, peak_to_second_ratio: 0.0 },
            AnchorPoint { master_time_s: 1137.0, offset_s: 22.40, confidence: 40.0, window_s: 25.0, peak_to_second_ratio: 0.0 },
            AnchorPoint { master_time_s: 1152.0, offset_s: 22.50, confidence: 40.0, window_s: 25.0, peak_to_second_ratio: 0.0 },
            AnchorPoint { master_time_s: 1167.0, offset_s: 0.0, confidence: 40.0, window_s: 25.0, peak_to_second_ratio: 0.0 },
        ];
        synth_map.refresh_anchor_diagnostics(
            &cluster_anchors,
            &vec![false; cluster_anchors.len()],
            24.0,
            25.0,
            6.0,
            15.0,
        );
        assert_eq!(synth_map.segments.len(), 1, "diagnostics must never alter segments");
        assert_eq!(synth_map.diagnostics.rejected_breakdown.outlier, 3);
        assert_eq!(synth_map.diagnostics.suppressed_jumps.len(), 1);
        let cev = synth_map.diagnostics.suppressed_jumps[0];
        assert_eq!(cev.source, SuppressedJumpSource::OutlierCluster);
        assert!((cev.master_time_s - 1122.0).abs() < 1e-3);
        assert!((cev.delta_s - 22.40).abs() < 1e-3);
        assert_eq!(cev.window_count, 3);
        let rows = crate::report::build_suppressed_jump_rows(&synth_map);
        assert_eq!(rows[0].suggested_max_segment_jump_s, 28);
        assert!(
            crate::report::format_suppressed_jumps_summary_line(&rows)
                .as_deref()
                .is_some_and(|line| line.contains("try --max-segment-jump-s 28"))
        );
    }

    /// Section 5 Test 4 — Extended Plateau Rescue:
    /// With `fill_extended_scenes = true` (`allow_extended_scenes = true`) and
    /// `max_segment_jump_s = 15.0`:
    /// 1. A coherent 32 s extended scene jump (`delta_s = -32.0 s`) supported by 4+
    ///    aligned windows agreeing within `<= 0.25 s` creates a new segment instead
    ///    of being suppressed and records `accepted_extended_jumps`.
    /// 2. Isolated 1–2 window noise spikes (`-32.0 s`) remain rejected.
    /// 3. With `allow_extended_scenes = false` (default), the same `-32.0 s` jump
    ///    stays suppressed under `max_segment_jump_s = 15.0`.
    /// 4. End-to-end `correlate_sliding_with_options(..., allow_extended_scenes = true)`
    ///    recovers a 32 s extended cut even when `max_drift_s = 15.0`.
    #[test]
    fn extended_plateau_rescue_accepts_32s_coherent_scene_and_rejects_short_spikes() {
        let mut anchors = Vec::new();
        // Segment 0: 10 windows at offset 0.0 s (t = 0..100 s).
        for k in 0..10 {
            anchors.push(AnchorPoint {
                master_time_s: k as f32 * 10.0,
                offset_s: 0.0,
                confidence: 25.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        // Isolated 2-window spike at -32.0 s (t = 100..120 s), returning to 0.0 s.
        anchors.push(AnchorPoint {
            master_time_s: 100.0,
            offset_s: -32.0,
            confidence: 20.0,
            window_s: 10.0,
            peak_to_second_ratio: 0.0,
        });
        anchors.push(AnchorPoint {
            master_time_s: 110.0,
            offset_s: -32.0,
            confidence: 20.0,
            window_s: 10.0,
            peak_to_second_ratio: 0.0,
        });
        for k in 12..18 {
            anchors.push(AnchorPoint {
                master_time_s: k as f32 * 10.0,
                offset_s: 0.0,
                confidence: 25.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        // Real 32 s extended scene jump followed by 5 coherent windows at -32.0 s (<= 0.25 s spread).
        for (idx, off) in [-32.00_f32, -32.04, -31.97, -32.02, -32.01].iter().enumerate() {
            anchors.push(AnchorPoint {
                master_time_s: 215.0 + idx as f32 * 10.0,
                offset_s: *off,
                confidence: 22.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let silent = vec![false; anchors.len()];

        // 1. Default (`allow_extended_scenes = false`): `-32 s` exceeds `max_jump_s = 15 s` -> suppressed!
        let map_default = OffsetMap::build_with_options(
            &anchors,
            &silent,
            25.0,
            280.0,
            10.0,
            6.0,
            15.0,
            false,
        )
        .expect("default build ok");
        assert_eq!(
            map_default.segments.len(),
            1,
            "without --fill-extended-scenes, -32s jump above 15s limit must stay suppressed"
        );
        assert!(map_default.accepted_extended_jumps().is_empty());

        // 2. Opt-in (`allow_extended_scenes = true`): rescues the 5-window `-32 s` plateau
        //    while STILL rejecting the isolated 2-window spike at t = 100..110 s!
        let map_ext = OffsetMap::build_with_options(
            &anchors,
            &silent,
            25.0,
            280.0,
            10.0,
            6.0,
            15.0,
            true,
        )
        .expect("extended build ok");
        assert_eq!(
            map_ext.segments.len(),
            2,
            "expected exactly 2 segments (isolated 2-win spike ignored, 5-win -32s plateau accepted), got {:?}",
            map_ext.segments
        );
        assert!((map_ext.segments[0].donor_offset_s - 0.0).abs() < 0.05);
        assert!((map_ext.segments[1].donor_offset_s - (-32.0)).abs() < 0.10);
        assert_eq!(map_ext.accepted_extended_jumps().len(), 1);
        assert!((map_ext.accepted_extended_jumps()[0].delta_s - (-32.0)).abs() < 0.10);
        assert!(map_ext.accepted_extended_jumps()[0].window_count >= 4);

        // 3. Isolated 2-window spike at the very end of the file must STILL be rejected!
        let mut tail_spike = Vec::new();
        for k in 0..8 {
            tail_spike.push(AnchorPoint {
                master_time_s: k as f32 * 10.0,
                offset_s: 0.0,
                confidence: 25.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        for k in 8..10 {
            tail_spike.push(AnchorPoint {
                master_time_s: k as f32 * 10.0,
                offset_s: -32.0,
                confidence: 20.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let map_tail_spike = OffsetMap::build_with_options(
            &tail_spike,
            &vec![false; tail_spike.len()],
            25.0,
            120.0,
            10.0,
            6.0,
            15.0,
            true,
        )
        .expect("tail spike build ok");
        assert_eq!(
            map_tail_spike.segments.len(),
            1,
            "isolated 2-window tail spike must be rejected even with --fill-extended-scenes"
        );

        // 4. End-to-end sliding correlation + OffsetMap with a real 32 s extended scene
        //    under `max_drift_s = 15.0` and `max_segment_jump_s = 15.0`.
        let sr = 8_000u32;
        let seg_a_s = 40usize;
        let ext_s = 32usize;
        let seg_b_s = 45usize;
        let mut rng_state = 0x5EED_CAFE_1234_5678_u64;
        let mut next_sample = || -> f32 {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng_state >> 32) as i32) as f32 / (i32::MAX as f32)) * 0.25
        };
        let seg_a: Vec<f32> = (0..seg_a_s * sr as usize).map(|_| next_sample()).collect();
        let ext_scene: Vec<f32> = (0..ext_s * sr as usize).map(|_| next_sample()).collect();
        let seg_b: Vec<f32> = (0..seg_b_s * sr as usize).map(|_| next_sample()).collect();

        let mut master = Vec::with_capacity(seg_a.len() + ext_scene.len() + seg_b.len());
        master.extend_from_slice(&seg_a);
        master.extend_from_slice(&ext_scene);
        master.extend_from_slice(&seg_b);

        let mut donor = Vec::with_capacity(seg_a.len() + seg_b.len());
        donor.extend_from_slice(&seg_a);
        donor.extend_from_slice(&seg_b);

        let (raw, flags) = crate::correlation::correlate_sliding_with_options(
            &master,
            &donor,
            sr,
            8.0,
            4.0,
            15.0,
            true,
            &|_| {},
        );
        let e2e_map = OffsetMap::build_with_options(
            &raw,
            &flags,
            25.0,
            master.len() as f32 / sr as f32,
            8.0,
            6.0,
            15.0,
            true,
        )
        .expect("e2e extended map ok");
        assert_eq!(
            e2e_map.segments.len(),
            2,
            "sliding correlation + plateau rescue must recover 32 s extended cut under max_drift_s=15s, got {:?}",
            e2e_map.segments
        );
        assert!((e2e_map.segments[0].donor_offset_s - 0.0).abs() < 0.05);
        assert!((e2e_map.segments[1].donor_offset_s - (-32.0)).abs() < 0.05);
    }

    /// Verify Dual-Edge Seam Lock pins `[t_in, t_in + L]` to `< 25 ms` on BOTH
    /// `fps_ratio == 1.0` AND drifted `fps_ratio = 25.0 / 23.976` (PAL vs NTSC).
    #[test]
    fn dual_edge_seam_lock_tracks_12s_extended_scene_on_identity_and_drifted_fps() {
        let sr = 8_000u32;
        let t_in_true = 30.0_f32;
        let extra_len = 12.0_f32;
        let t_out_true = t_in_true + extra_len;
        let master_dur_s = 72.0_f32;

        let mut rng = 0x1122_3344_5566_7788_u64;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((rng >> 32) as i32) as f32 / (i32::MAX as f32)) * 0.20
        };
        let n_a = (t_in_true * sr as f32) as usize;
        let n_ext = (extra_len * sr as f32) as usize;
        let n_b = ((master_dur_s - t_out_true) * sr as f32) as usize;

        let seg_a: Vec<f32> = (0..n_a).map(|_| next_u()).collect();
        let seg_ext: Vec<f32> = (0..n_ext).map(|_| next_u()).collect();
        let seg_b: Vec<f32> = (0..n_b).map(|_| next_u()).collect();

        let mut master = Vec::with_capacity(n_a + n_ext + n_b);
        master.extend_from_slice(&seg_a);
        master.extend_from_slice(&seg_ext);
        master.extend_from_slice(&seg_b);

        let mut donor_1x = Vec::with_capacity(n_a + n_b);
        donor_1x.extend_from_slice(&seg_a);
        donor_1x.extend_from_slice(&seg_b);

        // 1. Identity FPS ratio (1.0), intentionally coarse initial boundary 6 s late.
        let mut map_1x = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: t_in_true + extra_len * 0.5 + 5.5,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: t_in_true + extra_len * 0.5 + 5.5,
                    master_end_s: master_dur_s,
                    donor_offset_s: -extra_len,
                },
            ],
            master_duration_s: master_dur_s,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };
        map_1x.refine_transitions_with_options(
            &master,
            &donor_1x,
            sr,
            5.0,
            1.0,
            -35.0,
            -34.0,
            &[],
            true,
        );
        let (in_1x, out_1x) = map_1x
            .dual_edge_seam(0)
            .expect("1x Dual-Edge Seam Lock must succeed");
        assert!(
            (in_1x - t_in_true).abs() < 0.025 && (out_1x - t_out_true).abs() < 0.025,
            "1x Dual-Edge seam expected ({t_in_true:.3}, {t_out_true:.3}), got ({in_1x:.3}, {out_1x:.3})"
        );

        // 2. Drifted FPS ratio (Master 23.976 vs Donor 25.000 -> donor_scale_ratio = 25 / 23.976).
        let ratio = 25.0_f64 / (24_000.0 / 1001.0);
        let raw_donor_len = ((donor_1x.len() as f64) / ratio).floor() as usize;
        let mut donor_drifted = Vec::with_capacity(raw_donor_len);
        for i in 0..raw_donor_len {
            let pos = i as f64 * ratio;
            let idx = (pos.floor() as usize).min(donor_1x.len() - 2);
            let frac = (pos - idx as f64) as f32;
            donor_drifted.push(donor_1x[idx] * (1.0 - frac) + donor_1x[idx + 1] * frac);
        }
        let mut map_drift = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: t_in_true + extra_len * 0.5 - 4.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: t_in_true + extra_len * 0.5 - 4.0,
                    master_end_s: master_dur_s,
                    donor_offset_s: -extra_len,
                },
            ],
            master_duration_s: master_dur_s,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: master_dur_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };
        map_drift.refine_transitions_with_options(
            &master,
            &donor_drifted,
            sr,
            5.0,
            ratio,
            -35.0,
            -34.0,
            &[],
            true,
        );
        let (in_d, out_d) = map_drift
            .dual_edge_seam(0)
            .expect("drifted Dual-Edge Seam Lock must succeed");
        assert!(
            (in_d - t_in_true).abs() < 0.030 && (out_d - t_out_true).abs() < 0.030,
            "drifted Dual-Edge seam expected ({t_in_true:.3}, {t_out_true:.3}), got ({in_d:.3}, {out_d:.3})"
        );
    }

    /// Reproduces The West Wing S01E15 (`04:04..12:19` plateau at `-39.043 s` before the
    /// dominant Act 5 segment): a coherent contiguous plateau displaced `~1–2 s` from the
    /// dominant segment / neighboring acts must be preserved as a valid segment rather than
    /// collapsed/rejected as outliers, while genuinely noisy recap outliers at `[0..25 s]`
    /// continue to be rejected.
    #[test]
    fn coherent_contiguous_act_plateau_preserved_while_noisy_recap_rejected() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let s = sr as usize;
        let mut rng = StdRng::seed_from_u64(0x0115_3904);

        // Donor (198 s): continuous episode body across Acts 1..3.
        let donor: Vec<f32> = (0..198 * s).map(|_| rng.gen_range(-0.40_f32..0.40)).collect();

        // Master (226 s):
        //   [0..25 s]    exclusive uncorrelated recap (outliers!)
        //   [25..65 s]   Act 1 -> Donor [0..40]    (off = -25.0 s)
        //   [65..66.2 s] 1.2 s commercial black-silence break
        //   [66.2..126.2 s] Act 2 -> Donor [40..100] (off = -26.2 s, 60 s plateau!)
        //   [126.2..127.5 s] 1.3 s commercial black-silence break
        //   [127.5..225.5 s] Act 3 -> Donor [100..198] (off = -27.5 s, 98 s longest_idx!)
        let mut master: Vec<f32> = Vec::with_capacity(226 * s);
        for _ in 0..25 * s {
            master.push(rng.gen_range(-0.35_f32..0.35)); // exclusive recap
        }
        master.extend_from_slice(&donor[0..40 * s]);
        master.extend(std::iter::repeat(0.0_f32).take((1.2 * s as f32) as usize));
        master.extend_from_slice(&donor[40 * s..100 * s]);
        master.extend(std::iter::repeat(0.0_f32).take((1.3 * s as f32) as usize));
        master.extend_from_slice(&donor[100 * s..198 * s]);
        let master_dur_s = master.len() as f32 / sr as f32;

        // Build sliding anchors (W = 20 s, hop = 5 s):
        // noisy bogus recap peaks in 0..15s + clean coherent plateaus on Acts 1, 2, 3.
        let mut anchors = Vec::new();
        for (i, &bad_off) in [12.5_f32, -8.3, 41.2, -14.7].iter().enumerate() {
            anchors.push(AnchorPoint {
                master_time_s: i as f32 * 5.0,
                offset_s: bad_off,
                confidence: 8.5,
                window_s: 20.0,
                peak_to_second_ratio: 0.0,
            });
        }
        for k in 0..7 {
            anchors.push(AnchorPoint {
                master_time_s: 25.0 + k as f32 * 5.0,
                offset_s: -25.0,
                confidence: 45.0,
                window_s: 20.0,
                peak_to_second_ratio: 0.0,
            });
        }
        for k in 0..10 {
            anchors.push(AnchorPoint {
                master_time_s: 67.0 + k as f32 * 5.0,
                offset_s: -26.2,
                confidence: 48.0,
                window_s: 20.0,
                peak_to_second_ratio: 0.0,
            });
        }
        for k in 0..16 {
            anchors.push(AnchorPoint {
                master_time_s: 128.0 + k as f32 * 5.0,
                offset_s: -27.5,
                confidence: 52.0,
                window_s: 20.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let silent_flags = vec![false; anchors.len()];

        let mut map = OffsetMap::build_with_options(
            &anchors,
            &silent_flags,
            23.976,
            master_dur_s,
            20.0,
            6.0,
            15.0,
            false,
        )
        .expect("build map");
        map.collapse_spurious_lead_in_staircase(
            &master, &donor, sr, &anchors, 23.976, 20.0, 6.0, 1.0,
        );
        map.refresh_anchor_diagnostics(&anchors, &silent_flags, 23.976, 20.0, 6.0, 15.0);

        // Recap outliers must be collapsed, leaving ONLY the 3 real acts (-25.0, -26.2, -27.5).
        assert_eq!(
            map.segments.len(),
            3,
            "all 3 coherent acts must survive lead-in collapse while noisy recap is dropped, got {:?}",
            map.segments
        );
        assert!((map.segments[0].donor_offset_s - (-25.0)).abs() < 0.05);
        assert!(
            (map.segments[1].donor_offset_s - (-26.2)).abs() < 0.05,
            "contiguous mid-episode plateau (-26.2s) must be preserved, got {:?}",
            map.segments
        );
        assert!((map.segments[2].donor_offset_s - (-27.5)).abs() < 0.05);

        // Zero anchors inside Act 2 (`-26.2 s`) may be rejected as outliers;
        // meanwhile the noisy recap anchors in `[0..15 s]` MUST remain rejected as outliers.
        let act2_outliers = map
            .diagnostics
            .rejected_windows
            .iter()
            .filter(|w| {
                w.reason == RejectedReason::Outlier
                    && w.measured_offset_s.is_some_and(|o| (o - (-26.2)).abs() < 0.1)
            })
            .count();
        assert_eq!(
            act2_outliers, 0,
            "zero coherent Act 2 anchors should be rejected as outliers"
        );
        let recap_outliers = map
            .diagnostics
            .rejected_windows
            .iter()
            .filter(|w| w.reason == RejectedReason::Outlier && w.master_s <= 16.0)
            .count();
        assert!(
            recap_outliers >= 3,
            "noisy recap outliers in [0..15s] must stay rejected, got {recap_outliers}"
        );
        assert!(
            map.diagnostics.suppressed_jumps.is_empty(),
            "recap/collapsed-lead-in outliers must produce 0 suppressed jumps, got {:?}",
            map.diagnostics.suppressed_jumps
        );
    }

    /// Item 2 regression test:
    /// 1. Opening recap outliers (including a clustered 4-window false match inside the
    ///    unmapped opening recap `[0..39 s]`) and isolated 1–2 window mid-episode outliers
    ///    MUST produce `0` `suppressed_jumps` (no `Suppressed jumps:` line in terminal).
    /// 2. A genuine mid-episode jump between coherent plateaus (`>= 3` agreeing windows
    ///    outside the opening recap) exceeding `--max-segment-jump-s` MUST still be
    ///    recorded in `suppressed_jumps` and printed in the terminal summary.
    #[test]
    fn suppressed_jumps_ignores_recap_and_isolated_outliers_but_keeps_real_plateau_jump() {
        // Episode with 39 s exclusive opening recap (`offset = -39.0 s`),
        // 4 clustered bogus recap anchors at `offset = +12.0 s` inside `[0..30 s]`,
        // plus 2 isolated mid-episode outlier spikes at `t = 400 s` (`-5.0 s`) and `t = 600 s` (`+18.0 s`).
        let mut anchors = Vec::new();
        for k in 0..4 {
            anchors.push(AnchorPoint {
                master_time_s: k as f32 * 8.0, // 0, 8, 16, 24s — inside opening recap < 39s
                offset_s: 12.0,
                confidence: 25.0,
                window_s: 10.0,
                peak_to_second_ratio: 0.0,
            });
        }
        for k in 0..40 {
            let t = 40.0 + k as f32 * 20.0;
            let off = if k == 18 {
                -5.0 // isolated 1-window outlier (+34s delta > 15s)
            } else if k == 28 || k == 29 {
                18.0 // isolated 2-window outlier (+57s delta > 15s)
            } else {
                -39.0
            };
            anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: off,
                confidence: 45.0,
                window_s: 20.0,
                peak_to_second_ratio: 0.0,
            });
        }
        let silent = vec![false; anchors.len()];
        let map = OffsetMap::build_with_options(
            &anchors,
            &silent,
            23.976,
            900.0,
            20.0,
            6.0,
            15.0,
            false,
        )
        .expect("build map");

        assert!(
            map.diagnostics.suppressed_jumps.is_empty(),
            "recap outliers and 1–2 window isolated outliers must NOT produce suppressed_jumps, got {:?}",
            map.diagnostics.suppressed_jumps
        );
        let rows_zero = crate::report::build_suppressed_jump_rows(&map);
        assert!(rows_zero.is_empty());
        assert_eq!(
            crate::report::format_suppressed_jumps_summary_line(&rows_zero),
            None,
            "summary line must be omitted when suppressed_jumps == 0"
        );

        // Now add a real mid-episode coherent plateau jump (5 agreeing windows at -72.0s,
        // delta = -33.0s > max_segment_jump_s = 15.0s) starting at t = 720s (outside recap).
        let mut anchors_real = anchors.clone();
        for a in &mut anchors_real {
            if a.master_time_s >= 720.0 && a.master_time_s <= 800.0 {
                a.offset_s = -72.0;
            }
        }
        let silent_real = vec![false; anchors_real.len()];
        let map_real = OffsetMap::build_with_options(
            &anchors_real,
            &silent_real,
            23.976,
            900.0,
            20.0,
            6.0,
            15.0,
            false,
        )
        .expect("build real jump map");

        assert_eq!(
            map_real.diagnostics.suppressed_jumps.len(),
            1,
            "real 5-window coherent plateau jump (-33.0s) above max_jump_s=15 must be recorded, got {:?}",
            map_real.diagnostics.suppressed_jumps
        );
        let ev = map_real.diagnostics.suppressed_jumps[0];
        assert!((ev.master_time_s - 720.0).abs() <= 20.0);
        assert!((ev.delta_s - (-33.0)).abs() < 0.25);
        let rows_real = crate::report::build_suppressed_jump_rows(&map_real);
        let line = crate::report::format_suppressed_jumps_summary_line(&rows_real)
            .expect("real suppressed jump must format summary line");
        assert!(
            line.contains("Suppressed jumps: 1") && line.contains("try --max-segment-jump-s 38"),
            "unexpected suppressed jumps summary line: {line}"
        );
    }

    /// Guard 1 (short round-trip excursion in monotonic mode):
    /// Collapses both 1-segment islands and 2-segment step/zigzag round-trip excursions
    /// (modeling `+0.612s / -4.391s / +3.779s` returning to the original plateau) WITHOUT
    /// needing an adjacent `> --max-segment-jump-s` suppressed region, while preserving
    /// progressive drift steps, keeping `diagnostics.suppressed_jumps` empty, and leaving
    /// non-monotonic (`--reordered-scenes`) mode untouched.
    #[test]
    fn collapses_short_one_and_two_segment_roundtrip_excursions_without_suppressed_neighbors() {
        let window_s = 45.0_f32;
        let step_s = 22.5_f32;
        let max_jump_s = 5.0_f32;
        let plateau_a = -2.6751227_f32;
        let plateau_c = -2.675375_f32;

        // 1. 1-segment round-trip island with zero `> max_jump_s` neighbors.
        let mut anchors_1 = Vec::new();
        let mut t = 2800.0_f32;
        for _ in 0..8 {
            anchors_1.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_a,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for &off in &[plateau_a + 2.4, plateau_a + 2.4, plateau_a + 3.2] {
            anchors_1.push(AnchorPoint {
                master_time_s: t,
                offset_s: off,
                confidence: 20.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..8 {
            anchors_1.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_c,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        let map_1 = OffsetMap::build(&anchors_1, 25.0, t + window_s, window_s, 6.0, max_jump_s)
            .expect("build 1-segment round-trip map");
        assert_eq!(
            map_1.segments.len(),
            1,
            "1-segment round-trip excursion without suppressed neighbors must collapse to 1 segment, got {:?}",
            map_1.segments
        );
        assert!((map_1.segments[0].donor_offset_s - plateau_a).abs() < 0.01);
        assert!(
            map_1.diagnostics.suppressed_jumps.is_empty(),
            "round-trip collapse must not inflate suppressed_jumps, got {:?}",
            map_1.diagnostics.suppressed_jumps
        );

        // 2A. 2-segment round-trip (`+0.612s -> -4.391s -> +3.779s`) with ZERO anchors
        // exceeding `max_jump_s = 5.0s`, preceded by a legitimate progressive drift step
        // (`-2.5747s -> -2.6751s`) that MUST be preserved intact.
        let drift_prev = -2.5747418_f32;
        let mut anchors_2a = Vec::new();
        t = 2700.0;
        for _ in 0..6 {
            anchors_2a.push(AnchorPoint {
                master_time_s: t,
                offset_s: drift_prev,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..8 {
            anchors_2a.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_a,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        // All offsets stay strictly within `|off - plateau_a| <= 5.0s`, yet the 5-wide median
        // emits the exact 2-segment excursion `-2.0628085 (+0.612s) -> -6.4539413 (-4.391s)`
        // before returning to `-2.675375 (+3.779s)`.
        for &off in &[
            -2.0628085_f32,
            -0.2853164,
            -7.4000,
            -7.2000,
            1.8000,
            -6.4539413,
        ] {
            assert!(
                (off - plateau_a).abs() <= max_jump_s,
                "synthetic 2A anchor {off} must stay within max_jump_s={max_jump_s}"
            );
            anchors_2a.push(AnchorPoint {
                master_time_s: t,
                offset_s: off,
                confidence: 18.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..8 {
            anchors_2a.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_c,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        let map_2a = OffsetMap::build(&anchors_2a, 25.0, t + window_s, window_s, 6.0, max_jump_s)
            .expect("build 2A round-trip map");
        assert_eq!(
            map_2a.segments.len(),
            2,
            "2-segment +0.612/-4.391/+3.779 round-trip must collapse while keeping progressive drift step, got {:?}",
            map_2a.segments
        );
        assert!((map_2a.segments[0].donor_offset_s - drift_prev).abs() < 0.01);
        assert!((map_2a.segments[1].donor_offset_s - plateau_a).abs() < 0.01);
        assert!(
            map_2a.diagnostics.suppressed_jumps.is_empty(),
            "2A round-trip collapse must not inflate suppressed_jumps, got {:?}",
            map_2a.diagnostics.suppressed_jumps
        );

        // 2B. 2-segment zigzag (`+0.612s / -4.391s / +3.779s`) with 3 raw anchors per
        // intermediate leg and ZERO `> max_jump_s` neighbors: collapsed in monotonic mode,
        // left untouched when `monotonic_mode = false` (`--reordered-scenes`).
        let mut anchors_2b = Vec::new();
        t = 2900.0;
        for _ in 0..8 {
            anchors_2b.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_a,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..3 {
            anchors_2b.push(AnchorPoint {
                master_time_s: t,
                offset_s: -2.0628085,
                confidence: 20.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..3 {
            anchors_2b.push(AnchorPoint {
                master_time_s: t,
                offset_s: -6.4539413,
                confidence: 20.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..8 {
            anchors_2b.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_c,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        let silent_2b = vec![false; anchors_2b.len()];
        let map_2b = OffsetMap::build_with_options(
            &anchors_2b,
            &silent_2b,
            25.0,
            t + window_s,
            window_s,
            6.0,
            max_jump_s,
            false,
        )
        .expect("build 2B monotonic map");
        assert_eq!(
            map_2b.segments.len(),
            1,
            "2-segment zigzag round-trip (+0.612/-4.391/+3.779) must collapse in monotonic mode, got {:?}",
            map_2b.segments
        );
        assert!(map_2b.diagnostics.suppressed_jumps.is_empty());

        let map_2b_reordered = OffsetMap::build_with_mode(
            &anchors_2b,
            &silent_2b,
            25.0,
            t + window_s,
            window_s,
            6.0,
            max_jump_s,
            false,
            false,
        )
        .expect("build 2B non-monotonic map");
        assert_eq!(
            map_2b_reordered.segments.len(),
            4,
            "non-monotonic (--reordered-scenes) mode must not collapse multi-segment excursion, got {:?}",
            map_2b_reordered.segments
        );

        // 2C. Exact `The_Hour_2011_S02E03` window sequence around `t = 3056.5..3259s`.
        let mut anchors_real = Vec::new();
        t = 2944.0;
        for _ in 0..6 {
            anchors_real.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_a,
                confidence: 40.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for &off in &[
            -2.0628085_f32,
            -0.2853164,
            -43.500317,
            -18.473688,
            53.906822,
            -6.4539413,
        ] {
            anchors_real.push(AnchorPoint {
                master_time_s: t,
                offset_s: off,
                confidence: 15.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..6 {
            anchors_real.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau_c,
                confidence: 40.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        let map_real = OffsetMap::build(
            &anchors_real,
            25.0,
            3446.752,
            window_s,
            6.0,
            max_jump_s,
        )
        .expect("build The_Hour regression map");
        assert_eq!(
            map_real.segments.len(),
            1,
            "The_Hour S02E03 round-trip (+0.612/-4.391/+3.779) must collapse to 1 continuous plateau, got {:?}",
            map_real.segments
        );
        assert!((map_real.segments[0].donor_offset_s - plateau_a).abs() < 0.01);
        assert!(
            map_real.diagnostics.suppressed_jumps.is_empty(),
            "The_Hour S02E03 round-trip collapse must leave suppressed_jumps empty, got {:?}",
            map_real.diagnostics.suppressed_jumps
        );
    }

    /// Guard 2 (isolated terminal anchor at episode end) and positive regressions:
    /// - Discards a terminal segment supported by only 1 raw anchor when `|delta| > 1.0s`
    ///   (e.g. `-12.72s`) and extends the prior stable plateau to `master_duration_s`.
    /// - Preserves terminal cuts backed by `>= 2` coherent raw anchors (`|delta| > 1.0s`,
    ///   e.g. `-1.435s` and `+1.435s`).
    /// - Preserves small terminal adjustments (`|delta| <= 1.0s`) even with 1 raw anchor.
    /// - Preserves permanent plateau shifts (without return to the prior offset).
    #[test]
    fn discards_isolated_terminal_anchor_jump_and_preserves_valid_terminal_and_permanent_cuts() {
        let window_s = 45.0_f32;
        let step_s = 22.5_f32;
        let max_jump_s = 15.0_f32;
        let plateau = -2.50_f32;

        // 1. Isolated terminal anchor (`1` raw anchor at `-12.72s` delta, paired with a
        //    trailing outlier so the 5-wide edge median emits `-15.22s` as the last segment):
        //    both `[X, Y]` and `[Y, X]` orderings must discard the terminal jump and extend
        //    the prior plateau cleanly to `master_duration_s` (including under
        //    `allow_extended_scenes = true`).
        for (label, tail_pair, allow_ext) in [
            ("xy_default", [-15.22_f32, -52.40], false),
            ("yx_default", [-52.40_f32, -15.22], false),
            ("xy_extended", [-15.22_f32, -52.40], true),
        ] {
            let mut anchors = Vec::new();
            let mut t = 2800.0_f32;
            for _ in 0..10 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            for &off in &tail_pair {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: off,
                    confidence: 18.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            let total_s = t + window_s;
            let silent = vec![false; anchors.len()];
            let map = OffsetMap::build_with_options(
                &anchors,
                &silent,
                25.0,
                total_s,
                window_s,
                6.0,
                max_jump_s,
                allow_ext,
            )
            .expect("build isolated terminal jump map");
            assert_eq!(
                map.segments.len(),
                1,
                "[{label}] isolated 1-anchor terminal jump (-12.72s) must be discarded, got {:?}",
                map.segments
            );
            assert!((map.segments[0].donor_offset_s - plateau).abs() < 0.01);
            assert!((map.segments[0].master_end_s - total_s).abs() < 1e-3);
            assert!(
                map.diagnostics.suppressed_jumps.is_empty(),
                "[{label}] isolated terminal outlier must not inflate suppressed_jumps, got {:?}",
                map.diagnostics.suppressed_jumps
            );
        }

        // 2. Positive regression: real terminal cut (`-1.435s` and `+1.435s`) backed by
        //    `>= 2` coherent raw anchors MUST be preserved.
        for delta in [-1.435_f32, 1.435_f32] {
            let mut anchors = Vec::new();
            let mut t = 2800.0_f32;
            for _ in 0..10 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            for _ in 0..2 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau + delta,
                    confidence: 40.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            let total_s = t + window_s;
            let map = OffsetMap::build(&anchors, 25.0, total_s, window_s, 6.0, max_jump_s)
                .expect("build 2-anchor terminal cut map");
            assert_eq!(
                map.segments.len(),
                2,
                "terminal cut with 2 coherent raw anchors (delta={delta:+.3}s) must be preserved, got {:?}",
                map.segments
            );
            assert!((map.segments[0].donor_offset_s - plateau).abs() < 0.01);
            assert!((map.segments[1].donor_offset_s - (plateau + delta)).abs() < 0.01);
        }

        // 3. Positive regression: small terminal shift (`|delta| <= 1.0s`, e.g. `-0.75s`
        //    and `-1.0s`) even with 1 raw anchor MUST be preserved.
        for delta in [-0.75_f32, -1.0_f32] {
            let mut anchors = Vec::new();
            let mut t = 2800.0_f32;
            for _ in 0..10 {
                anchors.push(AnchorPoint {
                    master_time_s: t,
                    offset_s: plateau,
                    confidence: 45.0,
                    window_s,
                    peak_to_second_ratio: 0.0,
                });
                t += step_s;
            }
            anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau + delta,
                confidence: 30.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
            anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: plateau - 5.0,
                confidence: 20.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            let total_s = t + window_s;
            let map = OffsetMap::build(&anchors, 25.0, total_s, window_s, 6.0, max_jump_s)
                .expect("build small terminal jump map");
            assert_eq!(
                map.segments.len(),
                2,
                "small terminal jump (delta={delta:+.3}s <= 1.0s) must be preserved, got {:?}",
                map.segments
            );
            assert!((map.segments[1].donor_offset_s - (plateau + delta)).abs() < 0.01);
        }

        // 4. Positive regression: permanent plateau change (no return to prior offset)
        //    MUST be preserved intact.
        let mut perm_anchors = Vec::new();
        let mut t = 0.0_f32;
        for _ in 0..10 {
            perm_anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: -2.675,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        for _ in 0..10 {
            perm_anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: 1.100,
                confidence: 45.0,
                window_s,
                peak_to_second_ratio: 0.0,
            });
            t += step_s;
        }
        let perm_map =
            OffsetMap::build(&perm_anchors, 25.0, t + window_s, window_s, 6.0, max_jump_s)
                .expect("build permanent cut map");
        assert_eq!(
            perm_map.segments.len(),
            2,
            "permanent plateau change without return must be preserved, got {:?}",
            perm_map.segments
        );
        assert!((perm_map.segments[0].donor_offset_s - (-2.675)).abs() < 0.01);
        assert!((perm_map.segments[1].donor_offset_s - 1.100).abs() < 0.01);
    }

    fn make_modulated_broadband(len: usize, sr: u32, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let sr_f = sr as f32;
        (0..len)
            .map(|i| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (((state >> 32) as i32) as f32) / (i32::MAX as f32);
                let t = i as f32 / sr_f;
                // Modulate amplitude over 1.3 s so both waveform and 0.25 s envelope correlate.
                let env = 0.25 + 0.20 * (2.0 * std::f32::consts::PI * 0.77 * t).sin();
                u * env
            })
            .collect()
    }

    fn make_shifted_donor(master: &[f32], sr: u32, offset_s: f32) -> Vec<f32> {
        let off_samps = (f64::from(offset_s) * f64::from(sr)).round() as i64;
        let out_len = (master.len() as i64 + off_samps.max(0) + sr as i64).max(1) as usize;
        let mut donor = vec![0.0_f32; out_len];
        for (m_idx, &v) in master.iter().enumerate() {
            let d_idx = m_idx as i64 + off_samps;
            if d_idx >= 0 && (d_idx as usize) < donor.len() {
                donor[d_idx as usize] = v;
            }
        }
        donor
    }

    /// Post-refinement Guard (1):
    /// False 2-step island without master silences mirroring the real-world case
    /// (`-0.049 -> -0.105 [39.3s] -> -0.400 [7.0s] -> -0.045` at 25 fps, PCM coherent
    /// with `-0.047 s`) MUST collapse to 1 clean continuous segment, keeping parallel
    /// boundary vectors synchronized and `suppressed_jumps == 0`.
    /// Also verifies that a downstream real boundary outside the collapsed island
    /// preserves its `transition_zones` and `boundary_guards` alignment intact.
    #[test]
    fn post_refinement_collapses_false_two_step_island_without_master_silence() {
        let sr = 4_000u32;
        let total_s = 300.0_f32;
        let n = (total_s * sr as f32) as usize;
        let master = make_modulated_broadband(n, sr, 0x2500_0047);
        let donor = make_shifted_donor(&master, sr, -0.047);

        let b0 = 100.0_f32;
        let b1 = 139.3_f32; // seg #1 = 39.3 s
        let b2 = 146.3_f32; // seg #2 = 7.0 s (pair #1+#2 = 46.3 s)

        let make_guard = |t: f32| BoundaryAnchorGuard {
            prev_anchor_start_s: t - 20.0,
            prev_anchor_window_s: 30.0,
            next_anchor_start_s: t + 5.0,
            next_anchor_window_s: 30.0,
        };

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: b0,
                    donor_offset_s: -0.049,
                },
                Segment {
                    master_start_s: b0,
                    master_end_s: b1,
                    donor_offset_s: -0.105,
                },
                Segment {
                    master_start_s: b1,
                    master_end_s: b2,
                    donor_offset_s: -0.400,
                },
                Segment {
                    master_start_s: b2,
                    master_end_s: total_s,
                    donor_offset_s: -0.045,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 20,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: vec![make_guard(b0), make_guard(b1), make_guard(b2)],
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics {
                correlation_window_s: 30.0,
                transition_zones: vec![BoundaryTransitionZone::default(); 3],
                ..AnchorDiagnostics::default()
            },
        };

        let removed = map.suppress_post_refinement_unanchored_symmetric_islands(
            &master,
            &donor,
            sr,
            &[],
            25.0,
            30.0,
            6.0,
            1.0,
            &[],
            30.0,
        );

        assert_eq!(removed, 3, "expected 3 segments removed to collapse 4 -> 1");
        assert_eq!(
            map.segments.len(),
            1,
            "2-step false island without master silence must collapse to 1 segment, got {:?}",
            map.segments
        );
        assert_eq!(map.segments[0].master_start_s, 0.0);
        assert_eq!(map.segments[0].master_end_s, total_s);
        assert!(
            (map.segments[0].donor_offset_s - (-0.047)).abs() < 0.005,
            "merged offset expected near -0.047s, got {}",
            map.segments[0].donor_offset_s
        );
        assert!(map.boundary_guards.is_empty());
        assert!(map.diagnostics.transition_zones.is_empty());
        assert_eq!(map.suppressed_jumps, 0);

        // Verify downstream boundary alignment when a real 5th segment follows at t = 240 s.
        let b3 = 240.0_f32;
        let sentinel_guard = BoundaryAnchorGuard {
            prev_anchor_start_s: 220.0,
            prev_anchor_window_s: 30.0,
            next_anchor_start_s: 245.0,
            next_anchor_window_s: 30.0,
        };
        let sentinel_zone = BoundaryTransitionZone {
            last_a_s: Some(239.5),
            first_b_s: Some(240.5),
            dual_edge_seam_s: Some((239.5, 240.5)),
            seam_in_master_silence: true,
            seam_has_active_speech: false,
            seam_locked: true,
            independent_edges: false,
        };
        let mut map_with_tail = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: b0,
                    donor_offset_s: -0.049,
                },
                Segment {
                    master_start_s: b0,
                    master_end_s: b1,
                    donor_offset_s: -0.105,
                },
                Segment {
                    master_start_s: b1,
                    master_end_s: b2,
                    donor_offset_s: -0.400,
                },
                Segment {
                    master_start_s: b2,
                    master_end_s: b3,
                    donor_offset_s: -0.045,
                },
                Segment {
                    master_start_s: b3,
                    master_end_s: total_s,
                    donor_offset_s: -1.500,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 20,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: vec![make_guard(b0), make_guard(b1), make_guard(b2), sentinel_guard],
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics {
                correlation_window_s: 30.0,
                transition_zones: vec![
                    BoundaryTransitionZone::default(),
                    BoundaryTransitionZone::default(),
                    BoundaryTransitionZone::default(),
                    sentinel_zone,
                ],
                ..AnchorDiagnostics::default()
            },
        };
        let _ = map_with_tail.suppress_post_refinement_unanchored_symmetric_islands(
            &master,
            &donor,
            sr,
            &[],
            25.0,
            30.0,
            6.0,
            1.0,
            &[],
            30.0,
        );
        assert_eq!(map_with_tail.segments.len(), 2);
        assert_eq!(map_with_tail.boundary_guards.len(), 1);
        assert_eq!(map_with_tail.diagnostics.transition_zones.len(), 1);
        assert_eq!(
            map_with_tail.boundary_guards[0].next_anchor_start_s,
            sentinel_guard.next_anchor_start_s
        );
        assert_eq!(map_with_tail.diagnostics.transition_zones[0], sentinel_zone);
    }

    /// Post-refinement Guard (2):
    /// Real short scene anchored in big master silences (`29.9 s`, `+0.516 s / -0.570 s`
    /// and exact return `+0.516 s / -0.516 s`, anchored in `3.08 s` and `1.68 s` silences)
    /// MUST be preserved intact even when PCM does NOT confirm the shifted offset.
    #[test]
    fn post_refinement_preserves_short_scene_anchored_in_master_silences() {
        let sr = 4_000u32;
        let total_s = 260.0_f32;
        let n = (total_s * sr as f32) as usize;
        let master = make_modulated_broadband(n, sr, 0x511E_0C01);
        // Deliberately align donor at 0.0 s everywhere so the middle segment FAILS PCM!
        let donor = make_shifted_donor(&master, sr, 0.0);

        let b0 = 100.0_f32;
        let b1 = 129.9_f32; // 29.9 s scene
        let silences = vec![
            crate::audio::vad::SilenceInterval {
                start_s: b0 - 1.54,
                end_s: b0 + 1.54, // 3.08 s
            },
            crate::audio::vad::SilenceInterval {
                start_s: b1 - 0.84,
                end_s: b1 + 0.84, // 1.68 s
            },
        ];

        for (label, off_c) in [("return_54ms", -0.054_f32), ("exact_return_0ms", 0.0_f32)] {
            let mut map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: b0,
                        donor_offset_s: 0.0,
                    },
                    Segment {
                        master_start_s: b0,
                        master_end_s: b1,
                        donor_offset_s: 0.516,
                    },
                    Segment {
                        master_start_s: b1,
                        master_end_s: total_s,
                        donor_offset_s: off_c,
                    },
                ],
                master_duration_s: total_s,
                anchor_count: 18,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: total_s,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: AnchorDiagnostics {
                    correlation_window_s: 30.0,
                    transition_zones: vec![BoundaryTransitionZone::default(); 2],
                    ..AnchorDiagnostics::default()
                },
            };

            let removed = map.suppress_post_refinement_unanchored_symmetric_islands(
                &master,
                &donor,
                sr,
                &[],
                25.0,
                30.0,
                6.0,
                1.0,
                &silences,
                30.0,
            );
            assert_eq!(
                removed, 0,
                "[{label}] silence-anchored 29.9s scene must never be suppressed"
            );
            assert_eq!(map.segments.len(), 3, "[{label}] expected 3 segments");
            assert_eq!(map.diagnostics.transition_zones.len(), 2);
            assert!((map.segments[1].donor_offset_s - 0.516).abs() < 1e-4);
        }
    }

    /// Post-refinement Guard (3):
    /// Real short scene WITHOUT master silence whose PCM genuinely matches the shifted
    /// offset (`+0.450 s`, beating the outer plateau `0.0 s` on PCM) MUST be preserved intact.
    #[test]
    fn post_refinement_preserves_unanchored_short_scene_confirmed_by_pcm() {
        let sr = 4_000u32;
        let total_s = 240.0_f32;
        let b0 = 100.0_f32;
        let b1 = 125.0_f32; // 25.0 s real shifted scene
        let shift_s = 0.450_f32;
        let n = (total_s * sr as f32) as usize;
        let s0 = (b0 * sr as f32) as usize;
        let s1 = (b1 * sr as f32) as usize;
        let shift_samps = (shift_s * sr as f32).round() as usize;

        let master = make_modulated_broadband(n, sr, 0x2EAC_5CE4);
        let mut donor = vec![0.0_f32; n + shift_samps + sr as usize];
        // Outer plateaus match at offset = 0.0 s.
        donor[..s0].copy_from_slice(&master[..s0]);
        donor[s1..n].copy_from_slice(&master[s1..n]);
        // Middle scene genuinely matches at offset = +0.450 s.
        donor[s0 + shift_samps..s1 + shift_samps].copy_from_slice(&master[s0..s1]);

        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: b0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: b0,
                    master_end_s: b1,
                    donor_offset_s: shift_s,
                },
                Segment {
                    master_start_s: b1,
                    master_end_s: total_s,
                    donor_offset_s: 0.0,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 16,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics {
                correlation_window_s: 30.0,
                transition_zones: vec![BoundaryTransitionZone::default(); 2],
                ..AnchorDiagnostics::default()
            },
        };

        let removed = map.suppress_post_refinement_unanchored_symmetric_islands(
            &master,
            &donor,
            sr,
            &[],
            25.0,
            30.0,
            6.0,
            1.0,
            &[],
            30.0,
        );
        assert_eq!(
            removed, 0,
            "PCM-confirmed real scene without master silence must be preserved"
        );
        assert_eq!(map.segments.len(), 3);
        assert_eq!(map.diagnostics.transition_zones.len(), 2);
        assert!((map.segments[1].donor_offset_s - shift_s).abs() < 1e-4);
    }

    /// Post-refinement Guard (4 — Case B):
    /// False 7 s micro-island between two real plateaus separated by 180 ms
    /// (`-0.250 -> -0.600 [7s] -> -0.070`, `0.050 < 0.180 <= 0.250`): MUST absorb
    /// only the 7 s island into the better-matching neighbor (yielding 2 segments and
    /// preserving the real 180 ms cut, never collapsing everything into 1 segment).
    #[test]
    fn post_refinement_absorbs_false_7s_micro_island_preserving_180ms_cut() {
        let sr = 4_000u32;
        let total_s = 240.0_f32;
        let b0 = 100.0_f32;
        let b1 = 107.0_f32; // 7.0 s micro-island
        let off_a = -0.250_f32;
        let off_b = -0.600_f32;
        let off_c = -0.070_f32; // delta(A->C) = +0.180 s
        let n = (total_s * sr as f32) as usize;
        let s0 = (b0 * sr as f32) as usize;
        let s1 = (b1 * sr as f32) as usize;

        let master = make_modulated_broadband(n, sr, 0x0180_B1AD);

        // Subcase A: true audio over [b0..b1] matches seg A (-0.250 s) -> absorb into A.
        // Subcase C: true audio over [b0..b1] matches seg C (-0.070 s) -> absorb into C.
        for (label, true_split_samp, expected_cut_s) in [
            ("matches_prev_a", s1, b1),
            ("matches_next_c", s0, b0),
        ] {
            let mut donor = vec![0.0_f32; n + sr as usize];
            let off_a_samps = (f64::from(off_a) * f64::from(sr)).round() as i64;
            let off_c_samps = (f64::from(off_c) * f64::from(sr)).round() as i64;
            for (m_idx, &v) in master.iter().enumerate() {
                let d_idx = if m_idx < true_split_samp {
                    m_idx as i64 + off_a_samps
                } else {
                    m_idx as i64 + off_c_samps
                };
                if d_idx >= 0 && (d_idx as usize) < donor.len() {
                    donor[d_idx as usize] = v;
                }
            }

            let g0 = BoundaryAnchorGuard {
                prev_anchor_start_s: 70.0,
                prev_anchor_window_s: 30.0,
                next_anchor_start_s: 100.0,
                next_anchor_window_s: 30.0,
            };
            let g1 = BoundaryAnchorGuard {
                prev_anchor_start_s: 100.0,
                prev_anchor_window_s: 30.0,
                next_anchor_start_s: 115.0,
                next_anchor_window_s: 30.0,
            };
            let mut stale_zone = BoundaryTransitionZone::default();
            stale_zone.seam_locked = true;
            stale_zone.dual_edge_seam_s = Some((100.0, 100.35));

            let mut map = OffsetMap {
                segments: vec![
                    Segment {
                        master_start_s: 0.0,
                        master_end_s: b0,
                        donor_offset_s: off_a,
                    },
                    Segment {
                        master_start_s: b0,
                        master_end_s: b1,
                        donor_offset_s: off_b,
                    },
                    Segment {
                        master_start_s: b1,
                        master_end_s: total_s,
                        donor_offset_s: off_c,
                    },
                ],
                master_duration_s: total_s,
                anchor_count: 16,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: total_s,
                boundary_guards: vec![g0, g1],
                donor_intro_end_master_s: None,
                diagnostics: AnchorDiagnostics {
                    correlation_window_s: 30.0,
                    transition_zones: vec![stale_zone, stale_zone],
                    ..AnchorDiagnostics::default()
                },
            };

            let removed = map.suppress_post_refinement_unanchored_symmetric_islands(
                &master,
                &donor,
                sr,
                &[],
                25.0,
                30.0,
                6.0,
                1.0,
                &[],
                30.0,
            );
            assert_eq!(removed, 1, "[{label}] expected only the 7s micro-island removed");
            assert_eq!(
                map.segments.len(),
                2,
                "[{label}] must preserve 2 segments for the real 180ms cut, got {:?}",
                map.segments
            );
            assert!((map.segments[0].donor_offset_s - off_a).abs() < 1e-4);
            assert!((map.segments[1].donor_offset_s - off_c).abs() < 1e-4);
            assert!(
                (map.segments[0].master_end_s - expected_cut_s).abs() < 1e-3,
                "[{label}] expected boundary at {expected_cut_s}s, got {}",
                map.segments[0].master_end_s
            );
            assert!((map.segments[1].master_start_s - expected_cut_s).abs() < 1e-3);
            assert_eq!(map.boundary_guards.len(), 1);
            assert_eq!(map.boundary_guards[0].prev_anchor_start_s, g0.prev_anchor_start_s);
            assert_eq!(map.boundary_guards[0].next_anchor_start_s, g1.next_anchor_start_s);
            assert_eq!(map.diagnostics.transition_zones.len(), 1);
            assert!(!map.diagnostics.transition_zones[0].seam_locked);
            assert_eq!(map.diagnostics.transition_zones[0].dual_edge_seam_s, None);
            assert_eq!(map.suppressed_jumps, 0);
        }
    }

    /// Post-refinement Guard (5):
    /// Periodicity/phase false positive where `med_abs_r` beats the reference by `>= +0.08`
    /// (`passes_fast_pcm() == true`), yet the amplitude envelope degrades sharply
    /// (`d_env < -POST_REFINE_PCM_WAVE_MAX_ENV_DROP`): MUST NOT confirm the island and
    /// MUST NOT block either Case A full collapse or Case B micro-island absorption.
    #[test]
    fn post_refinement_rejects_wave_false_positive_when_envelope_drops() {
        let sr = 4_000u32;
        let total_s = 240.0_f32;
        let b0 = 100.0_f32;
        let b1 = 112.0_f32; // 12.0 s (< 15 s so eligible for both Case A and Case B)
        let n = (total_s * sr as f32) as usize;
        let s0 = (b0 * sr as f32) as usize;
        let s1 = (b1 * sr as f32) as usize;

        // Shifted false island offset: -0.40 s.
        // Construct 0.40 s blocks where master[k] = env[k] * w[k] and
        // donor[k] = env[k] * w[k + 1] (with independent broadband waveforms w[k]
        // and alternating macro amplitude envelope env[k]):
        // - At ref offset 0.0 s: envelopes match identically (env_r ~ 1.0) while
        //   waveforms w[k] vs w[k + 1] are uncorrelated (low med_abs_r).
        // - At false offset -0.40 s: donor reads block k - 1, whose waveform w[k]
        //   matches master's w[k] (high med_abs_r, passes_fast_pcm(), d_med >= +0.08),
        //   while its envelope env[k - 1] anti-correlates with env[k] (d_env << -0.05).
        let false_off_s = -0.40_f32;
        let block_samps = (0.40_f32 * sr as f32).round() as usize;
        let mut master = make_modulated_broadband(n, sr, 0xFA15_E001);
        let wave_pool = make_modulated_broadband(n + 2 * block_samps, sr, 0x1111_2222);

        let mut donor_case_a = master.clone();
        let island_len = s1 - s0;
        let n_blocks = island_len / block_samps;
        for blk in 0..n_blocks {
            let env = if blk % 2 == 0 { 1.0_f32 } else { 0.15_f32 };
            let m_off = s0 + blk * block_samps;
            let w_k_off = blk * block_samps;
            let w_k1_off = (blk + 1) * block_samps;
            for j in 0..block_samps {
                master[m_off + j] = env * wave_pool[w_k_off + j];
                donor_case_a[m_off + j] = env * wave_pool[w_k1_off + j];
            }
        }

        // First verify directly that eval_pcm_confirms_segment_over_ref sees the exact
        // false-positive regime (passes_fast_pcm && d_med >= +0.08 && d_env < -0.05)
        // and rejects confirmation.
        let island_seg = Segment {
            master_start_s: b0,
            master_end_s: b1,
            donor_offset_s: false_off_s,
        };
        let diag = eval_pcm_confirms_segment_over_ref(
            &master,
            &donor_case_a,
            sr,
            island_seg,
            0.0,
            1.0,
        );
        let d_med = diag.audit_seg.med_abs_r - diag.audit_ref.med_abs_r;
        let d_env = diag.audit_seg.env_r - diag.audit_ref.env_r;
        assert!(
            diag.audit_seg.passes_fast_pcm(),
            "expected test signal to pass fast PCM: {}",
            diag.summary()
        );
        assert!(
            d_med >= POST_REFINE_PCM_WAVE_MARGIN,
            "expected d_med >= +{:.2}, got {:+.3} ({})",
            POST_REFINE_PCM_WAVE_MARGIN,
            d_med,
            diag.summary()
        );
        assert!(
            d_env < -f64::from(POST_REFINE_PCM_WAVE_MAX_ENV_DROP),
            "expected d_env < -{:.2}, got {:+.3} ({})",
            POST_REFINE_PCM_WAVE_MAX_ENV_DROP,
            d_env,
            diag.summary()
        );
        assert!(
            !diag.wave_wins && !diag.env_wins && !diag.confirmed,
            "wave false positive with envelope drop must not confirm segment: {}",
            diag.summary()
        );

        // Case A: full collapse (3 -> 1) must NOT be blocked by the wave false positive.
        let mut map_a = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: b0,
                    donor_offset_s: 0.0,
                },
                island_seg,
                Segment {
                    master_start_s: b1,
                    master_end_s: total_s,
                    donor_offset_s: 0.0,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 16,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics {
                correlation_window_s: 30.0,
                transition_zones: vec![BoundaryTransitionZone::default(); 2],
                ..AnchorDiagnostics::default()
            },
        };
        let removed_a = map_a.suppress_post_refinement_unanchored_symmetric_islands(
            &master,
            &donor_case_a,
            sr,
            &[],
            25.0,
            30.0,
            6.0,
            1.0,
            &[],
            30.0,
        );
        assert_eq!(
            removed_a, 2,
            "Case A full collapse must not be blocked by wave false positive"
        );
        assert_eq!(map_a.segments.len(), 1);
        assert!(map_a.segments[0].donor_offset_s.abs() < 1e-4);

        // Case B: micro-island absorption (3 -> 2) between flanking plateaus differing by 180 ms
        // (`-0.180 -> -0.401 [12s] -> 0.0`) must NOT be blocked either.
        let off_a_b = -0.180_f32;
        let off_c_b = 0.0_f32;
        let mut donor_case_b = donor_case_a.clone();
        // Shift pre-island donor region to match off_a_b so the flanking plateau is real.
        let shift_a = (f64::from(off_a_b) * f64::from(sr)).round() as i64;
        for m_idx in 0..s0 {
            let d_idx = m_idx as i64 + shift_a;
            if d_idx >= 0 && (d_idx as usize) < s0 {
                donor_case_b[d_idx as usize] = master[m_idx];
            }
        }
        let mut map_b = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: b0,
                    donor_offset_s: off_a_b,
                },
                island_seg,
                Segment {
                    master_start_s: b1,
                    master_end_s: total_s,
                    donor_offset_s: off_c_b,
                },
            ],
            master_duration_s: total_s,
            anchor_count: 16,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: total_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics {
                correlation_window_s: 30.0,
                transition_zones: vec![BoundaryTransitionZone::default(); 2],
                ..AnchorDiagnostics::default()
            },
        };
        let removed_b = map_b.suppress_post_refinement_unanchored_symmetric_islands(
            &master,
            &donor_case_b,
            sr,
            &[],
            25.0,
            30.0,
            6.0,
            1.0,
            &[],
            30.0,
        );
        assert_eq!(
            removed_b, 1,
            "Case B micro-island absorption must not be blocked by wave false positive"
        );
        assert_eq!(map_b.segments.len(), 2);
        assert!((map_b.segments[0].donor_offset_s - off_a_b).abs() < 1e-4);
        assert!((map_b.segments[1].donor_offset_s - off_c_b).abs() < 1e-4);
    }

    #[test]
    fn s16le_direct_i16_matches_upfront_f32_across_pipeline() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        const PREV_SCALE: f32 = 1.0 / 32_768.0;
        let sr = 4_000u32;
        let s = sr as usize;
        let total_s = 120usize;
        let n_master = total_s * s;
        let cut_s = 60usize;
        let cut_samp = cut_s * s;
        let jump_s = 4usize;
        let jump_samp = jump_s * s;

        let mut rng = StdRng::seed_from_u64(0x516E_F320);
        let mut master_pcm = vec![0_i16; n_master];
        for (i, slot) in master_pcm.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            // Insert two genuine silence valleys (15..16.5 s and 59.5..60.5 s) so VAD
            // detects non-trivial silence intervals and transition refinement sees them.
            if (15.0..16.5).contains(&t) || (59.5..60.5).contains(&t) {
                *slot = rng.gen_range(-8..=8);
            } else {
                let mod_env = 0.35 + 0.65 * (std::f32::consts::TAU * 2.3 * t).sin().abs();
                let v = rng.gen_range(-0.65_f32..0.65) * mod_env;
                *slot = (v * 32_768.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            }
        }

        // Donor has a +4 s extra insertion right at master t = 60 s.
        let mut donor_pcm = vec![0_i16; n_master + jump_samp];
        donor_pcm[..cut_samp].copy_from_slice(&master_pcm[..cut_samp]);
        for slot in &mut donor_pcm[cut_samp..cut_samp + jump_samp] {
            *slot = rng.gen_range(-8_000..=8_000);
        }
        donor_pcm[cut_samp + jump_samp..].copy_from_slice(&master_pcm[cut_samp..]);

        // Serialize to raw little-endian s16le byte streams and decode via `decode_s16le_stream`.
        let master_bytes: Vec<u8> = master_pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let donor_bytes: Vec<u8> = donor_pcm.iter().flat_map(|v| v.to_le_bytes()).collect();

        let master_i16 =
            crate::ffmpeg::decode_s16le_stream(master_bytes.as_slice(), n_master).unwrap();
        let donor_i16 =
            crate::ffmpeg::decode_s16le_stream(donor_bytes.as_slice(), donor_pcm.len()).unwrap();
        assert_eq!(master_i16, master_pcm);
        assert_eq!(donor_i16, donor_pcm);

        // Upfront f32 reference using the exact previous scaling formula.
        let master_f32: Vec<f32> = master_i16.iter().map(|&v| v as f32 * PREV_SCALE).collect();
        let donor_f32: Vec<f32> = donor_i16.iter().map(|&v| v as f32 * PREV_SCALE).collect();

        // 1. PhatEngine direct parity on a 10 s window.
        let win_len = 10 * s;
        let search_len = 16 * s;
        let phat = PhatEngine::new(win_len, search_len, sr);
        let mut ws_i16 = phat.make_workspace();
        let mut ws_f32 = phat.make_workspace();
        let phat_i16 = phat.locate(&master_i16[20 * s..20 * s + win_len], &donor_i16[17 * s..17 * s + search_len], &mut ws_i16);
        let phat_f32 = phat.locate(&master_f32[20 * s..20 * s + win_len], &donor_f32[17 * s..17 * s + search_len], &mut ws_f32);
        assert_eq!(phat_i16.donor_offset_in_slice, phat_f32.donor_offset_in_slice);
        assert_eq!(phat_i16.donor_offset_exact.to_bits(), phat_f32.donor_offset_exact.to_bits());
        assert_eq!(phat_i16.confidence.to_bits(), phat_f32.confidence.to_bits());
        assert_eq!(
            phat_i16.peak_to_second_ratio.to_bits(),
            phat_f32.peak_to_second_ratio.to_bits()
        );

        // 2. `correlate_sliding_with_options` parity (anchors + silent_flags).
        let (anchors_i16, sil_flags_i16) = crate::correlation::correlate_sliding_with_options(
            &master_i16,
            &donor_i16,
            sr,
            16.0,
            8.0,
            15.0,
            false,
            &|_| {},
        );
        let (anchors_f32, sil_flags_f32) = crate::correlation::correlate_sliding_with_options(
            &master_f32,
            &donor_f32,
            sr,
            16.0,
            8.0,
            15.0,
            false,
            &|_| {},
        );
        assert_eq!(sil_flags_i16, sil_flags_f32);
        assert_eq!(anchors_i16.len(), anchors_f32.len());
        assert!(!anchors_i16.is_empty());
        for (idx, (a, b)) in anchors_i16.iter().zip(anchors_f32.iter()).enumerate() {
            assert_eq!(a.master_time_s.to_bits(), b.master_time_s.to_bits(), "anchor[{idx}] time");
            assert_eq!(a.offset_s.to_bits(), b.offset_s.to_bits(), "anchor[{idx}] offset");
            assert_eq!(a.confidence.to_bits(), b.confidence.to_bits(), "anchor[{idx}] conf");
            assert_eq!(a.window_s.to_bits(), b.window_s.to_bits(), "anchor[{idx}] window");
        }

        // 3. `detect_silence_mono` parity.
        let sil_i16 = crate::audio::vad::detect_silence_mono(&master_i16, sr, -45.0, 0.20);
        let sil_f32 = crate::audio::vad::detect_silence_mono(&master_f32, sr, -45.0, 0.20);
        assert_eq!(sil_i16.len(), sil_f32.len());
        assert!(sil_i16.len() >= 2, "expected both injected silence valleys to be detected");
        for (idx, (a, b)) in sil_i16.iter().zip(sil_f32.iter()).enumerate() {
            assert_eq!(a.start_s.to_bits(), b.start_s.to_bits(), "silence[{idx}] start");
            assert_eq!(a.end_s.to_bits(), b.end_s.to_bits(), "silence[{idx}] end");
        }

        // 4. `audit_segment_pcm` parity (both unscaled 1.0 and scaled ratio).
        for ratio in [1.0_f64, 25.0 / (24_000.0 / 1001.0)] {
            for seg in [
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 55.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 65.0,
                    master_end_s: 115.0,
                    donor_offset_s: jump_s as f32,
                },
            ] {
                let a = audit_segment_pcm(&master_i16, &donor_i16, sr, seg, ratio);
                let b = audit_segment_pcm(&master_f32, &donor_f32, sr, seg, ratio);
                assert_eq!(a.valid_blocks, b.valid_blocks);
                assert_eq!(a.active_blocks, b.active_blocks);
                assert_eq!(a.med_abs_r.to_bits(), b.med_abs_r.to_bits());
                assert_eq!(a.p75_abs_r.to_bits(), b.p75_abs_r.to_bits());
                assert_eq!(a.frac_hi.to_bits(), b.frac_hi.to_bits());
                assert_eq!(a.env_r.to_bits(), b.env_r.to_bits());
            }
        }

        // 5. End-to-end `OffsetMap::build_with_options` + `refine_transitions_with_options` parity.
        let mut map_i16 = OffsetMap::build_with_options(
            &anchors_i16,
            &sil_flags_i16,
            24.0,
            total_s as f32,
            16.0,
            6.0,
            10.0,
            false,
        )
        .expect("build map_i16");
        let mut map_f32 = OffsetMap::build_with_options(
            &anchors_f32,
            &sil_flags_f32,
            24.0,
            total_s as f32,
            16.0,
            6.0,
            10.0,
            false,
        )
        .expect("build map_f32");
        map_i16.refine_transitions_with_options(
            &master_i16,
            &donor_i16,
            sr,
            4.0,
            1.0,
            -45.0,
            -25.0,
            &sil_i16,
            false,
        );
        map_f32.refine_transitions_with_options(
            &master_f32,
            &donor_f32,
            sr,
            4.0,
            1.0,
            -45.0,
            -25.0,
            &sil_f32,
            false,
        );
        assert_eq!(map_i16.segments.len(), 2);
        assert_eq!(map_i16.segments.len(), map_f32.segments.len());
        for (idx, (a, b)) in map_i16.segments.iter().zip(map_f32.segments.iter()).enumerate() {
            assert_eq!(a.master_start_s.to_bits(), b.master_start_s.to_bits(), "seg[{idx}] start");
            assert_eq!(a.master_end_s.to_bits(), b.master_end_s.to_bits(), "seg[{idx}] end");
            assert_eq!(a.donor_offset_s.to_bits(), b.donor_offset_s.to_bits(), "seg[{idx}] offset");
        }
    }

    #[test]
    fn dual_edge_seam_lock_positive_tolerates_one_frame_jitter_before_act_break() {
        // Synthetic act-break (+1.50s positive jump) at master t = 20.0s where
        // the last 1.3s of Scene A before the break ([18.7s .. 20.0s]) has a
        // +42ms (1-frame @ 23.976fps) micro-shift between Master and Donor A —
        // mirroring The Expanse S02E03 B3 (14:33).
        let sr = 16_000u32;
        let sr_f = sr as f32;
        let dur_m = 32.0_f32;
        let dur_d = 35.0_f32;
        let n_m = (dur_m * sr_f) as usize;
        let n_d = (dur_d * sr_f) as usize;

        // Deterministic pulsed-envelope broadband signal so both waveform and
        // 10ms RMS envelope carry strong timing structure.
        let synth = |t_s: f32, seed_offset: u64| -> f32 {
            let idx = (t_s.max(0.0) * sr_f) as u64;
            let mut x = idx.wrapping_add(seed_offset).wrapping_mul(0x9e3779b97f4a7c15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58476d1ce4e5b9);
            x ^= x >> 27;
            let noise = ((x >> 33) as f32 / (u32::MAX as f32 * 0.5)) - 1.0;
            let env = 0.12
                + 0.35 * (0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.7 * t_s).sin()).powi(3)
                + 0.20 * (0.5 + 0.5 * (2.0 * std::f32::consts::PI * 6.3 * t_s + 0.9).sin()).powi(2);
            noise * env
        };

        let cut_m = 20.0_f32;
        let delta = 1.50_f32;
        let mut donor = vec![0.0_f32; n_d];
        for (i, s) in donor.iter_mut().enumerate() {
            let td = i as f32 / sr_f;
            if td < cut_m {
                *s = synth(td, 100);
            } else if td < cut_m + delta {
                // Extra 1.50s commercial-break content present only in Donor.
                *s = synth(td, 9_999) * 0.25;
            } else {
                *s = synth(td - delta, 500);
            }
        }

        let mut master = vec![0.0_f32; n_m];
        for (i, s) in master.iter_mut().enumerate() {
            let tm = i as f32 / sr_f;
            if tm < cut_m - 1.30 {
                *s = synth(tm, 100);
            } else if tm < cut_m {
                // 1-frame (+42ms) micro-shift right before the commercial break!
                *s = synth(tm + 0.042, 100);
            } else {
                *s = synth(tm, 500);
            }
        }

        let res = dual_edge_seam_lock_positive(
            &master,
            &donor,
            sr,
            17.5,
            22.5,
            0.0,
            delta,
            1.0,
            -55.0,
            -45.0,
            -25.0,
            &[],
        )
        .expect("dual_edge_seam_lock_positive must lock despite 1-frame pre-cut jitter");

        assert!(
            (res.t_in_s - cut_m).abs() <= 0.15,
            "expected t_in_s near {cut_m:.2}s despite +42ms pre-break jitter, got {:.3}s (score={:.3})",
            res.t_in_s,
            res.score
        );
    }

    #[test]
    fn p2s_filter_blocks_cross_language_noise_while_preserving_periodic_legacy_and_short_real_scenes() {
        let mk = |t: f32, off: f32, conf: f32, p2s: f32| AnchorPoint {
            master_time_s: t,
            offset_s: off,
            confidence: conf,
            window_s: 45.0,
            peak_to_second_ratio: p2s,
        };

        // 1. Quality gate unit checks:
        //    - Pure cross-language noise (conf=7.5, p2s=1.08) -> rejected
        assert!(!anchor_passes_quality(mk(100.0, -45.0, 7.5, 1.08), 6.0));
        //    - Genuine match (conf=7.5, p2s=1.35) -> accepted
        assert!(anchor_passes_quality(mk(100.0, -10.1, 7.5, 1.35), 6.0));
        //    - Periodic music high-conf exception (conf=13.5, p2s=1.15) -> accepted
        assert!(anchor_passes_quality(mk(100.0, -10.1, 13.5, 1.15), 6.0));
        //    - Legacy/synthetic p2s==0.0 -> accepted
        assert!(anchor_passes_quality(mk(100.0, -10.1, 7.0, 0.0), 6.0));
        //    - Clean zero-sidelobe match (p2s == +inf) -> accepted
        assert!(anchor_passes_quality(mk(100.0, -10.1, 20.0, f32::INFINITY), 6.0));

        // 2. End-to-end map with heavy cross-language noise bursts + one real -6.7s cut:
        //    Noise anchors have conf 6.5..8.8 but p2s 1.02..1.18 -> must be filtered BEFORE
        //    median smoothing so they never fabricate ghost medians or false segments.
        let mut anchors = Vec::new();
        let noise_offs = [-52.3_f32, -25.1, 39.2, -18.4, 12.6, -47.2, 22.1, -11.3];
        for i in 0..40 {
            let t = i as f32 * 22.5;
            let in_plateau_1 = i < 20;
            let is_noise = matches!(i, 5..=9 | 14..=16 | 24..=28 | 33..=35);
            if is_noise {
                anchors.push(mk(t, noise_offs[i % noise_offs.len()], 7.6, 1.07));
            } else {
                let off = if in_plateau_1 { -10.12 } else { -16.82 };
                anchors.push(mk(t, off, 14.0, 3.2));
            }
        }
        let map = OffsetMap::build(&anchors, 24.0, 950.0, 45.0, 6.0, 10.0)
            .expect("build must succeed on p2s-filtered anchors");
        assert_eq!(
            map.segments.len(),
            2,
            "noise bursts must not shatter the two real plateaus: {:?}",
            map.segments
        );
        assert!((map.segments[0].donor_offset_s - (-10.12)).abs() < 0.05);
        assert!((map.segments[1].donor_offset_s - (-16.82)).abs() < 0.05);

        // 3. Clean short real scene (e.g. 2 strong anchors in a 60s opening at a different offset)
        //    and 2-frame (83 ms) clean same-language edit MUST be preserved.
        let clean_short_scene = vec![
            mk(0.0, -30.0, 28.0, 8.0),
            mk(25.0, -30.0, 26.0, 7.5),
            mk(60.0, 0.0, 35.0, 12.0),
            mk(85.0, 0.0, 35.0, 12.0),
            mk(110.0, 0.0, 35.0, 12.0),
            mk(135.0, 0.0, 35.0, 12.0),
            mk(160.0, 0.083, 35.0, 12.0),
            mk(185.0, 0.083, 35.0, 12.0),
            mk(210.0, 0.083, 35.0, 12.0),
            mk(235.0, 0.083, 35.0, 12.0),
        ];
        let clean_map = OffsetMap::build(&clean_short_scene, 24.0, 300.0, 25.0, 6.0, 40.0)
            .expect("clean short-scene map must build");
        assert_eq!(
            clean_map.segments.len(),
            3,
            "2-anchor strong opening scene and 2-frame (83ms) clean edit must both survive: {:?}",
            clean_map.segments
        );
        assert!((clean_map.segments[0].donor_offset_s - (-30.0)).abs() < 0.02);
        assert!((clean_map.segments[1].donor_offset_s - 0.0).abs() < 0.02);
        assert!((clean_map.segments[2].donor_offset_s - 0.083).abs() < 0.02);
    }

    #[test]
    fn ghost_medians_and_long_zigzag_deadlock_collapsed_while_preserving_real_cut_and_short_scene() {
        let mk = |t: f32, off: f32, conf: f32, p2s: f32| AnchorPoint {
            master_time_s: t,
            offset_s: off,
            confidence: conf,
            window_s: 45.0,
            peak_to_second_ratio: p2s,
        };

        // Case 1: Long 6-segment zigzag (0-1 raw anchor per sub-segment, including a 1-anchor
        // brief return to plateau A that used to deadlock Defense 2 via `raw < 2` + `!irreducible`).
        let mut anchors = Vec::new();
        let plateau = -16.90_f32;
        for i in 0..6 {
            anchors.push(mk(i as f32 * 22.5, plateau, 14.0, 2.5));
        }
        // Noisy zigzag excursion where every sub-step has <= 1 raw agreeing anchor,
        // even if p2s barely cleared 1.25.
        let zigzag = [-24.5_f32, -18.4, -16.91, -18.4, -11.7, -22.8, -11.4];
        for (k, &off) in zigzag.iter().enumerate() {
            anchors.push(mk((6 + k) as f32 * 22.5, off, 8.0, 1.30));
        }
        for i in 0..6 {
            anchors.push(mk((13 + i) as f32 * 22.5, plateau, 14.0, 2.5));
        }
        let map = OffsetMap::build(&anchors, 24.0, 600.0, 45.0, 6.0, 10.0)
            .expect("zigzag map must build");
        assert_eq!(
            map.segments.len(),
            1,
            "spurious 1-anchor zigzag returning to same plateau must collapse to 1 segment: {:?}",
            map.segments
        );
        assert!((map.segments[0].donor_offset_s - plateau).abs() < 0.05);

        // Case 2: Defense 2 directly on a 6-segment weak excursion (`m = 6 > old max 4`)
        // spanning > 180s with 1-anchor intermediate touch of plateau A.
        let mut kept_d2 = Vec::new();
        for i in 0..3 {
            kept_d2.push(mk(i as f32 * 45.0, -16.9, 15.0, 3.0));
        }
        for (k, &off) in [-24.0_f32, -18.4, -16.9, -18.4, -11.7, -23.1].iter().enumerate() {
            kept_d2.push(mk((3 + k) as f32 * 45.0, off, 8.0, 1.3));
        }
        for i in 0..3 {
            kept_d2.push(mk((9 + i) as f32 * 45.0, -16.9, 15.0, 3.0));
        }
        let mut segs = vec![
            Segment { master_start_s: 0.0, master_end_s: 135.0, donor_offset_s: -16.9 },
            Segment { master_start_s: 135.0, master_end_s: 180.0, donor_offset_s: -24.0 },
            Segment { master_start_s: 180.0, master_end_s: 225.0, donor_offset_s: -18.4 },
            Segment { master_start_s: 225.0, master_end_s: 270.0, donor_offset_s: -16.9 },
            Segment { master_start_s: 270.0, master_end_s: 315.0, donor_offset_s: -18.4 },
            Segment { master_start_s: 315.0, master_end_s: 360.0, donor_offset_s: -11.7 },
            Segment { master_start_s: 360.0, master_end_s: 405.0, donor_offset_s: -23.1 },
            Segment { master_start_s: 405.0, master_end_s: 540.0, donor_offset_s: -16.9 },
        ];
        let mut ranges = vec![
            (0, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 12),
        ];
        let collapsed = filter_spurious_symmetric_islands(
            &mut segs, &mut ranges, &kept_d2, &[], 0.05, 45.0, 10.0,
        );
        assert!(collapsed > 0);
        assert_eq!(
            segs.len(),
            1,
            "6-segment 1-anchor zigzag (>180s) with intermediate plateau touch must collapse: {segs:?}"
        );
    }

    #[test]
    fn master_silence_shield_ignores_short_incidental_pause_for_unanchored_blip() {
        let sr = 4_000u32;
        let dur_s = 120usize;
        let n = dur_s * sr as usize;
        // Continuous matching signal at offset = 0.0s across the whole 120s clip.
        let mut master = vec![0.0_f32; n];
        for (i, s) in master.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.25 * (2.0 * std::f32::consts::PI * 310.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 733.0 * t).sin();
        }
        let donor = master.clone();

        // Spurious 1-segment island B [50..62s] at wrong offset +0.08s (only 1 raw anchor).
        // Under `--silence-min-ms 30`, an incidental 80 ms pause sits near the boundary.
        // The calibrated shield MUST NOT let an 80 ms pause shield a 1-anchor unconfirmed blip!
        let mut map = OffsetMap {
            segments: vec![
                Segment { master_start_s: 0.0, master_end_s: 50.0, donor_offset_s: 0.0 },
                Segment { master_start_s: 50.0, master_end_s: 62.0, donor_offset_s: 0.08 },
                Segment { master_start_s: 62.0, master_end_s: 120.0, donor_offset_s: 0.0 },
            ],
            master_duration_s: dur_s as f32,
            anchor_count: 8,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: dur_s as f32,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };
        let anchors = vec![
            AnchorPoint { master_time_s: 10.0, offset_s: 0.0, confidence: 20.0, window_s: 15.0, peak_to_second_ratio: 5.0 },
            AnchorPoint { master_time_s: 30.0, offset_s: 0.0, confidence: 20.0, window_s: 15.0, peak_to_second_ratio: 5.0 },
            AnchorPoint { master_time_s: 48.0, offset_s: 0.08, confidence: 7.0, window_s: 15.0, peak_to_second_ratio: 1.3 },
            AnchorPoint { master_time_s: 80.0, offset_s: 0.0, confidence: 20.0, window_s: 15.0, peak_to_second_ratio: 5.0 },
            AnchorPoint { master_time_s: 100.0, offset_s: 0.0, confidence: 20.0, window_s: 15.0, peak_to_second_ratio: 5.0 },
        ];
        // Short 90 ms silence right at boundary 50.0s (qualifies for delta=+0.08s under --silence-min-ms 30,
        // but < 0.25s shield floor).
        let short_silences = vec![crate::audio::vad::SilenceInterval {
            start_s: 49.955,
            end_s: 50.045,
        }];
        let removed = map.suppress_post_refinement_unanchored_symmetric_islands(
            &master,
            &donor,
            sr,
            &anchors,
            24.0,
            15.0,
            6.0,
            1.0,
            &short_silences,
            30.0,
        );
        assert!(
            removed > 0 && map.segments.len() == 1,
            "incidental 90 ms pause must NOT shield a 1-anchor PCM-unconfirmed blip: removed={removed}, segs={:?}",
            map.segments
        );
    }

    #[test]
    fn dual_edge_seam_lock_vetoes_matched_interior_and_falls_through_to_valid_candidate() {
        let sr = 4_000u32;
        let srf = sr as f32;
        let l_s = 6.66_f32;
        let off_a = 0.0_f32;
        let off_b = -l_s;
        let m_dur_s = 90.0_f32;
        let d_dur_s = 90.0_f32;
        let m_len = (m_dur_s * srf) as usize;
        let d_len = (d_dur_s * srf) as usize;

        // Deterministic rich time-varying envelope (modulated speech-like bursts) on Donor,
        // rendered with orthogonal carriers in Master vs Donor so waveform corr ≈ 0
        // (pure cross-language envelope lock regime).
        let env_at = |t_d: f32| -> f32 {
            // Around decoy region in Segment B (t_master 58..69 => t_donor 51.34..62.34):
            // Create two identical loud-to-quiet step drops separated by L=6.66s (at t_d=52.0
            // and t_d=58.66) plus active B-matched bursts inside t_d=55..57.5, with silent
            // 1.0s pockets at the decoy's inner edges (t_d=53.34..54.34 and t_d=59.0..60.0)
            // so `in_left` and `in_right` fall below quiet_msq (-45 dB).
            if (51.34..=62.50).contains(&t_d) {
                if t_d < 52.50 {
                    // Loud ramp down into silence before decoy t_in=60.0 (t_d=53.34)
                    let frac = ((52.50 - t_d) / 1.16).clamp(0.0, 1.0);
                    0.002 + 0.30 * frac
                } else if t_d < 54.40 {
                    // Deep quiet pocket (-54 dB) covering near_pre & in_left of decoy
                    0.002
                } else if t_d < 58.60 {
                    // Active Segment B bursts inside decoy interior [61.06..65.26] AND
                    // matching drop at t_d=58.0..59.0 (which equals D@A at t_m=58.0..59.0!)
                    if t_d < 57.50 {
                        0.03 + 0.28 * (0.5 + 0.5 * (2.0 * std::f32::consts::PI * 1.9 * t_d).sin())
                    } else {
                        let frac = ((58.60 - t_d) / 1.10).clamp(0.0, 1.0);
                        0.002 + 0.30 * frac
                    }
                } else if t_d < 60.00 {
                    // Deep quiet pocket (-54 dB) covering in_right of decoy [65.26..66.66]
                    0.002
                } else {
                    // Strong rising onset right at decoy t_out=66.66 (t_d=60.0)
                    0.04 + 0.26 * (0.5 + 0.5 * (2.0 * std::f32::consts::PI * 2.3 * t_d).sin())
                }
            } else {
                // Non-periodic multi-rate syllabic envelope everywhere else.
                let m1 = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 0.73 * t_d + 0.4).sin();
                let m2 = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 1.61 * t_d + 1.3).cos();
                let m3 = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 0.29 * t_d + 2.1).sin();
                0.02 + 0.26 * (m1 * m2 * 0.75 + m3 * 0.25)
            }
        };

        let mut donor = vec![0.0_f32; d_len];
        for (i, dst) in donor.iter_mut().enumerate() {
            let t = i as f32 / srf;
            let carrier = (2.0 * std::f32::consts::PI * 417.0 * t).sin();
            *dst = env_at(t) * carrier;
        }

        // Master:
        // - [0.0 .. 30.0]: Segment A (t_d = t_m)
        // - [30.0 .. 36.66]: Genuine unmatched Master-only extra scene
        // - [36.66 .. 90.0]: Segment B (t_d = t_m - 6.66)
        let mut master = vec![0.0_f32; m_len];
        for (i, dst) in master.iter_mut().enumerate() {
            let t_m = i as f32 / srf;
            // Orthogonal carrier (733 Hz vs 417 Hz) => waveform corr ≈ 0.0.
            let carrier = (2.0 * std::f32::consts::PI * 733.0 * t_m).sin();
            let amp = if t_m < 30.0 {
                env_at(t_m)
            } else if t_m < 30.0 + l_s {
                // Unrelated extra scene envelope (no match to A or B).
                let e = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.17 * t_m + 0.9).sin();
                0.04 + 0.22 * e
            } else {
                env_at(t_m - l_s)
            };
            *dst = amp * carrier;
        }

        // Subtest A: Searching strictly around the Segment-B decoy [52.0..72.0] MUST return None
        // (vetoed because interior [60.0..66.66] matches Segment B and FAR_PRE contradicts A).
        let decoy_only = dual_edge_seam_lock(
            &master,
            &donor,
            sr,
            52.0,
            72.0,
            off_a,
            off_b,
            1.0,
            -45.0,
            -35.0,
            -30.0,
            &[],
            false,
        );
        assert!(
            decoy_only.is_none(),
            "decoy inside Segment B with matched interior & step-drop must be vetoed, got {decoy_only:?}"
        );

        // Subtest B: Searching wide [15.0..72.0] containing BOTH the decoy and the genuine seam
        // MUST skip any vetoed decoy peak and lock onto the genuine extra scene [30.0..36.66].
        let full = dual_edge_seam_lock(
            &master,
            &donor,
            sr,
            15.0,
            72.0,
            off_a,
            off_b,
            1.0,
            -45.0,
            -35.0,
            -30.0,
            &[],
            false,
        )
        .expect("genuine seam at 30.0..36.66 must survive per-candidate Stage-4 fallback");
        assert!(
            (full.t_in_s - 30.0).abs() <= 0.25,
            "expected t_in ≈ 30.0s, got {:.3}s (t_out={:.3}s)",
            full.t_in_s,
            full.t_out_s
        );
    }

    #[test]
    fn regime_change_sweep_large_jump_uses_log_env_fallback_on_cross_language_signal() {
        let sr = 4_000u32;
        let srf = sr as f32;
        let l_s = 6.66_f32;
        let off_a = 0.0_f32;
        let off_b = -l_s;
        let dur_s = 100.0_f32;
        let n = (dur_s * srf) as usize;

        // Multi-rate envelope with zero waveform correlation between Master and Donor
        // (orthogonal carriers 417 Hz vs 733 Hz => 0% valid waveform blocks under large_jump).
        // Furthermore, immediately after the 6.66 s extra scene [40.0..46.66], apply a
        // +150 ms intermediate offset shift (mimicking real micro-edit drift before settling
        // onto off_b at t=70s) to exercise the ±200 ms micro-jitter tolerance.
        let env_at = |t_d: f32| -> f32 {
            let m1 = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 0.81 * t_d + 0.3).sin();
            let m2 = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 1.73 * t_d + 1.1).cos();
            let m3 = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 0.37 * t_d + 2.4).sin();
            0.015 + 0.25 * (m1 * m2 * 0.7 + m3 * 0.3)
        };

        let mut donor = vec![0.0_f32; n];
        for (i, dst) in donor.iter_mut().enumerate() {
            let t = i as f32 / srf;
            *dst = env_at(t) * (2.0 * std::f32::consts::PI * 417.0 * t).sin();
        }
        let mut master = vec![0.0_f32; n];
        for (i, dst) in master.iter_mut().enumerate() {
            let t_m = i as f32 / srf;
            let amp = if t_m < 40.0 {
                env_at(t_m)
            } else if t_m < 40.0 + l_s {
                0.04 + 0.20 * (0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.41 * t_m).sin())
            } else if t_m < 70.0 {
                // +150 ms intermediate shift relative to off_b
                env_at(t_m - l_s + 0.15)
            } else {
                env_at(t_m - l_s)
            };
            *dst = amp * (2.0 * std::f32::consts::PI * 733.0 * t_m).sin();
        }

        let res = regime_change_sweep(
            &master,
            &donor,
            sr,
            50.0,
            5.0,
            10.0,
            90.0,
            0.0,
            dur_s,
            None,
            off_a,
            off_b,
            1.0,
            -35.0,
            -45.0,
            &[],
        )
        .expect("O(N) 2s log-dB envelope fallback must locate large_jump cross-language transition");

        let true_mid = 40.0 + 0.5 * l_s; // 43.33 s
        assert!(
            (res.refined_s - true_mid).abs() <= 2.5,
            "expected refined_s near {true_mid:.2}s, got {:.2}s (last_a={:.2}, first_b={:.2})",
            res.refined_s,
            res.last_a_s,
            res.first_b_s
        );
    }

    fn make_reordered_test_map(segments: Vec<Segment>, master_duration_s: f32) -> OffsetMap {
        let nb = segments.len().saturating_sub(1);
        let transition_zones = (0..nb)
            .map(|i| BoundaryTransitionZone {
                last_a_s: Some(segments[i].master_end_s),
                first_b_s: Some(segments[i + 1].master_start_s),
                dual_edge_seam_s: None,
                seam_in_master_silence: false,
                seam_has_active_speech: false,
                seam_locked: false,
                independent_edges: true,
            })
            .collect();
        let valid_start = segments.first().map(|s| s.master_start_s).unwrap_or(0.0);
        let valid_end = segments
            .last()
            .map(|s| s.master_end_s)
            .unwrap_or(master_duration_s);
        let mut diagnostics = AnchorDiagnostics::default();
        diagnostics.non_linear_active_intervals = true;
        diagnostics.transition_zones = transition_zones;
        diagnostics.correlation_window_s = 30.0;
        OffsetMap {
            segments,
            master_duration_s,
            anchor_count: 100,
            rejected_count: 50,
            suppressed_jumps: 0,
            valid_master_start_s: valid_start,
            valid_master_end_s: valid_end,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics,
        }
    }

    #[test]
    fn reordered_gap_close_two_regimes_pillars_s01e05_topology() {
        use crate::audio::vad::SilenceInterval;

        // Exact Pillars of the Earth S01E05 segment layout:
        // - Seg 0 -> Seg 1: 128.56 s gap, delta = +0.4 ms (<= 35 ms -> Regime 1 MERGE)
        // - Seg 1 -> Seg 2:  70.02 s gap, delta = -45.6 ms (35..150 ms -> Regime 2 BRIDGE in silence)
        // - Seg 2 -> Seg 3:  77.65 s gap, delta = -60.8 ms (35..150 ms -> Regime 2 BRIDGE in silence)
        // - Head trim: 0.0 .. 0.86 s; Tail trim: 3355.7456 .. 3357.881 s (Donor covers 3371.54 s)
        let mut map = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 0.86,
                    master_end_s: 584.2399,
                    donor_offset_s: 12.241_129,
                },
                Segment {
                    master_start_s: 712.8,
                    master_end_s: 825.6849,
                    donor_offset_s: 12.241_533,
                },
                Segment {
                    master_start_s: 895.70496,
                    master_end_s: 2401.5454,
                    donor_offset_s: 12.195_909,
                },
                Segment {
                    master_start_s: 2479.1985,
                    master_end_s: 3355.7456,
                    donor_offset_s: 12.135_145,
                },
            ],
            3357.881,
        );

        let master_silences = vec![
            // Inside gap 1 [825.6849 .. 895.70496]: a tiny breath + a clean 1.4 s pause
            SilenceInterval {
                start_s: 859.0,
                end_s: 859.14,
            },
            SilenceInterval {
                start_s: 862.0,
                end_s: 863.4,
            },
            // Inside gap 2 [2401.5454 .. 2479.1985]: a clean 1.8 s pause
            SilenceInterval {
                start_s: 2440.0,
                end_s: 2441.8,
            },
        ];

        let stats = map.close_reordered_continuous_gaps(
            3371.54,
            1.0,
            &master_silences,
            15.0,
            &[],
            6.0,
            true,
        );

        assert_eq!(stats.merged_gaps, 1, "gap 0 (+0.4 ms) must merge");
        assert_eq!(stats.bridged_gaps, 2, "gaps 1 & 2 (-45.6 ms, -60.8 ms) must bridge");
        assert_eq!(
            stats.bridged_in_master_silence, 2,
            "both Regime 2 bridges must land in Master silence"
        );
        assert!(stats.extended_head, "head [0.0..0.86] must extend to 0.0");
        assert!(stats.extended_tail, "tail [3355.75..3357.88] must extend with keep_tail=true");

        assert_eq!(map.segments.len(), 3, "4 segments must consolidate to 3");
        assert!((map.segments[0].master_start_s - 0.0).abs() < 1e-4);
        assert!((map.segments[2].master_end_s - 3357.881).abs() < 1e-3);

        // Zero open silent gaps between segments!
        for i in 0..2 {
            let w_gap = (map.segments[i + 1].master_start_s - map.segments[i].master_end_s).abs();
            assert!(
                w_gap < 1e-4,
                "boundary {i} must be closed end-to-end, got gap={w_gap:.4}s"
            );
            assert!(
                !map.boundary_has_independent_edges(i),
                "bridged boundary {i} must clear independent_edges so master snap activates"
            );
        }

        // Exact offsets preserved on Seg 2 and Seg 3; Seg 0+1 weighted merge within 0.5 ms.
        assert!((map.segments[0].donor_offset_s - 12.2412).abs() < 0.001);
        assert!((map.segments[1].donor_offset_s - 12.195_909).abs() < 1e-6);
        assert!((map.segments[2].donor_offset_s - 12.135_145).abs() < 1e-6);

        // Boundaries placed in the clean Master silences inside each closed gap.
        assert!(
            (map.segments[0].master_end_s - 862.7).abs() < 0.05,
            "boundary 0 should land at clean 1.4 s silence center 862.7s, got {:.3}",
            map.segments[0].master_end_s
        );
        assert!(
            (map.segments[1].master_end_s - 2440.9).abs() < 0.05,
            "boundary 1 should land at clean 1.8 s silence center 2440.9s, got {:.3}",
            map.segments[1].master_end_s
        );

        // Confirm `best_master_silence_for_boundary` returns `Some` (`master_silence_used == true`).
        for i in 0..2 {
            let snap = crate::sync::applier::best_master_silence_for_boundary(
                &map,
                i,
                &master_silences,
                15.0,
            );
            assert!(
                snap.is_some(),
                "bridged boundary {i} must resolve master_silence_used == true"
            );
        }
    }

    #[test]
    fn reordered_gap_close_protects_against_cumulative_chain_drift_over_35ms() {
        use crate::audio::vad::SilenceInterval;

        // 4 equal segments with 3 consecutive +20 ms gaps (+60 ms total drift > 35 ms).
        let orig_offsets = [10.000_f32, 10.020, 10.040, 10.060];
        let mut map = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: orig_offsets[0],
                },
                Segment {
                    master_start_s: 130.0,
                    master_end_s: 230.0,
                    donor_offset_s: orig_offsets[1],
                },
                Segment {
                    master_start_s: 260.0,
                    master_end_s: 360.0,
                    donor_offset_s: orig_offsets[2],
                },
                Segment {
                    master_start_s: 390.0,
                    master_end_s: 490.0,
                    donor_offset_s: orig_offsets[3],
                },
            ],
            490.0,
        );

        let master_silences = vec![
            SilenceInterval {
                start_s: 114.0,
                end_s: 115.0,
            },
            SilenceInterval {
                start_s: 244.0,
                end_s: 245.2,
            },
            SilenceInterval {
                start_s: 374.0,
                end_s: 375.0,
            },
        ];

        let stats = map.close_reordered_continuous_gaps(
            520.0,
            1.0,
            &master_silences,
            15.0,
            &[],
            6.0,
            true,
        );

        // Must NOT merge all 4 segments into 1 segment (total drift +60 ms > 35 ms)!
        assert!(
            map.segments.len() >= 2,
            "cumulative +60 ms chain must fall back to Regime 2 instead of merging into 1 segment, got {:?}",
            map.segments
        );
        assert_eq!(stats.bridged_gaps, 1, "expected 1 Regime 2 fallback bridge");
        assert_eq!(stats.bridged_in_master_silence, 1);

        // Every gap must be closed end-to-end (0 long silence).
        for w in map.segments.windows(2) {
            assert!(
                (w[1].master_start_s - w[0].master_end_s).abs() < 1e-4,
                "all gaps must be closed end-to-end"
            );
        }

        // Every original sub-segment's offset must stay within <= 35 ms of the final segment covering it.
        let sample_points = [(50.0, 10.000), (180.0, 10.020), (310.0, 10.040), (440.0, 10.060)];
        for (t, orig_off) in sample_points {
            let seg = map
                .segments
                .iter()
                .find(|s| t >= s.master_start_s && t <= s.master_end_s)
                .expect("point covered");
            let err = (seg.donor_offset_s - orig_off).abs();
            assert!(
                err <= REORDERED_GAP_MERGE_MAX_DELTA_S + 1e-5,
                "sub-segment at {t}s drifted by {:.1} ms (> 35 ms)",
                err * 1000.0
            );
        }

        // The Regime 2 fallback boundary must snap into Master silence [244.0..245.2].
        assert!(
            crate::sync::applier::best_master_silence_for_boundary(
                &map,
                0,
                &master_silences,
                15.0,
            )
            .is_some(),
            "Regime 2 chain-drift fallback boundary must use Master silence"
        );
    }

    #[test]
    fn reordered_gap_close_blocks_donor_collision_and_conflicting_anchors() {
        use crate::audio::vad::SilenceInterval;

        // Case A: Reordered scene at Master [320..370] claims Donor [120..170] (off = -200).
        // Gap between Seg 0 [0..100] (off = 0) and Seg 1 [200..300] (off = 0) would claim
        // Donor [100..200], colliding with Donor [120..170] -> MUST NOT close!
        let mut map_coll = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 200.0,
                    master_end_s: 300.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 320.0,
                    master_end_s: 370.0,
                    donor_offset_s: -200.0, // Donor [120..170]
                },
            ],
            370.0,
        );
        let silences = vec![SilenceInterval {
            start_s: 149.0,
            end_s: 151.0,
        }];
        let stats_coll = map_coll.close_reordered_continuous_gaps(
            350.0,
            1.0,
            &silences,
            15.0,
            &[],
            6.0,
            false,
        );
        assert_eq!(stats_coll.merged_gaps, 0);
        assert_eq!(stats_coll.bridged_gaps, 0);
        assert_eq!(map_coll.segments.len(), 3);
        assert!((map_coll.segments[0].master_end_s - 100.0).abs() < 1e-4);
        assert!((map_coll.segments[1].master_start_s - 200.0).abs() < 1e-4);
        assert!(map_coll.boundary_has_independent_edges(0));

        // Case B: No collision, delta = 0, but an accepted anchor inside the gap points
        // to another offset (+5.0 s) -> MUST NOT close!
        let mut map_anchor = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 200.0,
                    master_end_s: 300.0,
                    donor_offset_s: 0.0,
                },
            ],
            300.0,
        );
        let conflicting = vec![AnchorPoint {
            master_time_s: 150.0,
            offset_s: 5.0,
            confidence: 18.0,
            window_s: 0.0,
            peak_to_second_ratio: 2.5,
        }];
        let stats_anchor = map_anchor.close_reordered_continuous_gaps(
            350.0,
            1.0,
            &silences,
            15.0,
            &conflicting,
            6.0,
            false,
        );
        assert_eq!(stats_anchor.merged_gaps, 0);
        assert_eq!(stats_anchor.bridged_gaps, 0);
        assert_eq!(map_anchor.segments.len(), 2);
        assert!((map_anchor.segments[1].master_start_s - map_anchor.segments[0].master_end_s - 100.0).abs() < 1e-4);
    }

    #[test]
    fn reordered_gap_close_preserves_real_cuts_over_150ms() {
        use crate::audio::vad::SilenceInterval;

        // Gap 0: delta = -200 ms (> 150 ms); Gap 1: delta = -20 s (extended scene).
        // Neither may merge or bridge!
        let mut map = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 30.0,
                },
                Segment {
                    master_start_s: 140.0,
                    master_end_s: 240.0,
                    donor_offset_s: 29.80, // -200 ms
                },
                Segment {
                    master_start_s: 300.0,
                    master_end_s: 400.0,
                    donor_offset_s: 9.80, // -20 s
                },
            ],
            400.0,
        );
        let silences = vec![
            SilenceInterval {
                start_s: 119.0,
                end_s: 121.0,
            },
            SilenceInterval {
                start_s: 269.0,
                end_s: 271.0,
            },
        ];

        let stats = map.close_reordered_continuous_gaps(
            500.0,
            1.0,
            &silences,
            15.0,
            &[],
            6.0,
            false,
        );
        assert_eq!(stats.merged_gaps, 0);
        assert_eq!(stats.bridged_gaps, 0);
        assert_eq!(map.segments.len(), 3);
        assert!((map.segments[0].master_end_s - 100.0).abs() < 1e-4);
        assert!((map.segments[1].master_start_s - 140.0).abs() < 1e-4);
        assert!((map.segments[1].master_end_s - 240.0).abs() < 1e-4);
        assert!((map.segments[2].master_start_s - 300.0).abs() < 1e-4);
        assert!(map.boundary_has_independent_edges(0));
        assert!(map.boundary_has_independent_edges(1));
    }

    #[test]
    fn reordered_gap_close_respects_donor_bounds_and_head_tail_rules() {
        // Case 1: Donor starts at Master 5.0 (off = -5.0) and ends at Master 95.0 (donor_dur = 90.0).
        // Head starts at 8.0 -> extends to 5.0 (Donor 0.0), NEVER < 0.0!
        // Tail ends at 90.0 with master_dur = 105.0 -> with keep_tail=true extends to 95.0 (Donor 90.0),
        // NEVER > donor_dur!
        let mut map = make_reordered_test_map(
            vec![Segment {
                master_start_s: 8.0,
                master_end_s: 90.0,
                donor_offset_s: -5.0,
            }],
            105.0,
        );
        let stats = map.close_reordered_continuous_gaps(90.0, 1.0, &[], 15.0, &[], 6.0, true);
        assert!(stats.extended_head);
        assert!(stats.extended_tail);
        assert!((map.segments[0].master_start_s - 5.0).abs() < 1e-4);
        assert!((map.segments[0].master_end_s - 95.0).abs() < 1e-4);
        assert!(map.segments[0].master_start_s + map.segments[0].donor_offset_s >= -1e-4);
        assert!(map.segments[0].master_end_s + map.segments[0].donor_offset_s <= 90.0 + 1e-4);

        // Case 2: keep_tail=false must NOT extend tail even when Donor covers it,
        // while head covered by Donor still extends to 0.0.
        let mut map_no_tail = make_reordered_test_map(
            vec![Segment {
                master_start_s: 1.5,
                master_end_s: 97.0,
                donor_offset_s: 10.0,
            }],
            100.0,
        );
        let stats_no_tail =
            map_no_tail.close_reordered_continuous_gaps(120.0, 1.0, &[], 15.0, &[], 6.0, false);
        assert!(stats_no_tail.extended_head);
        assert!(!stats_no_tail.extended_tail);
        assert!((map_no_tail.segments[0].master_start_s - 0.0).abs() < 1e-4);
        assert!((map_no_tail.segments[0].master_end_s - 97.0).abs() < 1e-4);

        // Case 3: Gap whose Donor range would exceed donor_duration_s MUST NOT close!
        let mut map_oob = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 50.0,
                    donor_offset_s: 10.0, // Donor [10..60]
                },
                Segment {
                    master_start_s: 90.0,
                    master_end_s: 95.0,
                    donor_offset_s: 10.0, // Donor [100..105] -> exceeds donor_dur=80!
                },
            ],
            100.0,
        );
        let stats_oob = map_oob.close_reordered_continuous_gaps(80.0, 1.0, &[], 15.0, &[], 6.0, false);
        assert_eq!(stats_oob.merged_gaps, 0);
        assert_eq!(stats_oob.bridged_gaps, 0);
        assert_eq!(map_oob.segments.len(), 2);

        // Case 4: Head extension colliding with a reordered segment MUST be blocked!
        let mut map_head_coll = make_reordered_test_map(
            vec![
                Segment {
                    master_start_s: 30.0,
                    master_end_s: 80.0,
                    donor_offset_s: 0.0, // Donor [30..80]; extending to 0 would claim Donor [0..30]
                },
                Segment {
                    master_start_s: 90.0,
                    master_end_s: 110.0,
                    donor_offset_s: -85.0, // Reordered scene claiming Donor [5..25]
                },
            ],
            110.0,
        );
        let stats_hc =
            map_head_coll.close_reordered_continuous_gaps(120.0, 1.0, &[], 15.0, &[], 6.0, false);
        assert!(!stats_hc.extended_head, "head extension colliding with reordered scene must be blocked");
        assert!((map_head_coll.segments[0].master_start_s - 30.0).abs() < 1e-4);
    }

    #[test]
    fn reordered_head_extension_stops_at_real_correlation_onset_excluding_uncorrelated_donor_logo_and_silence()
    {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Reproduces Miami Vice (2006) Director's Final Cut opening geometry:
        // Master 0..258.0s active exclusive opening + Donor 0..5.0s studio logo +
        // Donor 5.0..27.5s post-logo silence + shared scene starting at master 258.0s -> donor 27.5s
        // (off = -230.5s, so donor 0.0s corresponds to master 230.5s).
        let sr = 4_000u32;
        let master_excl_s = 258.0_f32;
        let shared_s = 54.0_f32;
        let master_total_s = master_excl_s + shared_s; // 312.0 s
        let donor_logo_s = 5.0_f32;
        let donor_sil_s = 22.5_f32;
        let donor_intro_s = donor_logo_s + donor_sil_s; // 27.5 s
        let donor_total_s = donor_intro_s + shared_s; // 81.5 s
        let off = donor_intro_s - master_excl_s; // -230.5 s -> donor 0.0s == master 230.5s

        let mut rng = StdRng::seed_from_u64(0x00A1_71CE);
        let excl_n = (master_excl_s * sr as f32) as usize;
        let shared_n = (shared_s * sr as f32) as usize;
        let logo_n = (donor_logo_s * sr as f32) as usize;
        let sil_n = (donor_sil_s * sr as f32) as usize;

        let shared_audio: Vec<f32> = (0..shared_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();

        // Master: active exclusive opening (0..258.0s) followed by shared scene (258.0..312.0s).
        let mut master = Vec::with_capacity(excl_n + shared_n);
        for _ in 0..excl_n {
            master.push(rng.gen_range(-0.32_f32..0.32));
        }
        master.extend_from_slice(&shared_audio);

        // Donor: uncorrelated studio logo (0..5.0s) + silence (5.0..27.5s) + shared scene (27.5..81.5s).
        let mut donor = Vec::with_capacity(logo_n + sil_n + shared_n);
        for _ in 0..logo_n {
            donor.push(rng.gen_range(-0.28_f32..0.28));
        }
        donor.resize(logo_n + sil_n, 0.0_f32);
        for &s in &shared_audio {
            donor.push(s + rng.gen_range(-0.02_f32..0.02));
        }

        // Case A: #00 starts slightly inside the shared scene (master 260.0s -> donor 29.5s);
        // backward walk must pull it back to ~258.0s and STOP there (NOT 230.5s).
        let mut map = make_reordered_test_map(
            vec![Segment {
                master_start_s: 260.0,
                master_end_s: master_total_s,
                donor_offset_s: off,
            }],
            master_total_s,
        );

        let _stats = map.close_reordered_continuous_gaps_with_audio(
            donor_total_s,
            1.0,
            &[],
            10.0,
            &[],
            6.0,
            true,
            &master,
            &donor,
            sr,
            -35.0,
        );

        let seg0_start = map.segments[0].master_start_s;
        let donor0_start = seg0_start + off;
        assert!(
            (seg0_start - master_excl_s).abs() <= 1.25,
            "expected #00 master_start_s near {master_excl_s}s (NOT 230.5s), got {seg0_start:.3}s (donor {donor0_start:.3}s)"
        );
        assert!(
            donor0_start >= donor_intro_s - 1.25,
            "expected #00 to exclude uncorrelated donor 0..27.5s intro, got donor_start_s={donor0_start:.3}s"
        );
        assert!(
            (map.valid_master_start_s - seg0_start).abs() < 1e-4,
            "recap coverage valid_master_start_s must match refined #00 start ({seg0_start:.3}s), got {:.3}s",
            map.valid_master_start_s
        );

        // Case B: #00 already starts right at the onset (master 258.1s -> donor 27.6s);
        // must stay pinned near 258.1s and NEVER pull back to 230.5s.
        let mut map_onset = make_reordered_test_map(
            vec![Segment {
                master_start_s: 258.1,
                master_end_s: master_total_s,
                donor_offset_s: off,
            }],
            master_total_s,
        );
        let stats_onset = map_onset.close_reordered_continuous_gaps_with_audio(
            donor_total_s,
            1.0,
            &[],
            10.0,
            &[],
            6.0,
            true,
            &master,
            &donor,
            sr,
            -35.0,
        );
        assert!(
            (map_onset.segments[0].master_start_s - 258.1).abs() <= 0.35,
            "expected onset-aligned #00 to stay near 258.1s (NOT 230.5s), got {:.3}s (extended_head={})",
            map_onset.segments[0].master_start_s,
            stats_onset.extended_head
        );
        assert!(
            (map_onset.valid_master_start_s - map_onset.segments[0].master_start_s).abs() < 1e-4,
            "valid_master_start_s must track #00 start"
        );
    }

    #[test]
    fn reordered_head_extension_normal_film_aligned_at_zero_with_shared_opening_silence() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Normal film without exclusive Master opening: Master and Donor start aligned at 0.0s
        // (off = 0.0) with 4.0s of shared black-screen silence before the first sound.
        let sr = 4_000u32;
        let shared_sil_s = 4.0_f32;
        let film_s = 80.0_f32;
        let total_s = shared_sil_s + film_s; // 84.0 s

        let mut rng = StdRng::seed_from_u64(0x00F1_1A00);
        let sil_n = (shared_sil_s * sr as f32) as usize;
        let film_n = (film_s * sr as f32) as usize;

        let film_audio: Vec<f32> = (0..film_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();

        let mut master = vec![0.0_f32; sil_n];
        master.extend_from_slice(&film_audio);

        let mut donor = vec![0.0_f32; sil_n];
        for &s in &film_audio {
            donor.push(s + rng.gen_range(-0.02_f32..0.02));
        }

        // Subcase A: missing opening anchors left #00 starting at 12.0s.
        let mut map = make_reordered_test_map(
            vec![Segment {
                master_start_s: 12.0,
                master_end_s: total_s,
                donor_offset_s: 0.0,
            }],
            total_s,
        );
        let stats = map.close_reordered_continuous_gaps_with_audio(
            total_s,
            1.0,
            &[],
            10.0,
            &[],
            6.0,
            true,
            &master,
            &donor,
            sr,
            -35.0,
        );
        assert!(
            stats.extended_head,
            "normal aligned film must extend #00 back to 0.0s across shared opening silence"
        );
        assert!(
            map.segments[0].master_start_s.abs() < 1e-4,
            "expected #00 master_start_s == 0.0s, got {:.3}s",
            map.segments[0].master_start_s
        );
        assert!(
            map.valid_master_start_s.abs() < 1e-4,
            "expected valid_master_start_s == 0.0s, got {:.3}s",
            map.valid_master_start_s
        );

        // Subcase B: #00 starts right after the shared silence at 4.2s.
        let mut map_edge = make_reordered_test_map(
            vec![Segment {
                master_start_s: 4.2,
                master_end_s: total_s,
                donor_offset_s: 0.0,
            }],
            total_s,
        );
        let stats_edge = map_edge.close_reordered_continuous_gaps_with_audio(
            total_s,
            1.0,
            &[],
            10.0,
            &[],
            6.0,
            true,
            &master,
            &donor,
            sr,
            -35.0,
        );
        assert!(
            stats_edge.extended_head,
            "normal aligned film starting right after shared silence must still extend #00 to 0.0s"
        );
        assert!(
            map_edge.segments[0].master_start_s.abs() < 1e-4,
            "expected #00 master_start_s == 0.0s, got {:.3}s",
            map_edge.segments[0].master_start_s
        );
    }

    #[test]
    fn reordered_head_extension_reaches_donor_zero_when_donor_starts_immediately_synced() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let recap_s = 100.0_f32;
        let shared_s = 80.0_f32;
        let master_total_s = recap_s + shared_s;
        let off = -recap_s; // donor 0.0s == master 100.0s

        let mut rng = StdRng::seed_from_u64(0x0057_7CED);
        let recap_n = (recap_s * sr as f32) as usize;
        let shared_n = (shared_s * sr as f32) as usize;

        let shared_audio: Vec<f32> = (0..shared_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();

        let mut master = Vec::with_capacity(recap_n + shared_n);
        for _ in 0..recap_n {
            master.push(rng.gen_range(-0.30_f32..0.30));
        }
        master.extend_from_slice(&shared_audio);

        let donor: Vec<f32> = shared_audio
            .iter()
            .map(|&s| s + rng.gen_range(-0.02_f32..0.02))
            .collect();

        // Missing opening anchors left #00 starting at master 112.0s (donor 12.0s).
        let mut map = make_reordered_test_map(
            vec![Segment {
                master_start_s: 112.0,
                master_end_s: master_total_s,
                donor_offset_s: off,
            }],
            master_total_s,
        );

        let stats = map.close_reordered_continuous_gaps_with_audio(
            shared_s,
            1.0,
            &[],
            10.0,
            &[],
            6.0,
            true,
            &master,
            &donor,
            sr,
            -35.0,
        );

        assert!(stats.extended_head, "synced opening must extend back to donor=0.0s");
        assert!(
            (map.segments[0].master_start_s - recap_s).abs() < 1e-4,
            "expected #00 master_start_s == {recap_s}s (donor 0.0s), got {:.3}s",
            map.segments[0].master_start_s
        );
        assert!(
            (map.valid_master_start_s - recap_s).abs() < 1e-4,
            "expected valid_master_start_s == {recap_s}s, got {:.3}s",
            map.valid_master_start_s
        );
    }

    #[test]
    fn reordered_head_extension_preserves_brief_shared_silence_before_first_speech_at_donor_zero() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let recap_s = 100.0_f32;
        let shared_sil_s = 1.5_f32;
        let speech_s = 78.5_f32;
        let donor_total_s = shared_sil_s + speech_s; // 80.0 s
        let master_total_s = recap_s + donor_total_s; // 180.0 s
        let off = -recap_s; // donor 0.0s == master 100.0s

        let mut rng = StdRng::seed_from_u64(0x0051_1E2C);
        let recap_n = (recap_s * sr as f32) as usize;
        let sil_n = (shared_sil_s * sr as f32) as usize;
        let speech_n = (speech_s * sr as f32) as usize;

        let speech_audio: Vec<f32> = (0..speech_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();

        // Master: active recap (0..100s) + 1.5s shared silence (100..101.5s) + synced speech (101.5..180s).
        let mut master = Vec::with_capacity(recap_n + sil_n + speech_n);
        for _ in 0..recap_n {
            master.push(rng.gen_range(-0.30_f32..0.30));
        }
        master.resize(recap_n + sil_n, 0.0_f32);
        master.extend_from_slice(&speech_audio);

        // Donor: 1.5s shared silence (0..1.5s) + synced speech (1.5..80s).
        let mut donor = vec![0.0_f32; sil_n];
        for &s in &speech_audio {
            donor.push(s + rng.gen_range(-0.02_f32..0.02));
        }

        // #00 starts at master 110.0s (donor 10.0s).
        let mut map = make_reordered_test_map(
            vec![Segment {
                master_start_s: 110.0,
                master_end_s: master_total_s,
                donor_offset_s: off,
            }],
            master_total_s,
        );

        let stats = map.close_reordered_continuous_gaps_with_audio(
            donor_total_s,
            1.0,
            &[],
            10.0,
            &[],
            6.0,
            true,
            &master,
            &donor,
            sr,
            -35.0,
        );

        assert!(
            stats.extended_head,
            "brief shared opening silence must NOT block extending back to donor=0.0s"
        );
        assert!(
            (map.segments[0].master_start_s - recap_s).abs() < 1e-4,
            "expected #00 master_start_s == {recap_s}s (preserving donor 0..1.5s shared silence and first word), got {:.3}s",
            map.segments[0].master_start_s
        );
        assert!(
            (map.valid_master_start_s - recap_s).abs() < 1e-4,
            "expected valid_master_start_s == {recap_s}s, got {:.3}s",
            map.valid_master_start_s
        );
    }

    #[test]
    fn long_exclusive_recap_over_60s_preserves_act1_and_commercial_breaks() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Regression test for The Expanse S02E13 topology:
        // Master has an 87.18 s exclusive opening recap (> LEADIN_AUDIT_MAX_SPAN_S = 60 s),
        // followed by Act 1 (87.18..562.5 s, offset -87.18 s, longest segment in file) and
        // 3 subsequent acts separated by +1.5015 s commercial-break jumps at 562.5 s, 912 s,
        // and 1295 s. `collapse_spurious_lead_in_staircase` must audit the real donor overlap
        // [87.18..147.18 s] and preserve seg 0 + the 562.5 s boundary intact.
        let sr = 2_000u32;
        let recap_s = 87.18_f32;
        let b1 = 562.5_f32;
        let b2 = 912.0_f32;
        let b3 = 1295.0_f32;
        let total_master_s = 1450.0_f32;
        let jump_s = 1.5015_f32;

        let act1_dur_s = b1 - recap_s;
        let act2_dur_s = b2 - b1;
        let act3_dur_s = b3 - b2;
        let act4_dur_s = total_master_s - b3;

        let mut rng = StdRng::seed_from_u64(0xE29A_5E13);
        let gen = |rng: &mut StdRng, dur_s: f32| -> Vec<f32> {
            let n = (dur_s * sr as f32).round() as usize;
            (0..n).map(|_| rng.gen_range(-0.35_f32..0.35)).collect()
        };

        let recap = gen(&mut rng, recap_s);
        let act1 = gen(&mut rng, act1_dur_s);
        let act2 = gen(&mut rng, act2_dur_s);
        let act3 = gen(&mut rng, act3_dur_s);
        let act4 = gen(&mut rng, act4_dur_s);
        let brk = vec![0.0_f32; (jump_s * sr as f32).round() as usize];

        let mut master = Vec::with_capacity(recap.len() + act1.len() + act2.len() + act3.len() + act4.len());
        master.extend_from_slice(&recap);
        master.extend_from_slice(&act1);
        master.extend_from_slice(&act2);
        master.extend_from_slice(&act3);
        master.extend_from_slice(&act4);

        let mut donor = Vec::with_capacity(act1.len() + act2.len() + act3.len() + act4.len() + 3 * brk.len());
        donor.extend_from_slice(&act1);
        donor.extend_from_slice(&brk);
        donor.extend_from_slice(&act2);
        donor.extend_from_slice(&brk);
        donor.extend_from_slice(&act3);
        donor.extend_from_slice(&brk);
        donor.extend_from_slice(&act4);

        let off0 = -recap_s;
        let off1 = off0 + jump_s;
        let off2 = off1 + jump_s;
        let off3 = off2 + jump_s;

        // Build sliding anchors mimicking 30s windows / 15s hop (+ dense opening low-conf).
        let mut anchors = Vec::new();
        for k in 0..23 {
            anchors.push(AnchorPoint {
                master_time_s: k as f32 * 4.0,
                offset_s: 0.0,
                confidence: 2.0,
                peak_to_second_ratio: 1.1,
                window_s: 8.0,
            });
        }
        let mut t = 90.0_f32;
        while t <= 1410.0 {
            let center = t + 15.0;
            let off = if center < b1 {
                off0
            } else if center < b2 {
                off1
            } else if center < b3 {
                off2
            } else {
                off3
            };
            anchors.push(AnchorPoint {
                master_time_s: t,
                offset_s: off,
                confidence: 80.0,
                peak_to_second_ratio: 12.0,
                window_s: 30.0,
            });
            t += 15.0;
        }

        let mut map = OffsetMap::build_with_options(
            &anchors,
            &[],
            23.976,
            total_master_s,
            30.0,
            6.0,
            10.0,
            false,
        )
        .expect("build map");
        assert_eq!(map.segments.len(), 4, "expected 4 acts before lead-in audit");

        // Direct audit check on seg 0 must scan [87.18..147.18 s] and pass cleanly.
        let audit0 = audit_segment_pcm(&master, &donor, sr, map.segments[0], 1.0);
        assert!(
            audit0.valid_blocks >= 40 && audit0.passes_fast_pcm(),
            "seg 0 must pass PCM audit over real donor overlap, got {audit0:?}"
        );

        let collapsed = map.collapse_spurious_lead_in_staircase(
            &master,
            &donor,
            sr,
            &anchors,
            23.976,
            30.0,
            6.0,
            1.0,
        );
        assert_eq!(collapsed, 0, "valid Act 1 after 87.18s recap must NOT collapse");
        assert_eq!(map.segments.len(), 4, "all 4 acts must survive intact");
        assert!(
            (map.segments[0].donor_offset_s - off0).abs() < 0.05,
            "seg 0 offset must stay {off0:.3}s, got {:.3}s",
            map.segments[0].donor_offset_s
        );
        assert!(
            (map.segments[0].master_end_s - b1).abs() < 1.0,
            "Act 1/2 boundary at {b1:.1}s must stay intact, got {:.2}s",
            map.segments[0].master_end_s
        );
        assert!(
            (map.segments[1].donor_offset_s - off1).abs() < 0.05,
            "seg 1 offset must stay {off1:.3}s, got {:.3}s",
            map.segments[1].donor_offset_s
        );
    }

    #[test]
    fn local_phat_confirm_segment_centers_inside_real_donor_overlap_after_long_recap() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Shorter seg 0 (0..120 s) with -87 s offset: real donor overlap is [87..120 s].
        // Without overlap clamping, center_start_s = 58 s fell inside the exclusive recap
        // (donor_t = -29 s < 0) and clamped donor_start = 0, failing confirmation.
        let sr = 4_000u32;
        let recap_s = 87.0_f32;
        let shared_s = 40.0_f32;
        let mut rng = StdRng::seed_from_u64(0x10CA_1947);

        let recap_n = (recap_s * sr as f32) as usize;
        let shared_n = (shared_s * sr as f32) as usize;
        let shared: Vec<f32> = (0..shared_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();
        let mut master = Vec::with_capacity(recap_n + shared_n);
        for _ in 0..recap_n {
            master.push(rng.gen_range(-0.35_f32..0.35));
        }
        master.extend_from_slice(&shared);
        let donor: Vec<f32> = shared
            .iter()
            .map(|&s| s + rng.gen_range(-0.02_f32..0.02))
            .collect();

        let seg = Segment {
            master_start_s: 0.0,
            master_end_s: 120.0,
            donor_offset_s: -recap_s,
        };
        let (conf, p2s) = local_phat_confirm_segment(&master, &donor, sr, seg, 1.0);
        assert!(
            conf >= LEADIN_PHAT_MIN_CONF && p2s >= LEADIN_PHAT_MIN_P2S,
            "local_phat_confirm_segment must confirm inside [87..120s] overlap; got conf={conf:.2}, p2s={p2s:.2}"
        );

        // Uncorrelated bogus offset over the same span must still fail confirmation.
        let bogus = Segment {
            master_start_s: 0.0,
            master_end_s: 120.0,
            donor_offset_s: -75.0,
        };
        let (bad_conf, _) = local_phat_confirm_segment(&master, &donor, sr, bogus, 1.0);
        assert!(
            bad_conf < LEADIN_PHAT_MIN_CONF,
            "bogus offset must not confirm; got conf={bad_conf:.2}"
        );
    }

    #[test]
    fn spurious_seg0_with_uncorrelated_donor_overlap_is_still_collapsed() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let recap_s = 87.0_f32;
        let ep_s = 220.0_f32;
        let mut rng = StdRng::seed_from_u64(0x5B06_0500);

        let recap_n = (recap_s * sr as f32) as usize;
        let ep_n = (ep_s * sr as f32) as usize;
        let ep_audio: Vec<f32> = (0..ep_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();

        let mut master = Vec::with_capacity(recap_n + ep_n);
        for _ in 0..recap_n {
            master.push(rng.gen_range(-0.35_f32..0.35));
        }
        master.extend_from_slice(&ep_audio);
        let donor = ep_audio;

        let total_master_s = recap_s + ep_s;
        let mut map = OffsetMap {
            segments: vec![
                // Spurious seg 0 whose donor-overlapping region [65..120s] does NOT match donor [0..55s].
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 120.0,
                    donor_offset_s: -65.0,
                },
                // Real episode body starting at 120 s (offset -87 s).
                Segment {
                    master_start_s: 120.0,
                    master_end_s: total_master_s,
                    donor_offset_s: -recap_s,
                },
            ],
            master_duration_s: total_master_s,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 70.0,
            valid_master_end_s: total_master_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let anchors: Vec<AnchorPoint> = (0..12)
            .map(|k| AnchorPoint {
                master_time_s: 125.0 + k as f32 * 15.0,
                offset_s: -recap_s,
                confidence: 60.0,
                peak_to_second_ratio: 10.0,
                window_s: 30.0,
            })
            .collect();

        let collapsed = map.collapse_spurious_lead_in_staircase(
            &master,
            &donor,
            sr,
            &anchors,
            23.976,
            30.0,
            6.0,
            1.0,
        );
        assert_eq!(collapsed, 1, "spurious uncorrelated seg 0 must collapse");
        assert_eq!(map.segments.len(), 1);
        assert!(map.segments[0].master_start_s.abs() < 1e-4);
        assert!((map.segments[0].donor_offset_s - (-recap_s)).abs() < 0.05);
    }

    #[test]
    fn dominant_seg0_fast_exit_is_symmetric_with_local_phat_when_waveform_r_is_low() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Dominant seg 0 (longest_idx == 0, 0..300 s, offset -87 s) with a sub-frame 15 ms
        // lag error (well within 1 frame / 50 ms PHAT tolerance, simulating codec/phase shift
        // where 0.25 s sample-by-sample waveform `|r|` fails `passes_fast_pcm()`), followed by
        // a shorter seg 1 (300..450 s, offset -85.5 s). Symmetric `check_main(seg0)` fast-exit
        // must confirm seg 0 via `local_phat_confirm_segment` and preserve both segments.
        let sr = 4_000u32;
        let recap_s = 87.0_f32;
        let b1 = 300.0_f32;
        let total_master_s = 450.0_f32;
        let jump_s = 1.5_f32;
        let subframe_lag_s = 0.015_f32; // 15 ms = 60 samples at 4 kHz (outside ±2 sample fast lag)

        let mut rng = StdRng::seed_from_u64(0x5733_7700);
        let gen = |rng: &mut StdRng, dur_s: f32| -> Vec<f32> {
            let n = (dur_s * sr as f32).round() as usize;
            (0..n).map(|_| rng.gen_range(-0.35_f32..0.35)).collect()
        };

        let recap = gen(&mut rng, recap_s);
        let act1 = gen(&mut rng, b1 - recap_s);
        let act2 = gen(&mut rng, total_master_s - b1);
        let brk = vec![0.0_f32; (jump_s * sr as f32).round() as usize];

        let mut master = Vec::with_capacity(recap.len() + act1.len() + act2.len());
        master.extend_from_slice(&recap);
        master.extend_from_slice(&act1);
        master.extend_from_slice(&act2);

        let mut donor = Vec::with_capacity(act1.len() + brk.len() + act2.len());
        donor.extend_from_slice(&act1);
        donor.extend_from_slice(&brk);
        donor.extend_from_slice(&act2);

        // Claim seg 0 offset off by 15 ms (within 1 frame and within PHAT ±50 ms tolerance),
        // so sample-wise `audit0.passes_fast_pcm()` is false while PHAT confirms strongly.
        let claimed_off0 = -recap_s + subframe_lag_s;
        let off1 = -recap_s + jump_s;

        let seg0 = Segment {
            master_start_s: 0.0,
            master_end_s: b1,
            donor_offset_s: claimed_off0,
        };
        let audit0 = audit_segment_pcm(&master, &donor, sr, seg0, 1.0);
        assert!(
            !audit0.passes_fast_pcm() && !audit0.passes_envelope_pcm(),
            "test precondition: waveform/envelope audit must fail so fast-exit relies on PHAT; got {audit0:?}"
        );
        let (phat_conf, _) = local_phat_confirm_segment(&master, &donor, sr, seg0, 1.0);
        assert!(
            phat_conf >= LEADIN_PHAT_MIN_CONF,
            "test precondition: local PHAT must confirm dominant seg 0; got {phat_conf:.2}"
        );

        let mut map = OffsetMap {
            segments: vec![
                seg0,
                Segment {
                    master_start_s: b1,
                    master_end_s: total_master_s,
                    donor_offset_s: off1,
                },
            ],
            master_duration_s: total_master_s,
            anchor_count: 20,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 90.0,
            valid_master_end_s: total_master_s,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let collapsed = map.collapse_spurious_lead_in_staircase(
            &master,
            &donor,
            sr,
            &[],
            23.976,
            30.0,
            6.0,
            1.0,
        );
        assert_eq!(
            collapsed, 0,
            "dominant seg 0 confirmed by local PHAT must fast-exit without collapsing"
        );
        assert_eq!(map.segments.len(), 2);
        assert!((map.segments[0].donor_offset_s - claimed_off0).abs() < 1e-4);
    }

    #[test]
    fn donor_eof_upper_clamping_in_audit_and_local_phat() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let master_dur_s = 200.0_f32;
        let donor_dur_s = 100.0_f32;
        let off = 10.0_f32; // master [60..90 s] <-> donor [70..100 s]

        let mut rng = StdRng::seed_from_u64(0x0E0F_C1A9);
        let shared_n = (30.0 * sr as f32) as usize;
        let shared: Vec<f32> = (0..shared_n)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();

        // Master: 60 s uncorrelated + 30 s shared (60..90 s) + 110 s tail past Donor EOF.
        let mut master: Vec<f32> = (0..(60.0 * sr as f32) as usize)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();
        master.extend_from_slice(&shared);
        master.extend((0..((master_dur_s - 90.0) * sr as f32) as usize).map(|_| rng.gen_range(-0.35_f32..0.35)));

        // Donor: 70 s uncorrelated + 30 s shared (70..100 s).
        let mut donor: Vec<f32> = (0..((donor_dur_s - 30.0) * sr as f32) as usize)
            .map(|_| rng.gen_range(-0.35_f32..0.35))
            .collect();
        donor.extend_from_slice(&shared);

        // 1. Segment entirely past Donor EOF (donor_t in [130..210 s] > 100 s): zero blocks, zero panic.
        let past_eof = Segment {
            master_start_s: 120.0,
            master_end_s: master_dur_s,
            donor_offset_s: off,
        };
        let past_audit = audit_segment_pcm(&master, &donor, sr, past_eof, 1.0);
        assert_eq!(past_audit.valid_blocks, 0);
        assert_eq!(past_audit.active_blocks, 0);
        assert_eq!(
            local_phat_confirm_segment(&master, &donor, sr, past_eof, 1.0),
            (0.0, 0.0)
        );

        // 2. Segment partially overlapping Donor end (master 60..200 s, valid overlap 60..90 s):
        //    both `audit_segment_pcm` and `local_phat_confirm_segment` clamp to [60..90 s]
        //    and confirm cleanly instead of centering past Donor EOF (128 s -> donor 138 s).
        let partial_eof = Segment {
            master_start_s: 60.0,
            master_end_s: master_dur_s,
            donor_offset_s: off,
        };
        let partial_audit = audit_segment_pcm(&master, &donor, sr, partial_eof, 1.0);
        assert!(
            partial_audit.valid_blocks >= 40 && partial_audit.passes_fast_pcm(),
            "partially overlapping Donor-EOF segment must pass audit inside [60..90s], got {partial_audit:?}"
        );
        let (conf, p2s) = local_phat_confirm_segment(&master, &donor, sr, partial_eof, 1.0);
        assert!(
            conf >= LEADIN_PHAT_MIN_CONF && p2s >= LEADIN_PHAT_MIN_P2S,
            "local_phat_confirm_segment must clamp upper bound to Donor EOF and confirm inside [60..90s]; got conf={conf:.2}, p2s={p2s:.2}"
        );

        // 3. Scaled donor EOF clamping (`donor_scale_ratio != 1.0`) also safely returns empty past EOF.
        let scaled_past = Segment {
            master_start_s: 120.0,
            master_end_s: master_dur_s,
            donor_offset_s: off,
        };
        let scaled_audit = audit_segment_pcm(&master, &donor, sr, scaled_past, 25.0 / 23.976024);
        assert_eq!(scaled_audit.valid_blocks, 0);
        assert_eq!(
            local_phat_confirm_segment(&master, &donor, sr, scaled_past, 25.0 / 23.976024),
            (0.0, 0.0)
        );
    }

    #[test]
    fn rescue_intermediate_monotonic_subsegments_before_extended_scene() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Reproduces the exact Gotham S01E01 ~31:55..32:08 geometry:
        // - Seg A [0..16.0 s] at off_a = -5.0 s (Donor [5..11 s] -> wait: positive donor times!)
        // Use positive donor timeline: Donor duration 50 s, Master duration 57 s.
        // - Master [10.0..26.0 s] = Donor [5.0..21.0 s]   -> off_a  = -5.00 s
        // - Pause  [26.0..27.5 s] (0.50 s extra pause in Master, Donor has 1.00 s quiet [21.0..22.0])
        // - Mid M1 [27.5..29.5 s] = Donor [22.0..24.0 s]  -> off_m1 = -5.50 s (delta -0.50 s)
        // - Pause  [29.5..30.5 s] (0.50 s extra pause in Master, Donor has 0.50 s quiet [24.0..24.5])
        // - Mid M2 [30.5..32.5 s] = Donor [24.5..26.5 s]  -> off_m2 = -6.00 s (delta -0.50 s)
        // - Extended Blu-ray scene [32.5..38.5 s] (6.00 s active Master-only audio, absent from Donor)
        // - Seg B  [38.5..56.5 s] = Donor [26.5..44.5 s]  -> off_b  = -12.00 s (delta -6.00 s from M2, -7.00 s total from A)
        //
        // Initial coarse OffsetMap only knows Seg A (off_a = -5.00) -> Seg B (off_b = -12.00)
        // with coarse boundary near 28.0 s. Without intermediate sub-segment rescue,
        // `dual_edge_seam_lock` fails (first_b - last_a = 12.5 s > L = 7.0 s) and the silence
        // valley at 26..27.5 s drags the 7.0 s extra fill back onto 23..30 s (6 s too early!).
        let sr = 8_000u32;
        let master_dur_s = 56.5_f32;
        let donor_dur_s = 46.0_f32;
        let mut rng = StdRng::seed_from_u64(0x607A_3202);
        let gen_sig = |rng: &mut StdRng, dur_s: f32, amp: f32| -> Vec<f32> {
            let n = (dur_s * sr as f32).round() as usize;
            (0..n).map(|_| rng.gen_range(-amp..amp)).collect()
        };

        let mut donor = vec![0.0_f32; (donor_dur_s * sr as f32).round() as usize];
        let mut master = vec![0.0_f32; (master_dur_s * sr as f32).round() as usize];

        let put = |buf: &mut [f32], t_s: f32, sig: &[f32]| {
            let s0 = (t_s * sr as f32).round() as usize;
            let len = sig.len().min(buf.len().saturating_sub(s0));
            buf[s0..s0 + len].copy_from_slice(&sig[..len]);
        };

        // Seg A: Master [6.0..26.0] <-> Donor [1.0..21.0] (off_a = -5.0)
        let sig_a = gen_sig(&mut rng, 20.0, 0.28);
        put(&mut master, 6.0, &sig_a);
        put(&mut donor, 1.0, &sig_a);

        // M1: Master [27.5..29.5] <-> Donor [22.0..24.0] (off_m1 = -5.5)
        let sig_m1 = gen_sig(&mut rng, 2.0, 0.30);
        put(&mut master, 27.5, &sig_m1);
        put(&mut donor, 22.0, &sig_m1);

        // M2: Master [30.5..32.5] <-> Donor [24.5..26.5] (off_m2 = -6.0)
        let sig_m2 = gen_sig(&mut rng, 2.0, 0.30);
        put(&mut master, 30.5, &sig_m2);
        put(&mut donor, 24.5, &sig_m2);

        // Extended Blu-ray scene: Master [32.5..38.5] (uncorrelated active speech/SFX)
        let sig_ext = gen_sig(&mut rng, 6.0, 0.32);
        put(&mut master, 32.5, &sig_ext);

        // Seg B: Master [38.5..56.0] <-> Donor [26.5..44.0] (off_b = -12.0)
        let sig_b = gen_sig(&mut rng, 17.5, 0.28);
        put(&mut master, 38.5, &sig_b);
        put(&mut donor, 26.5, &sig_b);

        let silences = crate::audio::vad::detect_silence_mono(&master, sr, -35.0, 0.12);
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 28.0,
                    donor_offset_s: -5.0,
                },
                Segment {
                    master_start_s: 28.0,
                    master_end_s: master_dur_s,
                    donor_offset_s: -12.0,
                },
            ],
            master_duration_s: master_dur_s,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 6.0,
            valid_master_end_s: 56.0,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 6.0,
                prev_anchor_window_s: 15.0,
                next_anchor_start_s: 40.0,
                next_anchor_window_s: 15.0,
            }],
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let _traces = map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            7.5,
            1.0,
            -35.0,
            -30.0,
            &silences,
            true,
        );

        // Must rescue both M1 (-5.50) and M2 (-6.00) -> 4 segments total.
        assert_eq!(
            map.segments.len(),
            4,
            "expected Seg A + M1 + M2 + Seg B (4 segments), got {:?}",
            map.segments
        );
        assert!(
            (map.segments[1].donor_offset_s - (-5.5)).abs() < 0.02,
            "expected M1 offset ~-5.50 s, got {}",
            map.segments[1].donor_offset_s
        );
        assert!(
            (map.segments[2].donor_offset_s - (-6.0)).abs() < 0.02,
            "expected M2 offset ~-6.00 s, got {}",
            map.segments[2].donor_offset_s
        );

        // The final boundary (M2 -> Seg B, delta -6.00 s) must lock cleanly onto [32.5..38.5 s]!
        assert!(
            map.is_seam_locked(2),
            "M2 -> Seg B boundary must be dual-edge seam locked after rescuing M1/M2"
        );
        let (t_in, t_out) = map
            .dual_edge_seam(2)
            .expect("M2 -> Seg B must have dual_edge_seam");
        assert!(
            (t_in - 32.5).abs() <= 0.15 && (t_out - 38.5).abs() <= 0.15,
            "expected extended scene seam ~[32.5..38.5], got [{t_in:.3}..{t_out:.3}]"
        );
        assert_eq!(map.boundary_guards.len(), map.segments.len() - 1);
    }

    #[test]
    fn bilateral_fallback_prevents_unlocked_extended_gap_from_invading_seg_a_or_starting_seg_b_early() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // Scenario where NO intermediate sub-segment matches Donor (e.g. replaced/uncorrelated
        // 10.0 s region [26.0..36.0] with a 1.5 s silence pocket at [26.0..27.5] right after
        // Seg A), while `L = off_a - off_b = 5.0 s` (`edge_b - edge_a = 10.0 s > L`).
        // Layer 2 bilateral guard must keep `[boundary - L/2, boundary + L/2]` strictly inside
        // `[26.0..36.0]` (never pulling `t_in < 26.0` into confirmed Seg A or leaving `t_out`
        // at 30.0 s on top of uncorrelated audio!).
        let sr = 8_000u32;
        let master_dur_s = 56.0_f32;
        let donor_dur_s = 46.0_f32;
        let mut rng = StdRng::seed_from_u64(0xB11A_7E8A);
        let gen_sig = |rng: &mut StdRng, dur_s: f32, amp: f32| -> Vec<f32> {
            let n = (dur_s * sr as f32).round() as usize;
            (0..n).map(|_| rng.gen_range(-amp..amp)).collect()
        };

        let mut donor = vec![0.0_f32; (donor_dur_s * sr as f32).round() as usize];
        let mut master = vec![0.0_f32; (master_dur_s * sr as f32).round() as usize];
        let put = |buf: &mut [f32], t_s: f32, sig: &[f32]| {
            let s0 = (t_s * sr as f32).round() as usize;
            let len = sig.len().min(buf.len().saturating_sub(s0));
            buf[s0..s0 + len].copy_from_slice(&sig[..len]);
        };

        // Seg A: Master [6.0..26.0] <-> Donor [1.0..21.0] (off_a = -5.0)
        let sig_a = gen_sig(&mut rng, 20.0, 0.28);
        put(&mut master, 6.0, &sig_a);
        put(&mut donor, 1.0, &sig_a);

        // Decoy silence at [26.0..27.5] + uncorrelated active audio at [27.5..36.0] (Donor has
        // unrelated noise in [21.0..26.0] so no intermediate sub-segment can match).
        let uncorr_m = gen_sig(&mut rng, 8.5, 0.30);
        put(&mut master, 27.5, &uncorr_m);
        let uncorr_d = gen_sig(&mut rng, 5.0, 0.30);
        put(&mut donor, 21.0, &uncorr_d);

        // Seg B: Master [36.0..55.0] <-> Donor [26.0..45.0] (off_b = -10.0, L = 5.0)
        let sig_b = gen_sig(&mut rng, 19.0, 0.28);
        put(&mut master, 36.0, &sig_b);
        put(&mut donor, 26.0, &sig_b);

        let silences = crate::audio::vad::detect_silence_mono(&master, sr, -35.0, 0.12);
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 27.0,
                    donor_offset_s: -5.0,
                },
                Segment {
                    master_start_s: 27.0,
                    master_end_s: master_dur_s,
                    donor_offset_s: -10.0,
                },
            ],
            master_duration_s: master_dur_s,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 6.0,
            valid_master_end_s: 55.0,
            boundary_guards: vec![],
            donor_intro_end_master_s: None,
            diagnostics: AnchorDiagnostics::default(),
        };

        let _traces = map.refine_transitions_with_options(
            &master,
            &donor,
            sr,
            7.5,
            1.0,
            -35.0,
            -30.0,
            &silences,
            true,
        );

        assert_eq!(map.segments.len(), 2, "uncorrelated middle must not rescue false segments");
        let bnd = map.segments[0].master_end_s;
        let t_in = bnd - 2.5;
        let t_out = bnd + 2.5;
        assert!(
            t_in >= 25.75 && t_out <= 36.25,
            "bilateral guard must keep unlocked [t_in={t_in:.2}..t_out={t_out:.2}] inside confirmed [26.0..36.0]"
        );
    }
}
