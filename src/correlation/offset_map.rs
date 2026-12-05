use super::sliding::AnchorPoint;
use crate::error::Result;
use serde::Serialize;
use std::path::Path;
use thiserror::Error;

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
        let total = anchors.len();
        let kept: Vec<AnchorPoint> = anchors
            .iter()
            .copied()
            .filter(|a| a.confidence >= min_confidence)
            .collect();
        let rejected_count = total - kept.len();

        if kept.is_empty() {
            return Err(BuildError::NoUsableAnchors {
                total,
                min_confidence,
            });
        }

        let smoothed = median_filter_offsets(&kept, 5);

        let frame_threshold = 1.0 / frame_rate;
        let mut segments: Vec<Segment> = Vec::new();
        let mut seg_start_s = 0.0_f32;
        let mut current_offset = smoothed[0].offset_s;
        let mut suppressed_jumps = 0usize;

        // A window of length W starting at master time t reports the *dominant* offset
        // across [t, t+W], so a 50/50 split (where the reported offset flips between
        // adjacent anchors) happens at t + W/2 — not at t. Therefore the true transition
        // for the pair (t_a, t_b) lies in (t_a + W/2, t_b + W/2), and the midpoint estimate
        // is (t_a + t_b)/2 + W/2. Failing to add this term puts every coarse boundary
        // exactly W/2 seconds too early.
        let half_window = correlation_window_s * 0.5;
        for w in smoothed.windows(2) {
            let prev = w[0];
            let curr = w[1];
            let jump = curr.offset_s - current_offset;
            let jump_abs = jump.abs();
            if jump_abs <= frame_threshold {
                continue;
            }
            if jump_abs > max_jump_s {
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
                suppressed_jumps += 1;
                continue;
            }
            let boundary = (prev.master_time_s + curr.master_time_s) * 0.5 + half_window;
            let boundary = boundary.min(master_duration_s);
            segments.push(Segment {
                master_start_s: seg_start_s,
                master_end_s: boundary,
                donor_offset_s: current_offset,
            });
            seg_start_s = boundary;
            current_offset = curr.offset_s;
        }
        segments.push(Segment {
            master_start_s: seg_start_s,
            master_end_s: master_duration_s,
            donor_offset_s: current_offset,
        });

        // Anchor at master_time T correlated content over [T, T + window]. The first kept
        // anchor backs from its own start; the last extends evidence one window forward.
        let first_t = kept.first().unwrap().master_time_s;
        let last_t = kept.last().unwrap().master_time_s;
        let valid_master_end_s = (last_t + correlation_window_s).min(master_duration_s);

        Ok(OffsetMap {
            segments,
            master_duration_s,
            anchor_count: kept.len(),
            rejected_count,
            suppressed_jumps,
            valid_master_start_s: first_t,
            valid_master_end_s,
        })
    }

    /// Refine each interior segment boundary in two passes:
    ///
    /// 1. **Coarse pass** — sweep a 4 s-max window at 0.25 s hop across the bracket
    ///    (`±half_hop_s` plus a `FINE_WINDOW_MAX_S` edge buffer). Locates the transition
    ///    zone: where lag_a stops winning and lag_b starts.
    /// 2. **Sub-frame pass** — re-sweep `[last_a_center − 0.5, first_b_center + 0.5]`
    ///    with a 1 s window at 0.05 s hop. Same comparison; pins the boundary to ~50 ms
    ///    (≈ one frame at 24 fps). If sub-frame disagrees with coarse by > 1 s, the
    ///    transition zone is structurally ambiguous and we keep the coarse answer.
    ///
    /// Returns one `BoundaryTrace` per interior boundary so the caller can dump
    /// `transition_traces.json` for offline analysis.
    pub fn refine_transitions(
        &mut self,
        master: &[f32],
        donor: &[f32],
        sample_rate: u32,
        half_hop_s: f32,
    ) -> Vec<BoundaryTrace> {
        self.refine_transitions_with_ratio(master, donor, sample_rate, half_hop_s, 1.0)
    }

    /// Same as [`refine_transitions`], but evaluates the un-resampled `donor` anchor
    /// buffer under a post-correlation drift scale `donor_scale_ratio` (`1.0` when no
    /// deferred drift correction was applied). This keeps sub-frame boundary refinement
    /// accurate across commercial breaks without re-running correlation or resampling
    /// the donor anchor WAV.
    pub fn refine_transitions_with_ratio(
        &mut self,
        master: &[f32],
        donor: &[f32],
        sample_rate: u32,
        half_hop_s: f32,
        donor_scale_ratio: f64,
    ) -> Vec<BoundaryTrace> {
        if self.segments.len() < 2 {
            return Vec::new();
        }
        let mut traces = Vec::with_capacity(self.segments.len() - 1);
        let edge_buffer_s = FINE_WINDOW_MAX_S;
        for i in 0..self.segments.len() - 1 {
            let original = self.segments[i].master_end_s;
            let off_a = self.segments[i].donor_offset_s;
            let off_b = self.segments[i + 1].donor_offset_s;
            let initial_lo = (original - half_hop_s - edge_buffer_s)
                .max(self.segments[i].master_start_s)
                .max(0.0);
            let initial_hi =
                (original + half_hop_s + edge_buffer_s).min(self.segments[i + 1].master_end_s);
            if initial_hi <= initial_lo {
                continue;
            }

            // Adaptive bracket extension: if the first sweep saw only one side win
            // (a `last_a` with no `first_b`, or vice versa) the true cut is past that
            // edge — extend in steps and re-sweep until both sides are seen, the cap
            // is hit, or we run out of segment to extend into.
            let seg_lo_bound = self.segments[i].master_start_s.max(0.0);
            let seg_hi_bound = self.segments[i + 1].master_end_s;
            let mut bracket_lo = initial_lo;
            let mut bracket_hi = initial_hi;
            let mut extended_lo_s = 0.0_f32;
            let mut extended_hi_s = 0.0_f32;
            let coarse = loop {
                let result = refine_one_boundary(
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
                    tracing::info!(
                        boundary = i,
                        from = format!("{:.2}", bracket_hi),
                        to = format!("{:.2}", new_hi),
                        "extending refinement bracket forward (cut past initial bracket_hi)"
                    );
                    bracket_hi = new_hi;
                } else if need_extend_lo
                    && extended_lo_s < BRACKET_EXTEND_MAX_S
                    && bracket_lo > seg_lo_bound
                {
                    let new_lo = (bracket_lo - BRACKET_EXTEND_STEP_S).max(seg_lo_bound);
                    if new_lo >= bracket_lo {
                        break result;
                    }
                    extended_lo_s += bracket_lo - new_lo;
                    tracing::info!(
                        boundary = i,
                        from = format!("{:.2}", bracket_lo),
                        to = format!("{:.2}", new_lo),
                        "extending refinement bracket backward (cut before initial bracket_lo)"
                    );
                    bracket_lo = new_lo;
                } else {
                    break result;
                }
            };

            let bracket_str = format!("[{:.2}, {:.2}]", bracket_lo, bracket_hi);
            let mut chosen_boundary: Option<f32> = coarse.refined_s;
            let mut subframe_refined: Option<f32> = None;
            let mut subframe_trace: Vec<TracePoint> = Vec::new();

            // Sub-frame second pass — only meaningful if the coarse pass found both sides.
            if let (Some(a_center), Some(b_center)) = (coarse.last_a_center, coarse.first_b_center)
            {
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
                    );
                    subframe_trace = sub.trace.clone();
                    if let (Some(sub_r), Some(coarse_r)) = (sub.refined_s, coarse.refined_s) {
                        if (sub_r - coarse_r).abs() <= SUBFRAME_DISAGREEMENT_LIMIT_S {
                            subframe_refined = Some(sub_r);
                            chosen_boundary = Some(sub_r);
                        } else {
                            tracing::warn!(
                                boundary = i,
                                coarse = format!("{:.3}", coarse_r),
                                subframe = format!("{:.3}", sub_r),
                                "sub-frame refinement disagrees with coarse pass by > {SUBFRAME_DISAGREEMENT_LIMIT_S}s — transition zone is ambiguous, keeping coarse"
                            );
                        }
                    }
                }
            }

            match chosen_boundary {
                Some(refined) => {
                    tracing::info!(
                        boundary = i,
                        coarse_s = format!("{:.3}", original),
                        refined_s = format!("{:.3}", refined),
                        shift_s = format!("{:+.3}", refined - original),
                        bracket = %bracket_str,
                        last_a_center_s = coarse
                            .last_a_center
                            .map(|v| format!("{:.3}", v))
                            .unwrap_or_else(|| "—".into()),
                        first_b_center_s = coarse
                            .first_b_center
                            .map(|v| format!("{:.3}", v))
                            .unwrap_or_else(|| "—".into()),
                        subframe_refined_s = subframe_refined
                            .map(|v| format!("{:.3}", v))
                            .unwrap_or_else(|| "—".into()),
                        "transition refined"
                    );
                    self.segments[i].master_end_s = refined;
                    self.segments[i + 1].master_start_s = refined;
                }
                None => {
                    let reason = match (coarse.last_a_center, coarse.first_b_center) {
                        (Some(_), None) => "bracket fell entirely on the pre-cut side — true cut is outside bracket_hi",
                        (None, Some(_)) => "bracket fell entirely on the post-cut side — true cut is outside bracket_lo",
                        (None, None) => "no fine window scored cleanly — possibly silent stretch or non-sharp cut",
                        _ => "unexpected — both sides seen but result was None",
                    };
                    tracing::warn!(
                        boundary = i,
                        coarse_s = format!("{:.3}", original),
                        bracket = %bracket_str,
                        last_a_center_s = coarse
                            .last_a_center
                            .map(|v| format!("{:.3}", v))
                            .unwrap_or_else(|| "—".into()),
                        first_b_center_s = coarse
                            .first_b_center
                            .map(|v| format!("{:.3}", v))
                            .unwrap_or_else(|| "—".into()),
                        reason,
                        "transition refinement inconclusive — keeping coarse boundary"
                    );
                }
            }

            traces.push(BoundaryTrace {
                boundary_idx: i,
                coarse_boundary_s: original,
                bracket_s: (bracket_lo, bracket_hi),
                refined_coarse_s: coarse.refined_s,
                refined_subframe_s: subframe_refined,
                last_a_center_s: coarse.last_a_center,
                first_b_center_s: coarse.first_b_center,
                trace: coarse.trace,
                subframe_trace,
            });
        }
        traces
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
/// - `0.0001` (0.01%) catches subtle clock/FPS drifts (including 23.976 <-> 24.000
///   at ~0.1%) while ignoring quantization noise.
/// - `0.05` (5%) covers PAL/NTSC 23.976 <-> 25.000 (~4.27%).
pub const LINEAR_DRIFT_MIN_SLOPE: f64 = 0.0001;
pub const LINEAR_DRIFT_MAX_SLOPE: f64 = 0.05;

const MIN_VALID_ANCHORS_FOR_DRIFT: usize = 6;
const MIN_DRIFT_SPAN_S: f64 = 30.0;
const MAX_LINEAR_RESIDUAL_MAD_S: f64 = 0.15;
const MIN_RESIDUAL_IMPROVEMENT_FACTOR: f64 = 0.70;
const MAX_RUN_POINTS_FOR_PAIRS: usize = 300;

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
    /// Median absolute residual (seconds) under a per-run constant-offset model.
    pub residual_const_s: f64,
    /// Median absolute residual (seconds) under the linear-drift model.
    pub residual_linear_s: f64,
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

/// Detect consistent linear drift in valid `(master_time, donor_offset)` anchors
/// using a two-stage robust Theil-Sen median estimator.
///
/// Stage 1 computes a short-lag Theil-Sen slope (`1 <= j - i <= 4`) so step jumps
/// from commercial breaks (even multiple monotonic breaks) can be cleanly split
/// into continuous runs. Stage 2 computes the full intra-run Theil-Sen median
/// slope across all pairs within each continuous run, then verifies that the
/// linear model genuinely reduces residuals over a piecewise-constant model and
/// falls within `[0.0001, 0.05]`.
pub fn detect_linear_drift(
    anchors: &[AnchorPoint],
    min_confidence: f32,
) -> Option<LinearDriftEstimate> {
    let mut kept: Vec<AnchorPoint> = anchors
        .iter()
        .copied()
        .filter(|a| {
            a.confidence >= min_confidence
                && a.master_time_s.is_finite()
                && a.offset_s.is_finite()
        })
        .collect();
    if kept.len() < MIN_VALID_ANCHORS_FOR_DRIFT {
        return None;
    }
    kept.sort_by(|a, b| a.master_time_s.total_cmp(&b.master_time_s));

    // Stage 1: short-lag Theil-Sen median slope (immune to commercial-break jumps).
    let mut local_slopes = Vec::with_capacity(kept.len() * 4);
    for i in 0..kept.len() {
        let max_j = (i + 4).min(kept.len() - 1);
        for j in (i + 1)..=max_j {
            let dt = f64::from(kept[j].master_time_s) - f64::from(kept[i].master_time_s);
            if dt > 1e-6 {
                let doff = f64::from(kept[j].offset_s) - f64::from(kept[i].offset_s);
                local_slopes.push(doff / dt);
            }
        }
    }
    let s_local = median_f64(&mut local_slopes)?.clamp(-0.1, 0.1);

    // Split into continuous runs whenever consecutive anchors jump away from s_local.
    let mut runs: Vec<Vec<AnchorPoint>> = Vec::new();
    let mut current_run: Vec<AnchorPoint> = vec![kept[0]];
    for &a in &kept[1..] {
        let prev = *current_run.last().unwrap();
        let dt = f64::from(a.master_time_s) - f64::from(prev.master_time_s);
        let doff = f64::from(a.offset_s) - f64::from(prev.offset_s);
        let jump_tol = 0.25_f64.max(0.005 * dt.max(0.0));
        if dt <= 0.0 || (doff - s_local * dt).abs() > jump_tol {
            if current_run.len() >= 2 {
                runs.push(current_run);
            }
            current_run = vec![a];
        } else {
            current_run.push(a);
        }
    }
    if current_run.len() >= 2 {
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

    // Stage 2: full intra-run Theil-Sen median slope.
    let mut pair_slopes = Vec::new();
    for run in &runs {
        let step = (run.len() / MAX_RUN_POINTS_FOR_PAIRS).max(1);
        let sampled: Vec<AnchorPoint> = run.iter().step_by(step).copied().collect();
        for i in 0..sampled.len() {
            for j in (i + 1)..sampled.len() {
                let dt = f64::from(sampled[j].master_time_s) - f64::from(sampled[i].master_time_s);
                if dt > 1e-6 {
                    let doff = f64::from(sampled[j].offset_s) - f64::from(sampled[i].offset_s);
                    pair_slopes.push(doff / dt);
                }
            }
        }
    }

    let slope = median_f64(&mut pair_slopes)?;
    if !slope.is_finite()
        || slope.abs() < LINEAR_DRIFT_MIN_SLOPE
        || slope.abs() > LINEAR_DRIFT_MAX_SLOPE
    {
        return None;
    }

    // Stage 3: consistency check — linear drift must fit tightly and clearly beat
    // a piecewise-constant offset model across the runs.
    let mut const_residuals = Vec::with_capacity(anchors_used);
    let mut lin_residuals = Vec::with_capacity(anchors_used);
    for run in &runs {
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
    let residual_const_s = median_f64(&mut const_residuals)?;
    let residual_linear_s = median_f64(&mut lin_residuals)?;
    if residual_linear_s > MAX_LINEAR_RESIDUAL_MAD_S {
        return None;
    }
    if residual_const_s <= 1e-6
        || residual_linear_s > residual_const_s * MIN_RESIDUAL_IMPROVEMENT_FACTOR
    {
        return None;
    }

    let ratio = 1.0 / (1.0 + slope);
    if !ratio.is_finite() || ratio <= 0.0 {
        return None;
    }

    Some(LinearDriftEstimate {
        slope,
        ratio,
        anchors_used,
        runs_used: runs.len(),
        residual_const_s,
        residual_linear_s,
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
        });
    }
    out
}

/// Pearson cross-correlation of `master[master_start..+window]` against
/// `donor[master_start + lag..+window]`. Returns NEG_INFINITY if the donor slice
/// would fall outside its buffer.
fn corr_at_lag(
    master: &[f32],
    donor: &[f32],
    master_start: usize,
    lag_samples: i64,
    window: usize,
) -> f32 {
    let donor_start_i = master_start as i64 + lag_samples;
    if donor_start_i < 0 {
        return f32::NEG_INFINITY;
    }
    let donor_start = donor_start_i as usize;
    if master_start + window > master.len() || donor_start + window > donor.len() {
        return f32::NEG_INFINITY;
    }
    let mut sum_ab = 0.0_f64;
    let mut sum_aa = 0.0_f64;
    let mut sum_bb = 0.0_f64;
    for i in 0..window {
        let a = master[master_start + i] as f64;
        let b = donor[donor_start + i] as f64;
        sum_ab += a * b;
        sum_aa += a * a;
        sum_bb += b * b;
    }
    let denom = (sum_aa * sum_bb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (sum_ab / denom) as f32
    }
}

/// Scaled Pearson cross-correlation for evaluating a post-drift-corrected offset
/// `offset_s` directly against the un-resampled `donor` anchor buffer (zero extra
/// RAM, no re-correlation). For sample `k`, un-resampled donor sample position is
/// `(k + offset_s * sample_rate) / donor_scale_ratio`, linearly interpolated.
fn corr_at_lag_scaled(
    master: &[f32],
    donor: &[f32],
    master_start: usize,
    offset_s: f32,
    sample_rate: u32,
    donor_scale_ratio: f64,
    window: usize,
) -> f32 {
    if master_start + window > master.len() || donor.len() < 2 {
        return f32::NEG_INFINITY;
    }
    let inv_ratio = 1.0 / donor_scale_ratio;
    let off_samps = f64::from(offset_s) * f64::from(sample_rate);
    let start_d = (master_start as f64 + off_samps) * inv_ratio;
    let end_d = ((master_start + window - 1) as f64 + off_samps) * inv_ratio;
    if start_d < 0.0 || end_d < 0.0 || (end_d.ceil() as usize) >= donor.len() {
        return f32::NEG_INFINITY;
    }
    let mut sum_ab = 0.0_f64;
    let mut sum_aa = 0.0_f64;
    let mut sum_bb = 0.0_f64;
    for i in 0..window {
        let a = master[master_start + i] as f64;
        let d = ((master_start + i) as f64 + off_samps) * inv_ratio;
        let idx = d.floor() as usize;
        let frac = d - idx as f64;
        let b = donor[idx] as f64 * (1.0 - frac) + donor[idx + 1] as f64 * frac;
        sum_ab += a * b;
        sum_aa += a * a;
        sum_bb += b * b;
    }
    let denom = (sum_aa * sum_bb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (sum_ab / denom) as f32
    }
}

const FINE_WINDOW_MAX_S: f32 = 4.0;
const FINE_WINDOW_MIN_S: f32 = 0.5;
const FINE_HOP_S: f32 = 0.25;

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

/// Parametrized fine sweep over `[bracket_start_s, bracket_end_s]` comparing
/// `corr_at_lag` at `offset_a_s` and `offset_b_s`. The window length is adaptive
/// (clamped between `min_window_s` and `max_window_s`) and the hop is `hop_s`.
#[allow(clippy::too_many_arguments)]
fn refine_one_boundary(
    master: &[f32],
    donor: &[f32],
    sample_rate: u32,
    bracket_start_s: f32,
    bracket_end_s: f32,
    offset_a_s: f32,
    offset_b_s: f32,
    min_window_s: f32,
    max_window_s: f32,
    hop_s: f32,
    donor_scale_ratio: f64,
) -> RefineResult {
    let sr = sample_rate as f32;
    let lag_a = (offset_a_s * sr).round() as i64;
    let lag_b = (offset_b_s * sr).round() as i64;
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
    if lo_samp + window > hi_samp || lo_samp + window > master.len() {
        return RefineResult::default();
    }

    let mut last_a_center: Option<f32> = None;
    let mut first_b_center: Option<f32> = None;
    let mut trace = Vec::new();

    let mut pos = lo_samp;
    while pos + window <= hi_samp.min(master.len()) {
        let center_s = (pos as f32 + window as f32 * 0.5) / sr;
        let (s_a, s_b) = if is_scaled {
            (
                corr_at_lag_scaled(
                    master,
                    donor,
                    pos,
                    offset_a_s,
                    sample_rate,
                    donor_scale_ratio,
                    window,
                ),
                corr_at_lag_scaled(
                    master,
                    donor,
                    pos,
                    offset_b_s,
                    sample_rate,
                    donor_scale_ratio,
                    window,
                ),
            )
        } else {
            (
                corr_at_lag(master, donor, pos, lag_a, window),
                corr_at_lag(master, donor, pos, lag_b, window),
            )
        };
        trace.push(TracePoint {
            master_t_s: center_s,
            s_a,
            s_b,
        });
        if s_a.is_finite() || s_b.is_finite() {
            if s_a >= s_b {
                last_a_center = Some(center_s);
            } else if first_b_center.is_none() {
                first_b_center = Some(center_s);
            }
        }
        pos += hop;
    }

    let refined_s = match (last_a_center, first_b_center) {
        (Some(a), Some(b)) => Some((a + b) * 0.5),
        _ => None,
    };
    RefineResult {
        refined_s,
        last_a_center,
        first_b_center,
        trace,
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
            },
            AnchorPoint {
                master_time_s: 15.0,
                offset_s: 100.0,
                confidence: 1.0,
            }, // outlier
            AnchorPoint {
                master_time_s: 30.0,
                offset_s: 0.5,
                confidence: 50.0,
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
            },
            AnchorPoint {
                master_time_s: 60.0,
                offset_s: 0.5,
                confidence: 50.0, // first kept
            },
            AnchorPoint {
                master_time_s: 240.0,
                offset_s: 0.5,
                confidence: 50.0, // last kept
            },
            AnchorPoint {
                master_time_s: 300.0,
                offset_s: 99.0,
                confidence: 0.5, // dropped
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
                }
            })
            .collect();
        assert!(detect_linear_drift(&huge, 6.0).is_none());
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
        };

        let traces = map.refine_transitions_with_ratio(&master, &donor, sr, 2.5, ratio);
        assert_eq!(traces.len(), 1);
        let refined = map.segments[0].master_end_s;
        assert!(
            (refined - 10.0).abs() < 0.15,
            "scaled refinement should pin cut near 10.0s, got {refined:.3}s"
        );
    }
}
