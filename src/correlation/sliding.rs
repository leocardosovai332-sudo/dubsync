use super::gcc_phat::{
    PhatEngine, PhatResult, PhatWorkspace, FAST_PROBE_DRIFT_S, FAST_PROBE_MIN_WINDOW_S,
    FAST_PROBE_WINDOW_S, SPOT_DRIFT_S, SPOT_MIN_WINDOW_S, SPOT_WINDOW_S,
};
use crate::audio::AnchorSample;
use rayon::prelude::*;
use serde::Serialize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Minimum GCC-PHAT confidence to trust an anchor as a seed / predictor.
const MIN_CONF_FOR_SEED: f32 = 6.0;

/// Minimum peak-to-second ratio required to advance `seed_offset_samps` from a
/// single wide-search anchor. Pure uncorrelated noise across `±60s` at 16 kHz
/// routinely reaches `confidence ≈ 7..9.5` while staying at `p2s ≈ 1.0..1.25`,
/// whereas genuine matches exceed `1.4` (typically `3..50+`).
const SEED_MIN_PEAK_TO_SECOND: f32 = 1.40;

/// Minimum peak-to-second ratio required on BOTH windows of an overlapping
/// fallback pair before advancing `seed_offset_samps` without a `reliable_seed`
/// hit. Prevents 50%-overlapping pure-noise windows (`p2s ≈ 1.00..1.18`, sharing
/// the same half-window of audio and producing `Δoff = 0.000 s`) from
/// self-confirming and driving a runaway seed random walk.
const FALLBACK_PAIR_MIN_P2S: f32 = 1.25;

/// Minimum confidence on at least one window of an overlapping `p2s >= 1.25`
/// fallback pair before advancing `seed_offset_samps`.
const FALLBACK_PAIR_OVERLAP_MIN_CONF: f32 = 9.0;

/// Opening / lead-in expanded drift discovery thresholds. When the normal
/// `±max_drift_s` search finds only noise during the opening minutes (e.g. an
/// exclusive Blu-ray/WEB-DL recap exceeding `--max-drift-s 60`), Tier 3 probes
/// up to `LEADIN_MAX_EXTRA_BANDS` adjacent donor bands reusing the exact same
/// `PhatEngine` and `PhatWorkspace` (zero extra RAM) and accepts an expanded
/// match only when it passes both gates.
const LEADIN_LOCK_CONF: f32 = 12.0;
const LEADIN_LOCK_P2S: f32 = 1.8;
const LEADIN_EXPAND_MIN_HORIZON_S: f32 = 240.0;
const LEADIN_MAX_BACK_BANDS: usize = 2;
const LEADIN_MAX_FWD_BANDS: usize = 1;

/// Global sparse wide-probe parameters for automatic discovery of large initial
/// offsets (e.g. long Blu-ray recaps > `--max-drift-s` such as `-195 s` under
/// `--max-drift-s 60`). Runs on decimated `~1.6 kHz` audio in bounded `<= 260 s`
/// bands (`<= 8 MiB` per worker) across 10 windows in the episode body.
const GLOBAL_PROBE_TARGET_SR: u32 = 1_600;
const GLOBAL_PROBE_NUM_WINDOWS: usize = 10;
const GLOBAL_PROBE_WIN_S: f32 = 12.0;
const GLOBAL_PROBE_MIN_DRIFT_S: f32 = 360.0;
const GLOBAL_PROBE_MAX_DRIFT_S: f32 = 600.0;
const GLOBAL_PROBE_BAND_SPAN_S: f32 = 260.0;
const GLOBAL_PROBE_MIN_CONF: f32 = 8.0;
const GLOBAL_PROBE_MIN_P2S: f32 = 1.5;
const GLOBAL_PROBE_CLUSTER_TOL_S: f32 = 0.50;
const GLOBAL_PROBE_MIN_CLUSTER_HITS: usize = 4;

/// Maximum offset disagreement (seconds) between two consecutive valid anchors
/// required to activate predictive narrow-window correlation (~50 ms).
const PREDICT_AGREE_TOL_S: f32 = 0.050;

/// Half-width (seconds) of the predictive narrow donor search window centered on
/// the predicted offset (`expected_offset ± 2.5s`).
pub const NARROW_DRIFT_S: f32 = 2.5;

/// Minimum GCC-PHAT confidence required to accept a narrow-window correlation
/// immediately without falling back to the full `±max_drift_s` FFT.
const NARROW_ACCEPT_CONF: f32 = 10.0;

/// Minimum ratio between the winning peak and the highest secondary peak
/// (outside the ±20 ms guard) required to accept a narrow-window hit.
/// Completely immune to PSR dilution across silent commercial gaps or sparse
/// impulsive/periodic action audio.
const NARROW_MIN_PEAK_TO_SECOND: f32 = 2.0;

/// Maximum deviation (seconds) from the predicted offset allowed to accept a
/// narrow-window match without wide-search verification. Covers normal jitter
/// and subtle clock/FPS drift (e.g. 24 <-> 23.976 across an entire chunk) while
/// guaranteeing that any jump or commercial-break mismatch verifies against the
/// full `±max_drift_s` range.
const NARROW_MAX_DEV_FROM_PRED_S: f32 = 0.25;

/// Edge guard (seconds) inside the narrow search slice: if the winning peak sits
/// within this margin of a non-EOF slice boundary, fall back to the full search.
const NARROW_EDGE_MARGIN_S: f32 = 0.25;

/// Tight lock requirements on the last two consecutive anchors to enable the
/// 8.0 s Fast Lock-Probe outside the opening 90 s (`anchor_center_s >= 90.0`).
const FAST_PROBE_SEED_MIN_CONF: f32 = 10.0;
const FAST_PROBE_SEED_AGREE_TOL_S: f32 = 0.035;

/// Strict acceptance gates for the 8.0 s Fast Lock-Probe (`expected_offset ± 1.5 s`).
/// Any failure transparently falls back to the full `window_s` narrow/wide path.
const FAST_PROBE_ACCEPT_CONF: f32 = 12.0;
const FAST_PROBE_MIN_PEAK_TO_SECOND: f32 = 2.2;
const FAST_PROBE_EDGE_MARGIN_S: f32 = 0.200;
const FAST_PROBE_MAX_DEV_FROM_PRED_S: f32 = 0.15;

/// Stable lock requirement shared by opening Early-Lock and Tier 0 Dual-Half
/// Spot-Verify: 4 consecutive valid anchors agreeing within `±15 ms` (`0.015 s`)
/// with confidence strictly above the normal `MIN_CONF_FOR_SEED` (`6.0`).
const STABLE_LOCK_CONSECUTIVE: usize = 4;
const STABLE_LOCK_MIN_CONF: f32 = 10.0;
const STABLE_LOCK_AGREE_TOL_S: f32 = 0.015;

/// Strict acceptance gates for Tier 0 Dual-Half Spot-Verify (`4.0 s ± 0.25 s`
/// on both the first and second halves of the window). BOTH halves must exceed
/// these thresholds and agree with each other and `expected_offset` within ±15 ms.
const SPOT_ACCEPT_CONF: f32 = 13.0;
const SPOT_MIN_PEAK_TO_SECOND: f32 = 2.5;
const SPOT_AGREE_TOL_S: f32 = 0.015;
const SPOT_EDGE_MARGIN_S: f32 = 0.050;

/// Silence Pre-Gate floor (`-55 dBFS`, 10 dB quieter than VAD's `-45 dBFS`
/// silence threshold). Master windows whose RMS falls below this floor carry no
/// useful correlation signal (black screens / mute gaps / codec noise floor) and
/// are discarded immediately before triggering `narrow` or `wide` FFTs.
const SILENCE_GATE_MEAN_SQ: f64 = 3.162_277_660_168_379_5e-6; // 10^(-55/10)

/// Opening/recap horizon (seconds) where denser correlation sampling is applied
/// automatically so short 10–25 s cold opens and recaps are resolved accurately
/// even when global `--correlation-window-s` is 20–30 s.
pub const OPENING_DENSE_LIMIT_S: f32 = 90.0;

/// Maximum effective correlation window length (seconds) in the opening 90 s.
pub const OPENING_MAX_WINDOW_S: f32 = 10.0;

/// Maximum effective hop/step (seconds) in the opening 90 s.
pub const OPENING_MAX_HOP_S: f32 = 4.0;

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct AnchorPoint {
    pub master_time_s: f32,
    pub offset_s: f32,
    pub confidence: f32,
    /// Effective correlation window duration (seconds) used for this anchor.
    /// Defaults to 0.0 for legacy/hand-built anchors (treated as the global
    /// `correlation_window_s` by `OffsetMap::build`).
    #[serde(default)]
    pub window_s: f32,
    /// Ratio of winning GCC-PHAT peak to highest secondary peak outside ±20 ms.
    /// Defaults to 0.0 for legacy/synthetic anchors (exempt from `p2s` gating).
    #[serde(default)]
    pub peak_to_second_ratio: f32,
}

impl AnchorPoint {
    /// Effective correlation window duration for this anchor, falling back to
    /// `default_window_s` when `self.window_s <= 0.0`.
    pub fn effective_window_s(self, default_window_s: f32) -> f32 {
        if self.window_s > 0.0 {
            self.window_s
        } else {
            default_window_s
        }
    }
}

/// Diagnostic counters reported by [`correlate_sliding_with_stats`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SlidingStats {
    pub total_windows: usize,
    pub opening_windows: usize,
    pub spot_hits: usize,
    pub spot_fallbacks: usize,
    pub silence_skipped: usize,
    pub fast_probe_hits: usize,
    pub fast_probe_fallbacks: usize,
    pub narrow_hits: usize,
    pub wide_fallbacks: usize,
    pub wide_direct: usize,
}

#[derive(Debug, Clone, Copy)]
struct WindowSpec {
    master_start: usize,
    window_samps: usize,
    window_s: f32,
    is_opening: bool,
}

/// Maximum concurrent large (`main_wide`, FFT length >= 1.5M, ~48 MiB/workspace)
/// `PhatWorkspace` instances in [`FftBufferPool`]. Capping at 3 slots keeps peak
/// RSS comfortably below ~330 MiB on Android/Termux and avoids L3/DRAM thrashing
/// and Cortex-A55 stragglers on 4+4 big.LITTLE SoCs.
const MAIN_WIDE_MAX_WORKSPACES: usize = 3;
const MAIN_WIDE_CAP_MIN_FFT_LEN: usize = 1_500_000;

struct FftPoolState {
    free: Vec<PhatWorkspace>,
    live: usize,
}

/// Scoped pool of per-thread real-FFT work buffers with optional concurrency cap.
///
/// Unlike `thread_local!` storage (which leaks multi-MiB FFT buffers for the
/// entire lifetime of the rayon worker pool), every workspace checked out here is
/// returned to `free` on Drop and freed immediately when `correlate_sliding`
/// finishes, while still being reused across windows, phases (opening -> main),
/// and narrow/wide fallbacks without holding duplicate buffers per thread.
struct FftBufferPool {
    state: Mutex<FftPoolState>,
    avail: Condvar,
    max_live: Option<usize>,
    init_fft_len: usize,
    init_spectrum_len: usize,
    init_scratch_len: usize,
}

impl FftBufferPool {
    fn new_capped(
        init_fft_len: usize,
        init_spectrum_len: usize,
        init_scratch_len: usize,
        max_live: Option<usize>,
    ) -> Self {
        Self {
            state: Mutex::new(FftPoolState {
                free: Vec::new(),
                live: 0,
            }),
            avail: Condvar::new(),
            max_live: max_live.map(|n| n.max(1)),
            init_fft_len,
            init_spectrum_len,
            init_scratch_len,
        }
    }

    fn checkout(&self) -> PooledFftBuffers<'_> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cap) = self.max_live {
            while st.live >= cap {
                st = self.avail.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        st.live += 1;
        let ws = st.free.pop().unwrap_or_else(|| {
            PhatWorkspace::new(
                self.init_fft_len,
                self.init_spectrum_len,
                self.init_scratch_len,
            )
        });
        PooledFftBuffers {
            pool: self,
            ws: Some(ws),
        }
    }
}

struct PooledFftBuffers<'a> {
    pool: &'a FftBufferPool,
    ws: Option<PhatWorkspace>,
}

impl Drop for PooledFftBuffers<'_> {
    fn drop(&mut self) {
        if let Some(ws) = self.ws.take() {
            let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            st.free.push(ws);
            st.live = st.live.saturating_sub(1);
            self.pool.avail.notify_one();
        }
    }
}

/// Build the master-timeline correlation schedule:
/// - In the first `OPENING_DENSE_LIMIT_S` (90 s), automatically uses
///   `min(window_s, 10.0)` and `min(hop_s, 4.0)` when those are finer than the
///   global settings, capturing short cold opens / recaps without inflating the
///   anchor count across the rest of the episode.
/// - From 90 s onward (or from 0 s when global settings are already <= 10s / 4s),
///   uses the global `(window_s, hop_s)`.
fn build_window_schedule(
    master_len: usize,
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
) -> Vec<WindowSpec> {
    let sr = sample_rate as f32;
    let main_window_samps = (window_s * sr).round().max(1.0) as usize;
    let main_hop_samps = (hop_s * sr).round().max(1.0) as usize;

    let open_window_s = window_s.min(OPENING_MAX_WINDOW_S);
    let open_hop_s = hop_s.min(OPENING_MAX_HOP_S);
    let use_dense_opening = open_window_s < window_s || open_hop_s < hop_s;

    let mut schedule = Vec::new();
    if !use_dense_opening {
        if master_len < main_window_samps {
            return schedule;
        }
        let mut pos = 0usize;
        while pos + main_window_samps <= master_len {
            schedule.push(WindowSpec {
                master_start: pos,
                window_samps: main_window_samps,
                window_s,
                is_opening: false,
            });
            pos += main_hop_samps;
        }
        return schedule;
    }

    let open_window_samps = (open_window_s * sr).round().max(1.0) as usize;
    let open_hop_samps = (open_hop_s * sr).round().max(1.0) as usize;
    let open_limit_samps = (OPENING_DENSE_LIMIT_S * sr).round() as usize;

    if master_len < open_window_samps {
        return schedule;
    }

    let mut pos = 0usize;
    while pos < open_limit_samps && pos + open_window_samps <= master_len {
        schedule.push(WindowSpec {
            master_start: pos,
            window_samps: open_window_samps,
            window_s: open_window_s,
            is_opening: true,
        });
        pos += open_hop_samps;
    }

    let mut main_pos = open_limit_samps;
    while main_pos + main_window_samps <= master_len {
        schedule.push(WindowSpec {
            master_start: main_pos,
            window_samps: main_window_samps,
            window_s,
            is_opening: false,
        });
        main_pos += main_hop_samps;
    }

    schedule
}

/// Count how many consecutive trailing anchors (up to `STABLE_LOCK_CONSECUTIVE`)
/// have confidence `>= STABLE_LOCK_MIN_CONF` and mutually agree on the same offset
/// within `STABLE_LOCK_AGREE_TOL_S` (`±15 ms`).
fn consecutive_stable_lock_len(anchors: &[AnchorPoint]) -> usize {
    let mut count = 0usize;
    let mut min_off = f32::INFINITY;
    let mut max_off = f32::NEG_INFINITY;
    for a in anchors.iter().rev().take(STABLE_LOCK_CONSECUTIVE) {
        if a.confidence < STABLE_LOCK_MIN_CONF {
            break;
        }
        let next_min = min_off.min(a.offset_s);
        let next_max = max_off.max(a.offset_s);
        if next_max - next_min > STABLE_LOCK_AGREE_TOL_S {
            break;
        }
        min_off = next_min;
        max_off = next_max;
        count += 1;
    }
    count
}

/// Predict the next donor offset (in samples) for Tier 0 Dual-Half Spot-Verify
/// when at least 4 consecutive prior valid anchors agree within `±15 ms`.
fn predict_stable_lock_offset_samps(anchors: &[AnchorPoint], sr: f32) -> Option<i64> {
    if consecutive_stable_lock_len(anchors) >= STABLE_LOCK_CONSECUTIVE {
        let last = anchors.last()?;
        Some((f64::from(last.offset_s) * f64::from(sr)).round() as i64)
    } else {
        None
    }
}

/// Fast chunked mean-squared energy for the Silence Pre-Gate (`O(N)`, auto-vectorizes
/// via NEON FMLA and takes <0.05 ms for a 25 s window at 16 kHz).
fn slice_mean_sq<S: AnchorSample>(samples: &[S]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for chunk in samples.chunks(1024) {
        let mut acc = 0.0_f32;
        for &s in chunk {
            let v = s.to_f32();
            acc += v * v;
        }
        sum += f64::from(acc);
    }
    sum / samples.len() as f64
}

/// Evaluate one half of Tier 0 Dual-Half Spot-Verify (`4.0 s ± 0.25 s` around
/// `pred_samps`). Returns `Some((offset_s, confidence))` only when the peak passes
/// strict SNR, peak-to-second uniqueness, slice-edge guard, and `±15 ms` agreement
/// with `pred_offset_s`.
#[allow(clippy::too_many_arguments)]
fn eval_spot_half<S: AnchorSample>(
    wide_engine: &PhatEngine,
    master: &[S],
    donor: &[S],
    sub_master_start: usize,
    spot_samps: usize,
    pred_samps: i64,
    pred_offset_s: f32,
    spot_drift_samps: usize,
    spot_donor_samps: usize,
    spot_edge_margin: usize,
    sr: f32,
    ws: &mut PhatWorkspace,
) -> Option<(f32, f32, f32)> {
    let sub_master = &master[sub_master_start..sub_master_start + spot_samps];
    let target: i64 = sub_master_start as i64 + pred_samps - spot_drift_samps as i64;
    let donor_start = target.max(0) as usize;
    let donor_end = (donor_start + spot_donor_samps).min(donor.len());
    if donor_end <= donor_start + spot_samps {
        return None;
    }
    let donor_slice = &donor[donor_start..donor_end];
    let res = wide_engine.locate_spot(sub_master, donor_slice, ws)?;
    if res.confidence < SPOT_ACCEPT_CONF || res.peak_to_second_ratio < SPOT_MIN_PEAK_TO_SECOND {
        return None;
    }
    let max_k = donor_slice.len() - spot_samps;
    let left_ok = donor_start == 0 || res.donor_offset_in_slice > spot_edge_margin;
    let right_ok = donor_end == donor.len()
        || res
            .donor_offset_in_slice
            .saturating_add(spot_edge_margin)
            < max_k;
    if !left_ok || !right_ok {
        return None;
    }
    let donor_index = donor_start as f64 + f64::from(res.donor_offset_exact);
    let offset_samps = donor_index - sub_master_start as f64;
    let offset_s = (offset_samps / f64::from(sr)) as f32;
    if (offset_s - pred_offset_s).abs() > SPOT_AGREE_TOL_S {
        return None;
    }
    Some((offset_s, res.confidence, res.peak_to_second_ratio))
}

/// Predict the next donor offset (in samples) for the 8.0 s Fast Lock-Probe
/// when the last two consecutive anchors are tightly locked (`conf >= 10.0` and
/// `|off_1 - off_2| <= 35 ms`).
fn predict_fast_probe_offset_samps(anchors: &[AnchorPoint], sr: f32) -> Option<i64> {
    if anchors.len() < 2 {
        return None;
    }
    let prev2 = anchors[anchors.len() - 2];
    let prev1 = anchors[anchors.len() - 1];
    if prev1.confidence >= FAST_PROBE_SEED_MIN_CONF
        && prev2.confidence >= FAST_PROBE_SEED_MIN_CONF
        && (prev1.offset_s - prev2.offset_s).abs() <= FAST_PROBE_SEED_AGREE_TOL_S
    {
        Some((f64::from(prev1.offset_s) * f64::from(sr)).round() as i64)
    } else {
        None
    }
}

/// Select a fallback seed offset (seconds) from a chunk that had no single
/// `reliable_seed` (`p2s >= 1.40`) anchor, while defending against 50%-overlapping
/// pure-noise windows self-confirming on a shared half-window (`Δoff = 0.000 s`,
/// `p2s ≈ 1.00..1.18`).
///
/// Accepts ONLY when:
/// 1. Three or more consecutive non-silent windows agree within `PREDICT_AGREE_TOL_S`
///    with `confidence >= MIN_CONF_FOR_SEED` and span at least one full window
///    (`last.master_time_s - first.master_time_s >= first.window_s - 0.5`, so the
///    endpoints share zero audio — handles genuinely periodic audio with low `p2s`), OR
/// 2. Two consecutive non-silent windows agree within `PREDICT_AGREE_TOL_S`, both
///    clear `confidence >= MIN_CONF_FOR_SEED` AND `p2s >= FALLBACK_PAIR_MIN_P2S`,
///    AND either do not overlap or at least one clears `FALLBACK_PAIR_OVERLAP_MIN_CONF`.
fn select_fallback_seed_offset_s(chunk: &[(AnchorPoint, bool, bool, f32)]) -> Option<(f32, f32)> {
    // Path 1: Independent non-overlapping run (>= 3 agreeing windows spanning >= 1 full window).
    if chunk.len() >= 3 {
        let mut run_end = chunk.len();
        while run_end >= 3 {
            let last_idx = run_end - 1;
            let (last_a, _, last_silent, _) = chunk[last_idx];
            if last_silent || last_a.confidence < MIN_CONF_FOR_SEED {
                run_end -= 1;
                continue;
            }
            let mut run_start = last_idx;
            while run_start > 0 {
                let (cand, _, cand_silent, _) = chunk[run_start - 1];
                if cand_silent
                    || cand.confidence < MIN_CONF_FOR_SEED
                    || (cand.offset_s - last_a.offset_s).abs() > PREDICT_AGREE_TOL_S
                {
                    break;
                }
                run_start -= 1;
            }
            let run_len = last_idx - run_start + 1;
            let first_a = chunk[run_start].0;
            let min_span = (first_a.window_s - 0.5).max(0.0);
            if run_len >= 3 && (last_a.master_time_s - first_a.master_time_s) >= min_span {
                return Some((last_a.offset_s, last_a.master_time_s));
            }
            run_end = run_start;
        }
    }

    // Path 2: p2s-gated agreeing pair (non-overlapping OR at least one strong peak).
    chunk.windows(2).rev().find_map(|w| {
        let (a, _, a_silent, a_p2s) = w[0];
        let (b, _, b_silent, b_p2s) = w[1];
        if a_silent || b_silent {
            return None;
        }
        if a.confidence < MIN_CONF_FOR_SEED
            || b.confidence < MIN_CONF_FOR_SEED
            || (a.offset_s - b.offset_s).abs() > PREDICT_AGREE_TOL_S
        {
            return None;
        }
        if a_p2s < FALLBACK_PAIR_MIN_P2S || b_p2s < FALLBACK_PAIR_MIN_P2S {
            return None;
        }
        let non_overlapping = (b.master_time_s - a.master_time_s) >= (a.window_s - 0.5).max(0.0);
        let strong_overlap = a.confidence >= FALLBACK_PAIR_OVERLAP_MIN_CONF
            || b.confidence >= FALLBACK_PAIR_OVERLAP_MIN_CONF;
        if non_overlapping || strong_overlap {
            Some((b.offset_s, b.master_time_s))
        } else {
            None
        }
    })
}

/// Predict the next donor offset (in samples) when the last two consecutive
/// anchors are both high-confidence and agree within `PREDICT_AGREE_TOL_S` (~50 ms).
fn predict_offset_samps(anchors: &[AnchorPoint], sr: f32) -> Option<i64> {
    if anchors.len() < 2 {
        return None;
    }
    let prev2 = anchors[anchors.len() - 2];
    let prev1 = anchors[anchors.len() - 1];
    if prev1.confidence >= MIN_CONF_FOR_SEED
        && prev2.confidence >= MIN_CONF_FOR_SEED
        && (prev1.offset_s - prev2.offset_s).abs() <= PREDICT_AGREE_TOL_S
    {
        Some((f64::from(prev1.offset_s) * f64::from(sr)).round() as i64)
    } else {
        None
    }
}

/// Sliding-window GCC-PHAT correlation between two mono anchor signals at the same sample rate.
///
/// Strategy:
/// - Denser sampling in the opening 90 s (`min(window_s, 10s)`, `min(hop_s, 4s)`)
///   so short cold opens and recaps are accurately resolved without inflating the
///   anchor count over the rest of the episode.
/// - Predictive narrow-window correlation (`expected_offset ± 2.5s`) whenever at
///   least two consecutive prior valid anchors agree within ~50 ms, using a smaller
///   FFT plan while reusing the same per-thread [`PhatWorkspace`]. Any low-confidence
///   or edge-ambiguous narrow result transparently falls back to the full `±max_drift_s`
///   search with zero loss of recall.
/// - Process in chunks via `rayon::par_iter` while updating the adaptive seed offset
///   between chunks so accumulated drift > `max_drift_s` still tracks.
///
/// `progress` is called with `fraction` in `[0.0, 1.0]` after each window.
pub fn correlate_sliding<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
    max_drift_s: f32,
    progress: &(dyn Fn(f32) + Sync),
) -> Vec<AnchorPoint> {
    correlate_sliding_with_silent_flags(
        master,
        donor,
        sample_rate,
        window_s,
        hop_s,
        max_drift_s,
        progress,
    )
    .0
}

/// Same as [`correlate_sliding`], also returning a lightweight per-window flag
/// vector (`len == anchors.len()`) marking windows skipped by the Silence
/// Pre-Gate (`< -55 dBFS RMS`).
pub fn correlate_sliding_with_silent_flags<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
    max_drift_s: f32,
    progress: &(dyn Fn(f32) + Sync),
) -> (Vec<AnchorPoint>, Vec<bool>) {
    correlate_sliding_with_options(
        master,
        donor,
        sample_rate,
        window_s,
        hop_s,
        max_drift_s,
        false,
        progress,
    )
}

/// Sliding-window correlation with extended-scene tracking (`allow_extended_scenes`):
/// when enabled (`--fill-extended-scenes`), Tier-3 wide fallback scans adjacent
/// bounded donor bands up to ±180 s relative to the active segment offset whenever
/// a long extended cut pushes the next segment past `±max_drift_s`, preventing
/// cumulative drift across multiple extended scenes from losing subsequent segments.
#[allow(clippy::too_many_arguments)]
pub fn correlate_sliding_with_options<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
    max_drift_s: f32,
    allow_extended_scenes: bool,
    progress: &(dyn Fn(f32) + Sync),
) -> (Vec<AnchorPoint>, Vec<bool>) {
    let (anchors, stats, silent_flags) = correlate_sliding_full(
        master,
        donor,
        sample_rate,
        window_s,
        hop_s,
        max_drift_s,
        true,
        allow_extended_scenes,
        progress,
    );
    tracing::info!(
        total_windows = stats.total_windows,
        opening_windows = stats.opening_windows,
        spot_hits = stats.spot_hits,
        spot_fallbacks = stats.spot_fallbacks,
        silence_skipped = stats.silence_skipped,
        fast_probe_hits = stats.fast_probe_hits,
        fast_probe_fallbacks = stats.fast_probe_fallbacks,
        narrow_hits = stats.narrow_hits,
        wide_fallbacks = stats.wide_fallbacks,
        wide_direct = stats.wide_direct,
        "sliding correlation complete"
    );
    (anchors, silent_flags)
}

/// Boxcar-decimate `src` by `decim` (`>= 1`) into `dst` (reusing allocation).
fn decimate_boxcar_into<S: AnchorSample>(src: &[S], decim: usize, dst: &mut Vec<f32>) {
    dst.clear();
    if decim <= 1 {
        dst.reserve(src.len());
        dst.extend(src.iter().map(|&s| s.to_f32()));
        return;
    }
    let out_len = src.len() / decim;
    dst.reserve(out_len);
    let inv = 1.0_f32 / decim as f32;
    for chunk in src.chunks_exact(decim) {
        let mut sum = 0.0_f32;
        for &s in chunk {
            sum += s.to_f32();
        }
        dst.push(sum * inv);
    }
}

/// Sparse wide-range global plateau probe (`±360 s`, or wider when duration delta
/// demands it) distributed across the middle/back body (`18%..85%`) of the episode
/// using decimated `~1.6 kHz` audio in bounded `<= 260 s` bands (`<= 8 MiB` FFT
/// workspace per worker).
///
/// Discovers cohesive global episode offsets far outside `--max-drift-s` (e.g. a
/// 3.5-minute Blu-ray recap producing `-195.08 s` under `--max-drift-s 60`) in
/// `< 0.25 s` so sliding correlation can re-anchor from the first common scene
/// without requiring manual `--max-drift-s` tuning.
pub(crate) fn probe_global_dominant_offset<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    window_s: f32,
    max_drift_s: f32,
) -> Option<f32> {
    if sample_rate == 0 || master.is_empty() || donor.is_empty() {
        return None;
    }
    let sr = sample_rate as f32;
    let master_dur_s = master.len() as f32 / sr;
    let donor_dur_s = donor.len() as f32 / sr;

    let probe_win_s = GLOBAL_PROBE_WIN_S
        .min(window_s.max(4.0))
        .min(master_dur_s * 0.15)
        .max(4.0);
    if master_dur_s < probe_win_s * 3.0 || donor_dur_s < probe_win_s * 2.0 {
        return None;
    }

    let decim = (sample_rate / GLOBAL_PROBE_TARGET_SR).max(1) as usize;
    let probe_sr = (sample_rate / decim as u32).max(1);
    let probe_sr_f = probe_sr as f32;
    let win_samps_full = (probe_win_s * sr).round() as usize;
    let win_samps_dec = win_samps_full / decim;
    if win_samps_dec < 64 || win_samps_full > master.len() {
        return None;
    }

    let dur_diff_s = (master_dur_s - donor_dur_s).abs();
    let probe_drift_s = GLOBAL_PROBE_MIN_DRIFT_S
        .max(max_drift_s * 3.0)
        .max(dur_diff_s + 120.0)
        .min(GLOBAL_PROBE_MAX_DRIFT_S)
        .min(master_dur_s.max(donor_dur_s));

    let band_span_s = GLOBAL_PROBE_BAND_SPAN_S
        .min(2.0 * probe_drift_s + probe_win_s)
        .max(probe_win_s * 2.0);
    let band_samps_dec = ((band_span_s * probe_sr_f).round() as usize).max(win_samps_dec + 64);
    let band_step_s = (band_span_s - probe_win_s).max(probe_win_s);

    // Distribute 10 probe windows evenly across [18% .. 85%] of master duration.
    let start_lo_s = (master_dur_s * 0.18).min((master_dur_s - probe_win_s).max(0.0));
    let start_hi_s = (master_dur_s * 0.85 - probe_win_s).max(start_lo_s);
    let n_probes = GLOBAL_PROBE_NUM_WINDOWS;
    let mut probe_starts: Vec<usize> = Vec::with_capacity(n_probes);
    for i in 0..n_probes {
        let frac = if n_probes > 1 {
            i as f32 / (n_probes - 1) as f32
        } else {
            0.5
        };
        let t_s = start_lo_s + frac * (start_hi_s - start_lo_s);
        let s0 = ((t_s * sr).round() as usize).min(master.len() - win_samps_full);
        if slice_mean_sq(&master[s0..s0 + win_samps_full]) >= SILENCE_GATE_MEAN_SQ {
            probe_starts.push(s0);
        }
    }
    if probe_starts.len() < 3 {
        return None;
    }

    let engine = PhatEngine::new(win_samps_dec, band_samps_dec, probe_sr);
    let fft_len = engine.fft_len();
    let spec_len = engine.spectrum_len();
    let scratch_len = engine.scratch_len();

    let hits: Vec<(f32, f32)> = probe_starts
        .par_iter()
        .filter_map(|&master_start| {
            let mut time_buf = vec![0.0_f32; fft_len];
            let mut master_spec = vec![realfft::num_complex::Complex::new(0.0_f32, 0.0); spec_len];
            let mut donor_spec = vec![realfft::num_complex::Complex::new(0.0_f32, 0.0); spec_len];
            let mut scratch = vec![realfft::num_complex::Complex::new(0.0_f32, 0.0); scratch_len];
            let mut master_dec = Vec::with_capacity(win_samps_dec);
            let mut donor_dec = Vec::with_capacity(band_samps_dec);

            decimate_boxcar_into(
                &master[master_start..master_start + win_samps_full],
                decim,
                &mut master_dec,
            );
            if master_dec.len() < win_samps_dec {
                return None;
            }
            master_dec.truncate(win_samps_dec);
            engine.prepare_master_spectrum(
                &master_dec,
                &mut time_buf,
                &mut master_spec,
                &mut scratch,
            );

            let m_t_s = master_start as f32 / sr;
            let search_lo_s = (m_t_s - probe_drift_s).max(0.0);
            let search_hi_s = (m_t_s + probe_drift_s + probe_win_s).min(donor_dur_s);
            if search_hi_s <= search_lo_s + probe_win_s {
                return None;
            }

            let mut best: Option<(f32, f32, f32)> = None; // (conf, p2s, offset_s)
            let mut band_lo_s = search_lo_s;
            while band_lo_s + probe_win_s < search_hi_s {
                let band_hi_s = (band_lo_s + band_span_s).min(search_hi_s);
                let d_lo = ((band_lo_s * sr).round() as usize).min(donor.len());
                let d_hi = ((band_hi_s * sr).round() as usize).min(donor.len());
                let full_avail = d_hi.saturating_sub(d_lo);
                if full_avail >= win_samps_full {
                    let capped_full = full_avail.min(band_samps_dec * decim);
                    decimate_boxcar_into(&donor[d_lo..d_lo + capped_full], decim, &mut donor_dec);
                    if donor_dec.len() >= win_samps_dec {
                        if donor_dec.len() > band_samps_dec {
                            donor_dec.truncate(band_samps_dec);
                        }
                        let res = engine.locate_with_master_spectrum(
                            win_samps_dec,
                            &master_spec,
                            &donor_dec,
                            &mut time_buf,
                            &mut donor_spec,
                            &mut scratch,
                        );
                        let donor_pos_full =
                            d_lo as f64 + f64::from(res.donor_offset_exact) * decim as f64;
                        let off_s = ((donor_pos_full - master_start as f64) / f64::from(sr)) as f32;
                        let is_better = match best {
                            None => true,
                            Some((b_conf, _, _)) => res.confidence > b_conf,
                        };
                        if is_better {
                            best = Some((res.confidence, res.peak_to_second_ratio, off_s));
                        }
                    }
                }
                if band_hi_s >= search_hi_s - 0.01 {
                    break;
                }
                band_lo_s += band_step_s;
            }

            let (conf, p2s, off_s) = best?;
            if conf >= GLOBAL_PROBE_MIN_CONF && p2s >= GLOBAL_PROBE_MIN_P2S {
                Some((off_s, conf))
            } else {
                None
            }
        })
        .collect();

    let min_hits = if probe_starts.len() <= 5 {
        3
    } else {
        GLOBAL_PROBE_MIN_CLUSTER_HITS
    };
    if hits.len() < min_hits {
        return None;
    }

    let mut sorted = hits;
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_l = 0usize;
    let mut best_r = 0usize;
    let mut best_count = 0usize;
    let mut best_conf_sum = 0.0_f32;
    let mut l = 0usize;
    for r in 0..sorted.len() {
        while sorted[r].0 - sorted[l].0 > GLOBAL_PROBE_CLUSTER_TOL_S {
            l += 1;
        }
        let cnt = r - l + 1;
        let conf_sum: f32 = sorted[l..=r].iter().map(|&(_, c)| c).sum();
        if cnt > best_count || (cnt == best_count && conf_sum > best_conf_sum) {
            best_count = cnt;
            best_conf_sum = conf_sum;
            best_l = l;
            best_r = r;
        }
    }

    if best_count < min_hits || (best_count as f32 / sorted.len() as f32) < 0.40 {
        return None;
    }
    let mid = (best_l + best_r) / 2;
    let median_off = if best_count % 2 == 1 {
        sorted[mid].0
    } else {
        0.5 * (sorted[mid].0 + sorted[mid + 1].0)
    };
    Some(median_off)
}

/// Returns `true` when the opening group shows signs of an unmapped recap or
/// large initial offset outside `±max_drift_s` (high offset dispersion, lack of
/// clean lock, late/large lock, or major master/donor duration discrepancy).
fn opening_needs_global_probe(
    anchors: &[AnchorPoint],
    early_locked: bool,
    master_dur_s: f32,
    donor_dur_s: f32,
    max_drift_s: f32,
) -> bool {
    if (master_dur_s - donor_dur_s).abs() > max_drift_s * 0.75 {
        return true;
    }
    if !early_locked {
        return true;
    }
    let valid: Vec<AnchorPoint> = anchors
        .iter()
        .copied()
        .filter(|a| a.confidence >= MIN_CONF_FOR_SEED)
        .collect();
    if valid.len() < STABLE_LOCK_CONSECUTIVE {
        return true;
    }
    let locked_off = valid.last().unwrap().offset_s;
    if locked_off.abs() > max_drift_s * 0.5 {
        return true;
    }
    let agreeing = valid
        .iter()
        .filter(|a| (a.offset_s - locked_off).abs() <= 0.25)
        .count();
    if (agreeing as f32 / valid.len() as f32) < 0.60 {
        return true;
    }
    let first_agree_t = valid
        .iter()
        .find(|a| (a.offset_s - locked_off).abs() <= 0.25)
        .map(|a| a.master_time_s)
        .unwrap_or(f32::INFINITY);
    first_agree_t > 30.0
}

/// Core sliding-window correlation returning both anchors and search statistics.
/// `enable_predictive` is exposed for unit tests to verify equivalence against
/// full-wide-only correlation.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn correlate_sliding_with_stats<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
    max_drift_s: f32,
    enable_predictive: bool,
    progress: &(dyn Fn(f32) + Sync),
) -> (Vec<AnchorPoint>, SlidingStats) {
    let (anchors, stats, _) = correlate_sliding_full(
        master,
        donor,
        sample_rate,
        window_s,
        hop_s,
        max_drift_s,
        enable_predictive,
        false,
        progress,
    );
    (anchors, stats)
}

const EXTENDED_SCENE_MAX_SINGLE_JUMP_S: f32 = 180.0;

/// Run Tier 3 wide GCC-PHAT across the normal `±max_drift_s` band plus any
/// global-plateau hint, backward, or forward expanded bands for one `master_slice`.
///
/// Computes the forward R2C spectrum of `master_slice` lazily at most once into
/// `ws` (`PhatEngine::prepare_master_in_workspace`) and reuses it across every
/// band (`PhatEngine::locate_with_prepared_master`) with zero extra allocations.
#[allow(clippy::too_many_arguments)]
fn search_tier3_wide_bands<S: AnchorSample>(
    wide_engine: &PhatEngine,
    master_slice: &[S],
    donor: &[S],
    spec: WindowSpec,
    seed_offset_samps: i64,
    active_global_hint: Option<i64>,
    drift_samps: usize,
    wide_donor_samps: usize,
    max_drift_s: f32,
    leadin_horizon_samps: usize,
    leadin_fwd_horizon_samps: usize,
    has_locked_pred: bool,
    allow_extended_scenes: bool,
    ws: &mut PhatWorkspace,
) -> Option<(PhatResult, usize)> {
    let mut master_prepared = false;
    let mut locate_band = |donor_slice: &[S]| -> PhatResult {
        if !master_prepared {
            wide_engine.prepare_master_in_workspace(master_slice, ws);
            master_prepared = true;
        }
        wide_engine.locate_with_prepared_master(master_slice.len(), donor_slice, ws)
    };

    let target_start: i64 = spec.master_start as i64 + seed_offset_samps - drift_samps as i64;
    let donor_start = target_start.max(0) as usize;
    let donor_end = (donor_start + wide_donor_samps).min(donor.len());

    let mut best_res: Option<(PhatResult, usize)> = None;
    if donor_end > donor_start + spec.window_samps {
        let donor_slice = &donor[donor_start..donor_end];
        let res = locate_band(donor_slice);
        best_res = Some((res, donor_start));
    }

    let is_strong_lock = |r: &PhatResult| {
        r.confidence >= LEADIN_LOCK_CONF && r.peak_to_second_ratio >= LEADIN_LOCK_P2S
    };

    // Global plateau re-anchoring: if the sparse wide probe discovered
    // a global dominant episode plateau outside `±max_drift_s` from the
    // current seed, check the `±max_drift_s` band centered on that hint
    // (reusing `wide_engine` and `ws`, zero extra RAM) as soon as the
    // master window reaches the donor timeline for that plateau.
    if let Some(hint_samps) = active_global_hint {
        if (hint_samps - seed_offset_samps).abs() > (drift_samps as i64 / 2)
            && spec.master_start as i64 + hint_samps + (drift_samps as i64) >= 0
        {
            let hint_target: i64 = spec.master_start as i64 + hint_samps - drift_samps as i64;
            let h_start = hint_target.max(0) as usize;
            let h_end = (h_start + wide_donor_samps).min(donor.len());
            if h_end > h_start + spec.window_samps {
                let cand = locate_band(&donor[h_start..h_end]);
                let cand_strong = is_strong_lock(&cand);
                let normal_strong = best_res.as_ref().is_some_and(|(b, _)| is_strong_lock(b));
                if (cand_strong && !normal_strong)
                    || best_res
                        .as_ref()
                        .map_or(true, |(b, _)| cand.confidence > b.confidence)
                {
                    best_res = Some((cand, h_start));
                }
            }
        }
    }

    // Opening / lead-in expanded drift fallback: if the opening minutes
    // have not yet locked (or normal `±max_drift_s` found only noise),
    // probe adjacent unsearched donor bands reusing the exact same
    // `wide_engine` and `ws` (zero extra RAM). Checking the unsearched
    // backward band `donor[0..donor_start]` whenever `donor_start > 0`
    // and `!has_locked_pred` also prevents repeating theme-song riffs
    // inside `[donor_start..]` from masking a far stronger true onset
    // near `donor = 0` (e.g. a 70 s Blu-ray recap with `--max-drift-s 60`).
    let normal_is_strong = best_res.as_ref().is_some_and(|(r, _)| is_strong_lock(r));
    let want_opening_bands = spec.master_start <= leadin_horizon_samps
        && (!normal_is_strong || (!has_locked_pred && donor_start > 0));
    let want_extended_bands = allow_extended_scenes && !normal_is_strong;
    if want_opening_bands || want_extended_bands {
        let band_step = wide_donor_samps.saturating_sub(spec.window_samps).max(1);
        let ext_bands = (((EXTENDED_SCENE_MAX_SINGLE_JUMP_S - max_drift_s).max(0.0))
            / (2.0 * max_drift_s).max(1.0))
        .ceil()
        .clamp(1.0, 4.0) as usize;
        let max_back_bands = if want_opening_bands {
            LEADIN_MAX_BACK_BANDS.max(ext_bands)
        } else {
            ext_bands
        };
        // Backward bands: catch Master exclusive recap or extended scene > max_drift_s.
        let mut cur_lo = donor_start.min(donor.len());
        for _ in 0..max_back_bands {
            if cur_lo == 0 {
                break;
            }
            let band_hi = (cur_lo + spec.window_samps).min(donor.len());
            let band_lo = cur_lo.saturating_sub(band_step);
            if band_hi > band_lo + spec.window_samps {
                let cand_slice = &donor[band_lo..band_hi];
                let cand = locate_band(cand_slice);
                if is_strong_lock(&cand)
                    && best_res
                        .as_ref()
                        .map_or(true, |(b, _)| cand.confidence > b.confidence)
                {
                    best_res = Some((cand, band_lo));
                    break;
                }
            }
            cur_lo = band_lo;
        }
        // Forward band: catch Donor exclusive recap or extra scene > max_drift_s.
        let allow_fwd = (want_opening_bands && spec.master_start <= leadin_fwd_horizon_samps)
            || want_extended_bands;
        if !best_res.as_ref().is_some_and(|(r, _)| is_strong_lock(r)) && allow_fwd {
            let max_fwd_bands = if want_opening_bands {
                LEADIN_MAX_FWD_BANDS.max(ext_bands.min(2))
            } else {
                ext_bands.min(2)
            };
            let mut cur_hi = donor_end;
            for _ in 0..max_fwd_bands {
                if cur_hi >= donor.len() {
                    break;
                }
                let band_lo = cur_hi.saturating_sub(spec.window_samps);
                let band_hi = (band_lo + wide_donor_samps).min(donor.len());
                if band_hi > band_lo + spec.window_samps {
                    let cand_slice = &donor[band_lo..band_hi];
                    let cand = locate_band(cand_slice);
                    if is_strong_lock(&cand)
                        && best_res
                            .as_ref()
                            .map_or(true, |(b, _)| cand.confidence > b.confidence)
                    {
                        best_res = Some((cand, band_lo));
                        break;
                    }
                }
                cur_hi = band_hi;
            }
        }
    }

    best_res
}

#[allow(clippy::too_many_arguments)]
fn correlate_sliding_full<S: AnchorSample>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
    max_drift_s: f32,
    enable_predictive: bool,
    allow_extended_scenes: bool,
    progress: &(dyn Fn(f32) + Sync),
) -> (Vec<AnchorPoint>, SlidingStats, Vec<bool>) {
    let sr = sample_rate as f32;
    let schedule = build_window_schedule(master.len(), sample_rate, window_s, hop_s);
    let total_windows = schedule.len();

    if total_windows == 0 {
        tracing::warn!("master shorter than correlation window; skipping correlation");
        progress(1.0);
        return (Vec::new(), SlidingStats::default(), Vec::new());
    }

    let opening_end = schedule.partition_point(|w| w.is_opening);
    let drift_samps = (max_drift_s * sr).round() as usize;
    let narrow_drift_samps = (NARROW_DRIFT_S.min(max_drift_s) * sr).round() as usize;
    let req_edge_margin = (NARROW_EDGE_MARGIN_S * sr).round() as usize;
    let probe_samps = (FAST_PROBE_WINDOW_S * sr).round().max(1.0) as usize;
    let probe_drift_samps = (FAST_PROBE_DRIFT_S.min(max_drift_s) * sr).round() as usize;
    let probe_donor_samps = probe_samps + 2 * probe_drift_samps;
    let probe_edge_margin = (FAST_PROBE_EDGE_MARGIN_S * sr).round() as usize;
    let spot_samps = (SPOT_WINDOW_S * sr).round().max(1.0) as usize;
    let spot_drift_samps = (SPOT_DRIFT_S.min(max_drift_s) * sr).round() as usize;
    let spot_donor_samps = spot_samps + 2 * spot_drift_samps;
    let spot_edge_margin = (SPOT_EDGE_MARGIN_S * sr).round() as usize;

    let main_window_samps = (window_s * sr).round().max(1.0) as usize;
    let main_hop_samps = (hop_s * sr).round().max(1.0) as usize;
    let open_hop_s = hop_s.min(OPENING_MAX_HOP_S);
    let open_hop_samps = (open_hop_s * sr).round().max(1.0) as usize;
    let open_limit_samps = (OPENING_DENSE_LIMIT_S * sr).round() as usize;
    let leadin_horizon_samps = ((max_drift_s * 3.0).max(LEADIN_EXPAND_MIN_HORIZON_S) * sr)
        .round()
        .max(0.0) as usize;
    let leadin_fwd_horizon_samps = ((max_drift_s * 1.5).max(OPENING_DENSE_LIMIT_S) * sr)
        .round()
        .max(0.0) as usize;

    let master_dur_s = master.len() as f32 / sr;
    let donor_dur_s = donor.len() as f32 / sr;

    let steady_chunk_size = rayon::current_num_threads().max(1) * 2;
    let bootstrap_chunk_size = rayon::current_num_threads().clamp(2, 4);

    let mut anchors: Vec<AnchorPoint> = Vec::with_capacity(total_windows);
    let mut silent_flags: Vec<bool> = Vec::with_capacity(total_windows);
    let mut seed_offset_samps: i64 = 0;
    // Persistent plateau seed used for strict Tier 1 Fast Lock-Probe pre-checks
    // after intermittent dialog/no-match windows break the consecutive-2 streak
    // (e.g. cross-language movies). Updated only once a plateau has confirmed
    // `>= 2` agreeing reliable anchors, and gated strictly (`conf >= 12.0`,
    // `p2s >= 2.2`, `|dev| <= 0.15 s`) so any real cut falls through to Wide FFT.
    let mut last_reliable_seed: Option<i64> = None;
    let mut prev_reliable_offset_s: Option<f32> = None;
    let mut global_hint_samps: Option<i64> = None;
    let mut global_probe_attempted = false;

    let total_windows_est = AtomicUsize::new(total_windows);
    let done = AtomicUsize::new(0);
    let spot_hits = AtomicUsize::new(0);
    let spot_fallbacks = AtomicUsize::new(0);
    let silence_skipped = AtomicUsize::new(0);
    let fast_probe_hits = AtomicUsize::new(0);
    let fast_probe_fallbacks = AtomicUsize::new(0);
    let narrow_hits = AtomicUsize::new(0);
    let wide_fallbacks = AtomicUsize::new(0);
    let wide_direct = AtomicUsize::new(0);

    let report = |done: &AtomicUsize| {
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        let denom = total_windows_est.load(Ordering::Relaxed).max(1);
        let frac = (n as f32 / denom as f32).min(1.0);
        progress(frac);
    };

    // Single reusable workspace pool shared across opening and main groups.
    // Sized directly from `next_smooth_even_len` without instantiating a throwaway
    // `PhatEngine` (which previously leaked ~4.7 MiB of unused opening-narrow
    // twiddle tables in `REAL_FFT_PLANNER`).
    let first_win_samps = schedule[0].window_samps;
    let init_donor_samps = if enable_predictive && narrow_drift_samps < drift_samps {
        first_win_samps + 2 * narrow_drift_samps
    } else {
        first_win_samps + 2 * drift_samps
    };
    let init_fft_len =
        crate::correlation::gcc_phat::next_smooth_even_len(first_win_samps + init_donor_samps);
    let main_win_samps = (window_s * sr).round().max(1.0) as usize;
    let main_wide_fft_len =
        crate::correlation::gcc_phat::next_smooth_even_len(2 * main_win_samps + 2 * drift_samps);
    let pool_max_live = if main_wide_fft_len >= MAIN_WIDE_CAP_MIN_FFT_LEN {
        Some(MAIN_WIDE_MAX_WORKSPACES)
    } else {
        None
    };
    let pool = FftBufferPool::new_capped(init_fft_len, init_fft_len / 2 + 1, 0, pool_max_live);

    let opening_slice = &schedule[..opening_end];
    let mut opening_windows_run = 0usize;
    let mut early_locked_next_start: Option<usize> = None;

    // When there is no dense opening group (global window <= 10s & hop <= 4s),
    // check immediately if duration delta signals a large initial offset outside max_drift_s.
    if opening_slice.is_empty() && (master_dur_s - donor_dur_s).abs() > max_drift_s * 0.75 {
        global_probe_attempted = true;
        if let Some(global_off_s) =
            probe_global_dominant_offset(master, donor, sample_rate, window_s, max_drift_s)
        {
            if global_off_s.abs() > max_drift_s * 0.75 {
                let hint = (f64::from(global_off_s) * f64::from(sr)).round() as i64;
                tracing::info!(
                    global_offset_s = format!("{:+.3}", global_off_s),
                    max_drift_s,
                    "sparse wide probe detected global dominant episode plateau outside --max-drift-s"
                );
                global_hint_samps = Some(hint);
                // When `--fill-extended-scenes` is active, multiple extended scenes can
                // push the dominant mid-episode plateau far past `--max-drift-s` even
                // though t = 0 starts synced near 0 s. Keep `seed_offset_samps = 0` so
                // early scenes lock cleanly while `global_hint_samps` stays available as
                // a fallback search band for any true opening recap.
                if !allow_extended_scenes {
                    seed_offset_samps = hint;
                }
            }
        }
    }

    // Helper closure-style block executed for group 0 (opening) and group 1 (main).
    // When opening early-locks (4 consecutive valid windows agreeing within ±15 ms),
    // group 0 exits early and group 1 starts immediately after the last opening window
    // using the global `(window_s, hop_s)` with Tier 0 Spot-Verify + Fast Probe active.
    let mut dynamic_main: Vec<WindowSpec> = Vec::new();
    for group_idx in 0..2 {
        let is_opening_group = group_idx == 0;
        let group: &[WindowSpec] = if is_opening_group {
            opening_slice
        } else if let Some(next_start) = early_locked_next_start {
            let mut pos = next_start;
            while pos + main_window_samps <= master.len() {
                dynamic_main.push(WindowSpec {
                    master_start: pos,
                    window_samps: main_window_samps,
                    window_s,
                    is_opening: false,
                });
                pos += main_hop_samps;
            }
            total_windows_est.store(opening_windows_run + dynamic_main.len(), Ordering::Relaxed);
            &dynamic_main
        } else {
            &schedule[opening_end..]
        };

        if group.is_empty() {
            continue;
        }
        let group_win_samps = group[0].window_samps;
        let wide_donor_samps = group_win_samps + 2 * drift_samps;
        let narrow_donor_samps = group_win_samps + 2 * narrow_drift_samps;

        let wide_engine = PhatEngine::new(group_win_samps, wide_donor_samps, sample_rate);
        let narrow_engine = if enable_predictive && narrow_drift_samps < drift_samps {
            let candidate = PhatEngine::new(group_win_samps, narrow_donor_samps, sample_rate);
            if candidate.fft_len() < wide_engine.fft_len() {
                Some(candidate)
            } else {
                None
            }
        } else {
            None
        };

        let mut idx = 0usize;
        let mut main_unreliable_streak = 0usize;
        while idx < group.len() {
            let has_locked_pred = predict_offset_samps(&anchors, sr).is_some();
            let predicted_offset = if narrow_engine.is_some() {
                predict_offset_samps(&anchors, sr)
            } else {
                None
            };
            let fast_probe_pred = if enable_predictive && wide_engine.has_probe() {
                predict_fast_probe_offset_samps(&anchors, sr).or_else(|| {
                    if !is_opening_group {
                        last_reliable_seed
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            let spot_pred = if enable_predictive && wide_engine.has_spot() {
                predict_stable_lock_offset_samps(&anchors, sr)
            } else {
                None
            };

            let chunk_len = if is_opening_group && enable_predictive {
                // Step only as far as needed to reach the 4-window Early-Lock threshold
                // (capped by `bootstrap_chunk_size`) so we exit opening immediately on lock.
                let needed = STABLE_LOCK_CONSECUTIVE
                    .saturating_sub(consecutive_stable_lock_len(&anchors))
                    .max(1);
                needed.min(bootstrap_chunk_size)
            } else if predicted_offset.is_some()
                || predict_fast_probe_offset_samps(&anchors, sr).is_some()
                || spot_pred.is_some()
            {
                steady_chunk_size
            } else {
                bootstrap_chunk_size
            };
            let chunk_end = (idx + chunk_len).min(group.len());
            let slice = &group[idx..chunk_end];
            let active_global_hint = global_hint_samps;

            let chunk: Vec<(AnchorPoint, bool, bool, f32)> = slice
                .par_iter()
                .map(|&spec| {
                        let master_slice =
                            &master[spec.master_start..spec.master_start + spec.window_samps];

                        // Silence Pre-Gate: discard mute / black-screen master windows
                        // (< -55 dBFS RMS) immediately before spending CPU on narrow/wide FFTs.
                        if slice_mean_sq(master_slice) < SILENCE_GATE_MEAN_SQ {
                            silence_skipped.fetch_add(1, Ordering::Relaxed);
                            report(&done);
                            return (
                                AnchorPoint {
                                    master_time_s: (spec.master_start as f64 / f64::from(sr))
                                        as f32,
                                    offset_s: (seed_offset_samps as f64 / f64::from(sr)) as f32,
                                    confidence: 0.0,
                                    window_s: spec.window_s,
                                    peak_to_second_ratio: 0.0,
                                },
                                false,
                                true,
                                0.0,
                            );
                        }

                        // Checkout a bounded workspace per active window (never inside
                        // `map_init`, avoiding any possible Rayon join/Condvar deadlock).
                        let mut guard = pool.checkout();
                        let ws = guard.ws.as_mut().expect("FFT workspace lives until Drop");

                        // Tier 0: Dual-Half Spot-Verify during stable lock (≥4 consecutive
                        // anchors within ±15 ms). Checks BOTH the first half (`[0..4s]`) and
                        // second half (`[W-4s..W]`) at `expected_offset ± 0.25 s`. Accepts
                        // ONLY when BOTH halves pass strict SNR and agree with each other
                        // and `expected_offset` within ±15 ms — guaranteeing no mid-window
                        // commercial cut or extended scene is missed.
                        if !spec.is_opening
                            && spec.window_s >= SPOT_MIN_WINDOW_S
                            && spec.window_samps >= 2 * spot_samps
                        {
                            if let Some(pred_samps) = spot_pred {
                                let pred_offset_s = (pred_samps as f64 / f64::from(sr)) as f32;
                                let half1_start = spec.master_start;
                                let half2_start =
                                    spec.master_start + spec.window_samps - spot_samps;
                                let h1 = eval_spot_half(
                                    &wide_engine,
                                    master,
                                    donor,
                                    half1_start,
                                    spot_samps,
                                    pred_samps,
                                    pred_offset_s,
                                    spot_drift_samps,
                                    spot_donor_samps,
                                    spot_edge_margin,
                                    sr,
                                    ws,
                                );
                                if let Some((off1, conf1, p2s1)) = h1 {
                                    let h2 = eval_spot_half(
                                        &wide_engine,
                                        master,
                                        donor,
                                        half2_start,
                                        spot_samps,
                                        pred_samps,
                                        pred_offset_s,
                                        spot_drift_samps,
                                        spot_donor_samps,
                                        spot_edge_margin,
                                        sr,
                                        ws,
                                    );
                                    if let Some((off2, conf2, p2s2)) = h2 {
                                        if (off1 - off2).abs() <= SPOT_AGREE_TOL_S {
                                            spot_hits.fetch_add(1, Ordering::Relaxed);
                                            report(&done);
                                            let p2s = p2s1.min(p2s2);
                                            return (
                                                AnchorPoint {
                                                    master_time_s: (spec.master_start as f64
                                                        / f64::from(sr))
                                                        as f32,
                                                    offset_s: 0.5 * (off1 + off2),
                                                    confidence: conf1.min(conf2),
                                                    window_s: spec.window_s,
                                                    peak_to_second_ratio: p2s,
                                                },
                                                true,
                                                false,
                                                p2s,
                                            );
                                        }
                                    }
                                }
                                spot_fallbacks.fetch_add(1, Ordering::Relaxed);
                            }
                        }

                        // Tier 1: Fast Lock-Probe (8.0 s centered sub-window, expected_offset ± 1.5 s):
                        // Active outside the opening phase (either after Early-Lock or after 90 s),
                        // when the previous two consecutive anchors are tightly locked.
                        if !spec.is_opening
                            && spec.window_s >= FAST_PROBE_MIN_WINDOW_S
                            && spec.window_samps >= probe_samps
                        {
                            if let Some(pred_samps) = fast_probe_pred {
                                let probe_master_start =
                                    spec.master_start + (spec.window_samps - probe_samps) / 2;
                                let probe_master_slice =
                                    &master[probe_master_start..probe_master_start + probe_samps];
                                let probe_target: i64 = probe_master_start as i64 + pred_samps
                                    - probe_drift_samps as i64;
                                let probe_start = probe_target.max(0) as usize;
                                let probe_end =
                                    (probe_start + probe_donor_samps).min(donor.len());

                                if probe_end > probe_start + probe_samps {
                                    let probe_slice = &donor[probe_start..probe_end];
                                    if let Some(res) = wide_engine.locate_probe(
                                        probe_master_slice,
                                        probe_slice,
                                        ws,
                                    ) {
                                        let max_k = probe_slice.len() - probe_samps;
                                        let left_ok = probe_start == 0
                                            || res.donor_offset_in_slice > probe_edge_margin;
                                        let right_ok = probe_end == donor.len()
                                            || res
                                                .donor_offset_in_slice
                                                .saturating_add(probe_edge_margin)
                                                < max_k;
                                        let donor_index = probe_start as f64
                                            + f64::from(res.donor_offset_exact);
                                        let offset_samps =
                                            donor_index - probe_master_start as f64;
                                        let offset_s =
                                            (offset_samps / f64::from(sr)) as f32;
                                        let pred_offset_s =
                                            (pred_samps as f64 / f64::from(sr)) as f32;
                                        let near_pred = (offset_s - pred_offset_s).abs()
                                            <= FAST_PROBE_MAX_DEV_FROM_PRED_S;

                                        if res.confidence >= FAST_PROBE_ACCEPT_CONF
                                            && res.peak_to_second_ratio
                                                >= FAST_PROBE_MIN_PEAK_TO_SECOND
                                            && left_ok
                                            && right_ok
                                            && near_pred
                                        {
                                            fast_probe_hits.fetch_add(1, Ordering::Relaxed);
                                            report(&done);
                                            return (
                                                AnchorPoint {
                                                    master_time_s: (spec.master_start as f64
                                                        / f64::from(sr))
                                                        as f32,
                                                    offset_s,
                                                    confidence: res.confidence,
                                                    window_s: spec.window_s,
                                                    peak_to_second_ratio: res.peak_to_second_ratio,
                                                },
                                                true,
                                                false,
                                                res.peak_to_second_ratio,
                                            );
                                        }
                                        fast_probe_fallbacks.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                        }

                        // Tier 2: Predictive narrow-window FFT when we have a stable offset
                        // predictor and a strictly smaller narrow FFT plan.
                        let mut tried_narrow = false;
                        if let (Some(pred_samps), Some(narrow_eng)) =
                            (predicted_offset, narrow_engine.as_ref())
                        {
                            let narrow_target: i64 =
                                spec.master_start as i64 + pred_samps - narrow_drift_samps as i64;
                            let narrow_start = narrow_target.max(0) as usize;
                            let narrow_end = (narrow_start + narrow_donor_samps).min(donor.len());

                            if narrow_end > narrow_start + spec.window_samps {
                                tried_narrow = true;
                                let narrow_slice = &donor[narrow_start..narrow_end];
                                let res = narrow_eng.locate(master_slice, narrow_slice, ws);
                                let max_k = narrow_slice.len() - spec.window_samps;
                                let left_ok =
                                    narrow_start == 0 || res.donor_offset_in_slice >= req_edge_margin;
                                let right_ok = narrow_end == donor.len()
                                    || res.donor_offset_in_slice.saturating_add(req_edge_margin)
                                        <= max_k;
                                let candidate = anchor_from_phat(
                                    &res,
                                    spec.master_start,
                                    narrow_start,
                                    sr,
                                    spec.window_s,
                                );
                                let pred_offset_s = (pred_samps as f64 / f64::from(sr)) as f32;
                                let near_pred = (candidate.offset_s - pred_offset_s).abs()
                                    <= NARROW_MAX_DEV_FROM_PRED_S;
                                if res.confidence >= NARROW_ACCEPT_CONF
                                    && res.peak_to_second_ratio >= NARROW_MIN_PEAK_TO_SECOND
                                    && left_ok
                                    && right_ok
                                    && near_pred
                                {
                                    narrow_hits.fetch_add(1, Ordering::Relaxed);
                                    report(&done);
                                    return (candidate, true, false, res.peak_to_second_ratio);
                                }
                            }
                        }

                        if tried_narrow {
                            wide_fallbacks.fetch_add(1, Ordering::Relaxed);
                        } else {
                            wide_direct.fetch_add(1, Ordering::Relaxed);
                        }

                        // Tier 3: Full `±max_drift_s` search (initial chunks or automatic fallback),
                        // reusing the prepared master spectrum across any extra bands in `ws`.
                        let best_res = search_tier3_wide_bands(
                            &wide_engine,
                            master_slice,
                            donor,
                            spec,
                            seed_offset_samps,
                            active_global_hint,
                            drift_samps,
                            wide_donor_samps,
                            max_drift_s,
                            leadin_horizon_samps,
                            leadin_fwd_horizon_samps,
                            has_locked_pred,
                            allow_extended_scenes,
                            ws,
                        );

                        let Some((res, chosen_start)) = best_res else {
                            report(&done);
                            return (
                                AnchorPoint {
                                    master_time_s: (spec.master_start as f64 / f64::from(sr))
                                        as f32,
                                    offset_s: (seed_offset_samps as f64 / f64::from(sr)) as f32,
                                    confidence: 0.0,
                                    window_s: spec.window_s,
                                    peak_to_second_ratio: 0.0,
                                },
                                false,
                                false,
                                0.0,
                            );
                        };
                        let reliable_seed = res.confidence >= MIN_CONF_FOR_SEED
                            && res.peak_to_second_ratio >= SEED_MIN_PEAK_TO_SECOND;
                        let anchor = anchor_from_phat(
                            &res,
                            spec.master_start,
                            chosen_start,
                            sr,
                            spec.window_s,
                        );
                        report(&done);
                        (anchor, reliable_seed, false, res.peak_to_second_ratio)
                })
                .collect();

            let chunk_had_reliable = chunk.iter().any(|(_, r, _, _)| *r);
            for &(a, reliable, _, _) in &chunk {
                if reliable {
                    if let Some(prev_off) = prev_reliable_offset_s {
                        if (a.offset_s - prev_off).abs() <= PREDICT_AGREE_TOL_S {
                            last_reliable_seed =
                                Some((f64::from(a.offset_s) * f64::from(sr)).round() as i64);
                        }
                    }
                    prev_reliable_offset_s = Some(a.offset_s);
                }
            }
            if let Some((last_good, _, _, _)) = chunk.iter().rev().find(|(_, reliable, _, _)| *reliable) {
                let new_seed = (f64::from(last_good.offset_s) * f64::from(sr)).round() as i64;
                // If a global dominant plateau hint was discovered and we are still in
                // the pre-entry recap zone (`master_t + hint < 0`), do not let a stray
                // recap false match pull `seed_offset_samps` away from the true plateau.
                let keep_global_hint = global_hint_samps.is_some_and(|hint| {
                    let last_m_samps = (f64::from(last_good.master_time_s) * f64::from(sr)).round() as i64;
                    last_m_samps + hint < 0 && (new_seed - hint).abs() > drift_samps as i64
                });
                if !keep_global_hint {
                    seed_offset_samps = new_seed;
                }
            } else if let Some((fallback_off_s, fallback_m_t_s)) =
                select_fallback_seed_offset_s(&chunk)
            {
                let new_seed = (f64::from(fallback_off_s) * f64::from(sr)).round() as i64;
                let keep_global_hint = global_hint_samps.is_some_and(|hint| {
                    let last_m_samps = (f64::from(fallback_m_t_s) * f64::from(sr)).round() as i64;
                    last_m_samps + hint < 0 && (new_seed - hint).abs() > drift_samps as i64
                });
                if !keep_global_hint {
                    seed_offset_samps = new_seed;
                }
            }

            for (a, _, is_silent, _) in chunk {
                anchors.push(a);
                silent_flags.push(is_silent);
            }
            idx = chunk_end;

            if is_opening_group {
                opening_windows_run = idx;
                // Early-Lock: exit opening phase immediately once 4 consecutive valid
                // anchors agree within ±15 ms above the normal confidence threshold.
                if enable_predictive
                    && idx < group.len()
                    && consecutive_stable_lock_len(&anchors) >= STABLE_LOCK_CONSECUTIVE
                {
                    let last_start = group[idx - 1].master_start;
                    early_locked_next_start =
                        Some((last_start + open_hop_samps).min(open_limit_samps));
                    break;
                }
            } else {
                // Lazy safety-net during main phase: if a real cold open early-locked
                // near 0 s and then hit a long recap exceeding `±max_drift_s` with
                // balanced episode durations, trigger the sparse wide probe once we
                // observe a sustained run of unreliable windows.
                if chunk_had_reliable {
                    main_unreliable_streak = 0;
                } else {
                    main_unreliable_streak = main_unreliable_streak.saturating_add(slice.len());
                }
                if !global_probe_attempted && main_unreliable_streak >= 4 {
                    global_probe_attempted = true;
                    if let Some(global_off_s) = probe_global_dominant_offset(
                        master,
                        donor,
                        sample_rate,
                        window_s,
                        max_drift_s,
                    ) {
                        let hint = (f64::from(global_off_s) * f64::from(sr)).round() as i64;
                        if (hint - seed_offset_samps).abs() > (drift_samps as i64 / 2) {
                            tracing::info!(
                                global_offset_s = format!("{:+.3}", global_off_s),
                                current_seed_s = format!("{:+.3}", seed_offset_samps as f64 / f64::from(sr)),
                                max_drift_s,
                                "mid-opening dry spell triggered sparse wide probe — re-anchoring to global plateau"
                            );
                            global_hint_samps = Some(hint);
                            // In `--fill-extended-scenes` mode, preserve `seed_offset_samps` if
                            // we already established a real locked segment so a later episode
                            // plateau cannot skip over an intermediate extended cut.
                            let already_locked_before =
                                anchors.iter().any(|a| a.confidence >= LEADIN_LOCK_CONF);
                            if !allow_extended_scenes || !already_locked_before {
                                seed_offset_samps = hint;
                            }
                        }
                    }
                }
            }
        }

        // Right after the opening group finishes, run the sparse wide probe if the
        // opening did not achieve a clean low-dispersion lock near 0 s (or durations
        // diverge beyond 0.75 * max_drift_s). This catches long Blu-ray/WEB-DL recaps
        // (e.g. -195.08 s under --max-drift-s 60) BEFORE the main group runs so every
        // window from the first common scene hits the true plateau immediately.
        if is_opening_group
            && !global_probe_attempted
            && opening_needs_global_probe(
                &anchors,
                early_locked_next_start.is_some(),
                master_dur_s,
                donor_dur_s,
                max_drift_s,
            )
        {
            global_probe_attempted = true;
            if let Some(global_off_s) =
                probe_global_dominant_offset(master, donor, sample_rate, window_s, max_drift_s)
            {
                let hint = (f64::from(global_off_s) * f64::from(sr)).round() as i64;
                let seed_diff_s = (global_off_s - (seed_offset_samps as f64 / f64::from(sr)) as f32).abs();
                if global_off_s.abs() > max_drift_s * 0.75 || seed_diff_s > max_drift_s * 0.75 {
                    tracing::info!(
                        global_offset_s = format!("{:+.3}", global_off_s),
                        opening_seed_s = format!("{:+.3}", seed_offset_samps as f64 / f64::from(sr)),
                        max_drift_s,
                        "sparse wide probe detected global dominant episode plateau — re-centering search anchor"
                    );
                    global_hint_samps = Some(hint);

                    // Re-evaluate any already-computed opening anchors that fall past
                    // the global plateau entry (`master_t + global_off >= -0.5s`) and
                    // failed to match `global_off_s` (e.g. a 70 s recap under max_drift_s = 30 s).
                    let opening_hint_engine = PhatEngine::new(
                        group_win_samps,
                        group_win_samps + 2 * drift_samps,
                        sample_rate,
                    );
                    let mut guard = pool.checkout();
                    let ws = guard.ws.as_mut().expect("FFT workspace lives until Drop");
                    for (a_idx, spec) in opening_slice.iter().take(opening_windows_run).enumerate() {
                        if (anchors[a_idx].offset_s - global_off_s).abs() <= 0.25
                            && anchors[a_idx].confidence >= LEADIN_LOCK_CONF
                        {
                            continue;
                        }
                        if spec.master_start as i64 + hint < -(sr as i64 / 2) {
                            continue;
                        }
                        let m_slice =
                            &master[spec.master_start..spec.master_start + spec.window_samps];
                        if slice_mean_sq(m_slice) < SILENCE_GATE_MEAN_SQ {
                            continue;
                        }
                        let h_target =
                            spec.master_start as i64 + hint - drift_samps as i64;
                        let h_start = h_target.max(0) as usize;
                        let h_end = (h_start + wide_donor_samps).min(donor.len());
                        if h_end > h_start + spec.window_samps {
                            let res = opening_hint_engine.locate(
                                m_slice,
                                &donor[h_start..h_end],
                                ws,
                            );
                            if res.confidence >= LEADIN_LOCK_CONF
                                && res.peak_to_second_ratio >= LEADIN_LOCK_P2S
                                && res.confidence > anchors[a_idx].confidence
                            {
                                anchors[a_idx] = anchor_from_phat(
                                    &res,
                                    spec.master_start,
                                    h_start,
                                    sr,
                                    spec.window_s,
                                );
                            }
                        }
                    }
                    drop(guard);

                    // If the opening did NOT cleanly lock onto a valid pre-plateau cold open,
                    // immediately re-center `seed_offset_samps` on the global dominant plateau
                    // so the main group captures the first common scene directly.
                    let opening_is_valid_cold_open = early_locked_next_start.is_some()
                        && anchors.last().is_some_and(|last| {
                            let d_end = last.master_time_s + last.window_s + last.offset_s;
                            let entry_donor = (last.master_time_s + global_off_s).max(0.0);
                            last.offset_s.abs() <= max_drift_s * 0.5
                                && (last.master_time_s + last.offset_s) >= -0.5
                                && (global_off_s < -5.0 && d_end <= entry_donor + 60.0)
                        });
                    if !opening_is_valid_cold_open
                        && !(allow_extended_scenes && early_locked_next_start.is_some())
                    {
                        seed_offset_samps = hint;
                    }
                }
            }
        }

        // Explicitly drop this group's engines and flush `REAL_FFT_PLANNER` after
        // the opening group so ~29 MiB of `open_wide` twiddle tables are freed
        // BEFORE `main_wide` and its workspaces are allocated.
        drop(wide_engine);
        drop(narrow_engine);
        if is_opening_group {
            crate::correlation::gcc_phat::clear_fft_planner_cache();
            crate::correlation::gcc_phat::purge_allocator_memory();
        }
    }

    drop(pool);
    crate::correlation::gcc_phat::clear_fft_planner_cache();
    crate::correlation::gcc_phat::purge_allocator_memory();
    progress(1.0);

    let stats = SlidingStats {
        total_windows: anchors.len(),
        opening_windows: opening_windows_run,
        spot_hits: spot_hits.into_inner(),
        spot_fallbacks: spot_fallbacks.into_inner(),
        silence_skipped: silence_skipped.into_inner(),
        fast_probe_hits: fast_probe_hits.into_inner(),
        fast_probe_fallbacks: fast_probe_fallbacks.into_inner(),
        narrow_hits: narrow_hits.into_inner(),
        wide_fallbacks: wide_fallbacks.into_inner(),
        wide_direct: wide_direct.into_inner(),
    };
    (anchors, stats, silent_flags)
}

fn anchor_from_phat(
    res: &PhatResult,
    master_start: usize,
    donor_start: usize,
    sr: f32,
    window_s: f32,
) -> AnchorPoint {
    // donor index of master content = donor_start + res.donor_offset_exact (sub-sample).
    // offset_s = donor_time - master_time at that anchor.
    let donor_index = donor_start as f64 + f64::from(res.donor_offset_exact);
    let offset_samps = donor_index - master_start as f64;
    AnchorPoint {
        master_time_s: (master_start as f64 / f64::from(sr)) as f32,
        offset_s: (offset_samps / f64::from(sr)) as f32,
        confidence: res.confidence,
        window_s,
        peak_to_second_ratio: res.peak_to_second_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn correlate_sliding_recovers_offset_with_pooled_fft_buffers() {
        let sr = 4_000u32;
        let master_s = 12.0_f32;
        let true_offset_s = 0.5_f32;
        let master_n = (master_s * sr as f32) as usize;
        let offset_n = (true_offset_s * sr as f32) as usize;

        let mut rng = StdRng::seed_from_u64(0x1234_5678);
        let master: Vec<f32> = (0..master_n)
            .map(|_| rng.gen_range(-0.5_f32..0.5))
            .collect();
        let mut donor = vec![0.0_f32; master_n + offset_n + sr as usize];
        donor[offset_n..offset_n + master_n].copy_from_slice(&master);

        let anchors = correlate_sliding(&master, &donor, sr, 2.0, 1.0, 1.5, &|_| {});
        assert!(!anchors.is_empty());
        let good = anchors.iter().filter(|a| a.confidence >= 6.0).count();
        assert!(
            good >= anchors.len() - 1,
            "expected high-confidence anchors, got {good}/{}",
            anchors.len()
        );
        for a in anchors.iter().filter(|a| a.confidence >= 6.0) {
            assert!(
                (a.offset_s - true_offset_s).abs() < 0.01,
                "offset {} != {true_offset_s}",
                a.offset_s
            );
        }
    }

    #[test]
    fn opening_schedule_is_denser_only_in_first_90s() {
        let sr = 4_000u32;
        let master_n = 300 * sr as usize; // 5 minutes
        let sched = build_window_schedule(master_n, sr, 28.0, 14.0);
        let opening: Vec<_> = sched.iter().filter(|w| w.is_opening).collect();
        let main: Vec<_> = sched.iter().filter(|w| !w.is_opening).collect();

        // Opening [0..90s) at 4s hop => 23 windows of 10s.
        assert_eq!(opening.len(), 23);
        assert!(opening.iter().all(|w| (w.window_s - 10.0).abs() < 1e-3));
        assert!(opening
            .windows(2)
            .all(|w| w[1].master_start - w[0].master_start == 4 * sr as usize));

        // Main [90..300s] keeps global 28s window / 14s hop without extra inflation.
        assert!(!main.is_empty());
        assert_eq!(main[0].master_start, 90 * sr as usize);
        assert!(main.iter().all(|w| (w.window_s - 28.0).abs() < 1e-3));
        assert!(main
            .windows(2)
            .all(|w| w[1].master_start - w[0].master_start == 14 * sr as usize));
    }

    /// Requirement (a): Verify predictive narrow-window correlation + automatic
    /// fallback across a simulated commercial-break jump (> ±2.5s) AND broadband
    /// impulsive / explosion transients without dialog, asserting equivalence with
    /// full-wide-only correlation.
    #[test]
    fn predictive_narrow_search_and_fallback_across_commercial_jump_and_impulses() {
        let sr = 4_000u32;
        let total_s = 60usize;
        let master_n = total_s * sr as usize;
        let cut_s = 30usize;
        let cut_samp = cut_s * sr as usize;
        let off_a_s = 1.0_f32;
        let off_b_s = 7.5_f32; // +6.5s jump — far outside ±2.5s narrow window!
        let off_a_samp = (off_a_s * sr as f32) as usize;
        let off_b_samp = (off_b_s * sr as f32) as usize;

        let mut rng = StdRng::seed_from_u64(0xA1B2_C3D4);
        // Mix broadband impulsive bursts (explosions/gunshots/footsteps) with
        // low-level room texture so action-scene transients drive correlation.
        let mut master = vec![0.0_f32; master_n];
        for s in master.iter_mut() {
            *s = rng.gen_range(-0.02_f32..0.02);
        }
        // Inject sharp broadband impulses every ~0.45 s across the entire clip.
        let mut t_samp = 200usize;
        while t_samp + 400 < master_n {
            for dt in 0..320 {
                let env = (-(dt as f32) / 55.0).exp();
                master[t_samp + dt] += env * rng.gen_range(-0.9_f32..0.9);
            }
            t_samp += (0.45 * sr as f32) as usize;
        }

        // Build donor with offset +1.0s before t=30s and +7.5s after t=30s
        // (6.5s commercial insertion) plus small additive noise.
        let donor_n = master_n + off_b_samp + 4 * sr as usize;
        let mut donor: Vec<f32> = (0..donor_n).map(|_| rng.gen_range(-0.02_f32..0.02)).collect();
        for i in 0..cut_samp {
            donor[off_a_samp + i] += master[i];
        }
        for i in cut_samp..master_n {
            donor[off_b_samp + i] += master[i];
        }

        let (pred_anchors, pred_stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 4.0, 2.0, 15.0, true, &|_| {});
        let (wide_anchors, wide_stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 4.0, 2.0, 15.0, false, &|_| {});

        assert_eq!(pred_anchors.len(), wide_anchors.len());
        assert_eq!(wide_stats.narrow_hits, 0);
        assert!(
            pred_stats.narrow_hits > 0,
            "predictive search should accept narrow hits in steady segments: {pred_stats:?}"
        );
        assert!(
            pred_stats.wide_fallbacks > 0,
            "commercial jump (+6.5s > ±2.5s) must trigger automatic wide fallback: {pred_stats:?}"
        );

        // Every non-straddling anchor must match both ground truth and wide-only reference.
        for (p, w) in pred_anchors.iter().zip(wide_anchors.iter()) {
            let start = p.master_time_s;
            let end = start + p.window_s;
            if end <= cut_s as f32 {
                assert!(p.confidence >= MIN_CONF_FOR_SEED, "pre-cut low conf at {start}s");
                assert!(
                    (p.offset_s - off_a_s).abs() < 0.01,
                    "pre-cut offset {:.4} != {off_a_s} at {start}s",
                    p.offset_s
                );
                assert!(
                    (p.offset_s - w.offset_s).abs() < 0.005,
                    "predictive {:.4} != wide {:.4} at {start}s",
                    p.offset_s,
                    w.offset_s
                );
            } else if start >= cut_s as f32 {
                assert!(p.confidence >= MIN_CONF_FOR_SEED, "post-cut low conf at {start}s");
                assert!(
                    (p.offset_s - off_b_s).abs() < 0.01,
                    "post-cut offset {:.4} != {off_b_s} at {start}s",
                    p.offset_s
                );
                assert!(
                    (p.offset_s - w.offset_s).abs() < 0.005,
                    "predictive {:.4} != wide {:.4} at {start}s",
                    p.offset_s,
                    w.offset_s
                );
            }
        }
    }

    /// Part B2 / Part C mandatory test:
    /// Verifies that the 8.0 s Fast Lock-Probe activates strictly outside the opening
    /// 90 s (`t >= 90s`), matches full-window offsets in steady segments, and falls back
    /// immediately without error when a commercial jump of >= 0.5 s occurs.
    #[test]
    fn fast_lock_probe_matches_full_window_and_falls_back_on_jump() {
        let sr = 2_000u32;
        let total_s = 220usize;
        let cut_s = 150usize;
        let master_n = total_s * sr as usize;
        let cut_samp = cut_s * sr as usize;
        let off_a_s = 1.0_f32;
        let off_b_s = 1.85_f32; // +0.85 s commercial jump (>= 0.5 s)
        let off_a_samp = (off_a_s * sr as f32).round() as usize;
        let off_b_samp = (off_b_s * sr as f32).round() as usize;

        let mut rng = StdRng::seed_from_u64(0x5A17_BEEF);
        let master: Vec<f32> = (0..master_n)
            .map(|_| rng.gen_range(-0.5_f32..0.5))
            .collect();

        let donor_n = master_n + off_b_samp + 4 * sr as usize;
        let mut donor: Vec<f32> = (0..donor_n).map(|_| rng.gen_range(-0.03_f32..0.03)).collect();
        for i in 0..cut_samp {
            donor[off_a_samp + i] += master[i];
        }
        for i in cut_samp..master_n {
            donor[off_b_samp + i] += master[i];
        }

        // window_s = 16.0 (>= 14.0) preallocates both Tier 0 Spot-Verify and Tier 1 Fast Lock-Probe.
        let (pred_anchors, pred_stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 16.0, 8.0, 12.0, true, &|_| {});
        let (wide_anchors, wide_stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 16.0, 8.0, 12.0, false, &|_| {});

        // Early-Lock exits the opening phase after 4 concordant windows instead of all 23.
        assert_eq!(pred_stats.opening_windows, STABLE_LOCK_CONSECUTIVE);
        assert!(
            pred_stats.opening_windows < wide_stats.opening_windows,
            "Early-Lock should reduce opening windows: pred={pred_stats:?} wide={wide_stats:?}"
        );
        assert_eq!(wide_stats.spot_hits, 0);
        assert_eq!(wide_stats.fast_probe_hits, 0);
        assert!(
            pred_stats.spot_hits > 0,
            "Tier 0 Dual-Half Spot-Verify should fire on steady locked anchors: {pred_stats:?}"
        );
        assert!(
            pred_stats.spot_fallbacks > 0 && pred_stats.fast_probe_fallbacks > 0,
            "commercial jump (+0.85s >= 0.5s) must trigger immediate spot + probe fallback: {pred_stats:?}"
        );

        for p in &pred_anchors {
            let start = p.master_time_s;
            let end = start + p.window_s;
            if end <= cut_s as f32 {
                assert!(p.confidence >= MIN_CONF_FOR_SEED, "pre-cut low conf at {start}s");
                assert!(
                    (p.offset_s - off_a_s).abs() < 0.01,
                    "pre-cut offset {:.4} != {off_a_s} at {start}s",
                    p.offset_s
                );
            } else if start >= cut_s as f32 {
                assert!(p.confidence >= MIN_CONF_FOR_SEED, "post-cut low conf at {start}s");
                assert!(
                    (p.offset_s - off_b_s).abs() < 0.01,
                    "post-cut offset {:.4} != {off_b_s} at {start}s",
                    p.offset_s
                );
            }
        }
        // Verify wide-only reference agrees on both segments as well.
        assert!(wide_anchors.iter().any(|w| {
            w.master_time_s + w.window_s <= cut_s as f32
                && (w.offset_s - off_a_s).abs() < 0.01
        }));
        assert!(wide_anchors.iter().any(|w| {
            w.master_time_s >= cut_s as f32 && (w.offset_s - off_b_s).abs() < 0.01
        }));
    }

    #[test]
    fn early_lock_and_dual_half_spot_verify_continuous_single_segment() {
        use crate::correlation::OffsetMap;

        let sr = 2_000u32;
        let total_s = 180usize;
        let master_n = total_s * sr as usize;
        let true_offset_s = 1.35_f32;
        let off_samp = (true_offset_s * sr as f32).round() as usize;

        let mut rng = StdRng::seed_from_u64(0xE411_10CC);
        let master: Vec<f32> = (0..master_n)
            .map(|_| rng.gen_range(-0.45_f32..0.45))
            .collect();
        let mut donor: Vec<f32> = (0..master_n + off_samp + 4 * sr as usize)
            .map(|_| rng.gen_range(-0.02_f32..0.02))
            .collect();
        for i in 0..master_n {
            donor[off_samp + i] += master[i];
        }

        let (pred_anchors, pred_stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 25.0, 12.5, 10.0, true, &|_| {});
        let (wide_anchors, wide_stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 25.0, 12.5, 10.0, false, &|_| {});

        assert_eq!(
            pred_stats.opening_windows, STABLE_LOCK_CONSECUTIVE,
            "Early-Lock must exit opening right after 4 concordant windows: {pred_stats:?}"
        );
        assert!(wide_stats.opening_windows > STABLE_LOCK_CONSECUTIVE);
        assert!(
            pred_stats.spot_hits >= 10,
            "Tier 0 Dual-Half Spot-Verify should handle steady 25s windows: {pred_stats:?}"
        );
        assert_eq!(pred_stats.spot_fallbacks, 0);
        assert_eq!(pred_stats.wide_fallbacks, 0);

        let pred_map =
            OffsetMap::build(&pred_anchors, 24.0, total_s as f32, 25.0, 6.0, 10.0).unwrap();
        let wide_map =
            OffsetMap::build(&wide_anchors, 24.0, total_s as f32, 25.0, 6.0, 10.0).unwrap();
        assert_eq!(pred_map.segments.len(), 1);
        assert_eq!(wide_map.segments.len(), 1);
        assert!(
            (pred_map.segments[0].donor_offset_s - true_offset_s).abs() < 0.002,
            "pred offset {} != {true_offset_s}",
            pred_map.segments[0].donor_offset_s
        );
        assert!(
            (pred_map.segments[0].donor_offset_s - wide_map.segments[0].donor_offset_s).abs()
                < 0.002,
            "pred {} != wide {}",
            pred_map.segments[0].donor_offset_s,
            wide_map.segments[0].donor_offset_s
        );
    }

    #[test]
    fn dual_half_spot_verify_catches_commercial_jump_in_first_or_second_half_of_25s_window() {
        use crate::correlation::OffsetMap;

        let sr = 2_000u32;
        let total_s = 200usize;
        let master_n = total_s * sr as usize;
        let off_a_s = 1.0_f32;
        let off_b_s = 3.25_f32; // +2.25s commercial jump
        let off_a_samp = (off_a_s * sr as f32).round() as usize;
        let off_b_samp = (off_b_s * sr as f32).round() as usize;

        // After 4 early-locked opening windows (0, 4, 8, 12s), main 25s windows start at
        // 16.0s with 12.5s hop, so window #5 spans [78.5s .. 103.5s]:
        //   - 1st half: [78.5 .. 91.0] -> test cut at 84.0s
        //   - 2nd half: [91.0 .. 103.5] -> test cut at 97.0s
        for (label, cut_s) in [("first_half_of_25s", 84usize), ("second_half_of_25s", 97usize)] {
            let cut_samp = cut_s * sr as usize;
            let mut rng = StdRng::seed_from_u64(0xC0FF_EE00 + cut_s as u64);
            let master: Vec<f32> = (0..master_n)
                .map(|_| rng.gen_range(-0.45_f32..0.45))
                .collect();
            let mut donor: Vec<f32> = (0..master_n + off_b_samp + 4 * sr as usize)
                .map(|_| rng.gen_range(-0.02_f32..0.02))
                .collect();
            for i in 0..cut_samp {
                donor[off_a_samp + i] += master[i];
            }
            for i in cut_samp..master_n {
                donor[off_b_samp + i] += master[i];
            }

            let (anchors, stats) =
                correlate_sliding_with_stats(&master, &donor, sr, 25.0, 12.5, 10.0, true, &|_| {});
            assert_eq!(stats.opening_windows, STABLE_LOCK_CONSECUTIVE, "{label}");
            assert!(
                stats.spot_hits > 0,
                "[{label}] Tier 0 should hit steady windows: {stats:?}"
            );
            assert!(
                stats.spot_fallbacks > 0,
                "[{label}] Tier 0 must fall back when cut splits a 25s window: {stats:?}"
            );

            let mut map = OffsetMap::build(&anchors, 24.0, total_s as f32, 25.0, 6.0, 10.0)
                .unwrap_or_else(|e| panic!("[{label}] OffsetMap::build failed: {e}"));
            map.refine_transitions(&master, &donor, sr, 6.25);

            assert_eq!(
                map.segments.len(),
                2,
                "[{label}] expected 2 segments around {cut_s}s, got {:?}",
                map.segments
            );
            assert!(
                (map.segments[0].donor_offset_s - off_a_s).abs() < 0.01,
                "[{label}] seg 0 offset {} != {off_a_s}",
                map.segments[0].donor_offset_s
            );
            assert!(
                (map.segments[1].donor_offset_s - off_b_s).abs() < 0.01,
                "[{label}] seg 1 offset {} != {off_b_s}",
                map.segments[1].donor_offset_s
            );
            assert!(
                (map.segments[0].master_end_s - cut_s as f32).abs() < 0.20,
                "[{label}] refined cut {:.3}s too far from {cut_s}s",
                map.segments[0].master_end_s
            );
        }
    }

    #[test]
    fn silence_pre_gate_skips_mute_windows_and_delays_early_lock_until_audio() {
        let sr = 2_000u32;
        let total_s = 180usize;
        let master_n = total_s * sr as usize;
        let off_a_s = 0.75_f32;
        let off_b_s = 2.75_f32;
        let off_a_samp = (off_a_s * sr as f32).round() as usize;
        let off_b_samp = (off_b_s * sr as f32).round() as usize;

        let mut rng = StdRng::seed_from_u64(0x511E_4CE1);
        let mut master = vec![0.0_f32; master_n];
        // [0..20s): mute opening (-70 dBFS floor) -> must skip via Silence Pre-Gate
        // and must NOT prematurely early-lock!
        for s in &mut master[..20 * sr as usize] {
            *s = rng.gen_range(-0.0002_f32..0.0002);
        }
        // [20..90s): active audio (segment A).
        for s in &mut master[20 * sr as usize..90 * sr as usize] {
            *s = rng.gen_range(-0.4_f32..0.4);
        }
        // [90..135s): 45s silent black gap -> must skip without wide FFT!
        // [135..180s): active audio (segment B).
        for s in &mut master[135 * sr as usize..master_n] {
            *s = rng.gen_range(-0.4_f32..0.4);
        }

        let mut donor = vec![0.0_f32; master_n + off_b_samp + 4 * sr as usize];
        for i in 20 * sr as usize..90 * sr as usize {
            donor[off_a_samp + i] = master[i];
        }
        for i in 135 * sr as usize..master_n {
            donor[off_b_samp + i] = master[i];
        }

        let (anchors, stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 25.0, 12.5, 10.0, true, &|_| {});
        assert!(
            stats.silence_skipped >= 3,
            "mute opening and 45s black gap must trigger silence pre-gate: {stats:?}"
        );
        assert!(
            stats.opening_windows > STABLE_LOCK_CONSECUTIVE,
            "Early-Lock must wait until 4 valid non-silent windows exist: {stats:?}"
        );
        assert!(
            anchors
                .iter()
                .any(|a| a.master_time_s >= 20.0 && a.master_time_s < 70.0 && a.confidence >= 6.0 && (a.offset_s - off_a_s).abs() < 0.01),
            "segment A offset must be recovered"
        );
        assert!(
            anchors
                .iter()
                .any(|a| a.master_time_s >= 135.0 && a.confidence >= 6.0 && (a.offset_s - off_b_s).abs() < 0.01),
            "segment B offset after silent gap must be recovered"
        );
    }

    #[test]
    fn tier3_multi_band_reused_master_spectrum_matches_direct_locate() {
        let sr = 2_000u32;
        let window_s = 10.0_f32;
        let max_drift_s = 10.0_f32;
        let win_samps = (window_s * sr as f32) as usize;
        let drift_samps = (max_drift_s * sr as f32) as usize;
        let wide_donor_samps = win_samps + 2 * drift_samps;
        let leadin_horizon_samps = (120.0 * sr as f32) as usize;
        let leadin_fwd_horizon_samps = (90.0 * sr as f32) as usize;

        let wide_engine = PhatEngine::new(win_samps, wide_donor_samps, sr);
        let mut rng = StdRng::seed_from_u64(0x71E3_BA4D);
        let master_slice: Vec<f32> = (0..win_samps).map(|_| rng.gen_range(-0.5_f32..0.5)).collect();

        // Reference implementation calling `wide_engine.locate` from scratch per band.
        let direct_reference = |donor: &[f32],
                                spec: WindowSpec,
                                seed_offset_samps: i64,
                                active_global_hint: Option<i64>,
                                has_locked_pred: bool,
                                allow_extended_scenes: bool|
         -> Option<(PhatResult, usize)> {
            let mut ws = wide_engine.make_workspace();
            let target_start: i64 =
                spec.master_start as i64 + seed_offset_samps - drift_samps as i64;
            let donor_start = target_start.max(0) as usize;
            let donor_end = (donor_start + wide_donor_samps).min(donor.len());
            let mut best_res: Option<(PhatResult, usize)> = None;
            if donor_end > donor_start + spec.window_samps {
                let res = wide_engine.locate(&master_slice, &donor[donor_start..donor_end], &mut ws);
                best_res = Some((res, donor_start));
            }
            let is_strong = |r: &PhatResult| {
                r.confidence >= LEADIN_LOCK_CONF && r.peak_to_second_ratio >= LEADIN_LOCK_P2S
            };
            if let Some(hint_samps) = active_global_hint {
                if (hint_samps - seed_offset_samps).abs() > (drift_samps as i64 / 2)
                    && spec.master_start as i64 + hint_samps + (drift_samps as i64) >= 0
                {
                    let h_start = (spec.master_start as i64 + hint_samps - drift_samps as i64)
                        .max(0) as usize;
                    let h_end = (h_start + wide_donor_samps).min(donor.len());
                    if h_end > h_start + spec.window_samps {
                        let cand = wide_engine.locate(&master_slice, &donor[h_start..h_end], &mut ws);
                        let cand_strong = is_strong(&cand);
                        let normal_strong = best_res.as_ref().is_some_and(|(b, _)| is_strong(b));
                        if (cand_strong && !normal_strong)
                            || best_res
                                .as_ref()
                                .map_or(true, |(b, _)| cand.confidence > b.confidence)
                        {
                            best_res = Some((cand, h_start));
                        }
                    }
                }
            }
            let normal_is_strong = best_res.as_ref().is_some_and(|(r, _)| is_strong(r));
            let want_opening = spec.master_start <= leadin_horizon_samps
                && (!normal_is_strong || (!has_locked_pred && donor_start > 0));
            let want_ext = allow_extended_scenes && !normal_is_strong;
            if want_opening || want_ext {
                let band_step = wide_donor_samps.saturating_sub(spec.window_samps).max(1);
                let ext_bands = (((EXTENDED_SCENE_MAX_SINGLE_JUMP_S - max_drift_s).max(0.0))
                    / (2.0 * max_drift_s).max(1.0))
                .ceil()
                .clamp(1.0, 4.0) as usize;
                let max_back = if want_opening {
                    LEADIN_MAX_BACK_BANDS.max(ext_bands)
                } else {
                    ext_bands
                };
                let mut cur_lo = donor_start.min(donor.len());
                for _ in 0..max_back {
                    if cur_lo == 0 {
                        break;
                    }
                    let band_hi = (cur_lo + spec.window_samps).min(donor.len());
                    let band_lo = cur_lo.saturating_sub(band_step);
                    if band_hi > band_lo + spec.window_samps {
                        let cand =
                            wide_engine.locate(&master_slice, &donor[band_lo..band_hi], &mut ws);
                        if is_strong(&cand)
                            && best_res
                                .as_ref()
                                .map_or(true, |(b, _)| cand.confidence > b.confidence)
                        {
                            best_res = Some((cand, band_lo));
                            break;
                        }
                    }
                    cur_lo = band_lo;
                }
                let allow_fwd =
                    (want_opening && spec.master_start <= leadin_fwd_horizon_samps) || want_ext;
                if !best_res.as_ref().is_some_and(|(r, _)| is_strong(r)) && allow_fwd {
                    let max_fwd = if want_opening {
                        LEADIN_MAX_FWD_BANDS.max(ext_bands.min(2))
                    } else {
                        ext_bands.min(2)
                    };
                    let mut cur_hi = donor_end;
                    for _ in 0..max_fwd {
                        if cur_hi >= donor.len() {
                            break;
                        }
                        let band_lo = cur_hi.saturating_sub(spec.window_samps);
                        let band_hi = (band_lo + wide_donor_samps).min(donor.len());
                        if band_hi > band_lo + spec.window_samps {
                            let cand =
                                wide_engine.locate(&master_slice, &donor[band_lo..band_hi], &mut ws);
                            if is_strong(&cand)
                                && best_res
                                    .as_ref()
                                    .map_or(true, |(b, _)| cand.confidence > b.confidence)
                            {
                                best_res = Some((cand, band_lo));
                                break;
                            }
                        }
                        cur_hi = band_hi;
                    }
                }
            }
            best_res
        };

        let donor_len = 120 * sr as usize;
        // Exercise all 4 Tier 3 paths: normal band, global hint band, backward band, forward band.
        let cases: [(&str, usize, usize, Option<i64>, bool); 4] = [
            // (label, master_start_s, true_donor_start_s, global_hint_s, allow_extended)
            ("normal_band", 20, 23, None, false),
            ("global_hint_band", 50, 12, Some(-38 * sr as i64), false),
            ("backward_expanded_band", 45, 18, None, false),
            ("forward_expanded_band", 10, 32, None, true),
        ];

        let mut reused_ws = wide_engine.make_workspace();
        for (label, m_start_s, true_d_start_s, hint, allow_ext) in cases {
            let mut donor: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.03_f32..0.03)).collect();
            let true_d_start = true_d_start_s * sr as usize;
            for i in 0..win_samps {
                donor[true_d_start + i] += master_slice[i];
            }
            let spec = WindowSpec {
                master_start: m_start_s * sr as usize,
                window_samps: win_samps,
                window_s,
                is_opening: true,
            };

            let got = search_tier3_wide_bands(
                &wide_engine,
                &master_slice,
                &donor,
                spec,
                0,
                hint,
                drift_samps,
                wide_donor_samps,
                max_drift_s,
                leadin_horizon_samps,
                leadin_fwd_horizon_samps,
                false,
                allow_ext,
                &mut reused_ws,
            )
            .unwrap_or_else(|| panic!("[{label}] expected Tier 3 match"));
            let expected = direct_reference(&donor, spec, 0, hint, false, allow_ext)
                .unwrap_or_else(|| panic!("[{label}] expected direct reference match"));

            assert_eq!(got.1, expected.1, "[{label}] chosen band start mismatch");
            assert_eq!(
                got.0.donor_offset_in_slice, expected.0.donor_offset_in_slice,
                "[{label}] lag mismatch"
            );
            assert_eq!(
                got.1 + got.0.donor_offset_in_slice,
                true_d_start,
                "[{label}] did not recover exact true donor position"
            );
            assert!(
                (got.0.donor_offset_exact - expected.0.donor_offset_exact).abs() < 1e-5,
                "[{label}] exact lag mismatch: {} vs {}",
                got.0.donor_offset_exact,
                expected.0.donor_offset_exact
            );
            assert!(
                (got.0.confidence - expected.0.confidence).abs() < 1e-4,
                "[{label}] confidence mismatch: {} vs {}",
                got.0.confidence,
                expected.0.confidence
            );
            assert!(
                (got.0.peak_to_second_ratio - expected.0.peak_to_second_ratio).abs() < 1e-4,
                "[{label}] p2s mismatch: {} vs {}",
                got.0.peak_to_second_ratio,
                expected.0.peak_to_second_ratio
            );
        }
    }

    #[test]
    fn fallback_seed_rejects_overlapping_noise_pairs_and_accepts_independent_or_strong_confirmation() {
        let mk = |t: f32, off: f32, conf: f32, win: f32, p2s: f32| {
            (
                AnchorPoint {
                    master_time_s: t,
                    offset_s: off,
                    confidence: conf,
                    window_s: win,
                    peak_to_second_ratio: p2s,
                },
                false,
                false,
                p2s,
            )
        };

        // 1. Overlapping 45s windows (hop 22.5s) with pure-noise p2s (1.03..1.14) and
        //    identical offset (Δoff = 0.000s) MUST NOT hijack seed_offset_samps.
        let noise_overlap = vec![
            mk(135.0, 226.796, 8.2, 45.0, 1.04),
            mk(157.5, 226.796, 7.9, 45.0, 1.08),
            mk(180.0, 191.200, 7.4, 45.0, 1.02),
            mk(202.5, 170.573, 8.8, 45.0, 1.14),
            mk(225.0, 170.573, 8.1, 45.0, 1.09),
        ];
        assert_eq!(
            select_fallback_seed_offset_s(&noise_overlap),
            None,
            "50%-overlapping low-p2s noise pairs must never advance seed_offset_samps"
        );

        // 2. Overlapping pair with genuine p2s >= 1.25 AND strong conf >= 9.0 IS accepted.
        let strong_pair = vec![
            mk(135.0, -10.04, 11.4, 45.0, 1.28),
            mk(157.5, -10.05, 8.6, 45.0, 1.26),
        ];
        let (off, _) = select_fallback_seed_offset_s(&strong_pair)
            .expect("p2s-gated agreeing pair with strong peak should advance seed");
        assert!((off - (-10.05)).abs() < 1e-4);

        // 3. Independent non-overlapping confirmation (>= 3 agreeing windows spanning >= 45s,
        //    so first & last share zero audio) IS accepted even on periodic low-p2s audio.
        let independent_run = vec![
            mk(135.0, -16.92, 7.5, 45.0, 1.08),
            mk(157.5, -16.91, 7.8, 45.0, 1.12),
            mk(180.0, -16.93, 7.6, 45.0, 1.09),
        ];
        let (off_run, _) = select_fallback_seed_offset_s(&independent_run)
            .expect("3 agreeing windows spanning >= window_s should advance seed");
        assert!((off_run - (-16.93)).abs() < 1e-4);

        // 4. Two overlapping windows with p2s >= 1.25 but weak conf (< 9.0) are still rejected.
        let marginal_overlap = vec![
            mk(135.0, 92.0, 7.2, 45.0, 1.26),
            mk(157.5, 92.0, 7.1, 45.0, 1.25),
        ];
        assert_eq!(select_fallback_seed_offset_s(&marginal_overlap), None);
    }

    #[test]
    fn last_reliable_seed_probe_recovers_after_dialog_gap_and_falls_back_on_cut() {
        let sr = 2_000u32;
        let total_s = 260usize;
        let master_n = total_s * sr as usize;
        let off_a_s = 1.0_f32;
        let off_b_s = 3.25_f32; // +2.25s real cut
        let off_a_samp = (off_a_s * sr as f32).round() as usize;
        let off_b_samp = (off_b_s * sr as f32).round() as usize;

        let mut rng = StdRng::seed_from_u64(0x5EED_9808);
        let master: Vec<f32> = (0..master_n)
            .map(|_| rng.gen_range(-0.45_f32..0.45))
            .collect();
        let mut donor: Vec<f32> = (0..master_n + off_b_samp + 4 * sr as usize)
            .map(|_| rng.gen_range(-0.45_f32..0.45))
            .collect();

        // [0..90s): strong match at off_a -> establishes `last_reliable_seed = off_a`.
        for i in 0..90 * sr as usize {
            donor[off_a_samp + i] = master[i] + rng.gen_range(-0.02_f32..0.02);
        }
        // [90..130s): uncorrelated cross-language dialog gap -> breaks consecutive streak!
        // (donor already holds independent random audio here).
        // [130..195s): matching audio resumes at off_a -> `last_reliable_seed` Fast Probe hits!
        for i in 130 * sr as usize..195 * sr as usize {
            donor[off_a_samp + i] = master[i] + rng.gen_range(-0.02_f32..0.02);
        }
        // [195..260s): real cut (+2.25s) to off_b -> probe fails strict ±0.15s gate & falls back to Wide!
        for i in 195 * sr as usize..master_n {
            donor[off_b_samp + i] = master[i] + rng.gen_range(-0.02_f32..0.02);
        }

        let (anchors, stats) =
            correlate_sliding_with_stats(&master, &donor, sr, 16.0, 8.0, 12.0, true, &|_| {});

        assert!(
            stats.fast_probe_hits > 0,
            "last_reliable_seed should allow Fast Probe hits after dialog gap: {stats:?}"
        );
        // Verify post-gap anchors at off_a and post-cut anchors at off_b both carry valid p2s and offsets.
        let post_gap_ok = anchors.iter().any(|a| {
            a.master_time_s >= 132.0
                && a.master_time_s <= 175.0
                && a.confidence >= 10.0
                && a.peak_to_second_ratio >= 2.0
                && (a.offset_s - off_a_s).abs() < 0.02
        });
        assert!(post_gap_ok, "must recover off_a cleanly after uncorrelated dialog gap");

        let post_cut_ok = anchors.iter().any(|a| {
            a.master_time_s >= 200.0
                && a.confidence >= 10.0
                && a.peak_to_second_ratio >= 2.0
                && (a.offset_s - off_b_s).abs() < 0.02
        });
        assert!(post_cut_ok, "real +2.25s cut must bypass probe and lock off_b via Wide FFT");
    }
}
