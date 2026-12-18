//! Low-RAM, audio-only FPS ratio auto-detection for video-less donor (or master)
//! inputs (e.g. standalone `.AC3`/`.DTS`/`.MKA` dubs synced against a Blu-ray).
//!
//! Operates directly on the already-decoded mono `AnchorPcm` (`Vec<i16>`) using a
//! 50 Hz (20 ms/frame) log-RMS amplitude envelope (`~2 MiB` per 3-hour track,
//! immediately dropped on return). Because log-RMS envelopes are invariant to
//! waveform phase, pitch shifts (`PureResample` or `KeepPitch`), cross-language
//! dialogue replacement, and aggressive lossy low-pass cutoffs (e.g. 96 kbps AC-3),
//! this recovers both:
//! - Fine NTSC/Film ratios (`23.976 <-> 24.000`, ~1000 ppm), and
//! - Coarse PAL/NTSC ratios (`25.000 <-> 24.000 / 23.976`, ~4.17–4.27%),
//! even across mid-movie cuts, layer breaks, and extended scenes, while enforcing
//! strict zero-false-positive gates when speeds already match.

use crate::audio::AnchorSample;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;

/// Target envelope sample rate (Hz) — 20 ms per frame (`~2 MiB` for 3 hours).
const ENV_TARGET_HZ: u32 = 50;

/// Minimum track duration (seconds) required to attempt audio-only FPS detection.
const MIN_DURATION_S: f64 = 120.0;

/// Minimum normalized envelope cross-correlation peak `r` for a window hit.
const MIN_WINDOW_R: f32 = 0.30;

/// Minimum z-score above background correlation floor for a window hit.
const MIN_WINDOW_Z: f32 = 3.5;

/// Half-width (seconds) excluded around the correlation peak when computing the
/// background mean/std for `z`.
const PEAK_GUARD_S: f64 = 1.0;

/// Maximum residual deviation (seconds) from local slope before splitting a
/// continuous run (tolerates 20 ms envelope quantization + minor micro-edits
/// while cleanly splitting real cuts / extended scenes).
const RUN_BREAK_TOL_S: f64 = 0.50;

/// Minimum windows per continuous run.
const MIN_RUN_LEN: usize = 3;

/// Maximum allowed linear-model MAD (seconds) for a valid coherent fit.
const MAX_LINEAR_MAD_S: f64 = 0.150;

/// Minimum residual slope magnitude (`600 ppm`) to accept a fine speed mismatch
/// inside the `1.0x` family (`23.976 <-> 24.000` is ~`1000 ppm`).
const MIN_FINE_SLOPE: f64 = 0.000_60;

/// Maximum `MAD_lin / MAD_const` ratio required for fine `1.0x`-family promotion.
const MAX_FINE_MAD_RATIO: f64 = 0.45;

/// Minimum absolute MAD reduction (seconds) required for fine `1.0x`-family promotion.
const MIN_FINE_MAD_REDUCTION_S: f64 = 0.120;

/// Relative snap tolerance (`±250 ppm`) for fine `23.976 <-> 24.000` ratios.
const FINE_SNAP_TOL_REL: f64 = 0.000_25;

/// Relative snap tolerance (`±350 ppm`) for PAL/NTSC ratios (`25 <-> 24 / 23.976`).
const PAL_SNAP_TOL_REL: f64 = 0.000_35;

/// Standard fine ratios inside the `1.0x` family (`donor_fps / master_fps`).
const FINE_STANDARD_RATIOS: [(&str, f64); 2] = [
    ("23.976/24", 1000.0 / 1001.0),
    ("24/23.976", 1001.0 / 1000.0),
];

/// Standard PAL/NTSC ratios (`donor_fps / master_fps`).
const PAL_STANDARD_RATIOS: [(&str, f64); 6] = [
    ("25/24", 25.0 / 24.0),
    ("24/25", 24.0 / 25.0),
    ("25/23.976", 25.0 / (24_000.0 / 1001.0)),
    ("23.976/25", (24_000.0 / 1001.0) / 25.0),
    ("24.975/24", 25_000.0 / 24_024.0),
    ("24/24.975", 24_024.0 / 25_000.0),
];

/// Result of audio-only FPS ratio detection.
#[derive(Debug, Clone, Copy)]
pub struct AudioFpsEstimate {
    /// Final snapped stretch ratio (`target_duration / input_duration` = `donor_fps / master_fps`).
    pub ratio: f64,
    /// Raw unsnapped ratio before snapping to a standard cinema/broadcast ratio.
    pub raw_ratio: f64,
    /// Coarse family ratio (`1.0`, `25/24`, or `24/25`) that won Stage 1.
    pub family_ratio: f64,
    /// Residual slope `d(donor_offset) / d(master_time)` measured inside the winning family.
    pub residual_slope: f64,
    /// Coherent inlier window count across continuous runs.
    pub inliers_used: usize,
    /// Number of continuous runs contributing to the estimate.
    pub runs_used: usize,
    /// Cumulative master-time span (seconds) across continuous runs.
    pub span_s: f64,
    /// Median absolute residual (seconds) under a piecewise-constant model.
    pub mad_const_s: f64,
    /// Median absolute residual (seconds) under the linear-drift model.
    pub mad_linear_s: f64,
    /// Human-readable label of the snapped standard FPS pair.
    pub standard_label: &'static str,
}

#[derive(Debug, Clone, Copy)]
struct EnvHit {
    master_s: f64,
    offset_s: f64,
    r: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct FamilyEval {
    family_ratio: f64,
    inliers_used: usize,
    runs_used: usize,
    span_s: f64,
    score_r: f64,
    slope: f64,
    mad_const_s: f64,
    mad_linear_s: f64,
}

/// Extract a 50 Hz log-RMS amplitude envelope directly from mono anchor samples
/// without allocating any full-rate `f32` buffer.
fn extract_log_rms_envelope<S: AnchorSample>(samples: &[S], hop: usize) -> Vec<f32> {
    if hop == 0 || samples.len() < hop {
        return Vec::new();
    }
    let n_frames = samples.len() / hop;
    let mut out = Vec::with_capacity(n_frames);
    let inv_hop = 1.0_f64 / hop as f64;
    for chunk in samples.chunks_exact(hop) {
        let mut sum_sq = 0.0_f64;
        for &s in chunk {
            let v = f64::from(s.to_f32());
            sum_sq += v * v;
        }
        let rms = (sum_sq * inv_hop + 1e-10).sqrt();
        out.push((rms + 1e-5).ln() as f32);
    }
    out
}

/// Linearly resample a 1D envelope by `ratio` (`out_len = round(in_len * ratio)`).
fn resample_envelope_linear(src: &[f32], ratio: f64) -> Vec<f32> {
    if src.is_empty() || !ratio.is_finite() || ratio <= 0.0 {
        return Vec::new();
    }
    let out_len = ((src.len() as f64) * ratio).round().max(1.0) as usize;
    if out_len == 1 || src.len() == 1 {
        return vec![src[0]; out_len];
    }
    let mut out = Vec::with_capacity(out_len);
    let max_src = (src.len() - 1) as f64;
    let step = max_src / (out_len - 1) as f64;
    for i in 0..out_len {
        let pos = (i as f64) * step;
        let idx = (pos as usize).min(src.len() - 2);
        let frac = (pos - idx as f64) as f32;
        out.push(src[idx] * (1.0 - frac) + src[idx + 1] * frac);
    }
    out
}

/// Smallest even power-of-two FFT length `>= need`.
fn next_pow2_even(need: usize) -> usize {
    need.max(2).next_power_of_two()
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

fn snap_to_standard(raw_ratio: f64, table: &[(&'static str, f64)], tol_rel: f64) -> Option<(&'static str, f64)> {
    let mut best: Option<(&'static str, f64, f64)> = None;
    for &(label, std_ratio) in table {
        let rel_err = ((raw_ratio - std_ratio) / std_ratio).abs();
        if rel_err <= tol_rel && best.map_or(true, |(_, _, b_err)| rel_err < b_err) {
            best = Some((label, std_ratio, rel_err));
        }
    }
    best.map(|(label, std_ratio, _)| (label, std_ratio))
}

/// Evaluate one coarse speed family (`1.0`, `25/24`, or `24/25`) over the 50 Hz
/// log-RMS envelopes and compute coherent-run Theil-Sen statistics.
fn evaluate_family(
    master_env: &[f32],
    donor_env_raw: &[f32],
    env_sr: f64,
    win_n: usize,
    starts_s: &[f64],
    family_ratio: f64,
) -> FamilyEval {
    let resampled_buf;
    let donor_env: &[f32] = if (family_ratio - 1.0).abs() <= 1e-9 {
        donor_env_raw
    } else {
        resampled_buf = resample_envelope_linear(donor_env_raw, family_ratio);
        &resampled_buf
    };

    if donor_env.len() <= win_n || master_env.len() <= win_n {
        return FamilyEval {
            family_ratio,
            mad_const_s: f64::INFINITY,
            mad_linear_s: f64::INFINITY,
            ..Default::default()
        };
    }

    let master_dur_s = master_env.len() as f64 / env_sr;
    let donor_dur_s = donor_env.len() as f64 / env_sr;
    let drift_s = ((master_dur_s - donor_dur_s).abs() + 180.0)
        .clamp(120.0, 600.0)
        .min(master_dur_s.max(donor_dur_s));
    let drift_n = (drift_s * env_sr).round() as usize;
    let max_donor_slice = (win_n + 2 * drift_n).min(donor_env.len());
    let n_fft = next_pow2_even(win_n + max_donor_slice);
    let spec_len = n_fft / 2 + 1;
    let guard_frames = (PEAK_GUARD_S * env_sr).round().max(1.0) as usize;

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let c2r = planner.plan_fft_inverse(n_fft);
    let scratch_len = r2c.get_scratch_len().max(c2r.get_scratch_len());

    let mut hits: Vec<EnvHit> = starts_s
        .par_iter()
        .map_init(
            || {
                (
                    vec![0.0_f32; n_fft],
                    vec![Complex::new(0.0_f32, 0.0); spec_len],
                    vec![Complex::new(0.0_f32, 0.0); spec_len],
                    vec![Complex::new(0.0_f32, 0.0); scratch_len],
                )
            },
            |(time_buf, spec_a, spec_b, scratch), &t_m| {
                let m0 = (t_m * env_sr).round() as usize;
                if m0 + win_n > master_env.len() {
                    return None;
                }
                let d0 = m0.saturating_sub(drift_n);
                let d1 = (m0 + win_n + drift_n).min(donor_env.len());
                if d1 <= d0 + win_n {
                    return None;
                }
                let m_sl = &master_env[m0..m0 + win_n];
                let d_sl = &donor_env[d0..d1];

                // Zero-mean / unit-std master window; skip silent/flat windows.
                let m_mean = m_sl.iter().map(|&v| f64::from(v)).sum::<f64>() / win_n as f64;
                let m_var = m_sl
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - m_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / win_n as f64;
                let m_std = m_var.sqrt();
                if m_std < 1e-4 {
                    return None;
                }
                let inv_m_std = 1.0 / m_std;

                let d_len = d_sl.len();
                let d_mean = d_sl.iter().map(|&v| f64::from(v)).sum::<f64>() / d_len as f64;
                let d_var = d_sl
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - d_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / d_len as f64;
                let d_std = d_var.sqrt();
                if d_std < 1e-4 {
                    return None;
                }
                let inv_d_std = 1.0 / d_std;

                // Forward FFT of normalized master window.
                for (dst, &v) in time_buf[..win_n].iter_mut().zip(m_sl.iter()) {
                    *dst = ((f64::from(v) - m_mean) * inv_m_std) as f32;
                }
                time_buf[win_n..].fill(0.0);
                r2c.process_with_scratch(time_buf, spec_a, scratch)
                    .expect("audio_fps r2c master length mismatch");

                // Forward FFT of normalized donor search slice.
                for (dst, &v) in time_buf[..d_len].iter_mut().zip(d_sl.iter()) {
                    *dst = ((f64::from(v) - d_mean) * inv_d_std) as f32;
                }
                time_buf[d_len..].fill(0.0);
                r2c.process_with_scratch(time_buf, spec_b, scratch)
                    .expect("audio_fps r2c donor length mismatch");

                // Cross-correlation spectrum: B * conj(A) peaks where donor[i + k] matches master[i].
                for (b, &a) in spec_b.iter_mut().zip(spec_a.iter()) {
                    let re = b.re * a.re + b.im * a.im;
                    let im = b.im * a.re - b.re * a.im;
                    *b = Complex::new(re, im);
                }
                spec_b[0].im = 0.0;
                spec_b[spec_len - 1].im = 0.0;

                c2r.process_with_scratch(spec_b, time_buf, scratch)
                    .expect("audio_fps c2r length mismatch");

                let n_lags = d_len - win_n + 1;
                let norm = 1.0_f32 / (n_fft as f32 * win_n as f32);
                let cc = &mut time_buf[..n_lags];
                let mut peak_idx = 0usize;
                let mut peak_val = f32::NEG_INFINITY;
                for (k, v) in cc.iter_mut().enumerate() {
                    *v *= norm;
                    if *v > peak_val {
                        peak_val = *v;
                        peak_idx = k;
                    }
                }

                // Background mean & std excluding ±guard_frames around peak.
                let lo = peak_idx.saturating_sub(guard_frames);
                let hi = (peak_idx + guard_frames).min(n_lags - 1);
                let mut bg_sum = 0.0_f64;
                let mut bg_sq = 0.0_f64;
                let mut bg_n = 0usize;
                for &v in &cc[..lo] {
                    let vf = f64::from(v);
                    bg_sum += vf;
                    bg_sq += vf * vf;
                    bg_n += 1;
                }
                if hi + 1 < n_lags {
                    for &v in &cc[hi + 1..] {
                        let vf = f64::from(v);
                        bg_sum += vf;
                        bg_sq += vf * vf;
                        bg_n += 1;
                    }
                }
                if bg_n < 16 {
                    return None;
                }
                let bg_mean = bg_sum / bg_n as f64;
                let bg_var = (bg_sq / bg_n as f64 - bg_mean * bg_mean).max(0.0);
                let bg_std = bg_var.sqrt() + 1e-12;
                let z = ((f64::from(peak_val) - bg_mean) / bg_std) as f32;

                if peak_val < MIN_WINDOW_R || z < MIN_WINDOW_Z {
                    return None;
                }

                // 3-point parabolic sub-frame refinement when peak is interior.
                let refined_idx = if peak_idx > 0 && peak_idx + 1 < n_lags {
                    let y0 = f64::from(cc[peak_idx - 1]);
                    let y1 = f64::from(cc[peak_idx]);
                    let y2 = f64::from(cc[peak_idx + 1]);
                    let denom = y0 - 2.0 * y1 + y2;
                    if denom.abs() > 1e-12 {
                        let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                        peak_idx as f64 + delta
                    } else {
                        peak_idx as f64
                    }
                } else {
                    peak_idx as f64
                };

                let offset_s = (d0 as f64 + refined_idx - m0 as f64) / env_sr;
                Some(EnvHit {
                    master_s: t_m,
                    offset_s,
                    r: peak_val,
                })
            },
        )
        .flatten()
        .collect();

    hits.sort_by(|a, b| a.master_s.total_cmp(&b.master_s));
    if hits.len() < MIN_RUN_LEN {
        return FamilyEval {
            family_ratio,
            mad_const_s: f64::INFINITY,
            mad_linear_s: f64::INFINITY,
            ..Default::default()
        };
    }

    // Stage 1: short-lag local Theil-Sen median slope (immune to mid-movie cuts).
    let mut local_slopes = Vec::with_capacity(hits.len() * 3);
    for i in 0..hits.len() {
        let max_j = (i + 3).min(hits.len() - 1);
        for j in (i + 1)..=max_j {
            let dt = hits[j].master_s - hits[i].master_s;
            if dt > 10.0 {
                local_slopes.push((hits[j].offset_s - hits[i].offset_s) / dt);
            }
        }
    }
    let s_loc = median_f64(&mut local_slopes)
        .unwrap_or(0.0)
        .clamp(-0.015, 0.015);

    // Split into continuous runs whenever consecutive hits jump off `s_loc`.
    let mut runs: Vec<Vec<EnvHit>> = Vec::new();
    let mut cur: Vec<EnvHit> = vec![hits[0]];
    for &h in &hits[1..] {
        let prev = *cur.last().unwrap();
        let dt = h.master_s - prev.master_s;
        let doff = h.offset_s - prev.offset_s;
        if dt <= 0.0 || (doff - s_loc * dt).abs() > RUN_BREAK_TOL_S {
            if cur.len() >= MIN_RUN_LEN {
                runs.push(cur);
            }
            cur = vec![h];
        } else {
            cur.push(h);
        }
    }
    if cur.len() >= MIN_RUN_LEN {
        runs.push(cur);
    }

    if runs.is_empty() {
        return FamilyEval {
            family_ratio,
            mad_const_s: f64::INFINITY,
            mad_linear_s: f64::INFINITY,
            ..Default::default()
        };
    }

    // Stage 2: intra-run Theil-Sen median slope (prefer pairs >= 60s apart).
    let mut long_slopes = Vec::new();
    let mut all_slopes = Vec::new();
    for run in &runs {
        for i in 0..run.len() {
            for j in (i + 1)..run.len() {
                let dt = run[j].master_s - run[i].master_s;
                if dt > 10.0 {
                    let s = (run[j].offset_s - run[i].offset_s) / dt;
                    all_slopes.push(s);
                    if dt >= 60.0 {
                        long_slopes.push(s);
                    }
                }
            }
        }
    }
    let slope = if !long_slopes.is_empty() {
        median_f64(&mut long_slopes).unwrap_or(0.0)
    } else {
        median_f64(&mut all_slopes).unwrap_or(0.0)
    };

    let inliers_used: usize = runs.iter().map(Vec::len).sum();
    let span_s: f64 = runs
        .iter()
        .map(|r| r.last().unwrap().master_s - r.first().unwrap().master_s)
        .sum();
    let score_r: f64 = runs
        .iter()
        .flat_map(|r| r.iter())
        .map(|h| f64::from(h.r))
        .sum();

    let mut res_const = Vec::with_capacity(inliers_used);
    let mut res_lin = Vec::with_capacity(inliers_used);
    for run in &runs {
        let mut offs: Vec<f64> = run.iter().map(|h| h.offset_s).collect();
        let c_const = median_f64(&mut offs).unwrap_or(0.0);
        let mut ints: Vec<f64> = run
            .iter()
            .map(|h| h.offset_s - slope * h.master_s)
            .collect();
        let c_lin = median_f64(&mut ints).unwrap_or(0.0);
        for h in run {
            res_const.push((h.offset_s - c_const).abs());
            res_lin.push((h.offset_s - (c_lin + slope * h.master_s)).abs());
        }
    }

    let mad_const_s = median_f64(&mut res_const).unwrap_or(f64::INFINITY);
    let mad_linear_s = median_f64(&mut res_lin).unwrap_or(f64::INFINITY);

    // Discard incoherent noisy runs so spurious hits cannot outscore a clean family.
    if mad_linear_s > 0.200 {
        return FamilyEval {
            family_ratio,
            mad_const_s,
            mad_linear_s,
            ..Default::default()
        };
    }

    FamilyEval {
        family_ratio,
        inliers_used,
        runs_used: runs.len(),
        span_s,
        score_r,
        slope,
        mad_const_s,
        mad_linear_s,
    }
}

/// Attempt to auto-detect a non-identity cinema/broadcast FPS ratio purely from
/// the mono anchor PCM buffers (`master` vs `donor` at `sample_rate`).
///
/// Returns `Some(AudioFpsEstimate)` ONLY when strict zero-false-positive gates
/// pass and the measured speed snaps cleanly to a standard ratio (`23.976/24`,
/// `24/23.976`, `25/24`, `24/25`, `25/23.976`, or `23.976/25`). Returns `None`
/// whenever speeds match (`1.0x`) or evidence is insufficient/ambiguous.
pub fn detect_audio_fps_ratio<S: AnchorSample + Sync>(
    master: &[S],
    donor: &[S],
    sample_rate: u32,
) -> Option<AudioFpsEstimate> {
    if sample_rate == 0 || master.is_empty() || donor.is_empty() {
        return None;
    }

    let hop = (sample_rate / ENV_TARGET_HZ).max(1) as usize;
    let env_sr = f64::from(sample_rate) / hop as f64;
    let master_env = extract_log_rms_envelope(master, hop);
    let donor_env = extract_log_rms_envelope(donor, hop);

    let master_dur_s = master_env.len() as f64 / env_sr;
    let donor_dur_s = donor_env.len() as f64 / env_sr;
    if master_dur_s < MIN_DURATION_S || donor_dur_s < MIN_DURATION_S {
        return None;
    }

    let win_s = if master_dur_s >= 1200.0 {
        90.0
    } else {
        (master_dur_s * 0.08).clamp(25.0, 90.0)
    };
    let win_n = (win_s * env_sr).round().max(16.0) as usize;
    let n_windows: usize = if master_dur_s >= 900.0 { 28 } else { 20 };

    let start_lo = (0.05 * master_dur_s).min((master_dur_s - win_s).max(0.0));
    let start_hi = (0.92 * master_dur_s - win_s).max(start_lo);
    if start_hi <= start_lo + 1.0 {
        return None;
    }

    let starts_s: Vec<f64> = (0..n_windows)
        .map(|i| {
            let frac = i as f64 / (n_windows - 1).max(1) as f64;
            start_lo + frac * (start_hi - start_lo)
        })
        .collect();

    let f_id = evaluate_family(&master_env, &donor_env, env_sr, win_n, &starts_s, 1.0);
    let f_pal_up = evaluate_family(
        &master_env,
        &donor_env,
        env_sr,
        win_n,
        &starts_s,
        25.0 / 24.0,
    );
    let f_pal_dn = evaluate_family(
        &master_env,
        &donor_env,
        env_sr,
        win_n,
        &starts_s,
        24.0 / 25.0,
    );

    let min_inliers = if master_dur_s >= 2100.0 { 8 } else { 6 };
    let min_span_s = (master_dur_s * 0.40).min(900.0).max(120.0);

    // Branch A: PAL/NTSC coarse speed mismatch (~4.17–4.27%).
    let best_pal = if (f_pal_up.inliers_used, f_pal_up.score_r.to_bits())
        >= (f_pal_dn.inliers_used, f_pal_dn.score_r.to_bits())
    {
        f_pal_up
    } else {
        f_pal_dn
    };

    if best_pal.inliers_used >= min_inliers
        && best_pal.span_s >= min_span_s
        && best_pal.mad_linear_s <= MAX_LINEAR_MAD_S
        && best_pal.inliers_used >= f_id.inliers_used.saturating_mul(2).max(min_inliers)
        && best_pal.score_r > f_id.score_r * 1.5
    {
        let raw_ratio = best_pal.family_ratio / (1.0 + best_pal.slope);
        if raw_ratio.is_finite() && raw_ratio > 0.0 {
            if let Some((label, snapped)) =
                snap_to_standard(raw_ratio, &PAL_STANDARD_RATIOS, PAL_SNAP_TOL_REL)
            {
                return Some(AudioFpsEstimate {
                    ratio: snapped,
                    raw_ratio,
                    family_ratio: best_pal.family_ratio,
                    residual_slope: best_pal.slope,
                    inliers_used: best_pal.inliers_used,
                    runs_used: best_pal.runs_used,
                    span_s: best_pal.span_s,
                    mad_const_s: best_pal.mad_const_s,
                    mad_linear_s: best_pal.mad_linear_s,
                    standard_label: label,
                });
            }
        }
    }

    // Branch B: Fine NTSC/Film mismatch inside `1.0x` family (`23.976 <-> 24.000`, ~1000 ppm).
    if f_id.inliers_used >= min_inliers
        && f_id.span_s >= min_span_s
        && f_id.mad_linear_s <= MAX_LINEAR_MAD_S
        && f_id.slope.abs() >= MIN_FINE_SLOPE
        && f_id.mad_const_s.is_finite()
        && f_id.mad_linear_s <= f_id.mad_const_s * MAX_FINE_MAD_RATIO
        && (f_id.mad_const_s - f_id.mad_linear_s) >= MIN_FINE_MAD_REDUCTION_S
    {
        let raw_ratio = 1.0 / (1.0 + f_id.slope);
        if raw_ratio.is_finite() && raw_ratio > 0.0 {
            if let Some((label, snapped)) =
                snap_to_standard(raw_ratio, &FINE_STANDARD_RATIOS, FINE_SNAP_TOL_REL)
            {
                return Some(AudioFpsEstimate {
                    ratio: snapped,
                    raw_ratio,
                    family_ratio: 1.0,
                    residual_slope: f_id.slope,
                    inliers_used: f_id.inliers_used,
                    runs_used: f_id.runs_used,
                    span_s: f_id.span_s,
                    mad_const_s: f_id.mad_const_s,
                    mad_linear_s: f_id.mad_linear_s,
                    standard_label: label,
                });
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG (xorshift64) so tests need zero external crates.
    fn xorshift(state: &mut u64) -> f64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        (x as f64) / (u64::MAX as f64) * 2.0 - 1.0
    }

    /// Build a synthetic audio track at `sr` with realistic broadband bursts,
    /// musical/speech-like amplitude modulation (1–4 s phrases + pauses), so its
    /// 50 Hz log-RMS envelope has distinct non-repeating structure.
    fn synth_modulated_audio(dur_s: f64, sr: u32, seed: u64) -> Vec<i16> {
        let n = (dur_s * f64::from(sr)).round() as usize;
        let mut out = Vec::with_capacity(n);
        let mut st = seed;
        // Generate piece-wise random amplitude envelope every 0.35 s so rhythm
        // is richly unique across the entire duration.
        let block = (0.35 * f64::from(sr)).round() as usize;
        let mut amp = 0.25_f64;
        for i in 0..n {
            if i % block == 0 {
                let u = 0.5 * (xorshift(&mut st) + 1.0); // [0, 1]
                // Mix of quiet pauses, mid speech, and loud SFX/music peaks.
                amp = if u < 0.22 {
                    0.005
                } else if u < 0.72 {
                    0.05 + 0.20 * u
                } else {
                    0.35 + 0.45 * u
                };
            }
            let sample = (xorshift(&mut st) * amp * 28_000.0).clamp(-32_767.0, 32_767.0);
            out.push(sample as i16);
        }
        out
    }

    /// Time-scale `master` by `donor_fps / master_fps = ratio` so that the donor
    /// plays at `donor_fps` (`donor_len ≈ master_len / ratio`), optionally
    /// adding independent cross-language "dialogue" noise + an opening offset
    /// and mid-movie cut.
    fn build_donor_from_master(
        master: &[i16],
        sr: u32,
        true_ratio: f64,
        lead_in_cut_s: f64,
        mid_cut_at_s: Option<(f64, f64)>, // (master_cut_t, cut_dur_s removed from donor)
        cross_lang_noise_amp: f64,
        noise_seed: u64,
    ) -> Vec<i16> {
        // First build master-rate donor timeline (with lead-in & optional mid cut removed).
        let lead_samps = (lead_in_cut_s.max(0.0) * f64::from(sr)).round() as usize;
        let mut timeline: Vec<i16> = Vec::with_capacity(master.len());
        let mut st = noise_seed;
        for (idx, &s) in master.iter().enumerate() {
            if idx < lead_samps {
                continue;
            }
            if let Some((cut_t, cut_dur)) = mid_cut_at_s {
                let c0 = (cut_t * f64::from(sr)).round() as usize;
                let c1 = ((cut_t + cut_dur) * f64::from(sr)).round() as usize;
                if idx >= c0 && idx < c1 {
                    continue;
                }
            }
            let mixed = if cross_lang_noise_amp > 0.0 {
                // Independent carrier/noise simulating different dub dialogue over shared M&E.
                let n_val = xorshift(&mut st) * cross_lang_noise_amp * 28_000.0;
                (f64::from(s) * 0.72 + n_val).clamp(-32_767.0, 32_767.0) as i16
            } else {
                s
            };
            timeline.push(mixed);
        }

        // Now resample `timeline` to length `timeline.len() / true_ratio`
        // (matching `target_duration = donor_duration * true_ratio`).
        let out_len = ((timeline.len() as f64) / true_ratio).round().max(1.0) as usize;
        let mut donor = Vec::with_capacity(out_len);
        let max_src = (timeline.len() - 1) as f64;
        let step = max_src / (out_len - 1).max(1) as f64;
        for i in 0..out_len {
            let pos = (i as f64) * step;
            let k = (pos as usize).min(timeline.len() - 2);
            let frac = pos - k as f64;
            let v = f64::from(timeline[k]) * (1.0 - frac) + f64::from(timeline[k + 1]) * frac;
            donor.push(v.round().clamp(-32_767.0, 32_767.0) as i16);
        }
        donor
    }

    #[test]
    fn detects_ntsc_23976_vs_24_with_mid_cut_and_cross_language_noise() {
        let sr = 1_000; // 50 Hz envelope with hop=20 -> exact 20ms frames, fast in test
        let master = synth_modulated_audio(3600.0, sr, 0x1234_5678_9abc_def0);
        let ratio_23976_24 = 1000.0 / 1001.0;
        let donor = build_donor_from_master(
            &master,
            sr,
            ratio_23976_24,
            10.0,                 // 10s master lead-in
            Some((1800.0, 6.75)), // -6.75s mid-movie cut
            0.12,                 // cross-language noise
            0xdead_beef_cafe_0001,
        );
        let est = detect_audio_fps_ratio(&master, &donor, sr)
            .expect("should detect 23.976/24.000 ratio across mid cut");
        assert_eq!(est.standard_label, "23.976/24");
        assert!((est.ratio - ratio_23976_24).abs() < 1e-9);
        assert!(est.runs_used >= 2, "expected >= 2 runs across cut, got {}", est.runs_used);
    }

    #[test]
    fn detects_pal_25_vs_24_and_25_vs_23976_with_cut() {
        let sr = 1_000;
        let master = synth_modulated_audio(2400.0, sr, 0xfeed_face_0000_0042);

        // PAL 25 -> 24 (ratio = 25/24)
        let donor_25_24 = build_donor_from_master(
            &master,
            sr,
            25.0 / 24.0,
            5.0,
            Some((1200.0, 8.0)),
            0.10,
            0x1111_2222_3333_4444,
        );
        let est_25_24 = detect_audio_fps_ratio(&master, &donor_25_24, sr)
            .expect("should detect PAL 25/24");
        assert_eq!(est_25_24.standard_label, "25/24");
        assert!((est_25_24.ratio - 25.0 / 24.0).abs() < 1e-9);

        // PAL 25 -> 23.976 (ratio = 25 / (24000/1001) ≈ 1.0427083)
        let ratio_pal_ntsc = 25.0 / (24_000.0 / 1001.0);
        let donor_25_ntsc = build_donor_from_master(
            &master,
            sr,
            ratio_pal_ntsc,
            4.0,
            Some((1200.0, 6.0)),
            0.10,
            0x5555_6666_7777_8888,
        );
        let est_25_ntsc = detect_audio_fps_ratio(&master, &donor_25_ntsc, sr)
            .expect("should detect PAL 25/23.976");
        assert_eq!(est_25_ntsc.standard_label, "25/23.976");
        assert!((est_25_ntsc.ratio - ratio_pal_ntsc).abs() < 1e-9);

        // Film 23.976 -> PAL 25 (ratio = (24000/1001) / 25 ≈ 0.959041)
        let ratio_ntsc_pal = (24_000.0 / 1001.0) / 25.0;
        let donor_ntsc_pal = build_donor_from_master(
            &master,
            sr,
            ratio_ntsc_pal,
            0.0,
            None,
            0.10,
            0x9999_aaaa_bbbb_cccc,
        );
        let est_ntsc_pal = detect_audio_fps_ratio(&master, &donor_ntsc_pal, sr)
            .expect("should detect 23.976/25");
        assert_eq!(est_ntsc_pal.standard_label, "23.976/25");
        assert!((est_ntsc_pal.ratio - ratio_ntsc_pal).abs() < 1e-9);
    }

    #[test]
    fn zero_false_positive_on_matching_fps_and_extended_edition() {
        let sr = 1_000;
        let master = synth_modulated_audio(3000.0, sr, 0xabcd_ef01_2345_6789);

        // Same FPS (1.0) with opening offset and noise
        let donor_same = build_donor_from_master(
            &master,
            sr,
            1.0,
            12.0,
            None,
            0.12,
            0x0102_0304_0506_0708,
        );
        assert!(
            detect_audio_fps_ratio(&master, &donor_same, sr).is_none(),
            "matching 1.0x speed must never trigger audio FPS adjustment"
        );

        // Extended edition at SAME FPS: two 120s scenes present in master but missing from donor
        let mut ext_donor = Vec::new();
        let cut1 = (900 * sr as usize, 1020 * sr as usize);
        let cut2 = (2000 * sr as usize, 2120 * sr as usize);
        ext_donor.extend_from_slice(&master[..cut1.0]);
        ext_donor.extend_from_slice(&master[cut1.1..cut2.0]);
        ext_donor.extend_from_slice(&master[cut2.1..]);
        assert!(
            detect_audio_fps_ratio(&master, &ext_donor, sr).is_none(),
            "extended edition with large cuts at 1.0x must never false-trigger audio FPS"
        );
    }
}
