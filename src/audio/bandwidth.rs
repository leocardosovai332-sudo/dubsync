//! Spectral useful-bandwidth detection and anti-aliased 2× in-place decimation
//! for anchor PCM buffers (`AnchorPcm`).
//!
//! Low-bitrate audio codecs (e.g. AC-3 96 kbps stereo with a brickwall around
//! 6–6.5 kHz and heavy channel-coupling distortion above ~3.8 kHz) and vintage
//! DVD/VHS/TV dubs (even when re-encoded at high bitrates like AC-3 384 kbps,
//! Opus, or FLAC) lack coherent phase information in the upper half of a 16 kHz
//! anchor spectrum. Because GCC-PHAT phase-whitens every frequency bin equally,
//! those dead/distorted upper bins inject uncorrelated phase noise that degrades
//! `confidence` and `peak_to_second_ratio` (`p2s`).
//!
//! Detecting the actual spectral cutoff directly on the in-memory `AnchorPcm`
//! buffers (in `< 10 ms`) and decimating 2× in-place (`16 kHz -> 8 kHz`) with a
//! linear-phase 31-tap Kaiser anti-aliasing FIR filter:
//! - Covers both low-bitrate streams and high-bitrate re-encodes of band-limited sources;
//! - Never fires on healthy full-band audio (Blu-ray / WEB-DL / vintage full-band);
//! - Halves anchor RAM and FFT compute in `[5/7]` while preserving the exact 8 kHz
//!   `PSR` and `p2s` geometry calibrated across `sliding.rs` and `offset_map.rs`.

use crate::audio::AnchorSample;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;
use std::f32::consts::PI;

/// Reference vocal/instrumental band (Hz) used to normalize high-frequency PSD.
pub const BW_REF_LO_HZ: f32 = 300.0;
pub const BW_REF_HI_HZ: f32 = 3_000.0;

/// Minimum anchor sample rate (Hz) for spectral bandwidth inspection.
pub const BW_INSPECT_MIN_SR: u32 = 12_000;

/// Minimum anchor sample rate (Hz) eligible for automatic 2× decimation (`16 kHz -> 8 kHz`).
pub const AUTO_DECIMATE_MIN_SR: u32 = 16_000;

/// Upper inspection ceiling as a fraction of Nyquist (`0.925 * 8000 = 7400 Hz` at 16 kHz),
/// staying cleanly below FFmpeg's `aresample=16000:filter_size=32` transition knee (~7.5 kHz).
pub const BW_CEIL_NYQUIST_FRAC: f32 = 0.925;

/// Sub-band width and step (Hz) used when scanning downward from the inspection ceiling.
/// At 16 kHz (`df = 31.25 Hz`), a 250 Hz sub-band spans 8 FFT bins — smooth enough to
/// ignore narrow notches while pinpointing brickwall cutoffs (e.g. AC-3 96k at ~6.3–6.5 kHz)
/// without lower-edge energy smearing into upper dead bands.
const BW_SUBBAND_WIDTH_HZ: f32 = 250.0;
const BW_SUBBAND_STEP_HZ: f32 = 200.0;

/// Relative PSD threshold (dB vs `300..3000 Hz` mean PSD) below which a high-frequency
/// sub-band is considered cut off / dead.
///
/// Empirically calibrated against real tracks at 16 kHz (`aresample=16000:filter_size=32`):
/// - Healthy Blu-ray / WEB-DL (2.0 & 5.1): `-11 .. -22 dB` at `7.0..7.4 kHz`
/// - Healthy vintage films / 1978 anime (2.0): `-25 .. -27.3 dB` at `7.0..7.4 kHz`
/// - AC-3 96 kbps brickwall (`~6.3 kHz`): `-36.9 dB` at `6.5..7.0 kHz`, `-62.2 dB` at `7.0..7.4 kHz`
/// - DVD/VHS/TV 4–6 kHz low-pass re-encodes: `-36 .. -70 dB` above cutoff.
pub const BW_CUTOFF_REL_DB: f32 = -36.0;

/// Trigger threshold (Hz): when `min(master_bw_hz, donor_bw_hz) <= 6800 Hz` (and the
/// user did not explicitly override `--anchor-rate`), decimate 2× (`16 kHz -> 8 kHz`).
pub const AUTO_DECIMATE_BW_THRESHOLD_HZ: f32 = 6_800.0;

const BW_FFT_LEN: usize = 512;
const BW_FFT_HOP: usize = 256;
const BW_SAMPLE_WINDOWS: usize = 16;
const BW_WINDOW_S: f32 = 2.0;

/// Minimum window mean-squared level (`-50 dBFS`) to count as active audio.
/// Low enough to accept quiet 5.1 theatrical downmixes while rejecting silence.
const BW_ACTIVE_MIN_MEAN_SQ: f64 = 1e-5; // 10^(-50/10)

/// Minimum active windows required on tracks >= 60 s to trust the estimate.
const BW_MIN_ACTIVE_WINDOWS_LONG: usize = 3;

/// Per-track spectral bandwidth measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackBandwidthEstimate {
    /// Estimated upper useful frequency (Hz). Equals the inspection ceiling
    /// (`~7400 Hz` at 16 kHz) for healthy full-band audio.
    pub effective_bw_hz: f32,
    /// Number of active (non-silent) windows averaged.
    pub active_windows: usize,
    /// Mean PSD (dB rel. `300..3000 Hz`) in `3.0..4.0 kHz`.
    pub band_3_4k_db: f32,
    /// Mean PSD (dB rel. `300..3000 Hz`) in `4.0..5.0 kHz`.
    pub band_4_5k_db: f32,
    /// Mean PSD (dB rel. `300..3000 Hz`) in `5.0..6.0 kHz`.
    pub band_5_6k_db: f32,
    /// Mean PSD (dB rel. `300..3000 Hz`) in `6.0..f_ceil`.
    pub band_6_ceil_db: f32,
    /// Mean PSD (dB rel. `300..3000 Hz`) in the topmost 400 Hz sub-band `[f_ceil-400..f_ceil]`.
    pub top_subband_db: f32,
}

/// Combined bandwidth diagnostic and auto-decimation decision for a master/donor pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorBandwidthReport {
    pub master_bw_hz: Option<f32>,
    pub donor_bw_hz: Option<f32>,
    pub effective_bw_hz: Option<f32>,
    pub auto_band_limit_applied: bool,
    pub original_anchor_rate: u32,
    pub effective_anchor_rate: u32,
    pub master_detail: Option<TrackBandwidthEstimate>,
    pub donor_detail: Option<TrackBandwidthEstimate>,
}

/// Estimate the useful high-frequency bandwidth of a mono anchor signal by
/// averaging normalized Welch PSDs across up to 16 active 2 s windows distributed
/// along the track.
///
/// Returns `None` when `sample_rate < BW_INSPECT_MIN_SR`, when the signal is too
/// short (`< 1.0 s`), or when too few active windows exist (safe fallback).
pub fn estimate_track_bandwidth<S: AnchorSample>(
    samples: &[S],
    sample_rate: u32,
) -> Option<TrackBandwidthEstimate> {
    if sample_rate < BW_INSPECT_MIN_SR {
        return None;
    }
    let sr_f = sample_rate as f32;
    let sr_usize = sample_rate as usize;
    if samples.len() < sr_usize.max(BW_FFT_LEN * 2) {
        return None;
    }

    let dur_s = samples.len() as f32 / sr_f;
    let win_s = if dur_s >= 4.0 { BW_WINDOW_S } else { 1.0 };
    let win_samps = ((win_s * sr_f).round() as usize)
        .min(samples.len())
        .max(BW_FFT_LEN);
    let max_start = samples.len().saturating_sub(win_samps);

    // Distribute up to 16 windows across [5%..95%] for full tracks, or [0..max_start]
    // for short clips.
    let (lo_start, hi_start) = if dur_s >= 40.0 {
        let lo = ((samples.len() as f64 * 0.05).round() as usize).min(max_start);
        let hi = ((samples.len() as f64 * 0.95).round() as usize)
            .saturating_sub(win_samps)
            .max(lo)
            .min(max_start);
        (lo, hi)
    } else {
        (0, max_start)
    };
    let n_windows = if hi_start == lo_start {
        1
    } else {
        BW_SAMPLE_WINDOWS.min(((dur_s / (win_s * 0.5)).ceil() as usize).max(1))
    };

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(BW_FFT_LEN);
    let nbins = BW_FFT_LEN / 2 + 1;
    let mut time_buf = vec![0.0_f32; BW_FFT_LEN];
    let mut spec_buf = vec![Complex::new(0.0_f32, 0.0_f32); nbins];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); r2c.get_scratch_len()];

    let mut hann = [0.0_f32; BW_FFT_LEN];
    let denom_hann = (BW_FFT_LEN - 1) as f32;
    for (i, w) in hann.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / denom_hann).cos());
    }

    let df = sr_f / BW_FFT_LEN as f32;
    let ref_b0 = ((BW_REF_LO_HZ / df).ceil() as usize).clamp(1, nbins - 1);
    let ref_b1 = ((BW_REF_HI_HZ / df).floor() as usize).clamp(ref_b0, nbins - 1);
    let ref_count = (ref_b1 - ref_b0 + 1) as f64;

    let mut avg_psd = vec![0.0_f64; nbins];
    let mut win_psd = vec![0.0_f64; nbins];
    let mut active_windows = 0usize;

    for wi in 0..n_windows {
        let start = if n_windows > 1 {
            lo_start
                + (((hi_start - lo_start) as f64 * wi as f64 / (n_windows - 1) as f64).round()
                    as usize)
        } else {
            lo_start
        };
        let slice = &samples[start..start + win_samps];

        // Fast energy check to skip silence windows.
        let mut sum_sq = 0.0_f64;
        for chunk in slice.chunks(512) {
            let mut acc = 0.0_f32;
            for &s in chunk {
                let v = s.to_f32();
                acc += v * v;
            }
            sum_sq += f64::from(acc);
        }
        let mean_sq = sum_sq / slice.len() as f64;
        if mean_sq < BW_ACTIVE_MIN_MEAN_SQ {
            continue;
        }

        win_psd.fill(0.0);
        let mut frames = 0usize;
        let mut off = 0usize;
        while off + BW_FFT_LEN <= slice.len() {
            let frame = &slice[off..off + BW_FFT_LEN];
            for i in 0..BW_FFT_LEN {
                time_buf[i] = frame[i].to_f32() * hann[i];
            }
            r2c.process_with_scratch(&mut time_buf, &mut spec_buf, &mut scratch)
                .expect("bandwidth Welch R2C length mismatch");
            for (dst, c) in win_psd.iter_mut().zip(spec_buf.iter()) {
                *dst += f64::from(c.re * c.re + c.im * c.im);
            }
            frames += 1;
            off += BW_FFT_HOP;
        }
        if frames == 0 {
            continue;
        }

        let ref_mean = win_psd[ref_b0..=ref_b1].iter().sum::<f64>() / ref_count;
        if ref_mean <= 1e-12 || !ref_mean.is_finite() {
            continue;
        }

        let inv_ref = 1.0 / ref_mean;
        for (dst, &val) in avg_psd.iter_mut().zip(win_psd.iter()) {
            *dst += val * inv_ref;
        }
        active_windows += 1;
    }

    let min_required = if dur_s >= 60.0 {
        BW_MIN_ACTIVE_WINDOWS_LONG
    } else {
        1
    };
    if active_windows < min_required {
        return None;
    }

    let inv_wins = 1.0 / active_windows as f64;
    for v in &mut avg_psd {
        *v *= inv_wins;
    }

    let band_db = |f_lo: f32, f_hi: f32| -> f32 {
        let b0 = ((f_lo / df).ceil() as usize).clamp(1, nbins - 1);
        let b1 = ((f_hi / df).floor() as usize).clamp(b0, nbins - 1);
        let mean = avg_psd[b0..=b1].iter().sum::<f64>() / (b1 - b0 + 1) as f64;
        (10.0 * mean.max(1e-12).log10()) as f32
    };

    let ref_db = band_db(BW_REF_LO_HZ, BW_REF_HI_HZ);
    let rel_band_db = |f_lo: f32, f_hi: f32| -> f32 { band_db(f_lo, f_hi) - ref_db };

    let nyquist_hz = sr_f * 0.5;
    let f_ceil = (nyquist_hz * BW_CEIL_NYQUIST_FRAC).floor();
    let band_3_4k_db = rel_band_db(3_000.0, 4_000.0_f32.min(f_ceil));
    let band_4_5k_db = rel_band_db(4_000.0, 5_000.0_f32.min(f_ceil));
    let band_5_6k_db = rel_band_db(5_000.0, 6_000.0_f32.min(f_ceil));
    let band_6_ceil_db = rel_band_db(6_000.0_f32.min(f_ceil - 200.0), f_ceil);
    let top_subband_db = rel_band_db((f_ceil - BW_SUBBAND_WIDTH_HZ).max(BW_REF_HI_HZ), f_ceil);

    // Scan downward from `f_ceil` in 200 Hz steps using 250 Hz sub-bands to locate
    // the highest frequency that still carries meaningful spectral energy (>= -36 dB).
    // For full-band tracks passing at `f_ceil`, report `f_ceil`; for cut-off tracks,
    // report the sub-band midpoint (`f - width/2`) so a brickwall edge isn't overstated
    // by the upper edge of the band.
    let mut effective_bw_hz = BW_REF_HI_HZ;
    let mut f = f_ceil;
    let mut first_step = true;
    while f >= BW_REF_HI_HZ + BW_SUBBAND_WIDTH_HZ - 1.0 {
        let sub_db = rel_band_db(f - BW_SUBBAND_WIDTH_HZ, f);
        if sub_db >= BW_CUTOFF_REL_DB {
            effective_bw_hz = if first_step {
                f
            } else {
                (f - BW_SUBBAND_WIDTH_HZ * 0.5).max(BW_REF_HI_HZ)
            };
            break;
        }
        first_step = false;
        f -= BW_SUBBAND_STEP_HZ;
    }

    Some(TrackBandwidthEstimate {
        effective_bw_hz,
        active_windows,
        band_3_4k_db,
        band_4_5k_db,
        band_5_6k_db,
        band_6_ceil_db,
        top_subband_db,
    })
}

/// Modified Bessel function of the first kind, order 0 (`I_0(x)`), for Kaiser windows.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = (x * 0.5) * (x * 0.5);
    for k in 1..=20 {
        term *= half_x_sq / (k * k) as f64;
        sum += term;
    }
    sum
}

/// Build the symmetric half (`h[0..=15]`) of a 31-tap Kaiser-windowed (`beta = 6.5`)
/// linear-phase low-pass FIR filter with normalized cutoff `fc = 0.215 * fs`
/// (`3440 Hz` at 16 kHz, reaching `> 55 dB` stopband attenuation by `4000 Hz` so
/// energy in `4.0..4.5 kHz` never aliases back into `3.5..4.0 kHz` on 2× decimation).
fn make_aa_lpf_31_half_taps() -> [f32; 16] {
    const M: usize = 15;
    let fc = 0.215_f64;
    let beta = 6.5_f64;
    let denom = bessel_i0(beta);
    let mut half = [0.0_f64; M + 1];
    half[0] = 2.0 * fc;
    let mut sum = half[0];
    for k in 1..=M {
        let kf = k as f64;
        let sinc = (2.0 * std::f64::consts::PI * fc * kf).sin() / (std::f64::consts::PI * kf);
        let r = kf / M as f64;
        let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
        half[k] = sinc * win;
        sum += 2.0 * half[k];
    }
    let scale = 1.0 / sum;
    let mut out = [0.0_f32; M + 1];
    for i in 0..=M {
        out[i] = (half[i] * scale) as f32;
    }
    out
}

/// In-place 2× anti-aliased decimation (`16 kHz -> 8 kHz`) of a mono `i16` anchor
/// buffer using a 31-tap linear-phase Kaiser low-pass FIR filter.
///
/// Allocates zero temporary heap memory (uses a 48-sample stack buffer for the head
/// overlap and disjoint `split_at_mut` blocks for the interior) and shrinks the
/// buffer's allocation in half immediately via `truncate` + `shrink_to_fit`.
pub fn decimate_2x_inplace(buf: &mut Vec<i16>) {
    const M: usize = 15;
    let n = buf.len();
    let out_len = n / 2;
    if out_len == 0 {
        buf.clear();
        buf.shrink_to_fit();
        return;
    }

    let h = make_aa_lpf_31_half_taps();
    let mut head = [0i16; 48];
    let head_len = n.min(48);
    head[..head_len].copy_from_slice(&buf[..head_len]);

    let body_start = (M + 1).min(out_len);
    let body_end = if n > M {
        ((n - 1 - M) / 2).min(out_len)
    } else {
        0
    };

    // Head [0..body_start]: boundary-clamped via `head` stack copy.
    for i in 0..body_start {
        let c = (2 * i) as isize;
        let get = |idx: isize| -> f32 {
            let k = idx.clamp(0, (n - 1) as isize) as usize;
            if k < head_len {
                head[k] as f32
            } else {
                buf[k] as f32
            }
        };
        let mut acc = h[0] * get(c);
        for k in 1..=M {
            acc += h[k] * (get(c - k as isize) + get(c + k as isize));
        }
        buf[i] = acc.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    }

    // Interior [body_start..body_end]: 100% safe disjoint blocks via `split_at_mut`.
    // For any `b0 >= M + 1`, all reads for `i >= b0` start at `2 * b0 - M > b0`, so
    // choosing `b1 <= 2 * b0 - M` guarantees `dst = &mut left[b0..b1]` and
    // `src = &right[..]` (starting at `b1`) never overlap.
    let mut b0 = body_start;
    while b0 < body_end {
        let max_safe_block = (2 * b0 - M) - b0; // == b0 - M >= 1
        let block_len = max_safe_block.min(4096).min(body_end - b0);
        let b1 = b0 + block_len;
        let (left, right) = buf.split_at_mut(b1);
        let dst = &mut left[b0..b1];
        for (j, out_sample) in dst.iter_mut().enumerate() {
            let i = b0 + j;
            let base = (2 * i - M) - b1;
            let w = &right[base..base + (2 * M + 1)];
            let mut acc = h[0] * w[M] as f32;
            for k in 1..=M {
                acc += h[k] * (w[M - k] as f32 + w[M + k] as f32);
            }
            *out_sample = acc.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
        b0 = b1;
    }

    // Tail [body_end.max(body_start)..out_len]: right-edge clamped.
    for i in body_end.max(body_start)..out_len {
        let c = (2 * i) as isize;
        let get = |idx: isize| -> f32 {
            let k = idx.clamp(0, (n - 1) as isize) as usize;
            if k < head_len {
                head[k] as f32
            } else {
                buf[k] as f32
            }
        };
        let mut acc = h[0] * get(c);
        for k in 1..=M {
            acc += h[k] * (get(c - k as isize) + get(c + k as isize));
        }
        buf[i] = acc.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    }

    buf.truncate(out_len);
    buf.shrink_to_fit();
}

const PURE_RESAMPLE_HALF_TAPS: usize = 16;
const PURE_RESAMPLE_TAPS: usize = PURE_RESAMPLE_HALF_TAPS * 2;
const PURE_RESAMPLE_PHASES: usize = 256;
/// Default stripe length (1M samples = 2 MiB scratch buffer) for multi-threaded
/// in-place Kaiser-windowed sinc resampling with bounded RAM.
const PURE_RESAMPLE_STRIPE_LEN: usize = 1_048_576;

/// Precompute a `(PURE_RESAMPLE_PHASES + 1) × 32` Kaiser-windowed sinc polyphase
/// filter table (`beta = 6.5`, unity DC gain per phase) for linear-interpolated
/// fractional-delay resampling.
fn build_pure_resample_lut(eff_ratio: f64) -> Vec<[f32; PURE_RESAMPLE_TAPS]> {
    let beta = 6.5_f64;
    let denom = bessel_i0(beta);
    // Gently scale cutoff when speeding up (`eff_ratio < 1.0`) so upper frequencies
    // never alias above Nyquist; keep full passband (`0.48 * fs`) when slowing down.
    let fc = 0.48_f64 * eff_ratio.min(1.0);
    let half_f = PURE_RESAMPLE_HALF_TAPS as f64;
    let mut lut = vec![[0.0_f32; PURE_RESAMPLE_TAPS]; PURE_RESAMPLE_PHASES + 1];

    for (p, row) in lut.iter_mut().enumerate() {
        let frac = p as f64 / PURE_RESAMPLE_PHASES as f64;
        let mut raw = [0.0_f64; PURE_RESAMPLE_TAPS];
        let mut sum = 0.0_f64;
        for (m, dst) in raw.iter_mut().enumerate() {
            let k = m as isize - (PURE_RESAMPLE_HALF_TAPS as isize - 1); // -15..=16
            let dist = k as f64 - frac;
            let r = dist / half_f;
            if r.abs() >= 1.0 {
                continue;
            }
            let sinc = if dist.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * std::f64::consts::PI * fc * dist).sin() / (std::f64::consts::PI * dist)
            };
            let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
            let w = sinc * win;
            *dst = w;
            sum += w;
        }
        let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for (dst, &w) in row.iter_mut().zip(raw.iter()) {
            *dst = (w * inv_sum) as f32;
        }
    }
    lut
}

/// Evaluate one resampled output sample at `out_idx` from immutable `src` using the
/// linearly interpolated polyphase Kaiser-sinc table.
#[inline(always)]
fn eval_pure_resample_sample(
    src: &[i16],
    out_idx: usize,
    inv_ratio: f64,
    lut: &[[f32; PURE_RESAMPLE_TAPS]],
) -> i16 {
    let pos = out_idx as f64 * inv_ratio;
    let idx = pos.floor() as isize;
    let frac = pos - idx as f64;
    let pf = frac * PURE_RESAMPLE_PHASES as f64;
    let p0 = (pf as usize).min(PURE_RESAMPLE_PHASES - 1);
    let alpha = (pf - p0 as f64) as f32;
    let one_minus_alpha = 1.0_f32 - alpha;
    let w0 = &lut[p0];
    let w1 = &lut[p0 + 1];

    let start = idx - (PURE_RESAMPLE_HALF_TAPS as isize - 1);
    let n = src.len();
    let mut acc = 0.0_f32;
    if start >= 0 && (start as usize) + PURE_RESAMPLE_TAPS <= n {
        let win = &src[start as usize..start as usize + PURE_RESAMPLE_TAPS];
        for m in 0..PURE_RESAMPLE_TAPS {
            let w = w0[m] * one_minus_alpha + w1[m] * alpha;
            acc += win[m] as f32 * w;
        }
    } else {
        let max_idx = (n - 1) as isize;
        for m in 0..PURE_RESAMPLE_TAPS {
            let s_idx = (start + m as isize).clamp(0, max_idx) as usize;
            let w = w0[m] * one_minus_alpha + w1[m] * alpha;
            acc += src[s_idx] as f32 * w;
        }
    }
    acc.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

/// In-place, multi-threaded 32-tap Kaiser-windowed sinc speed-ratio resampling
/// (`PureResample` equivalent to FFmpeg `asetrate=<sr>/eff_ratio,aresample=<sr>`)
/// on a mono `i16` anchor buffer.
///
/// Convention: `eff_ratio = target_duration / input_duration` (matching
/// `ffmpeg::effective_fps_stretch_ratio(..., FpsAdjustMethod::PureResample)`).
///
/// Uses a bounded 2 MiB stripe buffer + `<= 16`-sample pending carry so peak RAM
/// never duplicates the full anchor buffer:
/// - `eff_ratio < 1.0`: forward striped pass, then `truncate` + `shrink_to_fit`.
/// - `eff_ratio > 1.0`: grows `buf` by `eff_ratio - 1` (`<= 5%`), then backward
///   striped pass.
pub fn resample_pure_inplace(buf: &mut Vec<i16>, eff_ratio: f64) {
    resample_pure_inplace_with_stripe(buf, eff_ratio, PURE_RESAMPLE_STRIPE_LEN);
}

fn resample_pure_inplace_with_stripe(buf: &mut Vec<i16>, eff_ratio: f64, stripe_cap: usize) {
    if buf.is_empty()
        || !eff_ratio.is_finite()
        || eff_ratio <= 0.0
        || (eff_ratio - 1.0).abs() <= 1e-12
    {
        return;
    }

    let in_len = buf.len();
    let out_len = ((in_len as f64) * eff_ratio).round().max(1.0) as usize;
    let inv_ratio = 1.0 / eff_ratio;
    let lut = build_pure_resample_lut(eff_ratio);
    // Guarantee `stripe_cap >= PURE_RESAMPLE_TAPS` so non-final stripes always
    // flush `pending` strictly before `dst_lo` (forward) or `dst_hi` (backward).
    let stripe_cap = stripe_cap.max(PURE_RESAMPLE_TAPS * 2);
    let mut stripe = vec![0i16; stripe_cap.min(out_len)];
    let mut pending: Vec<i16> = Vec::with_capacity(PURE_RESAMPLE_HALF_TAPS + 2);

    if eff_ratio < 1.0 {
        debug_assert!(out_len <= in_len);
        let mut written = 0usize;
        let mut dst_lo = 0usize;
        while dst_lo < out_len {
            let dst_hi = (dst_lo + stripe.len()).min(out_len);
            let cur_len = dst_hi - dst_lo;
            {
                let src: &[i16] = &buf[..in_len];
                stripe[..cur_len]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(j, slot)| {
                        *slot = eval_pure_resample_sample(src, dst_lo + j, inv_ratio, &lut);
                    });
            }

            let next_src_lo = if dst_hi >= out_len {
                out_len
            } else {
                let first_needed = (dst_hi as f64 * inv_ratio).floor() as isize
                    - (PURE_RESAMPLE_HALF_TAPS as isize - 1);
                first_needed.max(0) as usize
            };
            let safe_write_end = dst_hi.min(next_src_lo);
            debug_assert!(safe_write_end >= dst_lo);

            if !pending.is_empty() {
                buf[written..dst_lo].copy_from_slice(&pending);
                pending.clear();
            }
            let ready = safe_write_end - dst_lo;
            if ready > 0 {
                buf[dst_lo..safe_write_end].copy_from_slice(&stripe[..ready]);
            }
            if ready < cur_len {
                pending.extend_from_slice(&stripe[ready..cur_len]);
            }
            written = safe_write_end;
            dst_lo = dst_hi;
        }
        debug_assert!(pending.is_empty());
        debug_assert_eq!(written, out_len);
        buf.truncate(out_len);
        buf.shrink_to_fit();
    } else {
        debug_assert!(out_len >= in_len);
        buf.resize(out_len, 0);
        let mut written_from = out_len;
        let mut dst_hi = out_len;
        while dst_hi > 0 {
            let dst_lo = dst_hi.saturating_sub(stripe.len());
            let cur_len = dst_hi - dst_lo;
            {
                let src: &[i16] = &buf[..in_len];
                stripe[..cur_len]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(j, slot)| {
                        *slot = eval_pure_resample_sample(src, dst_lo + j, inv_ratio, &lut);
                    });
            }

            let safe_write_start = if dst_lo == 0 {
                0
            } else {
                let prev_hi_src = (((dst_lo - 1) as f64 * inv_ratio).floor() as usize
                    + PURE_RESAMPLE_HALF_TAPS
                    + 1)
                .min(in_len);
                dst_lo.max(prev_hi_src)
            };
            debug_assert!(safe_write_start <= dst_hi);

            if !pending.is_empty() {
                buf[dst_hi..written_from].copy_from_slice(&pending);
                pending.clear();
            }
            let hold = safe_write_start - dst_lo;
            if safe_write_start < dst_hi {
                buf[safe_write_start..dst_hi].copy_from_slice(&stripe[hold..cur_len]);
            }
            if hold > 0 {
                pending.extend_from_slice(&stripe[..hold]);
            }
            written_from = safe_write_start;
            dst_hi = dst_lo;
        }
        debug_assert!(pending.is_empty());
        debug_assert_eq!(written_from, 0);
    }
}

/// Inspect both `master` and `donor` anchor PCM buffers for low-bandwidth / brickwall
/// spectral cutoffs and, unless `anchor_rate_explicit` is true, automatically decimate
/// both buffers 2× in-place (`16 kHz -> 8 kHz`) when `min(master_bw_hz, donor_bw_hz)
/// <= AUTO_DECIMATE_BW_THRESHOLD_HZ`.
pub fn evaluate_and_apply_auto_band_limit(
    master: &mut Vec<i16>,
    donor: &mut Vec<i16>,
    sample_rate: &mut u32,
    anchor_rate_explicit: bool,
) -> AnchorBandwidthReport {
    let original_anchor_rate = *sample_rate;
    if original_anchor_rate < BW_INSPECT_MIN_SR {
        return AnchorBandwidthReport {
            master_bw_hz: None,
            donor_bw_hz: None,
            effective_bw_hz: None,
            auto_band_limit_applied: false,
            original_anchor_rate,
            effective_anchor_rate: original_anchor_rate,
            master_detail: None,
            donor_detail: None,
        };
    }

    let (master_detail, donor_detail) = std::thread::scope(|s| {
        let m = s.spawn(|| estimate_track_bandwidth(master.as_slice(), original_anchor_rate));
        let d = s.spawn(|| estimate_track_bandwidth(donor.as_slice(), original_anchor_rate));
        (m.join().ok().flatten(), d.join().ok().flatten())
    });

    let master_bw_hz = master_detail.map(|e| e.effective_bw_hz);
    let donor_bw_hz = donor_detail.map(|e| e.effective_bw_hz);
    let effective_bw_hz = match (master_bw_hz, donor_bw_hz) {
        (Some(m), Some(d)) => Some(m.min(d)),
        (Some(m), None) => Some(m),
        (None, Some(d)) => Some(d),
        (None, None) => None,
    };

    let should_decimate = !anchor_rate_explicit
        && original_anchor_rate >= AUTO_DECIMATE_MIN_SR
        && original_anchor_rate.is_multiple_of(2)
        && effective_bw_hz.is_some_and(|bw| bw <= AUTO_DECIMATE_BW_THRESHOLD_HZ);

    if should_decimate {
        std::thread::scope(|s| {
            s.spawn(|| decimate_2x_inplace(master));
            s.spawn(|| decimate_2x_inplace(donor));
        });
        *sample_rate = original_anchor_rate / 2;
    }

    AnchorBandwidthReport {
        master_bw_hz,
        donor_bw_hz,
        effective_bw_hz,
        auto_band_limit_applied: should_decimate,
        original_anchor_rate,
        effective_anchor_rate: *sample_rate,
        master_detail,
        donor_detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::gcc_phat::PhatEngine;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Synthesize a deterministic broadband signal with optional frequency-domain
    /// brickwall cutoff (`cutoff_hz`) and optional natural spectral tilt (`tilt_db_at_7k`).
    fn synth_signal_i16(
        sr: u32,
        dur_s: f32,
        cutoff_hz: Option<f32>,
        tilt_db_at_7k: f32,
        seed: u64,
    ) -> Vec<i16> {
        let n = (sr as f32 * dur_s).round() as usize;
        let fft_n = n.next_power_of_two();
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(fft_n);
        let c2r = planner.plan_fft_inverse(fft_n);
        let nbins = fft_n / 2 + 1;

        let mut rng = StdRng::seed_from_u64(seed);
        let mut time = vec![0.0_f32; fft_n];
        for s in time[..n].iter_mut() {
            *s = rng.gen_range(-1.0_f32..1.0_f32);
        }
        let mut spec = vec![Complex::new(0.0_f32, 0.0_f32); nbins];
        let mut scratch = vec![
            Complex::new(0.0_f32, 0.0_f32);
            r2c.get_scratch_len().max(c2r.get_scratch_len())
        ];
        r2c.process_with_scratch(&mut time, &mut spec, &mut scratch)
            .unwrap();

        let df = sr as f32 / fft_n as f32;
        for (b, c) in spec.iter_mut().enumerate() {
            let f = b as f32 * df;
            if f < 80.0 {
                *c = Complex::new(0.0, 0.0);
                continue;
            }
            if let Some(cut) = cutoff_hz {
                if f > cut {
                    // Steep brickwall (-60 dB stopband, like AC-3 96k / DVD / VHS lowpass).
                    *c *= 1e-3;
                    continue;
                }
            }
            // Smooth natural roll-off from 300 Hz to 7400 Hz (e.g. -25 dB for vintage audio).
            if f > 300.0 && tilt_db_at_7k < 0.0 {
                let frac = ((f - 300.0) / (7_400.0 - 300.0)).clamp(0.0, 1.0);
                let db = tilt_db_at_7k * frac;
                let amp = 10.0_f32.powf(db / 20.0);
                *c *= amp;
            }
        }
        spec[0].im = 0.0;
        spec[nbins - 1].im = 0.0;

        c2r.process_with_scratch(&mut spec, &mut time, &mut scratch)
            .unwrap();
        let max_abs = time[..n]
            .iter()
            .fold(0.0_f32, |m, &v| m.max(v.abs()))
            .max(1e-6);
        let gain = 0.45 * 32_767.0 / max_abs;
        time[..n]
            .iter()
            .map(|&v| (v * gain).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16)
            .collect()
    }

    #[test]
    fn full_band_healthy_and_vintage_rolloff_never_trigger() {
        let sr = 16_000u32;
        // Modern Blu-ray/WEB-DL (-15 dB at 7.4 kHz)
        let mut modern_m = synth_signal_i16(sr, 12.0, None, -15.0, 1);
        let mut modern_d = synth_signal_i16(sr, 12.0, None, -18.0, 2);
        let mut eff_sr = sr;
        let rep = evaluate_and_apply_auto_band_limit(&mut modern_m, &mut modern_d, &mut eff_sr, false);
        assert!(
            !rep.auto_band_limit_applied,
            "modern full-band audio must never trigger auto band-limit: {rep:?}"
        );
        assert_eq!(eff_sr, 16_000);
        assert!(rep.master_bw_hz.unwrap() >= 7_200.0);
        assert!(rep.donor_bw_hz.unwrap() >= 7_200.0);

        // Vintage 1978–1993 full-band track with steep natural roll-off (-26 dB at 7.4 kHz)
        let mut vintage_m = synth_signal_i16(sr, 12.0, None, -25.0, 3);
        let mut vintage_d = synth_signal_i16(sr, 12.0, None, -26.0, 4);
        let mut eff_sr2 = sr;
        let rep2 =
            evaluate_and_apply_auto_band_limit(&mut vintage_m, &mut vintage_d, &mut eff_sr2, false);
        assert!(
            !rep2.auto_band_limit_applied,
            "vintage full-band audio (-26 dB at 7.4 kHz) must not false-positive: {rep2:?}"
        );
        assert_eq!(eff_sr2, 16_000);
    }

    #[test]
    fn low_bandwidth_cutoff_at_3800_and_6000_hz_triggers_auto_decimation() {
        let sr = 16_000u32;
        // Case 1: Old DVD/VHS dub cut at ~3.8 kHz (even if re-encoded at high bitrate / FLAC)
        let mut m1 = synth_signal_i16(sr, 12.0, None, -16.0, 10);
        let mut d1 = synth_signal_i16(sr, 12.0, Some(3_800.0), -8.0, 11);
        let orig_len = m1.len();
        let mut sr1 = sr;
        let rep1 = evaluate_and_apply_auto_band_limit(&mut m1, &mut d1, &mut sr1, false);
        assert!(
            rep1.auto_band_limit_applied,
            "3.8 kHz cutoff must trigger auto band-limit: {rep1:?}"
        );
        assert_eq!(sr1, 8_000);
        assert_eq!(rep1.effective_anchor_rate, 8_000);
        assert_eq!(m1.len(), orig_len / 2);
        assert_eq!(d1.len(), orig_len / 2);
        assert!(
            rep1.donor_bw_hz.unwrap() <= 4_200.0,
            "expected donor_bw_hz <= 4200, got {:?}",
            rep1.donor_bw_hz
        );
        assert!(rep1.master_bw_hz.unwrap() >= 7_200.0);

        // Case 2: AC-3 96 kbps brickwall around ~6.0 kHz
        let mut m2 = synth_signal_i16(sr, 12.0, None, -20.0, 12);
        let mut d2 = synth_signal_i16(sr, 12.0, Some(6_000.0), -10.0, 13);
        let mut sr2 = sr;
        let rep2 = evaluate_and_apply_auto_band_limit(&mut m2, &mut d2, &mut sr2, false);
        assert!(
            rep2.auto_band_limit_applied,
            "6.0 kHz brickwall must trigger auto band-limit: {rep2:?}"
        );
        assert_eq!(sr2, 8_000);
        assert!(
            rep2.donor_bw_hz.unwrap() <= 6_400.0,
            "expected donor_bw_hz <= 6400, got {:?}",
            rep2.donor_bw_hz
        );
    }

    #[test]
    fn explicit_anchor_rate_override_never_auto_decimates() {
        let sr = 16_000u32;
        let mut m = synth_signal_i16(sr, 12.0, None, -16.0, 20);
        let mut d = synth_signal_i16(sr, 12.0, Some(3_800.0), -8.0, 21);
        let orig_m = m.clone();
        let orig_d = d.clone();
        let mut eff_sr = sr;

        let rep = evaluate_and_apply_auto_band_limit(&mut m, &mut d, &mut eff_sr, true);
        assert!(
            !rep.auto_band_limit_applied,
            "explicit --anchor-rate must disable auto decimation: {rep:?}"
        );
        assert_eq!(eff_sr, 16_000);
        assert_eq!(rep.effective_anchor_rate, 16_000);
        assert_eq!(m, orig_m, "buffers must be untouched when explicit override is set");
        assert_eq!(d, orig_d, "buffers must be untouched when explicit override is set");
        // Still reports measured bandwidths for observability!
        assert!(rep.donor_bw_hz.unwrap() <= 4_200.0);
    }

    #[test]
    fn silent_and_very_short_audio_fall_back_safely_without_triggering() {
        let sr = 16_000u32;
        // Completely silent 12 s buffers
        let mut m_sil = vec![0i16; sr as usize * 12];
        let mut d_sil = vec![0i16; sr as usize * 12];
        let mut sr_sil = sr;
        let rep_sil =
            evaluate_and_apply_auto_band_limit(&mut m_sil, &mut d_sil, &mut sr_sil, false);
        assert!(!rep_sil.auto_band_limit_applied);
        assert_eq!(sr_sil, 16_000);
        assert_eq!(rep_sil.master_bw_hz, None);
        assert_eq!(rep_sil.donor_bw_hz, None);

        // Very short (0.4 s) audio
        let mut m_short = synth_signal_i16(sr, 0.4, Some(3_500.0), 0.0, 30);
        let mut d_short = synth_signal_i16(sr, 0.4, Some(3_500.0), 0.0, 31);
        let mut sr_short = sr;
        let rep_short =
            evaluate_and_apply_auto_band_limit(&mut m_short, &mut d_short, &mut sr_short, false);
        assert!(!rep_short.auto_band_limit_applied);
        assert_eq!(sr_short, 16_000);
        assert_eq!(rep_short.master_bw_hz, None);
    }

    #[test]
    fn decimate_2x_inplace_preserves_passband_and_rejects_alias_band() {
        let sr = 16_000.0_f32;
        let n = 16_000usize;
        // Sum of 1000 Hz passband tone (amp 10000) + 5200 Hz stopband tone (amp 10000).
        let mut sig: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f32 / sr;
                let v = 10_000.0 * (2.0 * PI * 1_000.0 * t).sin()
                    + 10_000.0 * (2.0 * PI * 5_200.0 * t).sin();
                v.round() as i16
            })
            .collect();

        decimate_2x_inplace(&mut sig);
        assert_eq!(sig.len(), n / 2);

        // Check interior [100..n/2 - 100]: 5200 Hz (which would alias to 2800 Hz without AA)
        // must be attenuated > 50 dB while 1000 Hz remains intact (~10000 amplitude).
        let slice = &sig[100..sig.len() - 100];
        let sr_out = 8_000.0_f64;
        let dft_mag = |freq: f64| -> f64 {
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (i, &s) in slice.iter().enumerate() {
                let ang = 2.0 * std::f64::consts::PI * freq * i as f64 / sr_out;
                re += f64::from(s) * ang.cos();
                im -= f64::from(s) * ang.sin();
            }
            (re * re + im * im).sqrt() * 2.0 / slice.len() as f64
        };
        let mag_1k = dft_mag(1_000.0);
        let mag_alias = dft_mag(2_800.0); // 8000 - 5200 = 2800 Hz alias
        assert!(
            (mag_1k - 10_000.0).abs() < 150.0,
            "1 kHz passband amplitude distorted: {mag_1k}"
        );
        let rej_db = 20.0 * (mag_1k / mag_alias.max(1e-6)).log10();
        assert!(
            rej_db > 50.0,
            "insufficient anti-aliasing stopband rejection at 5.2 kHz -> 2.8 kHz: {rej_db:.1} dB"
        );
    }

    #[test]
    fn auto_decimated_gcc_phat_preserves_exact_lag_and_strong_p2s() {
        // Simulate cross-language + low-bitrate AC-3 96k scenario:
        // Shared M&E content lives in [100..3500 Hz] at a known lag;
        // Master has full-band uncorrelated dialogue/sibilants in [3800..7600 Hz],
        // while Donor has uncorrelated codec distortion in [3800..6000 Hz] + brickwall > 6 kHz.
        let sr = 16_000u32;
        let true_lag_16k = 12_344usize; // even sample offset -> exact 6172 at 8 kHz
        let master_len = sr as usize * 8;
        let donor_len = master_len + sr as usize * 4;

        let shared_me = synth_signal_i16(sr, 12.0, Some(3_400.0), -6.0, 100);
        let master_hi = synth_signal_i16(sr, 8.0, None, -4.0, 101);
        let donor_hi = synth_signal_i16(sr, 12.0, Some(6_000.0), -4.0, 102);

        // Extract high-pass component (> 3.6 kHz) for master_hi & donor_hi via subtracting low-pass
        let highpass_approx = |x: &[i16]| -> Vec<i16> {
            let mut lp = x.to_vec();
            // Apply simple 3-sample moving average twice to approximate low component
            for _ in 0..2 {
                let prev = lp.clone();
                for i in 1..lp.len() - 1 {
                    lp[i] = ((prev[i - 1] as i32 + 2 * prev[i] as i32 + prev[i + 1] as i32) / 4)
                        as i16;
                }
            }
            x.iter()
                .zip(lp.iter())
                .map(|(&a, &b)| (a as i32 - b as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
                .collect()
        };
        let m_hp = highpass_approx(&master_hi);
        let d_hp = highpass_approx(&donor_hi);

        let mut master: Vec<i16> = (0..master_len)
            .map(|i| {
                ((shared_me[i] as i32 * 4 / 10) + (m_hp[i] as i32 * 9 / 10))
                    .clamp(i16::MIN as i32, i16::MAX as i32) as i16
            })
            .collect();
        let mut donor: Vec<i16> = (0..donor_len)
            .map(|i| {
                let me = if i >= true_lag_16k && i < true_lag_16k + master_len {
                    shared_me[i - true_lag_16k] as i32 * 4 / 10
                } else {
                    0
                };
                (me + (d_hp[i] as i32 * 9 / 10)).clamp(i16::MIN as i32, i16::MAX as i32) as i16
            })
            .collect();

        // Measure 16 kHz baseline before auto band-limit
        let eng16 = PhatEngine::new(master.len(), donor.len(), sr);
        let mut ws16 = eng16.make_workspace();
        let res16 = eng16.locate(&master, &donor, &mut ws16);

        // Apply automatic bandwidth detection + 2× decimation
        let mut eff_sr = sr;
        let rep = evaluate_and_apply_auto_band_limit(&mut master, &mut donor, &mut eff_sr, false);
        assert!(
            rep.auto_band_limit_applied,
            "6 kHz brickwall donor must trigger auto decimation: {rep:?}"
        );
        assert_eq!(eff_sr, 8_000);

        let eng8 = PhatEngine::new(master.len(), donor.len(), eff_sr);
        let mut ws8 = eng8.make_workspace();
        let res8 = eng8.locate(&master, &donor, &mut ws8);

        let expected_lag_8k = true_lag_16k / 2;
        assert!(
            res8.donor_offset_in_slice.abs_diff(expected_lag_8k) <= 1,
            "decimated 8 kHz lag mismatch: got {}, expected {expected_lag_8k}",
            res8.donor_offset_in_slice
        );
        assert!(
            res8.peak_to_second_ratio > 2.5,
            "decimated 8 kHz must maintain strong p2s >> 1.25 (got {:.3}, 16k baseline had {:.3})",
            res8.peak_to_second_ratio,
            res16.peak_to_second_ratio
        );
        assert!(
            res8.peak_to_second_ratio > res16.peak_to_second_ratio,
            "decimated 8 kHz p2s ({:.3}) should beat corrupted-highs 16 kHz p2s ({:.3})",
            res8.peak_to_second_ratio,
            res16.peak_to_second_ratio
        );
    }

    #[test]
    fn resample_pure_inplace_matches_out_of_place_reference_across_ratios_and_stripes() {
        let src: Vec<i16> = (0..4_321)
            .map(|i| {
                let t = i as f64 / 8_000.0;
                let v = 9_000.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 5_000.0 * (2.0 * std::f64::consts::PI * 1_730.0 * t).cos()
                    + 3_000.0 * (2.0 * std::f64::consts::PI * 2_900.0 * t).sin();
                v.round().clamp(-32_768.0, 32_767.0) as i16
            })
            .collect();

        let ratios = [
            0.99995,
            1000.0 / 1001.0,
            24.0 / 25.0,
            (24_000.0 / 1001.0) / 25.0,
            1.00005,
            1001.0 / 1000.0,
            25.0 / 24.0,
            25.0 / (24_000.0 / 1001.0),
        ];

        for &ratio in &ratios {
            let out_len = ((src.len() as f64) * ratio).round().max(1.0) as usize;
            let inv_ratio = 1.0 / ratio;
            let lut = build_pure_resample_lut(ratio);
            let expected: Vec<i16> = (0..out_len)
                .map(|i| eval_pure_resample_sample(&src, i, inv_ratio, &lut))
                .collect();

            // Tight stripe (64 samples) stresses multi-stripe pending overlap flushes.
            let mut tight = src.clone();
            resample_pure_inplace_with_stripe(&mut tight, ratio, 64);
            assert_eq!(
                tight, expected,
                "tight-stripe in-place resample diverged for ratio {ratio:.6}"
            );

            // Default production stripe size.
            let mut full = src.clone();
            resample_pure_inplace(&mut full, ratio);
            assert_eq!(
                full, expected,
                "default-stripe in-place resample diverged for ratio {ratio:.6}"
            );
        }
    }

    #[test]
    fn resample_pure_inplace_preserves_scaled_tone_with_high_snr() {
        let sr = 8_000.0_f64;
        let f_in = 1_000.0_f64;
        let n = 16_000usize;
        let src: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f64 / sr;
                (16_000.0 * (2.0 * std::f64::consts::PI * f_in * t).sin()).round() as i16
            })
            .collect();

        for &ratio in &[1000.0 / 1001.0, 25.0 / 24.0] {
            let mut got = src.clone();
            resample_pure_inplace(&mut got, ratio);
            let margin = 64usize;
            let mut sig_sq = 0.0_f64;
            let mut err_sq = 0.0_f64;
            for i in margin..(got.len() - margin) {
                let t_orig = (i as f64 / ratio) / sr;
                let ideal = 16_000.0 * (2.0 * std::f64::consts::PI * f_in * t_orig).sin();
                let diff = f64::from(got[i]) - ideal;
                sig_sq += ideal * ideal;
                err_sq += diff * diff;
            }
            let snr_db = 10.0 * (sig_sq / err_sq.max(1e-12)).log10();
            assert!(
                snr_db > 55.0,
                "expected >55 dB SNR for ratio {ratio:.6}, got {snr_db:.2} dB"
            );
        }
    }
}
