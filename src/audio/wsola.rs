//! Coupled multichannel WSOLA (Waveform Similarity Overlap-Add) time-stretcher.
//!
//! Dedicated to micro-stretches (`1.0×`–`1.5×`) inside `--smooth-gaps`
//! (`prepare_gap_patch`), avoiding STFT/phase-vocoder metallic artefacts and
//! preserving exact inter-channel phase coherence across mono, stereo, and 5.1
//! surround tracks.

/// Default analysis/synthesis window duration in seconds (36 ms, even frames).
const WSOLA_WIN_S: f64 = 0.036;
/// Default NCC lag search radius in seconds (±14 ms).
const WSOLA_SEARCH_S: f64 = 0.014;
/// Maximum stretch ratio handled by WSOLA in `prepare_gap_patch`.
pub const WSOLA_MAX_RATIO: f64 = 1.5;

/// Return `(win, search_radius)` in frames for `sample_rate`.
///
/// `win` is guaranteed even (`>= 4`) so `hop = win / 2` satisfies exact 50%
/// periodic Hann COLA (`w[i] + w[i + hop] == 1.0`).
#[inline]
pub fn wsola_params(sample_rate: u32) -> (usize, usize) {
    let sr = sample_rate.max(1) as f64;
    let raw_win = (sr * WSOLA_WIN_S).round() as usize;
    // Round to nearest even integer >= 4.
    let win = ((raw_win + 1) & !1).max(4);
    let search_radius = ((sr * WSOLA_SEARCH_S).round() as usize).max(1);
    (win, search_radius)
}

/// Return `true` when `(src_frames, target_frames)` qualifies for coupled WSOLA
/// in `--smooth-gaps`:
/// - non-shrinking (`target_frames >= src_frames`),
/// - micro-stretch ratio `<= WSOLA_MAX_RATIO` (`1.5×`),
/// - input long enough for window + symmetric search (`src_frames >= win + 2 * search_radius`)
///   and at least `3 * hop` frames for anchored overlap-add.
#[inline]
pub fn can_use_wsola(src_frames: usize, target_frames: usize, sample_rate: u32) -> bool {
    if src_frames == 0 || target_frames < src_frames {
        return false;
    }
    let ratio = target_frames as f64 / src_frames as f64;
    if ratio > WSOLA_MAX_RATIO {
        return false;
    }
    let (win, search_radius) = wsola_params(sample_rate);
    let hop = win / 2;
    let min_frames = (win + 2 * search_radius).max(3 * hop);
    src_frames >= min_frames
}

/// Build the periodic Hann window of even length `win = 2 * hop`.
///
/// For every `0 <= i < hop`:
/// `w[i] + w[i + hop] == 1.0` (exact COLA with zero gain modulation).
fn periodic_hann(win: usize) -> Vec<f32> {
    let mut w = Vec::with_capacity(win);
    let inv_win = 2.0 * std::f64::consts::PI / win as f64;
    for i in 0..win {
        let val = 0.5 * (1.0 - (inv_win * i as f64).cos());
        w.push(val as f32);
    }
    w
}

/// Compute exact `f64` dot product of two equal-length `f32` slices using
/// 4 independent SIMD/scalar accumulators (`float64x2_t × 4` on AArch64 NEON,
/// 4-way unrolled `f64` elsewhere) to eliminate the serial FMA dependency chain
/// while preserving full `f64` precision across all lags.
#[inline]
fn dot_f32_as_f64(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = a.len();
        let mut i = 0usize;
        // SAFETY: NEON (`asimd`) is mandatory on all AArch64 targets; loop bounds
        // ensure every `vld1q_f32` reads 4 in-bounds `f32` elements (`i + 8 <= n`).
        unsafe {
            let mut acc0 = vdupq_n_f64(0.0);
            let mut acc1 = vdupq_n_f64(0.0);
            let mut acc2 = vdupq_n_f64(0.0);
            let mut acc3 = vdupq_n_f64(0.0);
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            while i + 8 <= n {
                let va0 = vld1q_f32(pa.add(i));
                let vb0 = vld1q_f32(pb.add(i));
                let va1 = vld1q_f32(pa.add(i + 4));
                let vb1 = vld1q_f32(pb.add(i + 4));

                acc0 = vfmaq_f64(
                    acc0,
                    vcvt_f64_f32(vget_low_f32(va0)),
                    vcvt_f64_f32(vget_low_f32(vb0)),
                );
                acc1 = vfmaq_f64(
                    acc1,
                    vcvt_f64_f32(vget_high_f32(va0)),
                    vcvt_f64_f32(vget_high_f32(vb0)),
                );
                acc2 = vfmaq_f64(
                    acc2,
                    vcvt_f64_f32(vget_low_f32(va1)),
                    vcvt_f64_f32(vget_low_f32(vb1)),
                );
                acc3 = vfmaq_f64(
                    acc3,
                    vcvt_f64_f32(vget_high_f32(va1)),
                    vcvt_f64_f32(vget_high_f32(vb1)),
                );
                i += 8;
            }
            let sum_v = vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3));
            let mut dot = vaddvq_f64(sum_v);
            while i < n {
                dot += (*pa.add(i) as f64) * (*pb.add(i) as f64);
                i += 1;
            }
            dot
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut dot0 = 0.0_f64;
        let mut dot1 = 0.0_f64;
        let mut dot2 = 0.0_f64;
        let mut dot3 = 0.0_f64;
        let ca = a.chunks_exact(4);
        let cb = b.chunks_exact(4);
        let ra = ca.remainder();
        let rb = cb.remainder();
        for (xa, xb) in ca.zip(cb) {
            dot0 += (xa[0] as f64) * (xb[0] as f64);
            dot1 += (xa[1] as f64) * (xb[1] as f64);
            dot2 += (xa[2] as f64) * (xb[2] as f64);
            dot3 += (xa[3] as f64) * (xb[3] as f64);
        }
        let mut dot = (dot0 + dot1) + (dot2 + dot3);
        for (&xa, &xb) in ra.iter().zip(rb.iter()) {
            dot += (xa as f64) * (xb as f64);
        }
        dot
    }
}

/// Compute normalized cross-correlation (NCC) between `mono[ref_pos .. ref_pos + len]`
/// and `mono[cand_pos .. cand_pos + len]` using precomputed squared-energy prefix sums.
///
/// Returns `None` when either window has near-zero energy (`<= eps`).
#[inline]
fn ncc_window(
    mono: &[f32],
    prefix_sq: &[f64],
    ref_pos: usize,
    cand_pos: usize,
    len: usize,
    ref_energy: f64,
    eps: f64,
) -> Option<f64> {
    let cand_energy = prefix_sq[cand_pos + len] - prefix_sq[cand_pos];
    if cand_energy <= eps {
        return None;
    }
    let a = &mono[ref_pos..ref_pos + len];
    let b = &mono[cand_pos..cand_pos + len];
    let dot = dot_f32_as_f64(a, b);
    let denom = (ref_energy * cand_energy).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return None;
    }
    let score = dot / denom;
    if score.is_finite() {
        Some(score)
    } else {
        None
    }
}

/// Find the best analysis start position in `[lo, hi]` around `ideal` by maximizing
/// NCC against `ref_left` (length `hop`).
///
/// Iterates lags in order of increasing `|lag|` (`0, -1, +1, -2, +2, ...`) so ties
/// naturally prefer the smallest displacement. Falls back to `ideal.clamp(lo, hi)`
/// when reference or all candidate windows are near-silent.
fn find_best_single_sided(
    mono: &[f32],
    prefix_sq: &[f64],
    ref_left_pos: usize,
    ideal: usize,
    lo: usize,
    hi: usize,
    hop: usize,
    eps: f64,
) -> usize {
    let center = ideal.clamp(lo, hi);
    let ref_e = prefix_sq[ref_left_pos + hop] - prefix_sq[ref_left_pos];
    if ref_e <= eps {
        return center;
    }

    let max_d = (center - lo).max(hi - center);
    let mut best_pos = center;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;

    let mut eval = |cand: usize| {
        if let Some(score) = ncc_window(mono, prefix_sq, ref_left_pos, cand, hop, ref_e, eps) {
            if !found || score > best_score {
                found = true;
                best_score = score;
                best_pos = cand;
            }
        }
    };

    eval(center);
    for d in 1..=max_d {
        if center >= lo + d {
            eval(center - d);
        }
        if center + d <= hi {
            eval(center + d);
        }
    }

    if found {
        best_pos
    } else {
        center
    }
}

/// Find the best analysis start position in `[lo, hi]` for the penultimate block,
/// balancing phase continuity with both its left predecessor (`ref_left_pos`) and
/// the fixed anchored final block (`ref_right_pos`).
///
/// Maximizing `0.7 * min(ncc_l, ncc_r) + 0.15 * (ncc_l + ncc_r)` guarantees that
/// even under worst-case global phase mismatch, any residual phase difference is
/// split evenly across the final two overlaps instead of cancelling at one boundary.
#[allow(clippy::too_many_arguments)]
fn find_best_penultimate(
    mono: &[f32],
    prefix_sq: &[f64],
    ref_left_pos: usize,
    ref_right_pos: usize,
    ideal: usize,
    lo: usize,
    hi: usize,
    hop: usize,
    eps: f64,
) -> usize {
    let center = ideal.clamp(lo, hi);
    let ref_l_e = prefix_sq[ref_left_pos + hop] - prefix_sq[ref_left_pos];
    let ref_r_e = prefix_sq[ref_right_pos + hop] - prefix_sq[ref_right_pos];

    match (ref_l_e > eps, ref_r_e > eps) {
        (false, false) => return center,
        (true, false) => {
            return find_best_single_sided(
                mono,
                prefix_sq,
                ref_left_pos,
                ideal,
                lo,
                hi,
                hop,
                eps,
            );
        }
        (false, true) => {
            // Only the right boundary has energy: align cand's right half to ref_right.
            let max_d = (center - lo).max(hi - center);
            let mut best_pos = center;
            let mut best_score = f64::NEG_INFINITY;
            let mut found = false;
            let mut eval = |cand: usize| {
                if let Some(score) =
                    ncc_window(mono, prefix_sq, ref_right_pos, cand + hop, hop, ref_r_e, eps)
                {
                    if !found || score > best_score {
                        found = true;
                        best_score = score;
                        best_pos = cand;
                    }
                }
            };
            eval(center);
            for d in 1..=max_d {
                if center >= lo + d {
                    eval(center - d);
                }
                if center + d <= hi {
                    eval(center + d);
                }
            }
            return if found { best_pos } else { center };
        }
        (true, true) => {}
    }

    let max_d = (center - lo).max(hi - center);
    let mut best_pos = center;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;

    let mut eval = |cand: usize| {
        let nl = ncc_window(mono, prefix_sq, ref_left_pos, cand, hop, ref_l_e, eps);
        let nr = ncc_window(mono, prefix_sq, ref_right_pos, cand + hop, hop, ref_r_e, eps);
        if let (Some(l), Some(r)) = (nl, nr) {
            let score = 0.7 * l.min(r) + 0.15 * (l + r);
            if !found || score > best_score {
                found = true;
                best_score = score;
                best_pos = cand;
            }
        }
    };

    eval(center);
    for d in 1..=max_d {
        if center >= lo + d {
            eval(center - d);
        }
        if center + d <= hi {
            eval(center + d);
        }
    }

    if found {
        best_pos
    } else {
        center
    }
}

/// Linear interpolation fallback for degenerate tiny inputs (`< 6` frames) so
/// `stretch_wsola_coupled` never panics and always preserves endpoints and exact
/// output length.
fn linear_fallback(samples: &[f32], channels: usize, src_frames: usize, target_frames: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; target_frames * channels];
    if src_frames == 0 || target_frames == 0 {
        return out;
    }
    if src_frames == 1 || target_frames == 1 {
        for f in 0..target_frames {
            let src_idx = if f == target_frames - 1 {
                src_frames - 1
            } else {
                0
            };
            out[f * channels..(f + 1) * channels]
                .copy_from_slice(&samples[src_idx * channels..(src_idx + 1) * channels]);
        }
        return out;
    }
    let scale = (src_frames - 1) as f64 / (target_frames - 1) as f64;
    for f in 0..target_frames {
        let pos = f as f64 * scale;
        let idx0 = (pos.floor() as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = (pos - idx0 as f64) as f32;
        let inv = 1.0 - frac;
        let o = f * channels;
        let s0 = idx0 * channels;
        let s1 = idx1 * channels;
        for c in 0..channels {
            out[o + c] = samples[s0 + c] * inv + samples[s1 + c] * frac;
        }
    }
    out
}

/// Time-stretch interleaved multichannel PCM (`samples`) to exactly `target_frames`
/// frames using coupled multichannel WSOLA with 50% periodic Hann overlap.
///
/// Key guarantees:
/// - Output length is always `target_frames * channels` with no `NaN`/`Inf`.
/// - Strict inter-channel coupling: a single mono average drives NCC lag search,
///   and the chosen `lag` is applied identically to every channel.
/// - Exact COLA (`w[i] + w[i + hop] == 1.0`) across every overlap with zero gain
///   modulation.
/// - Anchored outer boundaries: the first block starts at `src_pos = 0` (`lag = 0`)
///   and the final block ends at `src_frames` (`lag = 0`), preserving phase
///   continuity with adjacent unstretched segments.
pub fn stretch_wsola_coupled(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    target_frames: usize,
) -> Vec<f32> {
    if channels == 0 || target_frames == 0 {
        return Vec::new();
    }
    let src_frames = samples.len() / channels;
    if src_frames == 0 {
        return vec![0.0_f32; target_frames * channels];
    }
    if target_frames == src_frames {
        return samples[..src_frames * channels].to_vec();
    }

    let (default_win, default_radius) = wsola_params(sample_rate);
    // Ensure `win` is even and `3 * hop <= min(src_frames, target_frames)`.
    let min_len = src_frames.min(target_frames);
    let max_win = ((min_len * 2) / 3) & !1;
    if max_win < 4 {
        return linear_fallback(samples, channels, src_frames, target_frames);
    }
    let win = default_win.min(max_win);
    let hop = win / 2;
    let search_radius = default_radius.min(src_frames.saturating_sub(win) / 2);

    // Downmix to mono (mean across channels) for coupled NCC search.
    let mut mono = Vec::with_capacity(src_frames);
    if channels == 1 {
        mono.extend_from_slice(&samples[..src_frames]);
    } else {
        let inv_ch = 1.0_f32 / channels as f32;
        for f in 0..src_frames {
            let base = f * channels;
            let mut sum = 0.0_f32;
            for c in 0..channels {
                sum += samples[base + c];
            }
            mono.push(sum * inv_ch);
        }
    }

    // Prefix sum of squared mono samples for O(1) window energy queries.
    let mut prefix_sq = Vec::with_capacity(src_frames + 1);
    prefix_sq.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &s in &mono {
        let v = s as f64;
        acc += v * v;
        prefix_sq.push(acc);
    }

    let hann = periodic_hann(win);
    let eps = 1e-12 * (hop as f64);

    // Block layout:
    //   target_frames = total_full_hops * hop + rem, with total_full_hops >= 3 and 0 <= rem < hop.
    //   num_blocks = total_full_hops - 1 >= 2.
    //   - Block 0 at out_pos = 0 (len = 2*hop), anchored at src_pos = 0:
    //       [0..hop) weight 1.0, [hop..2*hop) weight hann[hop..2*hop].
    //   - Interior blocks k = 1 .. num_blocks - 1 at out_pos = k*hop (len = 2*hop):
    //       [0..hop) weight hann[0..hop], [hop..2*hop) weight hann[hop..2*hop].
    //   - Final block k = num_blocks - 1 at out_pos = (num_blocks - 1)*hop
    //     (len = last_len = 2*hop + rem), anchored at src_pos = src_frames - last_len:
    //       [0..hop) weight hann[0..hop], [hop..last_len) weight 1.0.
    //
    // Every overlap region has exact length `hop` and exact COLA sum == 1.0.
    let total_full_hops = target_frames / hop;
    let rem = target_frames % hop;
    let num_blocks = total_full_hops - 1;
    let last_len = win + rem;
    let last_src_pos = src_frames - last_len;
    let max_interior_src = src_frames - win;

    let mut out = vec![0.0_f32; target_frames * channels];

    // Block 0: anchored at start (`src_pos = 0`, `lag = 0`).
    {
        // Unwindowed leading half `[0..hop)` → exact copy of start of input.
        out[..hop * channels].copy_from_slice(&samples[..hop * channels]);
        // Windowed trailing half `[hop..win)` fading out into Block 1.
        for j in hop..win {
            let w = hann[j];
            let base = j * channels;
            for c in 0..channels {
                out[base + c] = samples[base + c] * w;
            }
        }
    }

    let mut prev_src = 0usize;
    let span_blocks = (num_blocks - 1) as f64;

    // Interior blocks `k = 1 .. num_blocks - 1`.
    for k in 1..(num_blocks - 1) {
        let ideal = ((k as f64) * (last_src_pos as f64) / span_blocks).round() as usize;
        let lo = ideal.saturating_sub(search_radius);
        let hi = (ideal + search_radius).min(max_interior_src);
        let ref_left_pos = prev_src + hop;

        let src_pos = if k == num_blocks - 2 {
            find_best_penultimate(
                &mono,
                &prefix_sq,
                ref_left_pos,
                last_src_pos,
                ideal,
                lo,
                hi,
                hop,
                eps,
            )
        } else {
            find_best_single_sided(
                &mono,
                &prefix_sq,
                ref_left_pos,
                ideal,
                lo,
                hi,
                hop,
                eps,
            )
        };

        let out_start = k * hop;
        for j in 0..win {
            let w = hann[j];
            let o_base = (out_start + j) * channels;
            let s_base = (src_pos + j) * channels;
            for c in 0..channels {
                out[o_base + c] += samples[s_base + c] * w;
            }
        }

        prev_src = src_pos;
    }

    // Final block (`k = num_blocks - 1`): anchored at end (`src_pos = last_src_pos`, `lag = 0`).
    {
        let out_start = (num_blocks - 1) * hop;
        // Overlapping leading half `[0..hop)` fading in over the penultimate block.
        for j in 0..hop {
            let w = hann[j];
            let o_base = (out_start + j) * channels;
            let s_base = (last_src_pos + j) * channels;
            for c in 0..channels {
                out[o_base + c] += samples[s_base + c] * w;
            }
        }
        // Unwindowed trailing tail `[hop..last_len)` → exact copy of end of input.
        let tail_frames = last_len - hop;
        let o_tail = (out_start + hop) * channels;
        let s_tail = (last_src_pos + hop) * channels;
        out[o_tail..o_tail + tail_frames * channels]
            .copy_from_slice(&samples[s_tail..s_tail + tail_frames * channels]);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_window_satisfies_exact_cola() {
        for sr in [16_000u32, 44_100, 48_000] {
            let (win, _) = wsola_params(sr);
            assert_eq!(win % 2, 0, "window must be even for sr={sr}");
            let hop = win / 2;
            let w = periodic_hann(win);
            for i in 0..hop {
                let sum = w[i] + w[i + hop];
                assert!(
                    (sum - 1.0).abs() < 1e-6,
                    "COLA violated at sr={sr}, i={i}: w[i]+w[i+hop]={sum}"
                );
            }
        }
    }

    #[test]
    fn exact_output_length_for_mono_stereo_and_5_1() {
        let sr = 48_000u32;
        let src_frames = 28_800usize; // 0.6 s
        for &channels in &[1usize, 2, 6] {
            let samples: Vec<f32> = (0..src_frames * channels)
                .map(|i| {
                    let f = i / channels;
                    let t = f as f32 / sr as f32;
                    (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.25
                })
                .collect();

            for &ratio in &[1.0_f64, 1.03, 1.05, 1.10, 1.25] {
                let target_frames = (src_frames as f64 * ratio).round() as usize;
                let out = stretch_wsola_coupled(&samples, channels, sr, target_frames);
                assert_eq!(
                    out.len(),
                    target_frames * channels,
                    "length mismatch for ch={channels}, ratio={ratio}"
                );
                assert!(
                    out.iter().all(|s| s.is_finite()),
                    "non-finite sample for ch={channels}, ratio={ratio}"
                );
            }
        }
    }

    #[test]
    fn preserves_interchannel_phase_coherence_in_6ch() {
        let sr = 48_000u32;
        let channels = 6usize;
        let src_frames = 48_000usize; // 1.0 s

        // Case A: 6 identical channels with rich multi-tone + noise content.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_noise = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((state >> 33) as i32) as f32 / (i32::MAX as f32);
            bits * 0.15
        };

        let mut base = Vec::with_capacity(src_frames);
        for f in 0..src_frames {
            let t = f as f32 / sr as f32;
            let tone = 0.2 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                + 0.1 * (2.0 * std::f32::consts::PI * 510.0 * t).sin();
            base.push(tone + next_noise());
        }

        // Fixed per-channel DC offsets to also verify exact COLA preservation.
        let dc_offsets = [0.0_f32, 0.01, -0.02, 0.03, -0.015, 0.025];
        let mut samples_identical = Vec::with_capacity(src_frames * channels);
        let mut samples_offset = Vec::with_capacity(src_frames * channels);
        for &s in &base {
            for &dc in &dc_offsets {
                samples_identical.push(s);
                samples_offset.push(s + dc);
            }
        }

        for &ratio in &[1.05_f64, 1.10_f64] {
            let target_frames = (src_frames as f64 * ratio).round() as usize;

            let out_id = stretch_wsola_coupled(&samples_identical, channels, sr, target_frames);
            let mut max_diff_id = 0.0_f32;
            for f in 0..target_frames {
                let ref_v = out_id[f * channels];
                for c in 1..channels {
                    max_diff_id = max_diff_id.max((out_id[f * channels + c] - ref_v).abs());
                }
            }
            assert!(
                max_diff_id == 0.0,
                "6ch identical channels diverged at ratio={ratio}: max_diff={max_diff_id}"
            );

            let out_off = stretch_wsola_coupled(&samples_offset, channels, sr, target_frames);
            let mut max_diff_off = 0.0_f32;
            for f in 0..target_frames {
                let ref_v = out_off[f * channels] - dc_offsets[0];
                for c in 1..channels {
                    let v = out_off[f * channels + c] - dc_offsets[c];
                    max_diff_off = max_diff_off.max((v - ref_v).abs());
                }
            }
            assert!(
                max_diff_off < 1e-6,
                "6ch fixed-offset channels diverged at ratio={ratio}: max_diff={max_diff_off}"
            );
        }
    }

    #[test]
    fn sine_220hz_stretched_without_clicks_or_nans() {
        let sr = 48_000u32;
        let freq = 220.0_f32;
        let src_frames = 48_000usize; // 1.0 s
        let samples: Vec<f32> = (0..src_frames)
            .map(|f| {
                let t = f as f32 / sr as f32;
                (2.0 * std::f32::consts::PI * freq * t).sin() * 0.5
            })
            .collect();

        // Expected max adjacent sample diff of a 0.5-amplitude 220 Hz sine at 48 kHz:
        // 0.5 * 2*pi*220/48000 ≈ 0.01440.
        let expected_max_step = 0.5 * 2.0 * std::f32::consts::PI * freq / sr as f32;

        for &ratio in &[1.05_f64, 1.10_f64] {
            let target_frames = (src_frames as f64 * ratio).round() as usize;
            let out = stretch_wsola_coupled(&samples, 1, sr, target_frames);
            assert_eq!(out.len(), target_frames);
            assert!(out.iter().all(|s| s.is_finite()));

            let mut max_step = 0.0_f32;
            for i in 1..out.len() {
                max_step = max_step.max((out[i] - out[i - 1]).abs());
            }
            // Any click or phase discontinuity would spike far above 1.5x the sine slope.
            assert!(
                max_step < expected_max_step * 1.5,
                "click/discontinuity in 220 Hz sine at ratio={ratio}: max_step={max_step} vs expected={expected_max_step}"
            );

            // RMS energy should remain very close to the original sine RMS (0.5 / sqrt(2)).
            let in_rms =
                (samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / samples.len() as f64)
                    .sqrt();
            let out_rms =
                (out.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / out.len() as f64)
                    .sqrt();
            let rms_ratio = out_rms / in_rms;
            assert!(
                (0.95..=1.05).contains(&rms_ratio),
                "220 Hz sine RMS drifted at ratio={ratio}: rms_ratio={rms_ratio}"
            );
        }
    }

    #[test]
    fn anchors_start_and_end_boundaries_exactly() {
        let sr = 48_000u32;
        let channels = 2usize;
        let src_frames = 28_800usize; // 0.6 s
        let (win, _) = wsola_params(sr);
        let hop = win / 2;

        let samples: Vec<f32> = (0..src_frames * channels)
            .map(|i| {
                let f = i / channels;
                let c = i % channels;
                let t = f as f32 / sr as f32;
                let freq = if c == 0 { 190.0 } else { 310.0 };
                (2.0 * std::f32::consts::PI * freq * t).sin() * 0.3
            })
            .collect();

        // Test both exact-multiple and non-multiple-of-hop target lengths.
        for &target_frames in &[30_240usize, 30_247, 31_680, 31_999] {
            let out = stretch_wsola_coupled(&samples, channels, sr, target_frames);
            assert_eq!(out.len(), target_frames * channels);

            // Leading `hop` frames match the input start bit-for-bit.
            assert_eq!(
                &out[..hop * channels],
                &samples[..hop * channels],
                "start boundary not anchored for target_frames={target_frames}"
            );

            // Trailing `hop` frames match the input end bit-for-bit.
            let out_tail = (target_frames - hop) * channels;
            let src_tail = (src_frames - hop) * channels;
            assert_eq!(
                &out[out_tail..],
                &samples[src_tail..],
                "end boundary not anchored for target_frames={target_frames}"
            );
        }
    }

    #[test]
    fn ambient_noise_stretched_1_10x_has_stable_rms() {
        let sr = 48_000u32;
        let src_frames = 48_000usize; // 1.0 s

        // Synthetic stationary pink-ish ambient room tone via deterministic PRNG + 1-pole LP.
        let mut state: u64 = 0xfeed_face_cafe_beef;
        let mut lp = 0.0_f32;
        let mut samples = Vec::with_capacity(src_frames);
        for _ in 0..src_frames {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let white = ((state >> 33) as i32) as f32 / (i32::MAX as f32);
            lp = 0.85 * lp + 0.15 * white;
            samples.push(lp * 0.05);
        }

        let target_frames = (src_frames as f64 * 1.10).round() as usize;
        let out = stretch_wsola_coupled(&samples, 1, sr, target_frames);
        assert_eq!(out.len(), target_frames);
        assert!(out.iter().all(|s| s.is_finite()));

        let in_rms =
            (samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / samples.len() as f64)
                .sqrt();

        // Inspect 50 ms blocks across the stretched buffer: RMS must stay stable
        // without periodic gain dips (e.g., from broken overlap or cancellation).
        let block = (sr as usize) / 20; // 50 ms = 2400 frames
        let mut min_block_rms = f64::INFINITY;
        let mut max_block_rms = 0.0_f64;
        for chunk in out.chunks_exact(block) {
            let rms =
                (chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / chunk.len() as f64)
                    .sqrt();
            min_block_rms = min_block_rms.min(rms);
            max_block_rms = max_block_rms.max(rms);
        }

        assert!(
            min_block_rms > in_rms * 0.65,
            "periodic gain dip detected in ambient noise: min_block_rms={min_block_rms} vs in_rms={in_rms}"
        );
        assert!(
            max_block_rms < in_rms * 1.45,
            "unexpected gain surge in ambient noise: max_block_rms={max_block_rms} vs in_rms={in_rms}"
        );
    }

    #[test]
    fn silence_falls_back_to_zero_lag_without_nan() {
        let sr = 48_000u32;
        let src_frames = 24_000usize;
        let target_frames = 26_400usize;
        let samples = vec![0.0_f32; src_frames * 2];
        let out = stretch_wsola_coupled(&samples, 2, sr, target_frames);
        assert_eq!(out.len(), target_frames * 2);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn can_use_wsola_enforces_ratio_and_min_length() {
        let sr = 48_000u32;
        let (win, radius) = wsola_params(sr);
        let min_len = win + 2 * radius;

        // Valid micro-stretch up to 1.5x.
        assert!(can_use_wsola(min_len, min_len, sr));
        assert!(can_use_wsola(28_800, 30_240, sr)); // 1.05x
        assert!(can_use_wsola(28_800, 43_200, sr)); // 1.50x

        // Shrinking or extreme ratio > 1.5x -> fallback to rubberband.
        assert!(!can_use_wsola(28_800, 28_799, sr));
        assert!(!can_use_wsola(28_800, 43_201, sr));

        // Too short for window + 2*search_radius -> fallback to rubberband.
        assert!(!can_use_wsola(min_len - 1, min_len, sr));
        assert!(!can_use_wsola(0, 100, sr));
    }
}
