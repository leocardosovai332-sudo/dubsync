pub mod bandwidth;
pub mod ogg_opus;
pub mod peaks;
pub mod stretch;
pub mod vad;
pub mod wav;
pub mod wsola;

/// Exact `i16 -> f32` PCM normalization factor matching `audio::wav::read_mono_f32`
/// (`hound` integer path), `WavStreamReader`, and `ffmpeg::decode_s16le_stream`:
/// `1.0 / 32768.0` (`2^-15`).
pub const S16_TO_F32_SCALE: f32 = 1.0 / 32_768.0;

/// Convert a single signed 16-bit PCM sample to normalized `f32` using the exact
/// `s as f32 * (1.0 / 32768.0)` multiplication previously applied upfront in
/// `decode_s16le_stream` (bit-identical for every `i16` value).
#[inline(always)]
pub fn i16_to_f32(s: i16) -> f32 {
    s as f32 * S16_TO_F32_SCALE
}

/// Zero-cost abstraction over mono anchor PCM sample storage (`i16` in production
/// `AnchorPcm` buffers to halve RAM and memory bandwidth; `f32` in synthetic unit
/// tests to preserve exact test waveforms without artificial quantization).
pub trait AnchorSample: Copy + Send + Sync {
    fn to_f32(self) -> f32;

    /// Exact `i16` slice view when `Self` is `i16` (`None` for `f32`), enabling
    /// exact `i64` integer prefix-sum accumulation with zero floating-point
    /// cancellation and NEON auto-vectorization.
    #[inline(always)]
    fn as_i16_slice(_slice: &[Self]) -> Option<&[i16]> {
        None
    }

    /// Compute `sum(a[i]^2)` for `i = 0, step, 2*step, ... < window` in
    /// `f32`-normalized units.
    #[inline]
    fn sum_sq_strided(a: &[Self], window: usize, step: usize) -> f64 {
        let step = step.max(1);
        let mut saa = 0.0_f64;
        let mut i = 0usize;
        while i < window {
            let v = f64::from(a[i].to_f32());
            saa += v * v;
            i += step;
        }
        saa
    }

    /// Compute `(sum(b[i]^2), sum(a[i]*b[i]))` for `i = 0, step, 2*step, ... < window`
    /// in `f32`-normalized units.
    #[inline]
    fn sum_bb_ab_strided(a: &[Self], b: &[Self], window: usize, step: usize) -> (f64, f64) {
        let step = step.max(1);
        let mut sbb = 0.0_f64;
        let mut sab = 0.0_f64;
        let mut i = 0usize;
        while i < window {
            let va = f64::from(a[i].to_f32());
            let vb = f64::from(b[i].to_f32());
            sbb += vb * vb;
            sab += va * vb;
            i += step;
        }
        (sbb, sab)
    }
}

/// Exact `(1.0 / 32768.0)^2` scale factor for converting exact `i64` sums of
/// `i16 * i16` products into `f32`-normalized energy / dot-product units.
pub const S16_SQ_TO_F64_SCALE: f64 = (1.0_f64 / 32_768.0_f64) * (1.0_f64 / 32_768.0_f64);

/// Exact `i64` sum of squares over `a[..window]` with stride `step` (`>= 1`).
#[inline]
pub fn i16_sum_sq_strided(a: &[i16], window: usize, step: usize) -> i64 {
    let slice = &a[..window];
    if step <= 1 {
        let mut acc0 = 0_i64;
        let mut acc1 = 0_i64;
        let mut acc2 = 0_i64;
        let mut acc3 = 0_i64;
        let chunks = slice.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            let v0 = c[0] as i64;
            let v1 = c[1] as i64;
            let v2 = c[2] as i64;
            let v3 = c[3] as i64;
            acc0 += v0 * v0;
            acc1 += v1 * v1;
            acc2 += v2 * v2;
            acc3 += v3 * v3;
        }
        let mut sum = (acc0 + acc1) + (acc2 + acc3);
        for &x in rem {
            let v = x as i64;
            sum += v * v;
        }
        sum
    } else if step == 2 {
        let mut acc0 = 0_i64;
        let mut acc1 = 0_i64;
        let mut acc2 = 0_i64;
        let mut acc3 = 0_i64;
        let chunks = slice.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            let v0 = c[0] as i64;
            let v1 = c[2] as i64;
            let v2 = c[4] as i64;
            let v3 = c[6] as i64;
            acc0 += v0 * v0;
            acc1 += v1 * v1;
            acc2 += v2 * v2;
            acc3 += v3 * v3;
        }
        let mut sum = (acc0 + acc1) + (acc2 + acc3);
        let mut i = 0usize;
        while i < rem.len() {
            let v = rem[i] as i64;
            sum += v * v;
            i += 2;
        }
        sum
    } else {
        let mut sum = 0_i64;
        let mut i = 0usize;
        while i < window {
            let v = slice[i] as i64;
            sum += v * v;
            i += step;
        }
        sum
    }
}

/// Exact `i64` `(sum(b^2), sum(a*b))` over `a[..window]` and `b[..window]` with
/// stride `step` (`>= 1`).
#[inline]
pub fn i16_sum_bb_ab_strided(a: &[i16], b: &[i16], window: usize, step: usize) -> (i64, i64) {
    let sa = &a[..window];
    let sb = &b[..window];
    if step <= 1 {
        let mut bb0 = 0_i64;
        let mut bb1 = 0_i64;
        let mut bb2 = 0_i64;
        let mut bb3 = 0_i64;
        let mut ab0 = 0_i64;
        let mut ab1 = 0_i64;
        let mut ab2 = 0_i64;
        let mut ab3 = 0_i64;
        let ca = sa.chunks_exact(4);
        let cb = sb.chunks_exact(4);
        let ra = ca.remainder();
        let rb = cb.remainder();
        for (xa, xb) in ca.zip(cb) {
            let a0 = xa[0] as i64;
            let a1 = xa[1] as i64;
            let a2 = xa[2] as i64;
            let a3 = xa[3] as i64;
            let b0 = xb[0] as i64;
            let b1 = xb[1] as i64;
            let b2 = xb[2] as i64;
            let b3 = xb[3] as i64;
            bb0 += b0 * b0;
            bb1 += b1 * b1;
            bb2 += b2 * b2;
            bb3 += b3 * b3;
            ab0 += a0 * b0;
            ab1 += a1 * b1;
            ab2 += a2 * b2;
            ab3 += a3 * b3;
        }
        let mut sbb = (bb0 + bb1) + (bb2 + bb3);
        let mut sab = (ab0 + ab1) + (ab2 + ab3);
        for (&xa, &xb) in ra.iter().zip(rb.iter()) {
            let va = xa as i64;
            let vb = xb as i64;
            sbb += vb * vb;
            sab += va * vb;
        }
        (sbb, sab)
    } else if step == 2 {
        let mut bb0 = 0_i64;
        let mut bb1 = 0_i64;
        let mut bb2 = 0_i64;
        let mut bb3 = 0_i64;
        let mut ab0 = 0_i64;
        let mut ab1 = 0_i64;
        let mut ab2 = 0_i64;
        let mut ab3 = 0_i64;
        let ca = sa.chunks_exact(8);
        let cb = sb.chunks_exact(8);
        let ra = ca.remainder();
        let rb = cb.remainder();
        for (xa, xb) in ca.zip(cb) {
            let a0 = xa[0] as i64;
            let a1 = xa[2] as i64;
            let a2 = xa[4] as i64;
            let a3 = xa[6] as i64;
            let b0 = xb[0] as i64;
            let b1 = xb[2] as i64;
            let b2 = xb[4] as i64;
            let b3 = xb[6] as i64;
            bb0 += b0 * b0;
            bb1 += b1 * b1;
            bb2 += b2 * b2;
            bb3 += b3 * b3;
            ab0 += a0 * b0;
            ab1 += a1 * b1;
            ab2 += a2 * b2;
            ab3 += a3 * b3;
        }
        let mut sbb = (bb0 + bb1) + (bb2 + bb3);
        let mut sab = (ab0 + ab1) + (ab2 + ab3);
        let mut i = 0usize;
        while i < ra.len() {
            let va = ra[i] as i64;
            let vb = rb[i] as i64;
            sbb += vb * vb;
            sab += va * vb;
            i += 2;
        }
        (sbb, sab)
    } else {
        let mut sbb = 0_i64;
        let mut sab = 0_i64;
        let mut i = 0usize;
        while i < window {
            let va = sa[i] as i64;
            let vb = sb[i] as i64;
            sbb += vb * vb;
            sab += va * vb;
            i += step;
        }
        (sbb, sab)
    }
}

impl AnchorSample for i16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        i16_to_f32(self)
    }

    #[inline(always)]
    fn as_i16_slice(slice: &[Self]) -> Option<&[i16]> {
        Some(slice)
    }

    #[inline]
    fn sum_sq_strided(a: &[Self], window: usize, step: usize) -> f64 {
        i16_sum_sq_strided(a, window, step) as f64 * S16_SQ_TO_F64_SCALE
    }

    #[inline]
    fn sum_bb_ab_strided(a: &[Self], b: &[Self], window: usize, step: usize) -> (f64, f64) {
        let (sbb, sab) = i16_sum_bb_ab_strided(a, b, window, step);
        (
            sbb as f64 * S16_SQ_TO_F64_SCALE,
            sab as f64 * S16_SQ_TO_F64_SCALE,
        )
    }
}

impl AnchorSample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}
