use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

/// Treat cross-spectrum bins below this magnitude as zero — avoids dividing by
/// near-zero noise when a frequency bin is silent in both channels (which would
/// otherwise inject random phase into the whitened spectrum).
const PHAT_DENOM_EPS: f32 = 1e-12;

/// PSR guard width: samples on each side of the peak that are excluded from the
/// noise-floor mean when computing confidence. PHAT peaks are very narrow but can
/// have small adjacent sidelobes from spectral leakage — excluding them gives a
/// confidence value that reflects the *true* peak-vs-noise contrast.
const PSR_GUARD_S: f32 = 0.020;

#[derive(Debug, Clone, Copy)]
pub struct PhatResult {
    /// Index into the donor slice where the best match for the master slice begins.
    /// Range: [0, donor_slice.len() - master_slice.len()].
    pub donor_offset_in_slice: usize,
    /// Peak-to-sidelobe ratio of the GCC-PHAT response (peak / mean-abs of the
    /// noise floor, with a 20 ms guard region around the peak excluded). Higher
    /// = sharper match.
    pub confidence: f32,
}

/// Reusable per-thread scratch buffers for [`PhatEngine`].
///
/// Using real-to-complex (`R2C`) and complex-to-real (`C2R`) transforms halves
/// the spectrum size (`N/2 + 1` complex bins) and reuses a single real time-domain
/// buffer (`N` `f32`s) across inputs and the inverse output, reducing both CPU
/// time and per-thread RAM compared to complex-to-complex FFTs.
pub struct PhatWorkspace {
    time_buf: Vec<f32>,
    spec_a: Vec<Complex<f32>>,
    spec_b: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

impl PhatWorkspace {
    pub fn new(fft_len: usize, spectrum_len: usize, scratch_len: usize) -> Self {
        Self {
            time_buf: vec![0.0_f32; fft_len],
            spec_a: vec![Complex::new(0.0, 0.0); spectrum_len],
            spec_b: vec![Complex::new(0.0, 0.0); spectrum_len],
            scratch: vec![Complex::new(0.0, 0.0); scratch_len],
        }
    }
}

/// Reusable forward R2C + inverse C2R real FFT pair sized for one (master, donor)
/// length pair. Build once; share across rayon workers (`realfft` plans are `Sync`).
pub struct PhatEngine {
    n: usize,
    spec_len: usize,
    sample_rate: u32,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

impl PhatEngine {
    pub fn new(master_len: usize, donor_len: usize, sample_rate: u32) -> Self {
        // Linear (non-circular) cross-correlation needs N >= master_len + donor_len - 1.
        // realfft requires an even FFT length (>= 2).
        let need = master_len + donor_len;
        let n = need.next_power_of_two().max(2);
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(n);
        let c2r = planner.plan_fft_inverse(n);
        Self {
            n,
            spec_len: n / 2 + 1,
            sample_rate,
            r2c,
            c2r,
        }
    }

    pub fn fft_len(&self) -> usize {
        self.n
    }

    pub fn spectrum_len(&self) -> usize {
        self.spec_len
    }

    pub fn scratch_len(&self) -> usize {
        self.r2c.get_scratch_len().max(self.c2r.get_scratch_len())
    }

    pub fn make_workspace(&self) -> PhatWorkspace {
        PhatWorkspace::new(self.n, self.spec_len, self.scratch_len())
    }

    /// Precompute the forward R2C spectrum of a `master` window into `master_spec`.
    ///
    /// Call this once and pass `master_spec` to [`Self::locate_with_master_spectrum`]
    /// whenever the same master window is correlated against multiple donor slices.
    pub fn prepare_master_spectrum(
        &self,
        master: &[f32],
        time_buf: &mut Vec<f32>,
        master_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) {
        debug_assert!(master.len() <= self.n);
        let scratch_len = self.scratch_len();
        ensure_f32_len(time_buf, self.n);
        ensure_complex_len(master_spec, self.spec_len);
        ensure_complex_len(scratch, scratch_len);

        let time = &mut time_buf[..self.n];
        let spec = &mut master_spec[..self.spec_len];
        let scratch = &mut scratch[..scratch_len];

        time[..master.len()].copy_from_slice(master);
        time[master.len()..].fill(0.0);

        self.r2c
            .process_with_scratch(time, spec, scratch)
            .expect("realfft forward R2C length mismatch");
    }

    /// Correlate a precomputed `master_spec` (from [`Self::prepare_master_spectrum`])
    /// against `donor`, reusing caller-owned `time_buf`, `donor_spec`, and `scratch`.
    pub fn locate_with_master_spectrum(
        &self,
        master_len: usize,
        master_spec: &[Complex<f32>],
        donor: &[f32],
        time_buf: &mut Vec<f32>,
        donor_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) -> PhatResult {
        debug_assert!(donor.len() >= master_len);
        debug_assert!(master_len + donor.len() <= self.n);
        debug_assert!(master_spec.len() >= self.spec_len);

        let scratch_len = self.scratch_len();
        ensure_f32_len(time_buf, self.n);
        ensure_complex_len(donor_spec, self.spec_len);
        ensure_complex_len(scratch, scratch_len);

        let time = &mut time_buf[..self.n];
        let spec_a = &mut donor_spec[..self.spec_len];
        let spec_b = &master_spec[..self.spec_len];
        let scratch = &mut scratch[..scratch_len];

        // Load `donor` into `time` and zero-pad.
        // We compute r = C2R( R2C(donor) * conj(R2C(master)) / |...| ), so r[k]
        // peaks when donor[i+k] aligns with master[i] — i.e. master starts at k.
        time[..donor.len()].copy_from_slice(donor);
        time[donor.len()..].fill(0.0);

        self.r2c
            .process_with_scratch(time, spec_a, scratch)
            .expect("realfft forward R2C length mismatch");

        // Cross-spectrum with phase whitening on the half-spectrum [0..=N/2].
        // Contiguous, branchless inner loop structured for SIMD/NEON vectorization:
        // `mag.max(PHAT_DENOM_EPS)` avoids division by zero in masked-out lanes
        // while preserving exact zeroing for bins with `mag <= PHAT_DENOM_EPS`.
        for (a, &b) in spec_a.iter_mut().zip(spec_b.iter()) {
            let re = a.re * b.re + a.im * b.im;
            let im = a.im * b.re - a.re * b.im;
            let mag = (re * re + im * im).sqrt();
            let inv = if mag > PHAT_DENOM_EPS {
                1.0 / mag.max(PHAT_DENOM_EPS)
            } else {
                0.0
            };
            *a = Complex::new(re * inv, im * inv);
        }
        // realfft C2R requires DC and Nyquist bins to have strictly zero imaginary part.
        spec_a[0].im = 0.0;
        spec_a[self.spec_len - 1].im = 0.0;

        self.c2r
            .process_with_scratch(spec_a, time, scratch)
            .expect("realfft inverse C2R length mismatch");

        // Search range: master must fit entirely inside donor, so valid k ∈ [0, donor.len() - master_len].
        let max_k = donor.len() - master_len;
        let search = &time[..=max_k];

        // Pass 1: locate the peak on contiguous f32 correlation output.
        let mut peak_idx = 0usize;
        let mut peak_val = search[0];
        for (k, &sample) in search.iter().enumerate() {
            if sample > peak_val {
                peak_val = sample;
                peak_idx = k;
            }
        }

        // Pass 2: noise-floor mean-abs, excluding ±guard around the peak.
        // Split into two contiguous branchless slices `[..lo]` and `[hi + 1..]`
        // for clean auto-vectorization.
        let guard = (PSR_GUARD_S * self.sample_rate as f32).round() as usize;
        let lo = peak_idx.saturating_sub(guard);
        let hi = (peak_idx + guard).min(max_k);
        let mut sum_abs = 0.0_f64;
        for &sample in &search[..lo] {
            sum_abs += sample.abs() as f64;
        }
        if hi < max_k {
            for &sample in &search[hi + 1..] {
                sum_abs += sample.abs() as f64;
            }
        }
        let count = lo + (max_k - hi);
        let mean_abs = (sum_abs / count.max(1) as f64).max(PHAT_DENOM_EPS as f64) as f32;
        let confidence = peak_val / mean_abs;

        PhatResult {
            donor_offset_in_slice: peak_idx,
            confidence,
        }
    }

    /// Locate `master` inside `donor`. `donor.len()` must be `>= master.len()`.
    /// Returns the donor-relative starting index of the best match.
    pub fn locate(&self, master: &[f32], donor: &[f32], ws: &mut PhatWorkspace) -> PhatResult {
        self.prepare_master_spectrum(master, &mut ws.time_buf, &mut ws.spec_b, &mut ws.scratch);
        self.locate_with_master_spectrum(
            master.len(),
            &ws.spec_b,
            donor,
            &mut ws.time_buf,
            &mut ws.spec_a,
            &mut ws.scratch,
        )
    }
}

fn ensure_f32_len(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.reserve_exact(n - v.len());
        v.resize(n, 0.0_f32);
    }
}

fn ensure_complex_len(v: &mut Vec<Complex<f32>>, n: usize) {
    if v.len() < n {
        v.reserve_exact(n - v.len());
        v.resize(n, Complex::new(0.0, 0.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Reference complex-to-complex GCC-PHAT implementation matching the previous
    /// `rustfft`-only algorithm, used strictly in unit tests to verify equivalence.
    fn locate_c2c_reference(master: &[f32], donor: &[f32], sample_rate: u32) -> PhatResult {
        use rustfft::FftPlanner;

        let n = (master.len() + donor.len()).next_power_of_two();
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let ifft = planner.plan_fft_inverse(n);
        let scratch_len = fft
            .get_inplace_scratch_len()
            .max(ifft.get_inplace_scratch_len());

        let mut buf_a = vec![Complex::new(0.0_f32, 0.0); n];
        let mut buf_b = vec![Complex::new(0.0_f32, 0.0); n];
        let mut scratch = vec![Complex::new(0.0_f32, 0.0); scratch_len];

        for (i, &x) in donor.iter().enumerate() {
            buf_a[i] = Complex::new(x, 0.0);
        }
        for (i, &x) in master.iter().enumerate() {
            buf_b[i] = Complex::new(x, 0.0);
        }

        fft.process_with_scratch(&mut buf_a, &mut scratch);
        fft.process_with_scratch(&mut buf_b, &mut scratch);

        for i in 0..n {
            let prod = buf_a[i] * buf_b[i].conj();
            let mag = prod.norm();
            buf_a[i] = if mag > PHAT_DENOM_EPS {
                prod / mag
            } else {
                Complex::new(0.0, 0.0)
            };
        }

        ifft.process_with_scratch(&mut buf_a, &mut scratch);

        let max_k = donor.len() - master.len();
        let mut peak_idx = 0usize;
        let mut peak_val = buf_a[0].re;
        for (k, sample) in buf_a.iter().take(max_k + 1).enumerate() {
            if sample.re > peak_val {
                peak_val = sample.re;
                peak_idx = k;
            }
        }
        let guard = (PSR_GUARD_S * sample_rate as f32).round() as usize;
        let lo = peak_idx.saturating_sub(guard);
        let hi = (peak_idx + guard).min(max_k);
        let (mut sum_abs, mut count) = (0.0_f64, 0usize);
        for (k, sample) in buf_a.iter().take(max_k + 1).enumerate() {
            if k >= lo && k <= hi {
                continue;
            }
            sum_abs += sample.re.abs() as f64;
            count += 1;
        }
        let mean_abs = (sum_abs / count.max(1) as f64).max(PHAT_DENOM_EPS as f64) as f32;
        let confidence = peak_val / mean_abs;
        PhatResult {
            donor_offset_in_slice: peak_idx,
            confidence,
        }
    }

    /// Synthetic delay recovery: bury a chirp inside silence and assert the lag.
    #[test]
    fn recovers_known_lag() {
        let master_len = 4096;
        let true_lag = 1234;
        let donor_len = master_len + 2 * 2048;
        let sample_rate = 16_000u32;

        let mut master = Vec::with_capacity(master_len);
        for i in 0..master_len {
            let t = i as f32 / master_len as f32;
            master.push((2.0 * std::f32::consts::PI * (50.0 + 200.0 * t) * t).sin());
        }

        let mut donor = vec![0.0_f32; donor_len];
        donor[true_lag..true_lag + master_len].copy_from_slice(&master);
        let mut rng = StdRng::seed_from_u64(0xdead_beef);
        for s in donor.iter_mut() {
            *s += rng.gen_range(-0.025_f32..0.025);
        }

        let engine = PhatEngine::new(master.len(), donor.len(), sample_rate);
        let mut ws = engine.make_workspace();
        let res = engine.locate(&master, &donor, &mut ws);
        assert_eq!(
            res.donor_offset_in_slice, true_lag,
            "lag mismatch (conf {})",
            res.confidence
        );
        assert!(
            res.confidence > 5.0,
            "confidence too low: {}",
            res.confidence
        );
    }

    /// Verify that the `realfft` R2C+C2R implementation produces the exact same
    /// lag and equivalent confidence as the legacy complex-to-complex `rustfft`
    /// implementation across diverse signals.
    #[test]
    fn realfft_matches_complex_rustfft_reference() {
        let sample_rate = 16_000u32;

        // Case 1: broadband noise with known lag + background noise.
        let mut rng = StdRng::seed_from_u64(0xCAFE_BABE);
        let master_len = 4096;
        let donor_len = master_len + 4096;
        let true_lag = 1873;
        let master_noise: Vec<f32> = (0..master_len).map(|_| rng.gen_range(-0.5..0.5)).collect();
        let mut donor_noise: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.08..0.08)).collect();
        for i in 0..master_len {
            donor_noise[true_lag + i] += master_noise[i];
        }

        // Case 2: swept chirp + additive noise.
        let mut master_chirp = Vec::with_capacity(master_len);
        for i in 0..master_len {
            let t = i as f32 / master_len as f32;
            master_chirp.push((2.0 * std::f32::consts::PI * (80.0 + 350.0 * t) * t).sin());
        }
        let chirp_lag = 519;
        let mut donor_chirp: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.03..0.03)).collect();
        for i in 0..master_len {
            donor_chirp[chirp_lag + i] += master_chirp[i];
        }

        // Case 3: completely silent inputs (all bins <= PHAT_DENOM_EPS).
        let master_silent = vec![0.0_f32; master_len];
        let donor_silent = vec![0.0_f32; donor_len];

        let engine = PhatEngine::new(master_len, donor_len, sample_rate);
        let mut ws = engine.make_workspace();

        for (name, m, d, expected_lag) in [
            ("broadband", &master_noise, &donor_noise, Some(true_lag)),
            ("chirp", &master_chirp, &donor_chirp, Some(chirp_lag)),
            ("silent", &master_silent, &donor_silent, Some(0)),
        ] {
            let ref_res = locate_c2c_reference(m, d, sample_rate);
            let real_res = engine.locate(m, d, &mut ws);

            if let Some(lag) = expected_lag {
                assert_eq!(real_res.donor_offset_in_slice, lag, "{name}: lag mismatch");
            }
            assert_eq!(
                real_res.donor_offset_in_slice, ref_res.donor_offset_in_slice,
                "{name}: realfft lag != rustfft lag"
            );
            let rel_err = (real_res.confidence - ref_res.confidence).abs()
                / ref_res.confidence.abs().max(1.0);
            assert!(
                rel_err < 1e-4,
                "{name}: confidence mismatch realfft={} vs rustfft={} (rel_err={rel_err})",
                real_res.confidence,
                ref_res.confidence
            );
        }
    }

    /// Precomputing the master spectrum once and correlating against multiple
    /// donor slices must match calling `locate` from scratch bit-for-bit.
    #[test]
    fn precomputed_master_spectrum_matches_locate() {
        let sample_rate = 8_000u32;
        let master_len = 2048;
        let donor_len = 4096;
        let mut rng = StdRng::seed_from_u64(0x9988_7766);

        let master: Vec<f32> = (0..master_len).map(|_| rng.gen_range(-0.6..0.6)).collect();
        let engine = PhatEngine::new(master_len, donor_len, sample_rate);

        let mut time_buf = Vec::new();
        let mut master_spec = Vec::new();
        let mut donor_spec = Vec::new();
        let mut scratch = Vec::new();
        engine.prepare_master_spectrum(&master, &mut time_buf, &mut master_spec, &mut scratch);

        let mut ws = engine.make_workspace();
        for lag in [17usize, 512, 1900] {
            let mut donor: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.05..0.05)).collect();
            for i in 0..master_len {
                donor[lag + i] += master[i];
            }
            let direct = engine.locate(&master, &donor, &mut ws);
            let reused = engine.locate_with_master_spectrum(
                master.len(),
                &master_spec,
                &donor,
                &mut time_buf,
                &mut donor_spec,
                &mut scratch,
            );
            assert_eq!(reused.donor_offset_in_slice, lag);
            assert_eq!(reused.donor_offset_in_slice, direct.donor_offset_in_slice);
            assert_eq!(reused.confidence.to_bits(), direct.confidence.to_bits());
        }
    }
}
