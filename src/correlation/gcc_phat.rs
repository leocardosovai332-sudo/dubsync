use crate::audio::AnchorSample;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    /// Per-thread `RealFftPlanner<f32>` cache so repeated `PhatEngine::new` calls
    /// (opening/main sliding groups, narrow/wide/probe/spot plans, and boundary
    /// transition refinement) reuse `Arc` R2C/C2R plans in O(1) without rebuilding
    /// twiddle tables. Cleared explicitly between sliding groups and after `[5/7]`
    /// via [`clear_fft_planner_cache`] so multi-MiB twiddle tables never stay pinned.
    static REAL_FFT_PLANNER: RefCell<RealFftPlanner<f32>> =
        RefCell::new(RealFftPlanner::<f32>::new());
}

/// Drop all cached FFT plans and twiddle tables held by the current thread's
/// `RealFftPlanner<f32>` (`~29–85 MiB` after wide sliding correlation).
pub fn clear_fft_planner_cache() {
    REAL_FFT_PLANNER.with(|cell| {
        *cell.borrow_mut() = RealFftPlanner::<f32>::new();
    });
}

/// Ask Android's Bionic/Scudo allocator to immediately return freed dirty pages
/// back to the kernel (`M_PURGE_ALL` with `M_PURGE` fallback). No-op on other OSes.
#[cfg(target_os = "android")]
pub fn purge_allocator_memory() {
    const M_PURGE: libc::c_int = -101;
    const M_PURGE_ALL: libc::c_int = -104;
    extern "C" {
        fn mallopt(param: libc::c_int, value: libc::c_int) -> libc::c_int;
    }
    // SAFETY: `mallopt(M_PURGE_ALL / M_PURGE, 0)` is a standard Bionic allocator
    // hint with no memory-safety preconditions; unsupported values return 0.
    unsafe {
        if mallopt(M_PURGE_ALL, 0) == 0 {
            let _ = mallopt(M_PURGE, 0);
        }
    }
}

/// No-op on non-Android platforms.
#[cfg(not(target_os = "android"))]
pub fn purge_allocator_memory() {}

/// Treat cross-spectrum bins below this magnitude as zero — avoids dividing by
/// near-zero noise when a frequency bin is silent in both channels (which would
/// otherwise inject random phase into the whitened spectrum).
const PHAT_DENOM_EPS: f32 = 1e-12;

/// Sub-rumble high-pass cutoff (Hz) applied directly in the R2C cross-spectrum.
/// Strips DC and extreme LFE sub-bass differences (5.1 vs 2.0) while preserving
/// the full audible broadband spectrum (explosions, gunshots, footsteps,
/// impacts, music, and speech).
pub const PHAT_MIN_FREQ_HZ: f32 = 30.0;

/// Upper anti-aliasing guard as a fraction of Nyquist. Strips steep resampler /
/// codec filter roll-off right at Nyquist without cutting broadband transients.
pub const PHAT_MAX_NYQUIST_FRAC: f32 = 0.95;

/// PSR guard width: samples on each side of the peak that are excluded from the
/// noise-floor mean when computing confidence. PHAT peaks are very narrow but can
/// have small adjacent sidelobes from spectral leakage — excluding them gives a
/// confidence value that reflects the *true* peak-vs-noise contrast.
const PSR_GUARD_S: f32 = 0.020;

#[derive(Debug, Clone, Copy)]
pub struct PhatResult {
    /// Integer index into the donor slice where the best match for the master
    /// slice begins. Range: `[0, donor_slice.len() - master_slice.len()]`.
    pub donor_offset_in_slice: usize,
    /// Sub-sample refined donor offset in samples via 3-point parabolic
    /// interpolation around `donor_offset_in_slice` (equal to
    /// `donor_offset_in_slice as f32` when the peak lies on an extreme boundary).
    pub donor_offset_exact: f32,
    /// Peak-to-sidelobe ratio of the GCC-PHAT response (peak / mean-abs of the
    /// noise floor, with a 20 ms guard region around the peak excluded). Higher
    /// = sharper match.
    pub confidence: f32,
    /// Ratio of the winning peak to the highest secondary peak outside the 20 ms
    /// guard region. Invariant to partial-silence dilution (e.g. commercial black
    /// gaps or sparse impulsive audio), making it a reliable uniqueness check.
    pub peak_to_second_ratio: f32,
}

/// Minimum full correlation window duration (seconds) for preallocating the
/// 8.0 s Fast Lock-Probe FFT plan inside [`PhatEngine`].
pub const FAST_PROBE_MIN_WINDOW_S: f32 = 14.0;
/// Sub-window length (seconds) of the Fast Lock-Probe.
pub const FAST_PROBE_WINDOW_S: f32 = 8.0;
/// Half-width (seconds) of the Fast Lock-Probe donor search window (`±1.5 s`).
pub const FAST_PROBE_DRIFT_S: f32 = 1.5;

/// Minimum full correlation window duration (seconds) for preallocating the
/// Tier 0 Dual-Half Spot-Verify FFT plan inside [`PhatEngine`].
pub const SPOT_MIN_WINDOW_S: f32 = 12.0;
/// Sub-window length (seconds) of each half in Tier 0 Dual-Half Spot-Verify.
pub const SPOT_WINDOW_S: f32 = 4.0;
/// Half-width (seconds) of the Tier 0 Dual-Half Spot-Verify donor search (`±0.25 s`).
pub const SPOT_DRIFT_S: f32 = 0.25;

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

/// Internal real-FFT plan pair (R2C + C2R) for one FFT length.
struct FftPlan {
    n: usize,
    spec_len: usize,
    sample_rate: u32,
    band_lo_bin: usize,
    band_hi_bin_excl: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

impl FftPlan {
    /// Build a plan using the smallest smooth even `2^a * 3^b * 5^c`
    /// (`a >= 1`, `b <= 3`, `c <= 2`) length `>= master_len + donor_len`
    /// (strictly `<= next_power_of_two`), eliminating padding waste on Wide/Probe
    /// while keeping all factors 2/3/5-smooth for fast NEON FFT butterflies.
    fn new_smooth_wide(master_len: usize, donor_len: usize, sample_rate: u32) -> Self {
        let need = master_len + donor_len;
        let n = next_smooth_even_len(need);
        Self::with_len(n, sample_rate)
    }

    /// Build a plan using the smallest even `2^a * 3^b * 5^c` (`a >= 1`, `b <= 3`,
    /// `c <= 2`) length `>= master_len + donor_len` (used by Tier 0 Spot-Verify).
    fn new_smooth(master_len: usize, donor_len: usize, sample_rate: u32) -> Self {
        let need = master_len + donor_len;
        let n = next_smooth_even_len(need);
        Self::with_len(n, sample_rate)
    }

    fn with_len(n: usize, sample_rate: u32) -> Self {
        let spec_len = n / 2 + 1;
        let (band_lo_bin, band_hi_bin_excl) = spectral_band_bins(n, sample_rate);
        let (r2c, c2r) = REAL_FFT_PLANNER.with(|planner| {
            let mut p = planner.borrow_mut();
            (p.plan_fft_forward(n), p.plan_fft_inverse(n))
        });
        Self {
            n,
            spec_len,
            sample_rate,
            band_lo_bin,
            band_hi_bin_excl,
            r2c,
            c2r,
        }
    }

    fn scratch_len(&self) -> usize {
        self.r2c.get_scratch_len().max(self.c2r.get_scratch_len())
    }

    fn prepare_master_spectrum<S: AnchorSample>(
        &self,
        master: &[S],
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

        for (dst, &src) in time[..master.len()].iter_mut().zip(master.iter()) {
            *dst = src.to_f32();
        }
        time[master.len()..].fill(0.0);

        self.r2c
            .process_with_scratch(time, spec, scratch)
            .expect("realfft forward R2C length mismatch");
    }

    fn locate_with_master_spectrum<S: AnchorSample>(
        &self,
        master_len: usize,
        master_spec: &[Complex<f32>],
        donor: &[S],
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
        for (dst, &src) in time[..donor.len()].iter_mut().zip(donor.iter()) {
            *dst = src.to_f32();
        }
        time[donor.len()..].fill(0.0);

        self.r2c
            .process_with_scratch(time, spec_a, scratch)
            .expect("realfft forward R2C length mismatch");

        // Cross-spectrum with phase whitening on the half-spectrum [0..=N/2].
        // Zero out only DC / extreme sub-rumble (< 30 Hz, LFE 5.1 vs 2.0 mismatch)
        // and the anti-aliasing roll-off edge (> 0.95 * Nyquist) so broadband
        // transients (explosions, gunshots, footsteps) remain intact while skipping
        // sqrt/division on those extreme bins.
        let zero = Complex::new(0.0_f32, 0.0_f32);
        spec_a[..self.band_lo_bin].fill(zero);
        phat_whiten_cross_spectrum(
            &mut spec_a[self.band_lo_bin..self.band_hi_bin_excl],
            &spec_b[self.band_lo_bin..self.band_hi_bin_excl],
        );
        spec_a[self.band_hi_bin_excl..].fill(zero);
        // realfft C2R requires DC and Nyquist bins to have strictly zero imaginary part.
        spec_a[0].im = 0.0;
        spec_a[self.spec_len - 1].im = 0.0;

        self.c2r
            .process_with_scratch(spec_a, time, scratch)
            .expect("realfft inverse C2R length mismatch");

        // Search range: master must fit entirely inside donor, so valid k ∈ [0, donor.len() - master_len].
        let max_k = donor.len() - master_len;
        let search = &time[..=max_k];
        let guard = (PSR_GUARD_S * self.sample_rate as f32).round() as usize;
        analyze_phat_response(search, guard)
    }

    fn prepare_donor_spectrum<S: AnchorSample>(
        &self,
        donor: &[S],
        time_buf: &mut Vec<f32>,
        donor_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) {
        debug_assert!(donor.len() <= self.n);
        let scratch_len = self.scratch_len();
        ensure_f32_len(time_buf, self.n);
        ensure_complex_len(donor_spec, self.spec_len);
        ensure_complex_len(scratch, scratch_len);

        let time = &mut time_buf[..self.n];
        let spec = &mut donor_spec[..self.spec_len];
        let scratch = &mut scratch[..scratch_len];

        for (dst, &src) in time[..donor.len()].iter_mut().zip(donor.iter()) {
            *dst = src.to_f32();
        }
        time[donor.len()..].fill(0.0);

        self.r2c
            .process_with_scratch(time, spec, scratch)
            .expect("realfft forward R2C length mismatch");
    }

    #[allow(clippy::too_many_arguments)]
    fn locate_with_donor_spectrum_in_range<S: AnchorSample>(
        &self,
        master: &[S],
        donor_len: usize,
        donor_spec: &[Complex<f32>],
        lag_lo: usize,
        lag_hi_incl: usize,
        time_buf: &mut Vec<f32>,
        work_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) -> PhatResult {
        debug_assert!(donor_len >= master.len());
        debug_assert!(master.len() + donor_len <= self.n);
        debug_assert!(donor_spec.len() >= self.spec_len);
        debug_assert!(lag_lo <= lag_hi_incl && lag_hi_incl <= donor_len - master.len());

        let scratch_len = self.scratch_len();
        ensure_f32_len(time_buf, self.n);
        ensure_complex_len(work_spec, self.spec_len);
        ensure_complex_len(scratch, scratch_len);

        let time = &mut time_buf[..self.n];
        let spec_m = &mut work_spec[..self.spec_len];
        let spec_d = &donor_spec[..self.spec_len];
        let scratch = &mut scratch[..scratch_len];

        for (dst, &src) in time[..master.len()].iter_mut().zip(master.iter()) {
            *dst = src.to_f32();
        }
        time[master.len()..].fill(0.0);

        self.r2c
            .process_with_scratch(time, spec_m, scratch)
            .expect("realfft forward R2C length mismatch");

        let zero = Complex::new(0.0_f32, 0.0_f32);
        spec_m[..self.band_lo_bin].fill(zero);
        phat_whiten_donor_by_master_in_place(
            &spec_d[self.band_lo_bin..self.band_hi_bin_excl],
            &mut spec_m[self.band_lo_bin..self.band_hi_bin_excl],
        );
        spec_m[self.band_hi_bin_excl..].fill(zero);
        spec_m[0].im = 0.0;
        spec_m[self.spec_len - 1].im = 0.0;

        self.c2r
            .process_with_scratch(spec_m, time, scratch)
            .expect("realfft inverse C2R length mismatch");

        let search = &time[lag_lo..=lag_hi_incl];
        let guard = (PSR_GUARD_S * self.sample_rate as f32).round() as usize;
        let mut res = analyze_phat_response(search, guard);
        res.donor_offset_in_slice += lag_lo;
        res.donor_offset_exact += lag_lo as f32;
        res
    }

    fn locate<SM: AnchorSample, SD: AnchorSample>(
        &self,
        master: &[SM],
        donor: &[SD],
        ws: &mut PhatWorkspace,
    ) -> PhatResult {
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

/// Reusable forward R2C + inverse C2R real FFT pair sized for one (master, donor)
/// length pair, plus optional preallocated Tier 1 (8.0 s Fast Lock-Probe) and
/// Tier 0 (4.0 s Dual-Half Spot-Verify) plans when `window_s` is large enough.
/// Build once; share across rayon workers (`realfft` plans are `Sync`).
pub struct PhatEngine {
    main: FftPlan,
    probe: Option<FftPlan>,
    spot: Option<FftPlan>,
}

impl PhatEngine {
    pub fn new(master_len: usize, donor_len: usize, sample_rate: u32) -> Self {
        let main = FftPlan::new_smooth_wide(master_len, donor_len, sample_rate);
        let window_s = master_len as f32 / sample_rate.max(1) as f32;
        let sr = sample_rate as f32;
        let probe = if window_s >= FAST_PROBE_MIN_WINDOW_S {
            let probe_master_len = (FAST_PROBE_WINDOW_S * sr).round().max(1.0) as usize;
            let probe_drift_samps = (FAST_PROBE_DRIFT_S * sr).round() as usize;
            let probe_donor_len = probe_master_len + 2 * probe_drift_samps;
            let probe_n = next_smooth_even_len(probe_master_len + probe_donor_len);
            if probe_n < main.n {
                Some(FftPlan::new_smooth_wide(
                    probe_master_len,
                    probe_donor_len,
                    sample_rate,
                ))
            } else {
                None
            }
        } else {
            None
        };
        let spot = if window_s >= SPOT_MIN_WINDOW_S {
            let spot_master_len = (SPOT_WINDOW_S * sr).round().max(1.0) as usize;
            let spot_drift_samps = (SPOT_DRIFT_S * sr).round() as usize;
            let spot_donor_len = spot_master_len + 2 * spot_drift_samps;
            let spot_n = next_smooth_even_len(spot_master_len + spot_donor_len);
            if master_len >= 2 * spot_master_len && spot_n < main.n {
                Some(FftPlan::new_smooth(
                    spot_master_len,
                    spot_donor_len,
                    sample_rate,
                ))
            } else {
                None
            }
        } else {
            None
        };
        Self { main, probe, spot }
    }

    pub fn fft_len(&self) -> usize {
        self.main.n
    }

    pub fn spectrum_len(&self) -> usize {
        self.main.spec_len
    }

    pub fn scratch_len(&self) -> usize {
        let probe_scratch = self.probe.as_ref().map_or(0, FftPlan::scratch_len);
        let spot_scratch = self.spot.as_ref().map_or(0, FftPlan::scratch_len);
        self.main
            .scratch_len()
            .max(probe_scratch)
            .max(spot_scratch)
    }

    pub fn has_probe(&self) -> bool {
        self.probe.is_some()
    }

    pub fn probe_fft_len(&self) -> Option<usize> {
        self.probe.as_ref().map(|p| p.n)
    }

    pub fn has_spot(&self) -> bool {
        self.spot.is_some()
    }

    pub fn spot_fft_len(&self) -> Option<usize> {
        self.spot.as_ref().map(|p| p.n)
    }

    pub fn make_workspace(&self) -> PhatWorkspace {
        PhatWorkspace::new(self.main.n, self.main.spec_len, self.scratch_len())
    }

    /// Precompute the forward R2C spectrum of a `master` window into `master_spec`.
    ///
    /// Call this once and pass `master_spec` to [`Self::locate_with_master_spectrum`]
    /// whenever the same master window is correlated against multiple donor slices.
    pub fn prepare_master_spectrum<S: AnchorSample>(
        &self,
        master: &[S],
        time_buf: &mut Vec<f32>,
        master_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) {
        self.main
            .prepare_master_spectrum(master, time_buf, master_spec, scratch);
    }

    /// Correlate a precomputed `master_spec` (from [`Self::prepare_master_spectrum`])
    /// against `donor`, reusing caller-owned `time_buf`, `donor_spec`, and `scratch`.
    pub fn locate_with_master_spectrum<S: AnchorSample>(
        &self,
        master_len: usize,
        master_spec: &[Complex<f32>],
        donor: &[S],
        time_buf: &mut Vec<f32>,
        donor_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) -> PhatResult {
        self.main.locate_with_master_spectrum(
            master_len,
            master_spec,
            donor,
            time_buf,
            donor_spec,
            scratch,
        )
    }

    /// Precompute the forward R2C spectrum of a `donor` band into `donor_spec`.
    ///
    /// Call this once per gap/band and follow with [`Self::locate_with_donor_spectrum`]
    /// or [`Self::locate_with_donor_spectrum_in_range`] whenever multiple master
    /// queries correlate against the same donor band.
    pub fn prepare_donor_spectrum<S: AnchorSample>(
        &self,
        donor: &[S],
        time_buf: &mut Vec<f32>,
        donor_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) {
        self.main
            .prepare_donor_spectrum(donor, time_buf, donor_spec, scratch);
    }

    /// Correlate `master` against a precomputed `donor_spec` over the full valid
    /// lag range `[0 ..= donor_len - master.len()]`.
    pub fn locate_with_donor_spectrum<S: AnchorSample>(
        &self,
        master: &[S],
        donor_len: usize,
        donor_spec: &[Complex<f32>],
        time_buf: &mut Vec<f32>,
        work_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) -> PhatResult {
        self.main.locate_with_donor_spectrum_in_range(
            master,
            donor_len,
            donor_spec,
            0,
            donor_len - master.len(),
            time_buf,
            work_spec,
            scratch,
        )
    }

    /// Correlate `master` against a precomputed `donor_spec`, restricting the peak
    /// and noise-floor evaluation to lags `[lag_lo ..= lag_hi_incl]`.
    #[allow(clippy::too_many_arguments)]
    pub fn locate_with_donor_spectrum_in_range<S: AnchorSample>(
        &self,
        master: &[S],
        donor_len: usize,
        donor_spec: &[Complex<f32>],
        lag_lo: usize,
        lag_hi_incl: usize,
        time_buf: &mut Vec<f32>,
        work_spec: &mut Vec<Complex<f32>>,
        scratch: &mut Vec<Complex<f32>>,
    ) -> PhatResult {
        self.main.locate_with_donor_spectrum_in_range(
            master,
            donor_len,
            donor_spec,
            lag_lo,
            lag_hi_incl,
            time_buf,
            work_spec,
            scratch,
        )
    }

    /// Precompute the forward R2C spectrum of `master` directly into `ws`
    /// (zero extra allocations beyond the per-thread [`PhatWorkspace`]).
    /// Follow with one or more calls to [`Self::locate_with_prepared_master`]
    /// on the same `ws` to correlate multiple donor bands without repeating the
    /// forward master FFT.
    pub fn prepare_master_in_workspace<S: AnchorSample>(
        &self,
        master: &[S],
        ws: &mut PhatWorkspace,
    ) {
        self.main
            .prepare_master_spectrum(master, &mut ws.time_buf, &mut ws.spec_b, &mut ws.scratch);
    }

    /// Correlate `donor` against the master spectrum previously stored in `ws`
    /// by [`Self::prepare_master_in_workspace`], reusing `ws.time_buf`,
    /// `ws.spec_a`, and `ws.scratch` without modifying `ws.spec_b`.
    pub fn locate_with_prepared_master<S: AnchorSample>(
        &self,
        master_len: usize,
        donor: &[S],
        ws: &mut PhatWorkspace,
    ) -> PhatResult {
        self.main.locate_with_master_spectrum(
            master_len,
            &ws.spec_b,
            donor,
            &mut ws.time_buf,
            &mut ws.spec_a,
            &mut ws.scratch,
        )
    }

    /// Locate `master` inside `donor`. `donor.len()` must be `>= master.len()`.
    /// Returns the donor-relative starting index of the best match.
    pub fn locate<SM: AnchorSample, SD: AnchorSample>(
        &self,
        master: &[SM],
        donor: &[SD],
        ws: &mut PhatWorkspace,
    ) -> PhatResult {
        self.main.locate(master, donor, ws)
    }

    /// Run the preallocated 8.0 s Fast Lock-Probe plan reusing the existing
    /// per-thread [`PhatWorkspace`] buffers (zero heap allocations per anchor).
    /// Returns `None` if this engine has no probe plan or the slice exceeds its FFT size.
    pub fn locate_probe<SM: AnchorSample, SD: AnchorSample>(
        &self,
        master: &[SM],
        donor: &[SD],
        ws: &mut PhatWorkspace,
    ) -> Option<PhatResult> {
        let plan = self.probe.as_ref()?;
        if donor.len() < master.len() || master.len() + donor.len() > plan.n {
            return None;
        }
        Some(plan.locate(master, donor, ws))
    }

    /// Run the preallocated Tier 0 Dual-Half Spot-Verify plan (`4.0 s ± 0.25 s`)
    /// reusing the existing per-thread [`PhatWorkspace`] buffers (zero allocations).
    pub fn locate_spot<SM: AnchorSample, SD: AnchorSample>(
        &self,
        master: &[SM],
        donor: &[SD],
        ws: &mut PhatWorkspace,
    ) -> Option<PhatResult> {
        let plan = self.spot.as_ref()?;
        if donor.len() < master.len() || master.len() + donor.len() > plan.n {
            return None;
        }
        Some(plan.locate(master, donor, ws))
    }
}

/// Compute branchless IEEE-754 PHAT cross-spectrum whitening in-place on `spec_a`:
/// `spec_a[i] = (spec_a[i] * conj(spec_b[i])) / |spec_a[i] * conj(spec_b[i])|`,
/// zeroing bins whose magnitude is `<= PHAT_DENOM_EPS`.
#[inline]
fn phat_whiten_cross_spectrum(spec_a: &mut [Complex<f32>], spec_b: &[Complex<f32>]) {
    debug_assert_eq!(spec_a.len(), spec_b.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `Complex<f32>` is `#[repr(C)] { re: f32, im: f32 }` (8 bytes, 4-byte aligned),
        // and AArch64 always provides baseline NEON instructions.
        unsafe {
            phat_whiten_cross_spectrum_neon(spec_a, spec_b);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        phat_whiten_cross_spectrum_scalar(spec_a, spec_b);
    }
}

#[inline]
fn phat_whiten_cross_spectrum_scalar(spec_a: &mut [Complex<f32>], spec_b: &[Complex<f32>]) {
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
}

/// Variant of [`phat_whiten_cross_spectrum`] where `donor_spec` is read-only and
/// `master_in_out` holds `R2C(master)` on entry and receives the whitened
/// `donor_spec * conj(master_in_out)` on exit.
#[inline]
fn phat_whiten_donor_by_master_in_place(
    donor_spec: &[Complex<f32>],
    master_in_out: &mut [Complex<f32>],
) {
    debug_assert_eq!(donor_spec.len(), master_in_out.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            phat_whiten_donor_by_master_neon(donor_spec, master_in_out);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (&d, m) in donor_spec.iter().zip(master_in_out.iter_mut()) {
            let re = d.re * m.re + d.im * m.im;
            let im = d.im * m.re - d.re * m.im;
            let mag = (re * re + im * im).sqrt();
            let inv = if mag > PHAT_DENOM_EPS {
                1.0 / mag.max(PHAT_DENOM_EPS)
            } else {
                0.0
            };
            *m = Complex::new(re * inv, im * inv);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn phat_whiten_cross_spectrum_neon(spec_a: &mut [Complex<f32>], spec_b: &[Complex<f32>]) {
    use core::arch::aarch64::*;

    const _: () = assert!(
        std::mem::size_of::<Complex<f32>>() == 8 && std::mem::align_of::<Complex<f32>>() == 4
    );

    let len = spec_a.len();
    let chunks = len / 4;
    let eps_v = vdupq_n_f32(PHAT_DENOM_EPS);
    let one_v = vdupq_n_f32(1.0_f32);
    let zero_v = vdupq_n_f32(0.0_f32);

    let mut a_ptr = spec_a.as_mut_ptr() as *mut f32;
    let mut b_ptr = spec_b.as_ptr() as *const f32;

    for _ in 0..chunks {
        let a = vld2q_f32(a_ptr);
        let b = vld2q_f32(b_ptr);

        // Non-FMA add/sub keeps IEEE-754 rounding bit-identical to scalar.
        let re = vaddq_f32(vmulq_f32(a.0, b.0), vmulq_f32(a.1, b.1));
        let im = vsubq_f32(vmulq_f32(a.1, b.0), vmulq_f32(a.0, b.1));
        let mag_sq = vaddq_f32(vmulq_f32(re, re), vmulq_f32(im, im));
        let mag = vsqrtq_f32(mag_sq);
        let mask = vcgtq_f32(mag, eps_v);
        let safe_mag = vbslq_f32(mask, mag, one_v);
        let inv = vbslq_f32(mask, vdivq_f32(one_v, safe_mag), zero_v);

        let out = float32x4x2_t(vmulq_f32(re, inv), vmulq_f32(im, inv));
        vst2q_f32(a_ptr, out);

        a_ptr = a_ptr.add(8);
        b_ptr = b_ptr.add(8);
    }

    let rem_start = chunks * 4;
    if rem_start < len {
        phat_whiten_cross_spectrum_scalar(&mut spec_a[rem_start..], &spec_b[rem_start..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn phat_whiten_donor_by_master_neon(
    donor_spec: &[Complex<f32>],
    master_in_out: &mut [Complex<f32>],
) {
    use core::arch::aarch64::*;

    let len = donor_spec.len();
    let chunks = len / 4;
    let eps_v = vdupq_n_f32(PHAT_DENOM_EPS);
    let one_v = vdupq_n_f32(1.0_f32);
    let zero_v = vdupq_n_f32(0.0_f32);

    let mut d_ptr = donor_spec.as_ptr() as *const f32;
    let mut m_ptr = master_in_out.as_mut_ptr() as *mut f32;

    for _ in 0..chunks {
        let d = vld2q_f32(d_ptr);
        let m = vld2q_f32(m_ptr);

        let re = vaddq_f32(vmulq_f32(d.0, m.0), vmulq_f32(d.1, m.1));
        let im = vsubq_f32(vmulq_f32(d.1, m.0), vmulq_f32(d.0, m.1));
        let mag_sq = vaddq_f32(vmulq_f32(re, re), vmulq_f32(im, im));
        let mag = vsqrtq_f32(mag_sq);
        let mask = vcgtq_f32(mag, eps_v);
        let safe_mag = vbslq_f32(mask, mag, one_v);
        let inv = vbslq_f32(mask, vdivq_f32(one_v, safe_mag), zero_v);

        let out = float32x4x2_t(vmulq_f32(re, inv), vmulq_f32(im, inv));
        vst2q_f32(m_ptr, out);

        d_ptr = d_ptr.add(8);
        m_ptr = m_ptr.add(8);
    }

    let rem_start = chunks * 4;
    for (&d, m) in donor_spec[rem_start..]
        .iter()
        .zip(master_in_out[rem_start..].iter_mut())
    {
        let re = d.re * m.re + d.im * m.im;
        let im = d.im * m.re - d.re * m.im;
        let mag = (re * re + im * im).sqrt();
        let inv = if mag > PHAT_DENOM_EPS {
            1.0 / mag.max(PHAT_DENOM_EPS)
        } else {
            0.0
        };
        *m = Complex::new(re * inv, im * inv);
    }
}

/// Compute `(max_val, sum_abs_f64)` for a non-empty contiguous `f32` block using
/// AArch64 NEON (`vmaxq_f32` + `float64x2_t` accumulators) or scalar fallback.
#[inline]
fn block_max_and_sum_abs(chunk: &[f32]) -> (f32, f64) {
    debug_assert!(!chunk.is_empty());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            return block_max_and_sum_abs_neon(chunk);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut max_v = chunk[0];
        let mut sum_abs = 0.0_f64;
        for &x in chunk {
            if x > max_v {
                max_v = x;
            }
            sum_abs += f64::from(x.abs());
        }
        (max_v, sum_abs)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn block_max_and_sum_abs_neon(chunk: &[f32]) -> (f32, f64) {
    use core::arch::aarch64::*;

    let len = chunk.len();
    let ptr = chunk.as_ptr();
    let mut i = 0usize;

    let mut vmax = vdupq_n_f32(chunk[0]);
    let mut acc0 = vdupq_n_f64(0.0);
    let mut acc1 = vdupq_n_f64(0.0);

    while i + 4 <= len {
        let v = vld1q_f32(ptr.add(i));
        vmax = vmaxq_f32(vmax, v);
        let va = vabsq_f32(v);
        let lo = vcvt_f64_f32(vget_low_f32(va));
        let hi = vcvt_f64_f32(vget_high_f32(va));
        acc0 = vaddq_f64(acc0, lo);
        acc1 = vaddq_f64(acc1, hi);
        i += 4;
    }

    let mut max_v = vmaxvq_f32(vmax);
    let acc = vaddq_f64(acc0, acc1);
    let mut sum_abs = vgetq_lane_f64::<0>(acc) + vgetq_lane_f64::<1>(acc);

    while i < len {
        let x = *ptr.add(i);
        if x > max_v {
            max_v = x;
        }
        sum_abs += f64::from(x.abs());
        i += 1;
    }

    (max_v, sum_abs)
}

/// Fused 1-pass post-IFFT peak, noise-floor `mean_abs`, and `peak_to_second_ratio`
/// evaluator. Partitions `search` into blocks of size `block_len >= guard` so
/// `[peak_idx - guard ..= peak_idx + guard]` overlaps at most 3 adjacent blocks
/// `{B-1, B, B+1}`: tracking the top-4 block maxima guarantees exact `second_peak`
/// and exact `sum_abs` (subtracting only the `<= 2*guard + 1` guard slice) while
/// reading `search` from DRAM only once.
fn analyze_phat_response(search: &[f32], guard: usize) -> PhatResult {
    let max_k = search.len() - 1;
    let block_len = guard.max(64);

    if search.len() <= 4 * block_len {
        let mut peak_idx = 0usize;
        let mut peak_val = search[0];
        for (k, &sample) in search.iter().enumerate() {
            if sample > peak_val {
                peak_val = sample;
                peak_idx = k;
            }
        }
        let donor_offset_exact = parabolic_peak_offset(search, peak_idx);
        let lo = peak_idx.saturating_sub(guard);
        let hi = (peak_idx + guard).min(max_k);
        let mut sum_abs = 0.0_f64;
        let mut second_peak = 0.0_f32;
        for &sample in &search[..lo] {
            sum_abs += f64::from(sample.abs());
            second_peak = second_peak.max(sample);
        }
        if hi < max_k {
            for &sample in &search[hi + 1..] {
                sum_abs += f64::from(sample.abs());
                second_peak = second_peak.max(sample);
            }
        }
        let count = lo + (max_k - hi);
        let mean_abs = (sum_abs / count.max(1) as f64).max(PHAT_DENOM_EPS as f64) as f32;
        let confidence = peak_val / mean_abs;
        let peak_to_second_ratio = if second_peak > PHAT_DENOM_EPS {
            peak_val / second_peak
        } else if peak_val > PHAT_DENOM_EPS {
            f32::INFINITY
        } else {
            0.0
        };
        return PhatResult {
            donor_offset_in_slice: peak_idx,
            donor_offset_exact,
            confidence,
            peak_to_second_ratio,
        };
    }

    let mut peak_idx = 0usize;
    let mut peak_val = search[0];
    let mut total_sum_abs = 0.0_f64;
    // Top-4 blocks by `(blk_idx, blk_max)` sorted descending; initialized to 0.0 to
    // match scalar `second_peak = 0.0_f32`.
    let mut top4: [(usize, f32); 4] = [(usize::MAX, 0.0_f32); 4];

    for (blk_idx, chunk) in search.chunks(block_len).enumerate() {
        let (blk_max, blk_sum_abs) = block_max_and_sum_abs(chunk);
        total_sum_abs += blk_sum_abs;

        if blk_max > peak_val {
            let base = blk_idx * block_len;
            for (i, &sample) in chunk.iter().enumerate() {
                if sample > peak_val {
                    peak_val = sample;
                    peak_idx = base + i;
                }
            }
        }

        if blk_max > top4[3].1 {
            top4[3] = (blk_idx, blk_max);
            let mut j = 3usize;
            while j > 0 && top4[j].1 > top4[j - 1].1 {
                top4.swap(j, j - 1);
                j -= 1;
            }
        }
    }

    let donor_offset_exact = parabolic_peak_offset(search, peak_idx);
    let lo = peak_idx.saturating_sub(guard);
    let hi = (peak_idx + guard).min(max_k);

    let mut guard_sum_abs = 0.0_f64;
    for &sample in &search[lo..=hi] {
        guard_sum_abs += f64::from(sample.abs());
    }
    let sum_abs = (total_sum_abs - guard_sum_abs).max(0.0);

    let peak_blk = peak_idx / block_len;
    let mut second_peak = 0.0_f32;
    for &(blk_idx, blk_max) in &top4 {
        if blk_idx != usize::MAX && blk_idx.abs_diff(peak_blk) > 1 {
            second_peak = second_peak.max(blk_max);
            break;
        }
    }
    let win_lo = peak_blk.saturating_sub(1) * block_len;
    for &sample in &search[win_lo..lo] {
        second_peak = second_peak.max(sample);
    }
    let win_hi_excl = ((peak_blk + 2) * block_len).min(search.len());
    if hi + 1 < win_hi_excl {
        for &sample in &search[hi + 1..win_hi_excl] {
            second_peak = second_peak.max(sample);
        }
    }

    let count = lo + (max_k - hi);
    let mean_abs = (sum_abs / count.max(1) as f64).max(PHAT_DENOM_EPS as f64) as f32;
    let confidence = peak_val / mean_abs;
    let peak_to_second_ratio = if second_peak > PHAT_DENOM_EPS {
        peak_val / second_peak
    } else if peak_val > PHAT_DENOM_EPS {
        f32::INFINITY
    } else {
        0.0
    };

    PhatResult {
        donor_offset_in_slice: peak_idx,
        donor_offset_exact,
        confidence,
        peak_to_second_ratio,
    }
}

/// Smallest even `2^a * 3^b * 5^c` (`a >= 1`, `b <= 3`, `c <= 2`) `>= need`.
pub(crate) fn next_smooth_even_len(need: usize) -> usize {
    let target = need.max(2);
    let mut best = target.next_power_of_two();
    let mut p5 = 1usize;
    for _ in 0..=2 {
        let mut p3 = p5;
        for _ in 0..=3 {
            if p3 >= best {
                break;
            }
            let mut n = p3.saturating_mul(2);
            while n < target {
                match n.checked_mul(2) {
                    Some(next) => n = next,
                    None => break,
                }
            }
            if n >= target && n < best {
                best = n;
            }
            match p3.checked_mul(3) {
                Some(next) => p3 = next,
                None => break,
            }
        }
        match p5.checked_mul(5) {
            Some(next) => p5 = next,
            None => break,
        }
    }
    best
}

/// Compute the half-spectrum bin range `[lo, hi_excl)` kept by PHAT whitening:
/// strictly above `PHAT_MIN_FREQ_HZ` (and never including DC bin 0) and up to
/// `PHAT_MAX_NYQUIST_FRAC * nyquist`.
fn spectral_band_bins(fft_len: usize, sample_rate: u32) -> (usize, usize) {
    let spec_len = fft_len / 2 + 1;
    let nyquist_bin = fft_len / 2;
    let lo = ((f64::from(PHAT_MIN_FREQ_HZ) * fft_len as f64 / f64::from(sample_rate.max(1)))
        .ceil() as usize)
        .clamp(1, spec_len);
    let hi_excl = (((f64::from(PHAT_MAX_NYQUIST_FRAC) * nyquist_bin as f64).floor() as usize) + 1)
        .min(spec_len)
        .max(lo);
    (lo, hi_excl)
}

/// 3-point parabolic peak interpolation around `peak_idx` for sub-sample lag
/// refinement. Leaves boundary peaks (`0` or `len - 1`) untouched.
fn parabolic_peak_offset(search: &[f32], peak_idx: usize) -> f32 {
    if peak_idx == 0 || peak_idx + 1 >= search.len() {
        return peak_idx as f32;
    }
    let y_m1 = f64::from(search[peak_idx - 1]);
    let y_0 = f64::from(search[peak_idx]);
    let y_p1 = f64::from(search[peak_idx + 1]);
    let denom = y_m1 - 2.0 * y_0 + y_p1;
    if denom < -1e-12 {
        let delta = (0.5 * (y_m1 - y_p1) / denom).clamp(-0.5, 0.5);
        if delta.is_finite() {
            return (peak_idx as f64 + delta) as f32;
        }
    }
    peak_idx as f32
}

fn ensure_f32_len(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.clear();
        v.shrink_to(0);
        v.reserve_exact(n);
        v.resize(n, 0.0_f32);
    }
}

fn ensure_complex_len(v: &mut Vec<Complex<f32>>, n: usize) {
    if v.len() < n {
        v.clear();
        v.shrink_to(0);
        v.reserve_exact(n);
        v.resize(n, Complex::new(0.0, 0.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Reference complex-to-complex GCC-PHAT implementation matching the previous
    /// `rustfft`-only algorithm, returning both the full normalized correlation
    /// curve (`* 1.0 / N`) over `[0..=donor.len() - master.len()]` and [`PhatResult`].
    fn locate_c2c_reference_with_curve(
        master: &[f32],
        donor: &[f32],
        sample_rate: u32,
    ) -> (Vec<f32>, PhatResult) {
        use rustfft::FftPlanner;

        let n = next_smooth_even_len(master.len() + donor.len());
        let inv_n = 1.0_f32 / n as f32;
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

        let (band_lo, band_hi_excl) = spectral_band_bins(n, sample_rate);
        for i in 0..n {
            let mirror = i.min(n - i);
            if mirror < band_lo || mirror >= band_hi_excl {
                buf_a[i] = Complex::new(0.0, 0.0);
                continue;
            }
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
        let mut search_re = Vec::with_capacity(max_k + 1);
        let mut curve_norm = Vec::with_capacity(max_k + 1);
        for (k, sample) in buf_a.iter().take(max_k + 1).enumerate() {
            search_re.push(sample.re);
            curve_norm.push(sample.re * inv_n);
            if sample.re > peak_val {
                peak_val = sample.re;
                peak_idx = k;
            }
        }
        let donor_offset_exact = parabolic_peak_offset(&search_re, peak_idx);
        let guard = (PSR_GUARD_S * sample_rate as f32).round() as usize;
        let lo = peak_idx.saturating_sub(guard);
        let hi = (peak_idx + guard).min(max_k);
        let (mut sum_abs, mut count) = (0.0_f64, 0usize);
        let mut second_peak = 0.0_f32;
        for (k, sample) in buf_a.iter().take(max_k + 1).enumerate() {
            if k >= lo && k <= hi {
                continue;
            }
            sum_abs += sample.re.abs() as f64;
            second_peak = second_peak.max(sample.re);
            count += 1;
        }
        let mean_abs = (sum_abs / count.max(1) as f64).max(PHAT_DENOM_EPS as f64) as f32;
        let confidence = peak_val / mean_abs;
        let peak_to_second_ratio = if second_peak > PHAT_DENOM_EPS {
            peak_val / second_peak
        } else if peak_val > PHAT_DENOM_EPS {
            f32::INFINITY
        } else {
            0.0
        };
        (
            curve_norm,
            PhatResult {
                donor_offset_in_slice: peak_idx,
                donor_offset_exact,
                confidence,
                peak_to_second_ratio,
            },
        )
    }

    fn locate_c2c_reference(master: &[f32], donor: &[f32], sample_rate: u32) -> PhatResult {
        locate_c2c_reference_with_curve(master, donor, sample_rate).1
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
            assert_eq!(
                reused.donor_offset_exact.to_bits(),
                direct.donor_offset_exact.to_bits()
            );
            assert_eq!(reused.confidence.to_bits(), direct.confidence.to_bits());
        }
    }

    /// Sub-rumble (< 30 Hz, e.g. LFE 5.1 vs 2.0) and near-Nyquist (> 0.95*nyquist)
    /// interference must be zeroed without hurting broadband impulsive/explosion cues.
    #[test]
    fn sub_rumble_and_nyquist_mask_preserves_broadband_impulses() {
        let sample_rate = 16_000u32;
        let master_len = 8_192;
        let donor_len = master_len + 4_096;
        let true_lag = 1_537;

        let mut rng = StdRng::seed_from_u64(0xB00B_1E55);
        // Simulate an action scene without dialog: sparse high-energy broadband
        // explosion/gunshot transients (40 Hz .. 7 kHz).
        let mut master = vec![0.0_f32; master_len];
        for &center in &[1200usize, 3600, 6100] {
            for dt in 0..480 {
                let env = (-(dt as f32) / 90.0).exp();
                let burst = rng.gen_range(-1.0_f32..1.0)
                    + 0.4 * (2.0 * std::f32::consts::PI * 5200.0 * dt as f32 / sample_rate as f32).sin();
                master[center + dt] += env * burst * 0.6;
            }
        }

        // Donor contains the same transients at `true_lag`, PLUS heavy mismatched
        // DC + 15 Hz LFE sub-rumble and 7.85 kHz near-Nyquist aliasing tone.
        let mut donor = vec![0.0_f32; donor_len];
        for i in 0..master_len {
            donor[true_lag + i] += master[i];
        }
        for (i, s) in donor.iter_mut().enumerate() {
            let t = i as f32 / sample_rate as f32;
            *s += 0.35
                + 0.8 * (2.0 * std::f32::consts::PI * 15.0 * t).sin()
                + 0.8 * (2.0 * std::f32::consts::PI * 7850.0 * t).sin();
        }

        let engine = PhatEngine::new(master_len, donor_len, sample_rate);
        let mut ws = engine.make_workspace();
        let res = engine.locate(&master, &donor, &mut ws);
        assert_eq!(res.donor_offset_in_slice, true_lag);
        assert!(
            res.confidence > 15.0,
            "broadband impulse match should remain high confidence despite <30Hz/>0.95*Nyq noise, got {}",
            res.confidence
        );
    }

    /// 3-point parabolic interpolation refines fractional delays to sub-sample precision.
    #[test]
    fn parabolic_interpolation_recovers_fractional_lag() {
        let sample_rate = 16_000u32;
        let master_len = 8_192;
        let donor_len = master_len + 2_048;
        let true_lag_f = 742.35_f64;

        // Band-limited multi-tone + broadband signal evaluated analytically at
        // continuous time so the fractional delay is exact.
        let freqs = [120.0_f64, 310.0, 740.0, 1450.0, 2600.0, 4100.0, 5800.0];
        let eval = |sample_idx: f64| -> f32 {
            let t = sample_idx / f64::from(sample_rate);
            let mut sum = 0.0_f64;
            for (k, &f) in freqs.iter().enumerate() {
                let phase = 0.37 * k as f64;
                sum += (2.0 * std::f64::consts::PI * f * t + phase).sin();
            }
            (sum / freqs.len() as f64) as f32
        };

        // Window with a smooth Hann taper so edges don't create integer-sample leakage.
        let master: Vec<f32> = (0..master_len)
            .map(|i| {
                let w = 0.5
                    * (1.0
                        - (2.0 * std::f64::consts::PI * i as f64 / (master_len - 1) as f64).cos());
                eval(i as f64) * w as f32
            })
            .collect();
        let mut donor = vec![0.0_f32; donor_len];
        for i in 0..donor_len {
            let m_pos = i as f64 - true_lag_f;
            if m_pos >= 0.0 && m_pos <= (master_len - 1) as f64 {
                let w = 0.5
                    * (1.0 - (2.0 * std::f64::consts::PI * m_pos / (master_len - 1) as f64).cos());
                donor[i] = eval(m_pos) * w as f32;
            }
        }

        let engine = PhatEngine::new(master_len, donor_len, sample_rate);
        let mut ws = engine.make_workspace();
        let res = engine.locate(&master, &donor, &mut ws);
        assert_eq!(res.donor_offset_in_slice, 742);
        let err = (f64::from(res.donor_offset_exact) - true_lag_f).abs();
        assert!(
            err < 0.12,
            "parabolic lag {:.4} too far from true {true_lag_f:.2} (err={err:.4})",
            res.donor_offset_exact
        );
    }

    /// Full-curve float equivalence (`max_abs_diff < 1e-5` across the entire
    /// `1/N`-normalized correlation curve, plus identical sub-sample peak and
    /// confidence/PSR) between `realfft` (`r2c`/`c2r`) and complex `rustfft`
    /// covering positive lag, negative lag, and inverted phase (`-1.0`).
    #[test]
    fn realfft_full_curve_matches_reference_for_pos_neg_and_inverted_phase() {
        let sample_rate = 16_000u32;
        let master_len = 4096usize;
        let drift = 2048usize; // search center = drift (lag = donor_idx - drift)
        let donor_len = master_len + 2 * drift;

        let mut rng = StdRng::seed_from_u64(0x1234_ABCD);
        let master: Vec<f32> = (0..master_len)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                0.35 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 980.0 * t).cos()
                    + rng.gen_range(-0.35_f32..0.35_f32)
            })
            .collect();

        // 1. Positive lag (+731 samples relative to center)
        let pos_idx = drift + 731;
        let mut donor_pos: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.04..0.04)).collect();
        for i in 0..master_len {
            donor_pos[pos_idx + i] += master[i];
        }

        // 2. Negative lag (-889 samples relative to center)
        let neg_idx = drift - 889;
        let mut donor_neg: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.04..0.04)).collect();
        for i in 0..master_len {
            donor_neg[neg_idx + i] += master[i];
        }

        // 3. Inverted phase (-1.0 * master at +412 samples relative to center)
        let inv_idx = drift + 412;
        let mut donor_inv: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.04..0.04)).collect();
        for i in 0..master_len {
            donor_inv[inv_idx + i] -= master[i];
        }

        let engine = PhatEngine::new(master_len, donor_len, sample_rate);
        // Verify thread_local! RealFftPlanner caches and reuses the exact same Arc plans.
        let engine2 = PhatEngine::new(master_len, donor_len, sample_rate);
        assert!(Arc::ptr_eq(&engine.main.r2c, &engine2.main.r2c));
        assert!(Arc::ptr_eq(&engine.main.c2r, &engine2.main.c2r));

        let mut ws = engine.make_workspace();
        let max_k = donor_len - master_len;
        let inv_n = 1.0_f32 / engine.fft_len() as f32;

        for (label, donor, expected_idx, is_inverted) in [
            ("positive_lag", &donor_pos, pos_idx, false),
            ("negative_lag", &donor_neg, neg_idx, false),
            ("inverted_phase", &donor_inv, inv_idx, true),
        ] {
            let (ref_curve, ref_res) =
                locate_c2c_reference_with_curve(&master, donor, sample_rate);
            let real_res = engine.locate(&master, donor, &mut ws);
            let real_curve: Vec<f32> = ws.time_buf[..=max_k].iter().map(|&v| v * inv_n).collect();

            assert_eq!(real_curve.len(), ref_curve.len(), "{label}: curve len");
            let max_abs_diff = real_curve
                .iter()
                .zip(ref_curve.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs_diff < 1e-5,
                "{label}: full-curve max_abs_diff={max_abs_diff} >= 1e-5"
            );

            if is_inverted {
                // Phase-inverted signal produces a deep negative trough at `expected_idx`.
                let (min_idx, min_val) = real_curve
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::INFINITY), |(bi, bv), (i, &v)| {
                        if v < bv { (i, v) } else { (bi, bv) }
                    });
                assert_eq!(min_idx, expected_idx, "{label}: negative trough lag mismatch");
                assert!(min_val < -0.5, "{label}: expected deep negative trough, got {min_val}");
            } else {
                assert_eq!(real_res.donor_offset_in_slice, expected_idx, "{label}: lag");
            }

            assert_eq!(
                real_res.donor_offset_in_slice, ref_res.donor_offset_in_slice,
                "{label}: peak idx mismatch"
            );
            assert!(
                (real_res.donor_offset_exact - ref_res.donor_offset_exact).abs() < 1e-4,
                "{label}: sub-sample peak mismatch real={} vs ref={}",
                real_res.donor_offset_exact,
                ref_res.donor_offset_exact
            );
            let conf_rel = (real_res.confidence - ref_res.confidence).abs()
                / ref_res.confidence.abs().max(1.0);
            assert!(
                conf_rel < 1e-4,
                "{label}: confidence mismatch real={} vs ref={} (rel={conf_rel})",
                real_res.confidence,
                ref_res.confidence
            );
        }
    }

    #[test]
    fn smooth_fft_lengths_reduce_wide_and_probe_without_circular_aliasing() {
        let sr = 16_000u32;

        // Opening Wide: W=10s, max_drift=60s -> need = 160_000 + 2_080_000 = 2_240_000.
        let open_m = 10 * sr as usize;
        let open_d = open_m + 2 * 60 * sr as usize;
        let open_need = open_m + open_d;
        let open_pow2 = open_need.next_power_of_two();
        let open_wide = PhatEngine::new(open_m, open_d, sr);
        assert!(open_wide.fft_len() >= open_need);
        assert_eq!(open_wide.fft_len() % 2, 0);
        assert!(
            open_wide.fft_len() < open_pow2,
            "Opening Wide FFT {} should be strictly smaller than pow2 {}",
            open_wide.fft_len(),
            open_pow2
        );
        assert_eq!(open_wide.fft_len(), 2_359_296);

        // Main Wide: W=30s, max_drift=60s -> need = 480_000 + 2_400_000 = 2_880_000.
        let main_m = 30 * sr as usize;
        let main_d = main_m + 2 * 60 * sr as usize;
        let main_need = main_m + main_d;
        let main_pow2 = main_need.next_power_of_two();
        let main_wide = PhatEngine::new(main_m, main_d, sr);
        assert!(main_wide.fft_len() >= main_need);
        assert_eq!(main_wide.fft_len() % 2, 0);
        assert!(
            main_wide.fft_len() < main_pow2,
            "Main Wide FFT {} should be strictly smaller than pow2 {}",
            main_wide.fft_len(),
            main_pow2
        );
        assert_eq!(main_wide.fft_len(), 2_949_120);

        // Fast Probe (8.0s ± 1.5s): need = 128_000 + 176_000 = 304_000 < 524_288.
        let probe_need = (8 * sr as usize) + (11 * sr as usize);
        let probe_pow2 = probe_need.next_power_of_two();
        let probe_n = main_wide.probe_fft_len().expect("main wide should build probe plan");
        assert!(probe_n >= probe_need);
        assert_eq!(probe_n % 2, 0);
        assert!(
            probe_n < probe_pow2,
            "Fast Probe FFT {probe_n} should be strictly smaller than pow2 {probe_pow2}"
        );
        assert_eq!(probe_n, 307_200);

        // Spot Verify (4.0s ± 0.25s): need = 136_000 -> 138_240.
        assert_eq!(main_wide.spot_fft_len(), Some(138_240));

        // Narrow: Main Narrow (30s ± 2.5s, need=1_040_000) stays optimal at 1_048_576 (2^20);
        // Opening Narrow (10s ± 2.5s, need=400_000) shrinks to 409_600 (5^2 * 2^14);
        // W=20s Narrow (20s ± 2.5s, need=720_000) shrinks to 737_280 (3^2 * 5 * 2^14).
        let open_narrow = PhatEngine::new(open_m, open_m + 2 * (sr as usize * 5 / 2), sr);
        assert_eq!(open_narrow.fft_len(), 409_600);
        let main_narrow = PhatEngine::new(main_m, main_m + 2 * (sr as usize * 5 / 2), sr);
        assert!(main_narrow.fft_len() >= main_m + (main_m + 2 * (sr as usize * 5 / 2)));
        assert_eq!(main_narrow.fft_len(), 1_048_576);
        let w20_m = 20 * sr as usize;
        let w20_narrow = PhatEngine::new(w20_m, w20_m + 2 * (sr as usize * 5 / 2), sr);
        assert_eq!(w20_narrow.fft_len(), 737_280);

        // Cross-language 8 kHz Wide (W=45s, max_drift=60s): need = 1_680_000 -> 1_769_472 (< 2_097_152).
        let xlang_m = 45 * 8_000usize;
        let xlang_d = (45 + 2 * 60) * 8_000usize;
        let xlang_wide = PhatEngine::new(xlang_m, xlang_d, 8_000);
        assert_eq!(xlang_wide.fft_len(), 1_769_472);
        assert!(xlang_wide.fft_len() < (xlang_m + xlang_d).next_power_of_two());

        // Workspace buffers must be sized to the smaller smooth FFT length, not pow2.
        let ws = main_wide.make_workspace();
        assert_eq!(ws.time_buf.len(), 2_949_120);
        assert_eq!(ws.spec_a.len(), 2_949_120 / 2 + 1);
        assert_eq!(ws.spec_b.len(), 2_949_120 / 2 + 1);
    }

    #[test]
    fn workspace_prepared_master_matches_direct_locate_at_boundary_lags() {
        let sr = 4_000u32;
        // Choose non-pow2 lengths whose sum hits a smooth non-pow2 FFT (4000 + 7500 = 11500 -> 12288 = 3*2^12).
        let master_len = 4_000;
        let donor_len = 7_500;
        let max_k = donor_len - master_len;
        let mut rng = StdRng::seed_from_u64(0x5007_F771);
        let master: Vec<f32> = (0..master_len).map(|_| rng.gen_range(-0.5..0.5)).collect();

        let engine = PhatEngine::new(master_len, donor_len, sr);
        assert!(engine.fft_len() >= master_len + donor_len);
        assert!(engine.fft_len() < (master_len + donor_len).next_power_of_two());

        let mut ws_reused = engine.make_workspace();
        let mut ws_direct = engine.make_workspace();
        engine.prepare_master_in_workspace(&master, &mut ws_reused);

        // Include extreme lags 0 and max_k to verify zero circular wrap-around.
        for lag in [0usize, 1, 777, max_k - 1, max_k] {
            let mut donor: Vec<f32> = (0..donor_len).map(|_| rng.gen_range(-0.04..0.04)).collect();
            for i in 0..master_len {
                donor[lag + i] += master[i];
            }
            let direct = engine.locate(&master, &donor, &mut ws_direct);
            let reused = engine.locate_with_prepared_master(master.len(), &donor, &mut ws_reused);
            assert_eq!(reused.donor_offset_in_slice, lag);
            assert_eq!(reused.donor_offset_in_slice, direct.donor_offset_in_slice);
            assert_eq!(reused.donor_offset_exact.to_bits(), direct.donor_offset_exact.to_bits());
            assert_eq!(reused.confidence.to_bits(), direct.confidence.to_bits());
            assert_eq!(
                reused.peak_to_second_ratio.to_bits(),
                direct.peak_to_second_ratio.to_bits()
            );
        }
    }

    #[test]
    fn i16_vs_f32_phat_engine_bit_exact_parity() {
        // 1. Exhaustively verify `i16_to_f32` matches the exact previous formula across all 65,536 values.
        const PREV_SCALE: f32 = 1.0 / 32_768.0;
        for s in i16::MIN..=i16::MAX {
            let expected = s as f32 * PREV_SCALE;
            assert_eq!(
                crate::audio::i16_to_f32(s).to_bits(),
                expected.to_bits(),
                "i16_to_f32 bit mismatch for {s}"
            );
        }

        // 2. Build raw `s16le` bytes for a 16 s master and 20 s donor so main, probe (8 s),
        //    and spot (4 s) plans are all active.
        let sr = 2_000u32;
        let master_len = 16 * sr as usize;
        let drift_samps = 2 * sr as usize;
        let donor_len = master_len + 2 * drift_samps;
        let lag = drift_samps + 317;

        let mut rng = StdRng::seed_from_u64(0x16F3_2BAD);
        let mut master_raw = Vec::with_capacity(master_len * 2);
        let mut master_vals = Vec::with_capacity(master_len);
        for _ in 0..master_len {
            let v: i16 = rng.gen_range(-20_000..=20_000);
            master_vals.push(v);
            master_raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut donor_raw = Vec::with_capacity(donor_len * 2);
        for i in 0..donor_len {
            let noise: i32 = rng.gen_range(-1_500..=1_500);
            let sig: i32 = if i >= lag && i < lag + master_len {
                i32::from(master_vals[i - lag])
            } else {
                0
            };
            let v = (sig + noise).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            donor_raw.extend_from_slice(&v.to_le_bytes());
        }

        // a) Direct `Vec<i16>` decoded from raw `s16le` bytes.
        let master_i16 =
            crate::ffmpeg::decode_s16le_stream(master_raw.as_slice(), master_len).unwrap();
        let donor_i16 =
            crate::ffmpeg::decode_s16le_stream(donor_raw.as_slice(), donor_len).unwrap();

        // b) Upfront `Vec<f32>` converted using the previous formula.
        let master_f32: Vec<f32> = master_i16.iter().map(|&s| s as f32 * PREV_SCALE).collect();
        let donor_f32: Vec<f32> = donor_i16.iter().map(|&s| s as f32 * PREV_SCALE).collect();

        let engine = PhatEngine::new(master_len, donor_len, sr);
        assert!(engine.has_probe(), "expected probe plan to be active");
        assert!(engine.has_spot(), "expected spot plan to be active");

        let assert_phat_eq = |label: &str, a: PhatResult, b: PhatResult| {
            assert_eq!(a.donor_offset_in_slice, b.donor_offset_in_slice, "{label}: lag");
            assert_eq!(
                a.donor_offset_exact.to_bits(),
                b.donor_offset_exact.to_bits(),
                "{label}: exact offset"
            );
            assert_eq!(
                a.confidence.to_bits(),
                b.confidence.to_bits(),
                "{label}: confidence"
            );
            assert_eq!(
                a.peak_to_second_ratio.to_bits(),
                b.peak_to_second_ratio.to_bits(),
                "{label}: peak_to_second_ratio"
            );
        };

        // Main `locate`
        let mut ws_i16 = engine.make_workspace();
        let mut ws_f32 = engine.make_workspace();
        let r_i16 = engine.locate(&master_i16, &donor_i16, &mut ws_i16);
        let r_f32 = engine.locate(&master_f32, &donor_f32, &mut ws_f32);
        assert_eq!(r_i16.donor_offset_in_slice, lag);
        assert_phat_eq("locate", r_i16, r_f32);

        // `prepare_master_in_workspace` + `locate_with_prepared_master`
        engine.prepare_master_in_workspace(&master_i16, &mut ws_i16);
        let p_i16 = engine.locate_with_prepared_master(master_i16.len(), &donor_i16, &mut ws_i16);
        engine.prepare_master_in_workspace(&master_f32, &mut ws_f32);
        let p_f32 = engine.locate_with_prepared_master(master_f32.len(), &donor_f32, &mut ws_f32);
        assert_phat_eq("prepared_workspace", p_i16, p_f32);

        // `prepare_master_spectrum` + `locate_with_master_spectrum`
        let mut t1 = vec![0.0_f32; engine.fft_len()];
        let mut ms1 = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
        let mut ds1 = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
        let mut sc1 = vec![Complex::new(0.0, 0.0); engine.scratch_len()];
        engine.prepare_master_spectrum(&master_i16, &mut t1, &mut ms1, &mut sc1);
        let s_i16 = engine.locate_with_master_spectrum(
            master_i16.len(),
            &ms1,
            &donor_i16,
            &mut t1,
            &mut ds1,
            &mut sc1,
        );
        let mut t2 = vec![0.0_f32; engine.fft_len()];
        let mut ms2 = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
        let mut ds2 = vec![Complex::new(0.0, 0.0); engine.spectrum_len()];
        let mut sc2 = vec![Complex::new(0.0, 0.0); engine.scratch_len()];
        engine.prepare_master_spectrum(&master_f32, &mut t2, &mut ms2, &mut sc2);
        let s_f32 = engine.locate_with_master_spectrum(
            master_f32.len(),
            &ms2,
            &donor_f32,
            &mut t2,
            &mut ds2,
            &mut sc2,
        );
        assert_phat_eq("master_spectrum", s_i16, s_f32);

        // `locate_probe` (8 s ± 1.5 s)
        let probe_m = (FAST_PROBE_WINDOW_S * sr as f32).round() as usize;
        let probe_d_drift = (FAST_PROBE_DRIFT_S * sr as f32).round() as usize;
        let p_m0 = 4 * sr as usize;
        let p_d0 = p_m0 + lag - probe_d_drift;
        let p_d1 = p_d0 + probe_m + 2 * probe_d_drift;
        let pr_i16 = engine
            .locate_probe(&master_i16[p_m0..p_m0 + probe_m], &donor_i16[p_d0..p_d1], &mut ws_i16)
            .expect("probe i16");
        let pr_f32 = engine
            .locate_probe(&master_f32[p_m0..p_m0 + probe_m], &donor_f32[p_d0..p_d1], &mut ws_f32)
            .expect("probe f32");
        assert_phat_eq("locate_probe", pr_i16, pr_f32);

        // `locate_spot` (4 s ± 0.25 s)
        let spot_m = (SPOT_WINDOW_S * sr as f32).round() as usize;
        let spot_d_drift = (SPOT_DRIFT_S * sr as f32).round() as usize;
        let s_m0 = 2 * sr as usize;
        let s_d0 = s_m0 + lag - spot_d_drift;
        let s_d1 = s_d0 + spot_m + 2 * spot_d_drift;
        let sp_i16 = engine
            .locate_spot(&master_i16[s_m0..s_m0 + spot_m], &donor_i16[s_d0..s_d1], &mut ws_i16)
            .expect("spot i16");
        let sp_f32 = engine
            .locate_spot(&master_f32[s_m0..s_m0 + spot_m], &donor_f32[s_d0..s_d1], &mut ws_f32)
            .expect("spot f32");
        assert_phat_eq("locate_spot", sp_i16, sp_f32);
    }

    #[test]
    fn neon_whitening_fused_post_ifft_and_precomputed_donor_match_scalar_reference() {
        let mut rng = StdRng::seed_from_u64(0x9E04_51A7);
        // 1. Cross-spectrum whitening: NEON vs scalar bit-exactness (including tail + zero/tiny bins).
        let n_bins = 259usize;
        let mut a_fast: Vec<Complex<f32>> = (0..n_bins)
            .map(|i| {
                if i % 37 == 0 {
                    Complex::new(0.0, 0.0)
                } else if i % 41 == 0 {
                    Complex::new(1e-14, -1e-14)
                } else {
                    Complex::new(rng.gen_range(-2.0..2.0), rng.gen_range(-2.0..2.0))
                }
            })
            .collect();
        let b: Vec<Complex<f32>> = (0..n_bins)
            .map(|_| Complex::new(rng.gen_range(-2.0..2.0), rng.gen_range(-2.0..2.0)))
            .collect();
        let mut a_scalar = a_fast.clone();
        let mut m_in_place = b.clone();
        let d_copy = a_fast.clone();

        phat_whiten_cross_spectrum(&mut a_fast, &b);
        phat_whiten_cross_spectrum_scalar(&mut a_scalar, &b);
        phat_whiten_donor_by_master_in_place(&d_copy, &mut m_in_place);

        for i in 0..n_bins {
            assert_eq!(a_fast[i].re.to_bits(), a_scalar[i].re.to_bits(), "re bin {i}");
            assert_eq!(a_fast[i].im.to_bits(), a_scalar[i].im.to_bits(), "im bin {i}");
            assert_eq!(
                m_in_place[i].re.to_bits(),
                a_scalar[i].re.to_bits(),
                "donor_by_master re bin {i}"
            );
            assert_eq!(
                m_in_place[i].im.to_bits(),
                a_scalar[i].im.to_bits(),
                "donor_by_master im bin {i}"
            );
        }

        // 2. 1-pass `analyze_phat_response` vs 2-pass scalar on > 4 * block_len slice,
        //    covering interior peak, boundary peak, and close secondary peaks.
        let guard = 320usize;
        let len = 5003usize;
        let mut curve: Vec<f32> = (0..len).map(|_| rng.gen_range(-1.0_f32..1.0)).collect();
        curve[2100] = 18.5;
        curve[2100 - guard - 1] = 7.25; // right outside guard inside neighboring block!
        curve[4500] = 6.9;

        let ref_2pass = |s: &[f32], g: usize| -> PhatResult {
            let max_k = s.len() - 1;
            let mut peak_idx = 0usize;
            let mut peak_val = s[0];
            for (k, &v) in s.iter().enumerate() {
                if v > peak_val {
                    peak_val = v;
                    peak_idx = k;
                }
            }
            let exact = parabolic_peak_offset(s, peak_idx);
            let lo = peak_idx.saturating_sub(g);
            let hi = (peak_idx + g).min(max_k);
            let mut sum_abs = 0.0_f64;
            let mut second_peak = 0.0_f32;
            for &v in &s[..lo] {
                sum_abs += f64::from(v.abs());
                second_peak = second_peak.max(v);
            }
            if hi < max_k {
                for &v in &s[hi + 1..] {
                    sum_abs += f64::from(v.abs());
                    second_peak = second_peak.max(v);
                }
            }
            let count = lo + (max_k - hi);
            let mean_abs = (sum_abs / count.max(1) as f64).max(PHAT_DENOM_EPS as f64) as f32;
            let conf = peak_val / mean_abs;
            let p2s = if second_peak > PHAT_DENOM_EPS {
                peak_val / second_peak
            } else if peak_val > PHAT_DENOM_EPS {
                f32::INFINITY
            } else {
                0.0
            };
            PhatResult {
                donor_offset_in_slice: peak_idx,
                donor_offset_exact: exact,
                confidence: conf,
                peak_to_second_ratio: p2s,
            }
        };

        let got = analyze_phat_response(&curve, guard);
        let exp = ref_2pass(&curve, guard);
        assert_eq!(got.donor_offset_in_slice, exp.donor_offset_in_slice);
        assert_eq!(got.donor_offset_exact.to_bits(), exp.donor_offset_exact.to_bits());
        assert!((got.confidence - exp.confidence).abs() < 1e-5);
        assert_eq!(got.peak_to_second_ratio.to_bits(), exp.peak_to_second_ratio.to_bits());

        // 3. `prepare_donor_spectrum` + `locate_with_donor_spectrum` matches `locate`.
        let sr = 8_000u32;
        let master: Vec<f32> = (0..4_000).map(|_| rng.gen_range(-0.5_f32..0.5)).collect();
        let mut donor = vec![0.0_f32; 12_000];
        let lag = 3_456usize;
        donor[lag..lag + master.len()].copy_from_slice(&master);
        let eng = PhatEngine::new(master.len(), donor.len(), sr);
        let mut ws = eng.make_workspace();
        let r_normal = eng.locate(&master, &donor, &mut ws);

        let mut tbuf = vec![0.0_f32; eng.fft_len()];
        let mut dspec = vec![Complex::new(0.0, 0.0); eng.spectrum_len()];
        let mut wspec = vec![Complex::new(0.0, 0.0); eng.spectrum_len()];
        let mut sc = vec![Complex::new(0.0, 0.0); eng.scratch_len()];
        eng.prepare_donor_spectrum(&donor, &mut tbuf, &mut dspec, &mut sc);
        let r_pre = eng.locate_with_donor_spectrum(
            &master,
            donor.len(),
            &dspec,
            &mut tbuf,
            &mut wspec,
            &mut sc,
        );
        assert_eq!(r_normal.donor_offset_in_slice, r_pre.donor_offset_in_slice);
        assert!((r_normal.donor_offset_exact - r_pre.donor_offset_exact).abs() < 1e-5);
        assert!((r_normal.confidence - r_pre.confidence).abs() < 1e-4);
    }
}
