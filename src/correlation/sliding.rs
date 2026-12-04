use super::gcc_phat::{PhatEngine, PhatResult};
use rayon::prelude::*;
use rustfft::num_complex::Complex;
use serde::Serialize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct AnchorPoint {
    pub master_time_s: f32,
    pub offset_s: f32,
    pub confidence: f32,
}

struct FftBuffers {
    buf_a: Vec<Complex<f32>>,
    buf_b: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
}

/// Scoped pool of per-thread FFT work buffers used with `rayon::map_init`.
///
/// Unlike `thread_local!` storage (which leaks multi-MiB FFT buffers for the
/// entire lifetime of the rayon worker pool), every buffer checked out here is
/// returned to `free` on Drop and freed immediately when `correlate_sliding`
/// finishes, while still being reused across windows and chunks without
/// reallocation.
struct FftBufferPool {
    free: Mutex<Vec<FftBuffers>>,
    fft_len: usize,
    scratch_len: usize,
}

impl FftBufferPool {
    fn new(fft_len: usize, scratch_len: usize) -> Self {
        Self {
            free: Mutex::new(Vec::new()),
            fft_len,
            scratch_len,
        }
    }

    fn checkout(&self) -> PooledFftBuffers<'_> {
        let bufs = self
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| FftBuffers {
                buf_a: vec![Complex::new(0.0, 0.0); self.fft_len],
                buf_b: vec![Complex::new(0.0, 0.0); self.fft_len],
                scratch: vec![Complex::new(0.0, 0.0); self.scratch_len],
            });
        PooledFftBuffers {
            pool: self,
            bufs: Some(bufs),
        }
    }
}

struct PooledFftBuffers<'a> {
    pool: &'a FftBufferPool,
    bufs: Option<FftBuffers>,
}

impl Drop for PooledFftBuffers<'_> {
    fn drop(&mut self) {
        if let Some(bufs) = self.bufs.take() {
            self.pool
                .free
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(bufs);
        }
    }
}

/// Sliding-window GCC-PHAT correlation between two mono anchor signals at the same sample rate.
///
/// Strategy: process in chunks of `chunk_size` windows. All windows in a chunk share a seed
/// offset (taken from the previous chunk's last high-confidence anchor); within a chunk we
/// dispatch via `rayon::par_iter`. This buys real parallelism on the FFT cost while keeping
/// the seed adaptive across the timeline so accumulated drift > max_drift_s still tracks.
///
/// `progress` is called with `fraction` in `[0.0, 1.0]` after each window. The callback
/// must be cheap (the inner loop calls it once per FFT window across all rayon threads).
pub fn correlate_sliding(
    master: &[f32],
    donor: &[f32],
    sample_rate: u32,
    window_s: f32,
    hop_s: f32,
    max_drift_s: f32,
    progress: &(dyn Fn(f32) + Sync),
) -> Vec<AnchorPoint> {
    let sr = sample_rate as f32;
    let window_samps = (window_s * sr).round() as usize;
    let drift_samps = (max_drift_s * sr).round() as usize;
    let donor_slice_samps = window_samps + 2 * drift_samps;

    if master.len() < window_samps {
        tracing::warn!("master shorter than correlation window; skipping correlation");
        progress(1.0);
        return Vec::new();
    }

    let hop_samps = (hop_s * sr).round() as usize;
    let total_windows = ((master.len() - window_samps) / hop_samps) + 1;

    let engine = PhatEngine::new(window_samps, donor_slice_samps, sample_rate);
    let pool = FftBufferPool::new(engine.fft_len(), engine.scratch_len());

    let chunk_size = rayon::current_num_threads().max(1) * 2;
    let mut anchors: Vec<AnchorPoint> = Vec::with_capacity(total_windows);
    let mut seed_offset_samps: i64 = 0;
    const MIN_CONF_FOR_SEED: f32 = 6.0;

    let done = AtomicUsize::new(0);
    let report = |done: &AtomicUsize| {
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        let frac = (n as f32 / total_windows as f32).min(1.0);
        progress(frac);
    };

    for chunk_start in (0..total_windows).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(total_windows);

        let chunk: Vec<AnchorPoint> = (chunk_start..chunk_end)
            .into_par_iter()
            .map_init(
                || pool.checkout(),
                |guard, i| {
                    let master_start = i * hop_samps;
                    let master_slice = &master[master_start..master_start + window_samps];

                    // Search range in donor: [master_start + seed - drift, ... + window + 2*drift].
                    let target_start: i64 =
                        master_start as i64 + seed_offset_samps - drift_samps as i64;
                    let donor_start = target_start.max(0) as usize;
                    let donor_end = (donor_start + donor_slice_samps).min(donor.len());

                    if donor_end <= donor_start + window_samps {
                        report(&done);
                        return AnchorPoint {
                            master_time_s: master_start as f32 / sr,
                            offset_s: seed_offset_samps as f32 / sr,
                            confidence: 0.0,
                        };
                    }
                    let donor_slice = &donor[donor_start..donor_end];

                    let bufs = guard.bufs.as_mut().expect("FFT buffers live until Drop");
                    let res = engine.locate(
                        master_slice,
                        donor_slice,
                        &mut bufs.buf_a,
                        &mut bufs.buf_b,
                        &mut bufs.scratch,
                    );

                    let anchor = anchor_from_phat(&res, master_start, donor_start, sr);
                    report(&done);
                    anchor
                },
            )
            .collect();

        // Update seed from the last good anchor in this chunk so the next chunk's
        // search window centres on the actual offset rather than drifting away.
        if let Some(last_good) = chunk
            .iter()
            .rev()
            .find(|a| a.confidence >= MIN_CONF_FOR_SEED)
        {
            seed_offset_samps = (last_good.offset_s * sr).round() as i64;
        }

        anchors.extend(chunk);
    }

    drop(pool);
    drop(engine);

    progress(1.0);
    anchors
}

fn anchor_from_phat(
    res: &PhatResult,
    master_start: usize,
    donor_start: usize,
    sr: f32,
) -> AnchorPoint {
    // donor index of master content = donor_start + res.donor_offset_in_slice.
    // offset_s = donor_time - master_time at that anchor.
    let donor_index = donor_start + res.donor_offset_in_slice;
    let offset_samps = donor_index as i64 - master_start as i64;
    AnchorPoint {
        master_time_s: master_start as f32 / sr,
        offset_s: offset_samps as f32 / sr,
        confidence: res.confidence,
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
        assert!(good >= anchors.len() - 1, "expected high-confidence anchors, got {good}/{}", anchors.len());
        for a in anchors.iter().filter(|a| a.confidence >= 6.0) {
            assert!(
                (a.offset_s - true_offset_s).abs() < 0.01,
                "offset {} != {true_offset_s}",
                a.offset_s
            );
        }
    }
}
