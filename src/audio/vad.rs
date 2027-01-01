use crate::audio::wav::{Pcm, PcmFrameSource, WavStreamReader};
use crate::audio::AnchorSample;
use crate::error::Result;
use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct SilenceInterval {
    pub start_s: f32,
    pub end_s: f32,
}

/// Three-way classification used by the optional gap-fill path to decide whether a
/// neighbouring buffer can safely be time-stretched. We deliberately keep the API
/// agnostic to the underlying detector so a future Silero VAD upgrade slots in
/// without changing the splicer call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Buffer is below the silence floor end-to-end — nothing useful to stretch.
    Silent,
    /// Energy and ZCR consistent with broadband ambience or music. Safe to stretch.
    Ambient,
    /// Likely speech. The gap filler must NOT stretch this — falls back to silence.
    Speech,
}

/// Classify an interleaved PCM buffer as Silent / Ambient / Speech using a simple
/// energy + zero-crossing-rate heuristic on a downmixed mono view. This is the
/// fallback detector when Silero VAD is unavailable; the same `Verdict` shape is
/// returned in either case so the gap-filler is detector-agnostic.
///
/// Heuristic rationale:
/// - **Silent** (RMS < `silence_db`): nothing to stretch; gap fill aborts and the
///   region stays at the buffer's zero initialisation.
/// - **Speech**: voiced speech has a distinctive *low* zero-crossing rate (vocal
///   cords drive the spectrum below ~4 kHz where energy concentrates) and a
///   middle-ish RMS level. Broadband noise / music tends to have ZCR > 0.15 and
///   often higher RMS extremes. We mark a buffer as `Speech` when RMS exceeds
///   `speech_db` AND ZCR is below 0.15 — both conditions to reduce false positives
///   on loud music with tonal content.
/// - **Ambient**: anything else (in-between RMS, or high ZCR even when loud).
pub fn classify_buffer<S: AnchorSample>(
    samples: &[S],
    channels: usize,
    silence_db: f32,
    speech_db: f32,
) -> Verdict {
    if samples.is_empty() || channels == 0 {
        return Verdict::Silent;
    }
    let frames = samples.len() / channels;
    if frames == 0 {
        return Verdict::Silent;
    }

    let mut sum_sq = 0.0_f64;
    let mut zero_crossings = 0u64;
    let mut prev_mono: f32 = 0.0;
    for f in 0..frames {
        // Average channels for the mono view used by both metrics.
        let mut sum = 0.0_f32;
        for c in 0..channels {
            sum += samples[f * channels + c].to_f32();
        }
        let mono = sum / channels as f32;
        sum_sq += (mono as f64) * (mono as f64);
        if f > 0 && (prev_mono.signum() != mono.signum()) && mono != 0.0 && prev_mono != 0.0 {
            zero_crossings += 1;
        }
        prev_mono = mono;
    }
    let rms = (sum_sq / frames as f64).sqrt() as f32;
    let rms_db = 20.0 * rms.max(1e-9_f32).log10();
    // Crossings per sample. Speech voiced regions sit around 0.02–0.10; music
    // typically 0.05–0.15; broadband noise > 0.20.
    let zcr = zero_crossings as f32 / frames.max(1) as f32;

    if rms_db < silence_db {
        Verdict::Silent
    } else if rms_db >= speech_db && zcr < 0.15 {
        Verdict::Speech
    } else {
        Verdict::Ambient
    }
}

/// RMS-based silence detection on an interleaved PCM buffer.
/// Frames below `silence_db` (dBFS) lasting at least `min_duration_s` are returned as
/// `SilenceInterval`s in source-track time.
pub fn detect_silence(pcm: &Pcm, silence_db: f32, min_duration_s: f32) -> Vec<SilenceInterval> {
    detect_silence_inner(
        &pcm.samples,
        pcm.channels(),
        pcm.sample_rate(),
        silence_db,
        min_duration_s,
    )
}

/// Same algorithm as [`detect_silence`], but operating on a raw mono anchor buffer
/// (`&[i16]` in production or `&[f32]` in synthetic unit tests) with zero upfront
/// full-track conversion or cloning into a `Pcm`.
pub fn detect_silence_mono<S: AnchorSample>(
    samples: &[S],
    sample_rate: u32,
    silence_db: f32,
    min_duration_s: f32,
) -> Vec<SilenceInterval> {
    detect_silence_inner(samples, 1, sample_rate, silence_db, min_duration_s)
}

fn detect_silence_inner<S: AnchorSample>(
    samples: &[S],
    channels: usize,
    sample_rate: u32,
    silence_db: f32,
    min_duration_s: f32,
) -> Vec<SilenceInterval> {
    let sr = sample_rate as f32;
    let hop_s = 0.020_f32; // 20 ms
    let hop_frames = (hop_s * sr).round().max(1.0) as usize;
    let total_frames = samples.len() / channels.max(1);

    let threshold = 10f32.powf(silence_db / 20.0); // dBFS → linear amplitude
    let threshold_sq = (threshold * threshold) as f64;
    let ch = channels.max(1);

    // Coalesce contiguous silent hops in streaming (no `silent_flags: Vec<bool>`),
    // using exact `i64`/`u64` accumulation for `i16` anchors.
    let mut intervals = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut hop_idx = 0usize;
    let mut frame = 0usize;

    if let Some(s16) = S::as_i16_slice(samples) {
        let scale = crate::audio::S16_SQ_TO_F64_SCALE;
        while frame < total_frames {
            let end = (frame + hop_frames).min(total_frames);
            let n = (end - frame) * ch;
            let mean_sq = if n == 0 {
                0.0
            } else {
                let sum_sq = crate::audio::i16_sum_sq_strided(&s16[frame * ch..], n, 1) as u64;
                (sum_sq as f64 * scale) / n as f64
            };
            let silent = mean_sq < threshold_sq;
            match (silent, run_start) {
                (true, None) => run_start = Some(hop_idx),
                (false, Some(start)) => {
                    push_if_long_enough(&mut intervals, start, hop_idx, hop_s, min_duration_s);
                    run_start = None;
                }
                _ => {}
            }
            hop_idx += 1;
            frame = end;
        }
    } else {
        while frame < total_frames {
            let end = (frame + hop_frames).min(total_frames);
            let slice = &samples[frame * ch..end * ch];
            let n = slice.len();
            let mean_sq = if n == 0 {
                0.0
            } else {
                let mut acc0 = 0.0_f64;
                let mut acc1 = 0.0_f64;
                let mut acc2 = 0.0_f64;
                let mut acc3 = 0.0_f64;
                let chunks = slice.chunks_exact(4);
                let rem = chunks.remainder();
                for c in chunks {
                    let s0 = c[0].to_f32() as f64;
                    let s1 = c[1].to_f32() as f64;
                    let s2 = c[2].to_f32() as f64;
                    let s3 = c[3].to_f32() as f64;
                    acc0 += s0 * s0;
                    acc1 += s1 * s1;
                    acc2 += s2 * s2;
                    acc3 += s3 * s3;
                }
                let mut sum_sq = (acc0 + acc1) + (acc2 + acc3);
                for &x in rem {
                    let s = x.to_f32() as f64;
                    sum_sq += s * s;
                }
                sum_sq / n as f64
            };
            let silent = mean_sq < threshold_sq;
            match (silent, run_start) {
                (true, None) => run_start = Some(hop_idx),
                (false, Some(start)) => {
                    push_if_long_enough(&mut intervals, start, hop_idx, hop_s, min_duration_s);
                    run_start = None;
                }
                _ => {}
            }
            hop_idx += 1;
            frame = end;
        }
    }
    if let Some(start) = run_start {
        push_if_long_enough(&mut intervals, start, hop_idx, hop_s, min_duration_s);
    }

    tracing::debug!(
        intervals = intervals.len(),
        threshold_db = silence_db,
        min_ms = (min_duration_s * 1000.0) as u32,
        "VAD pass complete"
    );
    intervals
}

/// Streaming RMS-based silence detection over source-time windows on a
/// [`WavStreamReader`].
///
/// Each 20 ms hop is aligned to global hop index `0, 1, 2, ...`, using the exact
/// same frame size and RMS threshold math as [`detect_silence`]. Overlapping or
/// adjacent requested ranges are merged and read in small blocks (64 hops ≈ 1.28 s)
/// so peak RAM stays under ~2 MiB even for 7.1 tracks.
pub fn detect_silence_in_ranges(
    reader: &mut WavStreamReader,
    ranges_s: &[(f64, f64)],
    silence_db: f32,
    min_duration_s: f32,
) -> Result<Vec<SilenceInterval>> {
    detect_silence_in_ranges_from_source(reader, ranges_s, silence_db, min_duration_s)
}

/// Generic streaming RMS-based silence detection over source-time windows on any
/// [`PcmFrameSource`] (`WavStreamReader` or `WindowedDonorPipe`).
///
/// Produces bit-identical `SilenceInterval`s whether total length is known up front
/// (disk WAV) or discovered upon reaching EOF on a streaming pipe.
pub fn detect_silence_in_ranges_from_source<S: PcmFrameSource>(
    source: &mut S,
    ranges_s: &[(f64, f64)],
    silence_db: f32,
    min_duration_s: f32,
) -> Result<Vec<SilenceInterval>> {
    let channels = source.channels().max(1);
    let sample_rate = source.sample_rate();

    let sr = sample_rate as f32;
    let hop_s = 0.020_f32; // 20 ms — matches `detect_silence_inner`
    let hop_frames = (hop_s * sr).round().max(1.0) as usize;
    let known_total_hops = source
        .known_total_frames()
        .map(|tf| (tf as usize).div_ceil(hop_frames));
    if known_total_hops == Some(0) || ranges_s.is_empty() {
        return Ok(Vec::new());
    }

    let mut hop_ranges: Vec<(usize, usize)> = Vec::with_capacity(ranges_s.len());
    for &(start_s, end_s) in ranges_s {
        if end_s <= start_s {
            continue;
        }
        let lo = (start_s / hop_s as f64).floor().max(0.0) as usize;
        let hi = if end_s.is_infinite() {
            known_total_hops.unwrap_or(usize::MAX / hop_frames.max(1))
        } else {
            (end_s / hop_s as f64).ceil().max(0.0) as usize
        };
        let (lo, hi) = match known_total_hops {
            Some(th) => (lo.min(th), hi.min(th)),
            None => (lo, hi),
        };
        if hi > lo {
            hop_ranges.push((lo, hi));
        }
    }
    if hop_ranges.is_empty() {
        return Ok(Vec::new());
    }

    // Sort and merge overlapping / adjacent hop ranges so each hop is scanned once.
    hop_ranges.sort_unstable_by_key(|&(lo, _)| lo);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(hop_ranges.len());
    for (lo, hi) in hop_ranges {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }

    let threshold = 10f32.powf(silence_db / 20.0);
    let threshold_sq = (threshold * threshold) as f64;
    const HOPS_PER_BLOCK: usize = 64;

    let mut buf: Vec<f32> = Vec::with_capacity(HOPS_PER_BLOCK * hop_frames * channels);
    let mut intervals = Vec::new();

    for (range_lo, mut range_hi) in merged {
        if let Some(tf) = source.known_total_frames() {
            let th = (tf as usize).div_ceil(hop_frames);
            if range_lo >= th {
                break;
            }
            range_hi = range_hi.min(th);
        }
        let mut run_start: Option<usize> = None;
        let mut cur_hop = range_lo;
        while cur_hop < range_hi {
            let batch_end_hop = (cur_hop + HOPS_PER_BLOCK).min(range_hi);
            let start_frame = cur_hop * hop_frames;
            let raw_end_frame = batch_end_hop * hop_frames;
            let req_end_frame = match source.known_total_frames() {
                Some(tf) => raw_end_frame.min(tf as usize),
                None => raw_end_frame,
            };
            let req_frame_count = req_end_frame.saturating_sub(start_frame);
            source.hint_sequential_consume_before(start_frame as u64);
            source.read_frames_into(start_frame as i64, req_frame_count, &mut buf)?;

            let (eff_batch_end_hop, frame_count) = match source.known_total_frames() {
                Some(tf) => {
                    let tf_u = tf as usize;
                    let th = tf_u.div_ceil(hop_frames);
                    let eff_end = batch_end_hop.min(th);
                    let end_f = (eff_end * hop_frames).min(tf_u);
                    if eff_end < batch_end_hop {
                        range_hi = eff_end;
                    }
                    (eff_end, end_f.saturating_sub(start_frame))
                }
                None => (batch_end_hop, req_frame_count),
            };

            if eff_batch_end_hop <= cur_hop {
                break;
            }

            for h in cur_hop..eff_batch_end_hop {
                let local_start = (h - cur_hop) * hop_frames;
                let local_end = (local_start + hop_frames).min(frame_count);
                let slice = &buf[local_start * channels..local_end * channels];
                let n = slice.len();
                let mut acc0 = 0.0_f64;
                let mut acc1 = 0.0_f64;
                let mut acc2 = 0.0_f64;
                let mut acc3 = 0.0_f64;
                let chunks = slice.chunks_exact(4);
                let rem = chunks.remainder();
                for c in chunks {
                    let s0 = c[0] as f64;
                    let s1 = c[1] as f64;
                    let s2 = c[2] as f64;
                    let s3 = c[3] as f64;
                    acc0 += s0 * s0;
                    acc1 += s1 * s1;
                    acc2 += s2 * s2;
                    acc3 += s3 * s3;
                }
                let mut sum_sq = (acc0 + acc1) + (acc2 + acc3);
                for &x in rem {
                    let s = x as f64;
                    sum_sq += s * s;
                }
                let mean_sq = if n == 0 { 0.0 } else { sum_sq / n as f64 };
                let silent = mean_sq < threshold_sq;
                match (silent, run_start) {
                    (true, None) => run_start = Some(h),
                    (false, Some(start)) => {
                        push_if_long_enough(&mut intervals, start, h, hop_s, min_duration_s);
                        run_start = None;
                    }
                    _ => {}
                }
            }
            cur_hop = eff_batch_end_hop;
        }
        if let Some(start) = run_start {
            push_if_long_enough(&mut intervals, start, range_hi, hop_s, min_duration_s);
        }
    }

    tracing::debug!(
        intervals = intervals.len(),
        threshold_db = silence_db,
        min_ms = (min_duration_s * 1000.0) as u32,
        "streaming local VAD pass complete"
    );
    Ok(intervals)
}

fn push_if_long_enough(
    intervals: &mut Vec<SilenceInterval>,
    start_hop: usize,
    end_hop: usize,
    hop_s: f32,
    min_duration_s: f32,
) {
    let start_s = start_hop as f32 * hop_s;
    let end_s = end_hop as f32 * hop_s;
    if end_s - start_s >= min_duration_s {
        intervals.push(SilenceInterval { start_s, end_s });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::float_spec;

    fn make_tone_then_silence_then_tone(sr: u32) -> Pcm {
        let total_s = 6.0_f32;
        let frames = (total_s * sr as f32) as usize;
        let mut samples = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let env = if t < 2.0 {
                1.0
            } else if t < 4.0 {
                0.0
            } else {
                1.0
            };
            samples.push((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5 * env);
        }
        Pcm {
            samples,
            spec: float_spec(1, sr),
        }
    }

    #[test]
    fn finds_middle_silence() {
        let pcm = make_tone_then_silence_then_tone(16_000);
        let silences = detect_silence(&pcm, -45.0, 0.2);
        assert_eq!(silences.len(), 1, "expected one silence interval");
        let s = silences[0];
        assert!(
            s.start_s > 1.9 && s.start_s < 2.2,
            "start was {}",
            s.start_s
        );
        assert!(s.end_s > 3.9 && s.end_s < 4.1, "end was {}", s.end_s);
    }

    #[test]
    fn classify_buffer_silence_speech_ambient() {
        let sr = 48_000u32;
        let n = (sr as usize) / 2; // 0.5 s

        // Silent: zeros.
        let silent: Vec<f32> = vec![0.0; n];
        assert_eq!(classify_buffer(&silent, 1, -45.0, -25.0), Verdict::Silent);

        // Speech-like: 200 Hz sine at -15 dBFS (loud, low ZCR).
        let amp = 10f32.powf(-15.0 / 20.0);
        let speechy: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr as f32).sin() * amp)
            .collect();
        assert_eq!(classify_buffer(&speechy, 1, -45.0, -25.0), Verdict::Speech);

        // Ambient-like: white noise at -30 dBFS (broadband, high ZCR, mid energy).
        let mut state: u64 = 0xdead_beef;
        let amp_n = 10f32.powf(-30.0 / 20.0);
        let noise: Vec<f32> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0 * amp_n
            })
            .collect();
        assert_eq!(classify_buffer(&noise, 1, -45.0, -25.0), Verdict::Ambient);
    }

    #[test]
    fn streaming_vad_matches_in_memory_bit_for_bit() {
        let pcm = make_tone_then_silence_then_tone(16_000);
        let expected = detect_silence(&pcm, -45.0, 0.2);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vad_test.wav");
        crate::audio::wav::write_interleaved_f32(&path, &pcm.samples, &pcm.spec).unwrap();
        let mut reader = WavStreamReader::open(&path).unwrap();

        // Full-range streaming scan must match in-memory `detect_silence` identically.
        let full_stream =
            detect_silence_in_ranges(&mut reader, &[(0.0, f64::INFINITY)], -45.0, 0.2).unwrap();
        assert_eq!(full_stream.len(), expected.len());
        for (a, b) in full_stream.iter().zip(expected.iter()) {
            assert_eq!(a.start_s, b.start_s);
            assert_eq!(a.end_s, b.end_s);
        }

        // Local window covering [1.5, 4.5] must also find the exact same [2.0, 4.0] silence.
        let local_stream =
            detect_silence_in_ranges(&mut reader, &[(1.5, 4.5)], -45.0, 0.2).unwrap();
        assert_eq!(local_stream.len(), expected.len());
        assert_eq!(local_stream[0].start_s, expected[0].start_s);
        assert_eq!(local_stream[0].end_s, expected[0].end_s);
    }
}
