//! Apply the offset map to each donor dub track.
//!
//! Splice strategy: every interior boundary is *snapped* into a moment that is silent
//! in the master-anchor track when one is available within `snap_radius_s` of the
//! refined boundary. Inside that silence we either insert |Δ| seconds of literal
//! silence (Δ < 0 — donor falls behind master, master needs to "wait") or hard-cut
//! at the silence centre and let the donor jump |Δ| seconds forward (Δ > 0). Either
//! way, the splice lands inside an already-silent master moment, so the cut is
//! imperceptible to the viewer regardless of dub content.
//!
//! When no master-anchor silence is available within `snap_radius_s`, we fall back
//! to mutual donor-dub silence (per-track), and finally to a hard cut + silence-gap
//! at the refined boundary itself. There is **no** WSOLA time-stretch path: stretch
//! cannot smoothly cross a hard donor edit, so it tended to glitch in exactly the
//! cases this module tries to fix.

use crate::audio::stretch;
use crate::audio::vad::{self, SilenceInterval, Verdict};
use crate::audio::wav::{WavStreamReader, WavStreamWriter};
use crate::correlation::OffsetMap;
use crate::error::Result;
use crate::ffmpeg::ExtractedDub;
use crate::progress::{PhaseId, PipelineEvent, ProgressReporter};
use std::path::{Path, PathBuf};

/// Result of applying the OffsetMap to one dub. The output WAV is f32le interleaved
/// at the dub's native sample rate / channel count, matching the master duration.
#[derive(Debug, Clone)]
pub struct SyncedDub {
    pub donor_index: u32,
    pub wav: PathBuf,
}

/// All splice-related configuration. Kept in one struct so adding future tunables
/// stays cheap.
#[derive(Debug, Clone)]
pub struct SpliceConfig {
    pub silence_db: f32,
    pub silence_min_ms: u32,
    /// Maximum master-time radius around each refined boundary in which the splicer
    /// is allowed to search for a master-anchor silence. Wider = more chance of
    /// finding a wide-enough silence, but the visual splice moves further from the
    /// detected scene transition.
    pub snap_radius_s: f32,
    /// Equal-power sin crossfade duration applied at every splice (segment ↔ segment,
    /// segment ↔ silence-gap, segment ↔ stretched gap-fill). Default 10 ms (middle of
    /// the perceptually-clean 5–15 ms range). Below this clicks become audible; above
    /// 50 ms the crossfade starts eating into segment audio.
    pub crossfade_ms: u32,
    /// Optional gap-filling — replace the literal silent gap at each splice with a
    /// time-stretched copy of the neighbouring dub audio (via `rubberband`). Speech
    /// is never stretched: if the neighbour buffer is dominated by speech the gap
    /// stays as silence. Default ON.
    pub smooth_gaps: bool,
    /// Length of dub audio sampled before AND after each gap as the stretch source.
    /// Wider = more material to stretch (less artefact), but more risk of catching
    /// dialog (which forces fallback to silence). Default 1.0 s.
    pub gap_fill_margin_s: f32,
    /// Above this dBFS level a neighbour buffer is treated as speech and the gap
    /// stays at silence. RMS+ZCR fallback only; ignored if Silero VAD is in use.
    pub speech_db: f32,
    /// Hard cap on `target / source` ratio for each independent pre/post stretch.
    /// Below the cap the stretched buffer can extend up to `gap_s/2` into the gap
    /// from its side; above the cap residual silence remains in the middle.
    /// Default 1.2 — inaudible on ambient/music; 1.5+ starts to drift on melodic
    /// content. Values < 1.0 are nonsensical and treated as 1.0.
    pub gap_fill_max_ratio: f32,
    /// Length of the soft fade-out (at end of stretched_pre) and fade-in (at start
    /// of stretched_post) used when the ratio cap leaves a residual silence in the
    /// middle of the gap. Wider = gentler transition into silence, less "hard cut"
    /// feel. Default 100 ms. Range [0, 500] — 0 reproduces the old hard-cut edge.
    pub gap_fill_silence_fade_ms: u32,
    /// When true, do not silence the tail-out region `[valid_end_s..master_duration_s]`:
    /// continue copying donor audio using the last valid segment's `donor_offset_s`
    /// until the end of the master (silencing only if the donor WAV ends earlier).
    /// Default false.
    pub keep_tail: bool,
}

#[derive(Debug, Clone, Copy)]
enum SpliceStrategy {
    /// Splice centred at `snap_master_s`, an interior point of a master-anchor
    /// silence wide enough to absorb |Δ|. Renders as a hard cut + literal `gap_s`
    /// of silence — donor reads continuously through the gap when Δ < 0, or jumps
    /// `|Δ|` forward in donor time at the splice when Δ > 0. This is the preferred
    /// strategy: master is silent there, so the splice is inaudible.
    InMasterSilence { snap_master_s: f64, gap_s: f64 },
    /// No usable master-anchor silence within `snap_radius_s`, but the dub itself
    /// has mutual silence at both donor positions of the splice. Snap the boundary
    /// per-dub into the dub's silence; render as hard cut + `gap_s` of silence
    /// (`gap_s == |Δ|` for Δ < 0, `0` for Δ ≥ 0). The splice is still inaudible
    /// for that particular dub but moves to a different master time per track.
    InDubSilence { snap_master_s: f64, gap_s: f64 },
    /// Last-resort fallback: no silence (master or dub) within radius. Splice at the
    /// refined boundary with a 20 ms equal-power crossfade. If Δ < 0 we additionally
    /// insert `|Δ|` of silence centred on the boundary — audible but never glitches.
    AtBoundary { gap_s: f64 },
}

/// Internally-mutable view of one segment after boundary adjustments.
#[derive(Debug, Clone, Copy)]
struct AdjSegment {
    master_start_s: f64,
    master_end_s: f64,
    donor_offset_s: f64,
}

/// Hard floor for crossfade duration. Below this every splice becomes a click.
const MIN_CROSSFADE_MS: u32 = 1;
/// Hard ceiling — keeps the operator from accidentally setting it to seconds and
/// eating into segment audio.
const MAX_CROSSFADE_MS: u32 = 50;

/// Safety margin (seconds) kept between a snapped splice and the flanking
/// confirmed high-confidence anchors of the adjacent segments.
const ANCHOR_GUARD_MARGIN_S: f64 = 0.5;

/// Minimum master timestamp (seconds) allowed for any interior boundary snap,
/// preventing an interior cut from ever being pulled onto `t = 0.0`.
const INTERIOR_SNAP_MIN_TIME_S: f64 = 0.5;

/// Silence intervals starting at or before this timestamp are treated as the
/// file-opening silence (`t = 0.0`) and are never eligible targets for an
/// interior segment boundary snap.
const OPENING_SILENCE_EPS_S: f64 = 0.15;

fn clamp_crossfade_ms(cfg: &SpliceConfig) -> u32 {
    cfg.crossfade_ms.clamp(MIN_CROSSFADE_MS, MAX_CROSSFADE_MS)
}

fn crossfade_s(cfg: &SpliceConfig) -> f64 {
    clamp_crossfade_ms(cfg) as f64 * 0.001
}

/// Number of interleaved frames processed per streaming render block.
/// 16,384 frames @ 48 kHz ≈ 341 ms (~384 KiB for 5.1 f32, ~128 KiB for stereo).
const STREAM_BLOCK_FRAMES: usize = 16_384;

/// Apply the offset map to every dub **sequentially** (one track at a time) using
/// blockwise WAV streaming so peak RSS stays bounded to a few MiB regardless of
/// track duration or channel count.
///
/// Emits `PhaseProgress` after each dub finishes so the UI can render a 1/N… N/N bar.
pub fn apply_to_dubs(
    dubs: &[ExtractedDub],
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    out_dir: &Path,
    cfg: &SpliceConfig,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<SyncedDub>> {
    let silence_min_s = cfg.silence_min_ms as f32 / 1000.0;
    let radius = cfg.snap_radius_s as f64;
    if cfg.crossfade_ms != clamp_crossfade_ms(cfg) {
        tracing::warn!(
            requested = cfg.crossfade_ms,
            applied = clamp_crossfade_ms(cfg),
            "crossfade_ms clamped to allowed range [1, 50]"
        );
    }

    // Compute master-side strategy decisions once: where master is silent, the same
    // splice geometry applies to every dub. Returns one entry per interior boundary
    // (None = no master silence available; per-dub mutual silence will be tried).
    let master_decisions: Vec<Option<MasterSnap>> =
        master_snap_per_boundary(map, master_silences, radius);
    log_master_snaps(map, &master_decisions);

    let total = dubs.len().max(1);
    let mut synced = Vec::with_capacity(dubs.len());

    for (idx, dub) in dubs.iter().enumerate() {
        let mut reader = WavStreamReader::open(&dub.wav)?;
        let mut segments = build_segments(map);

        // Only scan local donor windows around boundaries that did not snap to a
        // master-anchor silence — avoids reading the full dub twice when master
        // silences cover every boundary, and keeps RAM bounded to a small block.
        let local_ranges = collect_dub_silence_ranges(
            map,
            &segments,
            &master_decisions,
            radius,
            silence_min_s as f64,
        );
        let dub_silences = if local_ranges.is_empty() {
            Vec::new()
        } else {
            vad::detect_silence_in_ranges(&mut reader, &local_ranges, cfg.silence_db, silence_min_s)?
        };

        tracing::info!(
            track = dub.donor_index,
            channels = reader.channels(),
            rate = reader.sample_rate(),
            duration_s = format!("{:.2}", reader.duration_s()),
            silences = dub_silences.len(),
            "applying offset map"
        );

        let strategies =
            classify_strategies(map, &segments, &master_decisions, &dub_silences, radius);
        for (i, strat) in strategies.iter().enumerate() {
            tracing::info!(
                track = dub.donor_index,
                boundary = i,
                strategy = format!("{:?}", strat),
                "splice strategy"
            );
        }
        let xfade_s = crossfade_s(cfg);
        apply_segment_geometry(&mut segments, &strategies, xfade_s);

        let out_path = out_dir.join(format!("synced_dub_{}.wav", dub.donor_index));
        render_and_fill_streaming(
            &mut reader,
            &out_path,
            &segments,
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            xfade_s,
            cfg,
            out_dir,
            dub.donor_index,
        )?;
        // Drop the reader explicitly before moving on to the next track.
        drop(reader);

        let n = idx + 1;
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::Splice,
            fraction: n as f32 / total as f32,
            detail: Some(format!("{n}/{total} tracks")),
        });

        synced.push(SyncedDub {
            donor_index: dub.donor_index,
            wav: out_path,
        });
    }

    Ok(synced)
}

/// Compute the safe master-time search interval `[lo, hi]` for silence snapping
/// around interior boundary `boundary_idx` (between `map.segments[boundary_idx]`
/// and `map.segments[boundary_idx + 1]`).
///
/// Intersects `--snap-radius-s` with:
/// - Adjacent segment bounds (with a non-zero floor so an interior boundary can
///   never be pulled to `t = 0.0` or collapse a segment).
/// - Confirmed high-confidence flanking anchors in `map.boundary_guards` (with
///   `ANCHOR_GUARD_MARGIN_S` headroom) so snapping never crosses into verified
///   synchronized dialogue or SFX of either segment, even with large `--snap-radius-s`.
pub fn snap_search_bounds(map: &OffsetMap, boundary_idx: usize, radius: f64) -> (f64, f64) {
    let seg_a = map.segments[boundary_idx];
    let seg_b = map.segments[boundary_idx + 1];
    let boundary = seg_a.master_end_s as f64;
    let seg_a_start = seg_a.master_start_s as f64;
    let seg_b_end = seg_b.master_end_s as f64;

    let seg_a_floor = (seg_a_start + INTERIOR_SNAP_MIN_TIME_S).min(boundary);
    let seg_b_ceil = (seg_b_end - INTERIOR_SNAP_MIN_TIME_S).max(boundary);

    let mut lo = (boundary - radius)
        .max(seg_a_floor)
        .max(INTERIOR_SNAP_MIN_TIME_S.min(boundary));
    let mut hi = (boundary + radius).min(seg_b_ceil);

    if let Some(g) = map.boundary_guards.get(boundary_idx) {
        let prev_c = g.prev_anchor_center_s() as f64;
        let next_c = g.next_anchor_center_s() as f64;
        let anchor_lo = (prev_c + ANCHOR_GUARD_MARGIN_S).min(boundary);
        let anchor_hi = (next_c - ANCHOR_GUARD_MARGIN_S).max(boundary);
        lo = lo.max(anchor_lo);
        hi = hi.min(anchor_hi);
    }

    (lo.min(boundary), hi.max(boundary))
}

/// Build the local donor-time search windows needed by `find_dub_mutual_silence` for
/// every interior boundary that did not resolve via a master-anchor silence.
fn collect_dub_silence_ranges(
    map: &OffsetMap,
    segs: &[AdjSegment],
    master_decisions: &[Option<MasterSnap>],
    radius: f64,
    silence_min_s: f64,
) -> Vec<(f64, f64)> {
    if segs.len() < 2 {
        return Vec::new();
    }
    // Pad beyond the guarded search interval by `silence_min_s + 2*hop_s` (0.04 s)
    // so any silence straddling the edges still satisfies `min_duration_s`.
    let pad = silence_min_s + 0.04;
    let mut ranges = Vec::new();
    for i in 0..segs.len() - 1 {
        if master_decisions.get(i).and_then(|x| x.as_ref()).is_some() {
            continue;
        }
        let (lo_m, hi_m) = snap_search_bounds(map, i, radius);
        let off_a = segs[i].donor_offset_s;
        let off_b = segs[i + 1].donor_offset_s;
        ranges.push((lo_m + off_a - pad, hi_m + off_a + pad));
        ranges.push((lo_m + off_b - pad, hi_m + off_b + pad));
    }
    ranges
}

/// Snap decision computed from master-anchor silences. `gap_s` is the amount of
/// silence the renderer should insert (0 for Δ ≥ 0, |Δ| for Δ < 0).
#[derive(Debug, Clone, Copy)]
struct MasterSnap {
    snap_master_s: f64,
    gap_s: f64,
    silence_width_s: f64,
}

/// Find the best master-anchor silence for interior boundary `boundary_idx`
/// respecting both `--snap-radius-s` and the anchor/opening-silence safety locks.
/// Returns `Some((snap_master_s, silence_width_s))` when a qualifying silence exists.
pub fn best_master_silence_for_boundary(
    map: &OffsetMap,
    boundary_idx: usize,
    master_silences: &[SilenceInterval],
    radius: f64,
) -> Option<(f64, f64)> {
    let boundary = map.segments[boundary_idx].master_end_s as f64;
    let delta = map.segments[boundary_idx + 1].donor_offset_s as f64
        - map.segments[boundary_idx].donor_offset_s as f64;
    let (search_lo, search_hi) = snap_search_bounds(map, boundary_idx, radius);
    best_master_silence(
        boundary,
        delta,
        master_silences,
        radius,
        search_lo,
        search_hi,
    )
    .map(|m| (m.snap_master_s, m.silence_width_s))
}

fn master_snap_per_boundary(
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    radius: f64,
) -> Vec<Option<MasterSnap>> {
    if map.segments.len() < 2 {
        return Vec::new();
    }
    (0..map.segments.len() - 1)
        .map(|i| {
            let boundary = map.segments[i].master_end_s as f64;
            let delta =
                map.segments[i + 1].donor_offset_s as f64 - map.segments[i].donor_offset_s as f64;
            let (search_lo, search_hi) = snap_search_bounds(map, i, radius);
            best_master_silence(boundary, delta, master_silences, radius, search_lo, search_hi)
        })
        .collect()
}

/// Pick the master silence best suited to absorb |Δ| at this boundary. We require
/// the silence to be at least `|Δ|` wide so the inserted gap fits *entirely inside*
/// the silence — the 20 ms crossfade at the gap edges then lands in silent content
/// and is therefore inaudible.
///
/// The candidate centre must stay within `[search_lo, search_hi]` (enforcing
/// `--snap-radius-s`, flanking confirmed anchors, and non-zero floor) and must
/// never target the file-opening silence (`start <= OPENING_SILENCE_EPS_S`).
///
/// Among qualifying silences, we prefer the one closest to the boundary (smallest
/// visual splice movement); ties broken by width (wider = more headroom).
fn best_master_silence(
    boundary: f64,
    delta: f64,
    silences: &[SilenceInterval],
    radius: f64,
    search_lo: f64,
    search_hi: f64,
) -> Option<MasterSnap> {
    let needed = delta.abs();
    let gap_s = if delta < 0.0 { needed } else { 0.0 };
    let mut best: Option<(f64, f64, f64)> = None; // (distance, width, center)
    for s in silences {
        let start = s.start_s as f64;
        let end = s.end_s as f64;
        // Never snap an interior boundary into the file-opening silence at t = 0.0.
        if start <= OPENING_SILENCE_EPS_S {
            continue;
        }
        let width = end - start;
        if width < needed {
            continue;
        }
        let center = (start + end) * 0.5;
        if center < search_lo || center > search_hi {
            continue;
        }
        // Keep the inserted silence gap away from t = 0.0 as well.
        if gap_s > 0.0 && center - gap_s * 0.5 <= OPENING_SILENCE_EPS_S {
            continue;
        }
        let dist = (center - boundary).abs();
        if dist > radius {
            continue;
        }
        let better = match best {
            None => true,
            Some((d, w, _)) => dist < d || (dist == d && width > w),
        };
        if better {
            best = Some((dist, width, center));
        }
    }
    best.map(|(_, w, c)| MasterSnap {
        snap_master_s: c,
        gap_s,
        silence_width_s: w,
    })
}

fn log_master_snaps(map: &OffsetMap, decisions: &[Option<MasterSnap>]) {
    for (i, d) in decisions.iter().enumerate() {
        let boundary = map.segments[i].master_end_s as f64;
        let delta =
            map.segments[i + 1].donor_offset_s as f64 - map.segments[i].donor_offset_s as f64;
        match d {
            Some(s) => tracing::info!(
                boundary = i,
                refined_s = format!("{:.3}", boundary),
                snap_s = format!("{:.3}", s.snap_master_s),
                shift_s = format!("{:+.3}", s.snap_master_s - boundary),
                gap_s = format!("{:.3}", s.gap_s),
                silence_width_s = format!("{:.3}", s.silence_width_s),
                delta_s = format!("{:+.3}", delta),
                "master-silence snap"
            ),
            None => tracing::info!(
                boundary = i,
                refined_s = format!("{:.3}", boundary),
                delta_s = format!("{:+.3}", delta),
                "no master-anchor silence within radius — will try dub silence per track"
            ),
        }
    }
}

fn build_segments(map: &OffsetMap) -> Vec<AdjSegment> {
    map.segments
        .iter()
        .map(|s| AdjSegment {
            master_start_s: s.master_start_s as f64,
            master_end_s: s.master_end_s as f64,
            donor_offset_s: s.donor_offset_s as f64,
        })
        .collect()
}

/// Decide one strategy per interior boundary by combining the precomputed master-
/// silence decisions with this dub's own silence intervals. Master silence is
/// preferred; mutual dub silence is the second choice; AtBoundary is the fallback.
fn classify_strategies(
    map: &OffsetMap,
    segs: &[AdjSegment],
    master_decisions: &[Option<MasterSnap>],
    dub_silences: &[SilenceInterval],
    radius: f64,
) -> Vec<SpliceStrategy> {
    if segs.len() < 2 {
        return Vec::new();
    }
    (0..segs.len() - 1)
        .map(|i| {
            let boundary = segs[i].master_end_s;
            let off_a = segs[i].donor_offset_s;
            let off_b = segs[i + 1].donor_offset_s;
            let delta = off_b - off_a;
            let abs_delta = delta.abs();

            if let Some(m) = master_decisions.get(i).and_then(|x| x.as_ref()) {
                return SpliceStrategy::InMasterSilence {
                    snap_master_s: m.snap_master_s,
                    gap_s: m.gap_s,
                };
            }

            let (search_lo, search_hi) = snap_search_bounds(map, i, radius);
            if let Some(t) = find_dub_mutual_silence(
                boundary,
                off_a,
                off_b,
                dub_silences,
                search_lo,
                search_hi,
            ) {
                return SpliceStrategy::InDubSilence {
                    snap_master_s: t,
                    gap_s: if delta < 0.0 { abs_delta } else { 0.0 },
                };
            }

            SpliceStrategy::AtBoundary {
                gap_s: if delta < 0.0 { abs_delta } else { 0.0 },
            }
        })
        .collect()
}

/// Mutual-silence search on the donor dub itself: find a master time `t'` inside
/// `[search_lo, search_hi]` (enforcing `--snap-radius-s`, anchor safety locks,
/// and non-zero floor) such that *both* donor reads (`t' + off_a` and `t' + off_b`)
/// sit inside detected dub silence intervals, never snapping into file-opening silence.
fn find_dub_mutual_silence(
    boundary: f64,
    off_a: f64,
    off_b: f64,
    silences: &[SilenceInterval],
    search_lo: f64,
    search_hi: f64,
) -> Option<f64> {
    let delta = off_b - off_a;
    let gap_s = if delta < 0.0 { delta.abs() } else { 0.0 };
    let s_a_iter = silences.iter().filter(|s| {
        let (ss, se) = (s.start_s as f64, s.end_s as f64);
        let m_start = ss - off_a;
        !(ss <= OPENING_SILENCE_EPS_S && m_start <= OPENING_SILENCE_EPS_S)
            && se >= search_lo + off_a
            && ss <= search_hi + off_a
    });
    let s_b_set: Vec<&SilenceInterval> = silences
        .iter()
        .filter(|s| {
            let (ss, se) = (s.start_s as f64, s.end_s as f64);
            let m_start = ss - off_b;
            !(ss <= OPENING_SILENCE_EPS_S && m_start <= OPENING_SILENCE_EPS_S)
                && se >= search_lo + off_b
                && ss <= search_hi + off_b
        })
        .collect();

    let mut best: Option<(f64, f64)> = None;
    for s_a in s_a_iter {
        let m_a_lo = s_a.start_s as f64 - off_a;
        let m_a_hi = s_a.end_s as f64 - off_a;
        for s_b in &s_b_set {
            let m_b_lo = s_b.start_s as f64 - off_b;
            let m_b_hi = s_b.end_s as f64 - off_b;
            let lo = m_a_lo.max(m_b_lo).max(search_lo);
            let hi = m_a_hi.min(m_b_hi).min(search_hi);
            if lo > hi {
                continue;
            }
            let t_prime = boundary.clamp(lo, hi);
            if t_prime <= OPENING_SILENCE_EPS_S {
                continue;
            }
            if gap_s > 0.0 && t_prime - gap_s * 0.5 <= OPENING_SILENCE_EPS_S {
                continue;
            }
            let dev = (t_prime - boundary).abs();
            if best.map_or(true, |(d, _)| dev < d) {
                best = Some((dev, t_prime));
            }
        }
    }
    best.map(|(_, t)| t)
}

/// Bake the per-strategy splice geometry into the segment endpoints.
///
/// After this, each segment's `[master_start_s, master_end_s]` is the exact range
/// that the renderer fills with donor audio at constant offset.
///
/// **Crossfade overlap for `gap_s == 0`:** when adjacent segments would otherwise
/// touch at a single frame (HardCut), expand each side by `xfade_s / 2` so the two
/// renders overlap by `xfade_s`. The renderer's fade-out and fade-in then form a
/// true equal-power overlap-add (sum gain ≈ 1) instead of meeting at zero (which
/// produced a 1-frame near-silent dip — audible as a click on loud splices).
fn apply_segment_geometry(segs: &mut [AdjSegment], strategies: &[SpliceStrategy], xfade_s: f64) {
    if segs.len() < 2 {
        return;
    }
    for i in 0..segs.len() - 1 {
        let strat = strategies[i];
        let (snap, gap) = match strat {
            SpliceStrategy::InMasterSilence {
                snap_master_s,
                gap_s,
            }
            | SpliceStrategy::InDubSilence {
                snap_master_s,
                gap_s,
            } => (snap_master_s, gap_s),
            SpliceStrategy::AtBoundary { gap_s } => (segs[i].master_end_s, gap_s),
        };
        // For hard cuts (gap_s == 0) make the two segments overlap by xfade_s so the
        // crossfade produces equal-power summing instead of two ramps meeting at zero.
        // For real gaps (gap_s > 0) the silence between them already separates the
        // fades — overlap is impossible and unnecessary there.
        let overlap_each_side = if gap <= 0.0 { xfade_s * 0.5 } else { 0.0 };
        let half = gap * 0.5;
        let new_end = (snap - half + overlap_each_side).max(segs[i].master_start_s);
        let new_start = (snap + half - overlap_each_side).min(segs[i + 1].master_end_s);
        if new_end > new_start && gap > 0.0 {
            tracing::warn!(
                boundary = i,
                snap_s = format!("{:.3}", snap),
                gap_s = format!("{:.3}", gap),
                "splice geometry collapses adjacent segments — clamping"
            );
        }
        // For gap > 0 we still want new_end <= new_start; for gap = 0 with overlap
        // the relationship inverts (new_end > new_start) and that's intentional.
        if gap > 0.0 {
            segs[i].master_end_s = new_end.min(new_start);
            segs[i + 1].master_start_s = new_start.max(new_end);
        } else {
            segs[i].master_end_s = new_end;
            segs[i + 1].master_start_s = new_start;
        }
    }
}

/// Precomputed integer-frame segment span used inside the streaming render loop.
struct SegFrames {
    m_start: i64,
    m_end: i64,
    donor_start: i64,
    seg_len: usize,
    fade_in: bool,
    fade_out: bool,
}

/// Lightweight geometry description of one candidate `--smooth-gaps` boundary.
/// Holds zero sample buffers until the streaming cursor approaches `zone_start_frame`.
struct GapDescriptor {
    boundary_idx: usize,
    gap_start_s: f64,
    gap_end_s: f64,
    gap_s: f64,
    pre_donor_lo: usize,
    pre_donor_hi: usize,
    post_donor_lo: usize,
    post_donor_hi: usize,
    src_pre_s: f64,
    src_post_s: f64,
    zone_start_frame: i64,
    zone_n: usize,
    prepared: bool,
}

/// Materialised `--smooth-gaps` patch for a single active gap window. Kept in RAM
/// only while the streaming output cursor overlaps `[zone_start_frame, zone_start_frame + zone_n)`.
struct GapPatch {
    boundary_idx: usize,
    zone_start_frame: i64,
    zone_n: usize,
    left_edge: usize,
    right_edge: usize,
    mix: Vec<f32>,
}

impl GapPatch {
    fn zone_end_frame(&self) -> i64 {
        self.zone_start_frame + self.zone_n as i64
    }

    /// Apply this patch to the rendered block `[block_start, block_end)` using
    /// replace-then-crossfade-at-edges semantics identical to the in-memory pass.
    fn apply_to_block(
        &self,
        block_start: i64,
        block_end: i64,
        channels: usize,
        block_out: &mut [f32],
    ) {
        let zone_start = self.zone_start_frame;
        let zone_end = self.zone_end_frame();
        let ov_lo = block_start.max(zone_start);
        let ov_hi = block_end.min(zone_end);
        if ov_hi <= ov_lo {
            return;
        }

        for dst_frame in ov_lo..ov_hi {
            let f = (dst_frame - zone_start) as usize;
            let local = (dst_frame - block_start) as usize;
            if self.left_edge > 0 && f < self.left_edge {
                let t = (f as f32 + 0.5) / self.left_edge as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                let sin_g = (t * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    let existing = block_out[local * channels + c];
                    let new_v = self.mix[f * channels + c];
                    block_out[local * channels + c] = existing * cos_g + new_v * sin_g;
                }
            } else if self.right_edge > 0 && f >= self.zone_n - self.right_edge {
                // s = 0 at start of right-edge window, right_edge-1 at last frame.
                // mix fades 1 → 0, existing (segs[i+1]) fades 0 → 1.
                let s = f - (self.zone_n - self.right_edge);
                let t = (s as f32 + 0.5) / self.right_edge as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                let sin_g = (t * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    let existing = block_out[local * channels + c];
                    let new_v = self.mix[f * channels + c];
                    block_out[local * channels + c] = new_v * cos_g + existing * sin_g;
                }
            } else {
                for c in 0..channels {
                    block_out[local * channels + c] = self.mix[f * channels + c];
                }
            }
        }
    }
}

/// Stream-render the dub onto the master timeline in fixed blocks, lazily computing
/// and discarding `--smooth-gaps` patches as the write cursor crosses each gap.
///
/// Produces output mathematically identical to rendering the entire timeline into a
/// `Vec<f32>` and running a second `fill_gaps` pass, while keeping only the active
/// render block (`STREAM_BLOCK_FRAMES`) and any active gap-fill window in RAM.
#[allow(clippy::too_many_arguments)]
fn render_and_fill_streaming(
    reader: &mut WavStreamReader,
    out_path: &Path,
    segments: &[AdjSegment],
    master_duration_s: f64,
    valid_start_s: f64,
    valid_end_s: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<()> {
    let sr = reader.sample_rate() as f64;
    let channels = reader.channels();
    let total_frames = (master_duration_s * sr).round().max(0.0) as usize;
    let xfade = (xfade_s * sr).round() as usize;
    let valid_lo_frame = (valid_start_s * sr).round() as i64;
    let valid_hi_frame = if cfg.keep_tail {
        total_frames as i64
    } else {
        (valid_end_s * sr).round() as i64
    };

    let mut seg_frames: Vec<SegFrames> = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        let m_start = (seg.master_start_s * sr).round() as i64;
        let m_end = (seg.master_end_s * sr).round() as i64;
        if m_end <= m_start {
            continue;
        }
        let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr).round() as i64;
        seg_frames.push(SegFrames {
            m_start,
            m_end,
            donor_start,
            seg_len: (m_end - m_start) as usize,
            // Fades only at the splice boundaries — not at the master-timeline edges.
            fade_in: idx > 0,
            fade_out: idx + 1 < segments.len(),
        });
    }
    if cfg.keep_tail {
        if let Some(last) = seg_frames.last_mut() {
            let master_end_frame = total_frames as i64;
            if last.m_end < master_end_frame {
                last.m_end = master_end_frame;
                last.seg_len = (last.m_end - last.m_start) as usize;
                last.fade_out = false;
            }
        }
    }

    let mut gap_descs = if cfg.smooth_gaps {
        build_gap_descriptors(
            segments,
            reader.frames(),
            sr,
            xfade_s,
            cfg,
            track_id,
        )
    } else {
        Vec::new()
    };
    let mut active_patches: Vec<GapPatch> = Vec::new();

    let mut writer = WavStreamWriter::create(out_path, reader.spec(), total_frames as u64)?;
    let mut block_out: Vec<f32> = Vec::new();
    let mut donor_buf: Vec<f32> = Vec::new();
    let donor_total_frames = reader.frames_u64();

    let mut block_start_u = 0usize;
    while block_start_u < total_frames {
        let block_len = STREAM_BLOCK_FRAMES.min(total_frames - block_start_u);
        let block_start = block_start_u as i64;
        let block_end = block_start + block_len as i64;

        // 1. Lazily materialise any gap-fill patch whose zone starts before `block_end`.
        //    Each patch stays in RAM only for the blocks intersecting its zone.
        for desc in &mut gap_descs {
            if !desc.prepared && desc.zone_start_frame < block_end {
                desc.prepared = true;
                if let Some(patch) =
                    prepare_gap_patch(desc, reader, xfade, cfg, workspace, track_id)?
                {
                    if patch.zone_end_frame() > block_start {
                        active_patches.push(patch);
                    }
                }
            }
        }
        if active_patches.len() > 1 {
            active_patches.sort_by_key(|p| p.boundary_idx);
        }

        let has_active_patch = active_patches
            .iter()
            .any(|p| p.zone_start_frame < block_end && p.zone_end_frame() > block_start);

        // Fast paths when no `--smooth-gaps` patch intersects this block:
        // - Pure silence block (0 overlapping valid segments): emit zero bytes directly.
        // - Single continuous unity-gain segment spanning the whole block: stream raw
        //   PCM bytes directly from `WavStreamReader` to `WavStreamWriter` (zero float
        //   decode/encode, zero zero-fill, zero per-sample mixing loop).
        if !has_active_patch {
            let mut single_seg: Option<(&SegFrames, i64, i64)> = None;
            let mut overlap_count = 0usize;
            for seg in &seg_frames {
                if seg.m_end <= block_start || seg.m_start >= block_end {
                    continue;
                }
                let ov_lo = seg.m_start.max(block_start).max(valid_lo_frame);
                let ov_hi = seg.m_end.min(block_end).min(valid_hi_frame);
                if ov_hi <= ov_lo {
                    continue;
                }
                overlap_count += 1;
                if overlap_count == 1 {
                    single_seg = Some((seg, ov_lo, ov_hi));
                } else {
                    break;
                }
            }

            if overlap_count == 0 {
                writer.write_silence_frames(block_len)?;
                active_patches.retain(|p| p.zone_end_frame() > block_end);
                block_start_u += block_len;
                continue;
            }

            if overlap_count == 1 {
                let (seg, ov_lo, ov_hi) = single_seg.unwrap();
                if ov_lo == block_start && ov_hi == block_end {
                    let first_i = (ov_lo - seg.m_start) as usize;
                    let has_fade_in = seg.fade_in && xfade > 0 && first_i < xfade;
                    let has_fade_out = seg.fade_out
                        && xfade > 0
                        && seg.seg_len > xfade
                        && first_i + block_len > seg.seg_len - xfade;
                    if !has_fade_in && !has_fade_out {
                        let src_start = seg.donor_start + first_i as i64;
                        let src_end = src_start.saturating_add(block_len as i64);
                        if src_start >= 0 && (src_end as u64) <= donor_total_frames {
                            reader.copy_raw_frames_to(src_start as u64, block_len, &mut writer)?;
                        } else {
                            reader.read_frames_into(src_start, block_len, &mut donor_buf)?;
                            writer.write_samples(&donor_buf)?;
                        }
                        active_patches.retain(|p| p.zone_end_frame() > block_end);
                        block_start_u += block_len;
                        continue;
                    }
                }
            }
        }

        // 2. General path: render all segments overlapping `[block_start, block_end)` into `block_out`.
        let block_samples = block_len * channels;
        block_out.resize(block_samples, 0.0_f32);
        block_out.fill(0.0_f32);

        for seg in &seg_frames {
            if seg.m_end <= block_start || seg.m_start >= block_end {
                continue;
            }
            let ov_lo = seg.m_start.max(block_start).max(valid_lo_frame);
            let ov_hi = seg.m_end.min(block_end).min(valid_hi_frame);
            if ov_hi <= ov_lo {
                continue;
            }

            let count = (ov_hi - ov_lo) as usize;
            let first_i = (ov_lo - seg.m_start) as usize;
            let src_start = seg.donor_start + first_i as i64;
            reader.read_frames_into(src_start, count, &mut donor_buf)?;

            let block_offset = (ov_lo - block_start) as usize;
            let has_fade_in = seg.fade_in && xfade > 0 && first_i < xfade;
            let has_fade_out = seg.fade_out
                && xfade > 0
                && seg.seg_len > xfade
                && first_i + count > seg.seg_len - xfade;

            if !has_fade_in && !has_fade_out {
                let dst_slice =
                    &mut block_out[block_offset * channels..(block_offset + count) * channels];
                let src_slice = &donor_buf[..count * channels];
                for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    *d += s;
                }
            } else {
                for k in 0..count {
                    let i = first_i + k;
                    let mut gain = 1.0_f32;
                    if seg.fade_in && xfade > 0 && i < xfade {
                        let t = (i as f32 + 0.5) / xfade as f32;
                        gain *= (t * std::f32::consts::FRAC_PI_2).sin();
                    }
                    if seg.fade_out
                        && xfade > 0
                        && seg.seg_len > xfade
                        && i >= seg.seg_len - xfade
                    {
                        let pos = seg.seg_len - 1 - i;
                        let t = (pos as f32 + 0.5) / xfade as f32;
                        gain *= (t * std::f32::consts::FRAC_PI_2).sin();
                    }

                    let dst_base = (block_offset + k) * channels;
                    let src_base = k * channels;
                    for c in 0..channels {
                        block_out[dst_base + c] += donor_buf[src_base + c] * gain;
                    }
                }
            }
        }

        // 3. Overlay any active `--smooth-gaps` patches in boundary order.
        for patch in &active_patches {
            patch.apply_to_block(block_start, block_end, channels, &mut block_out);
        }
        // Drop patches that have completely passed behind the write cursor.
        active_patches.retain(|p| p.zone_end_frame() > block_end);

        // 4. Flush the block directly to the buffered WAV writer.
        writer.write_samples(&block_out)?;
        block_start_u += block_len;
    }

    writer.finalize()?;
    Ok(())
}

/// Precompute lightweight descriptors for every interior gap eligible for `--smooth-gaps`.
/// Does not touch sample data; audio is read lazily inside [`prepare_gap_patch`].
fn build_gap_descriptors(
    segments: &[AdjSegment],
    total_donor: usize,
    sr: f64,
    xfade_s: f64,
    cfg: &SpliceConfig,
    track_id: u32,
) -> Vec<GapDescriptor> {
    if segments.len() < 2 {
        return Vec::new();
    }
    let margin_s = cfg.gap_fill_margin_s.max(0.0) as f64;
    if margin_s <= 0.0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for i in 0..segments.len() - 1 {
        let gap_start_s = segments[i].master_end_s;
        let gap_end_s = segments[i + 1].master_start_s;
        let gap_s = gap_end_s - gap_start_s;
        if gap_s <= 1.0 / sr {
            continue; // no real gap (HardCut overlap or collapsed boundary)
        }

        // Per-side margin is capped by the segment's own master-time length minus its
        // own fade-in/out zone so gap-fill never overwrites the previous/next splice.
        let segs_i_master_s = segments[i].master_end_s - segments[i].master_start_s;
        let segs_ip1_master_s = segments[i + 1].master_end_s - segments[i + 1].master_start_s;
        let margin_pre_s = margin_s.min((segs_i_master_s - xfade_s).max(0.0));
        let margin_post_s = margin_s.min((segs_ip1_master_s - xfade_s).max(0.0));
        if margin_pre_s <= 0.0 || margin_post_s <= 0.0 {
            tracing::info!(
                track = track_id,
                boundary = i,
                "gap-fill skipped: adjacent segment shorter than crossfade — no margin available"
            );
            continue;
        }
        let margin_pre_frames = (margin_pre_s * sr).round() as usize;
        let margin_post_frames = (margin_post_s * sr).round() as usize;

        let pre_donor_end = ((gap_start_s + segments[i].donor_offset_s) * sr).round() as i64;
        let post_donor_start = ((gap_end_s + segments[i + 1].donor_offset_s) * sr).round() as i64;

        let pre_donor_lo = (pre_donor_end - margin_pre_frames as i64).max(0) as usize;
        let pre_donor_hi = (pre_donor_end.max(0) as usize).min(total_donor);
        let post_donor_lo = post_donor_start.max(0) as usize;
        let post_donor_hi =
            ((post_donor_start + margin_post_frames as i64).max(0) as usize).min(total_donor);

        if pre_donor_hi <= pre_donor_lo || post_donor_hi <= post_donor_lo {
            tracing::info!(
                track = track_id,
                boundary = i,
                "gap-fill skipped: donor neighbour out of bounds"
            );
            continue;
        }

        let src_pre_s = (pre_donor_hi - pre_donor_lo) as f64 / sr;
        let src_post_s = (post_donor_hi - post_donor_lo) as f64 / sr;
        let zone_n = ((gap_s + src_pre_s + src_post_s) * sr).round() as usize;
        if zone_n == 0 {
            continue;
        }
        let zone_start_s = gap_start_s - src_pre_s;
        let zone_start_frame = (zone_start_s * sr).round() as i64;

        out.push(GapDescriptor {
            boundary_idx: i,
            gap_start_s,
            gap_end_s,
            gap_s,
            pre_donor_lo,
            pre_donor_hi,
            post_donor_lo,
            post_donor_hi,
            src_pre_s,
            src_post_s,
            zone_start_frame,
            zone_n,
            prepared: false,
        });
    }
    out
}

/// Materialise one `--smooth-gaps` patch by reading only its pre/post donor margins
/// from `reader`, running speech protection, stretching with `rubberband`, and
/// building the replacement `mix` window.
fn prepare_gap_patch(
    desc: &GapDescriptor,
    reader: &mut WavStreamReader,
    xfade_n: usize,
    cfg: &SpliceConfig,
    workspace: &Path,
    track_id: u32,
) -> Result<Option<GapPatch>> {
    let i = desc.boundary_idx;
    let sr = reader.sample_rate() as f64;
    let sample_rate = reader.sample_rate();
    let channels = reader.channels();
    let max_ratio = cfg.gap_fill_max_ratio.max(1.0) as f64;
    let silence_fade_n = ((cfg.gap_fill_silence_fade_ms as f64 / 1000.0) * sr).round() as usize;

    let mut pre_slice = Vec::new();
    let mut post_slice = Vec::new();
    reader.read_frames_into(
        desc.pre_donor_lo as i64,
        desc.pre_donor_hi - desc.pre_donor_lo,
        &mut pre_slice,
    )?;
    reader.read_frames_into(
        desc.post_donor_lo as i64,
        desc.post_donor_hi - desc.post_donor_lo,
        &mut post_slice,
    )?;

    // Speech protection: if either half looks like dialog, refuse to stretch and
    // leave the gap as silence — preserves lip sync at the cost of missing a fill.
    let v_pre = vad::classify_buffer(&pre_slice, channels, cfg.silence_db, cfg.speech_db);
    let v_post = vad::classify_buffer(&post_slice, channels, cfg.silence_db, cfg.speech_db);
    if matches!(v_pre, Verdict::Speech) || matches!(v_post, Verdict::Speech) {
        tracing::info!(
            track = track_id,
            boundary = i,
            pre = format!("{:?}", v_pre),
            post = format!("{:?}", v_post),
            "gap-fill skipped: speech in neighbour buffer"
        );
        return Ok(None);
    }

    // Skip ONLY if both neighbours are truly digital silence (energy ≈ 0).
    let pre_energy: f64 = pre_slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let post_energy: f64 = post_slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
    if pre_energy < 1e-9 && post_energy < 1e-9 {
        tracing::debug!(
            track = track_id,
            boundary = i,
            "gap-fill skipped: both neighbours are digitally zero (no signal to stretch)"
        );
        return Ok(None);
    }

    let half_gap_s = desc.gap_s * 0.5;
    let ext_pre_s = half_gap_s.min(desc.src_pre_s * (max_ratio - 1.0));
    let ext_post_s = half_gap_s.min(desc.src_post_s * (max_ratio - 1.0));
    let target_pre_s = desc.src_pre_s + ext_pre_s;
    let target_post_s = desc.src_post_s + ext_post_s;

    let stretched_pre = match stretch::stretch_to_duration(
        &pre_slice,
        channels as u16,
        sample_rate,
        target_pre_s,
        workspace,
    ) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                boundary = i,
                error = %e,
                "gap-fill: pre-side rubberband failed — leaving silence"
            );
            return Ok(None);
        }
    };
    drop(pre_slice);

    let stretched_post = match stretch::stretch_to_duration(
        &post_slice,
        channels as u16,
        sample_rate,
        target_post_s,
        workspace,
    ) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(
                track = track_id,
                boundary = i,
                error = %e,
                "gap-fill: post-side rubberband failed — leaving silence"
            );
            return Ok(None);
        }
    };
    drop(post_slice);

    let stretched_pre_n = stretched_pre.len() / channels;
    let stretched_post_n = stretched_post.len() / channels;
    let zone_n = desc.zone_n;
    let mut mix = vec![0.0_f32; zone_n * channels];

    let pre_end = stretched_pre_n.min(zone_n);
    let post_start = zone_n.saturating_sub(stretched_post_n);
    let meets = pre_end + stretched_post_n >= zone_n;

    for f in 0..pre_end {
        for c in 0..channels {
            mix[f * channels + c] = stretched_pre[f * channels + c];
        }
    }

    if meets {
        let overlap_n = pre_end - post_start;
        if overlap_n > 0 {
            for k in 0..overlap_n {
                let mix_idx = post_start + k;
                let t = (k as f32 + 0.5) / overlap_n as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                let sin_g = (t * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    let pre_v = mix[mix_idx * channels + c];
                    let post_v = stretched_post[k * channels + c];
                    mix[mix_idx * channels + c] = pre_v * cos_g + post_v * sin_g;
                }
            }
        }
        for k in overlap_n..stretched_post_n {
            let mix_idx = post_start + k;
            if mix_idx >= zone_n {
                break;
            }
            for c in 0..channels {
                mix[mix_idx * channels + c] = stretched_post[k * channels + c];
            }
        }
    } else {
        let fade_n = silence_fade_n.min(pre_end).min(stretched_post_n);
        if fade_n > 0 {
            for k in 0..fade_n {
                let mix_idx = pre_end - fade_n + k;
                let t = (k as f32 + 0.5) / fade_n as f32;
                let cos_g = ((1.0 - t) * std::f32::consts::FRAC_PI_2).sin();
                for c in 0..channels {
                    mix[mix_idx * channels + c] *= cos_g;
                }
            }
        }
        for k in 0..stretched_post_n {
            let mix_idx = post_start + k;
            if mix_idx >= zone_n {
                break;
            }
            let gain = if k < fade_n {
                let t = (k as f32 + 0.5) / fade_n as f32;
                (t * std::f32::consts::FRAC_PI_2).sin()
            } else {
                1.0
            };
            for c in 0..channels {
                mix[mix_idx * channels + c] = stretched_post[k * channels + c] * gain;
            }
        }
    }

    tracing::info!(
        track = track_id,
        boundary = i,
        gap_master_s = format!("[{:.3}, {:.3}]", desc.gap_start_s, desc.gap_end_s),
        gap_s = format!("{:.3}", desc.gap_s),
        stretched_pre_s = format!("{:.3}", stretched_pre_n as f64 / sr),
        stretched_post_s = format!("{:.3}", stretched_post_n as f64 / sr),
        meets,
        "gap-fill: stretched neighbour audio into gap"
    );

    let left_edge = xfade_n.min(stretched_pre_n).min(zone_n / 2);
    let right_edge = xfade_n.min(stretched_post_n).min(zone_n / 2);

    Ok(Some(GapPatch {
        boundary_idx: i,
        zone_start_frame: desc.zone_start_frame,
        zone_n,
        left_edge,
        right_edge,
        mix,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::{self, float_spec, Pcm};
    use crate::correlation::Segment;
    use crate::progress::NullReporter;

    /// Helper that writes `samples` to a temp WAV, runs the production streaming
    /// renderer (`render_and_fill_streaming`), and reads back the output samples.
    #[allow(clippy::too_many_arguments)]
    fn render_via_stream(
        samples: &[f32],
        channels: u16,
        sr: u32,
        segments: &[AdjSegment],
        master_duration_s: f64,
        valid_start_s: f64,
        valid_end_s: f64,
        xfade_s: f64,
        cfg: &SpliceConfig,
    ) -> Vec<f32> {
        let dir = tempfile::tempdir().expect("tempdir");
        let in_path = dir.path().join("donor.wav");
        let out_path = dir.path().join("synced.wav");
        let spec = float_spec(channels, sr);
        wav::write_interleaved_f32(&in_path, samples, &spec).expect("write donor wav");
        let mut reader = WavStreamReader::open(&in_path).expect("open stream reader");
        render_and_fill_streaming(
            &mut reader,
            &out_path,
            segments,
            master_duration_s,
            valid_start_s,
            valid_end_s,
            xfade_s,
            cfg,
            dir.path(),
            0,
        )
        .expect("streaming render");
        wav::read_interleaved_f32(&out_path)
            .expect("read synced wav")
            .samples
    }

    /// Reference in-memory renderer used only by tests to assert bit-for-bit
    /// equivalence with the streaming renderer.
    fn render_reference(
        pcm: &Pcm,
        segments: &[AdjSegment],
        master_duration_s: f64,
        valid_start_s: f64,
        valid_end_s: f64,
        xfade_s: f64,
    ) -> Vec<f32> {
        let sr = pcm.sample_rate() as f64;
        let channels = pcm.channels();
        let total_frames = (master_duration_s * sr).round() as usize;
        let mut out = vec![0.0_f32; total_frames * channels];

        let xfade = (xfade_s * sr).round() as usize;
        let valid_lo_frame = (valid_start_s * sr).round() as i64;
        let valid_hi_frame = (valid_end_s * sr).round() as i64;

        for (idx, seg) in segments.iter().enumerate() {
            let m_start = (seg.master_start_s * sr).round() as i64;
            let m_end = (seg.master_end_s * sr).round() as i64;
            if m_end <= m_start {
                continue;
            }
            let donor_start = ((seg.master_start_s + seg.donor_offset_s) * sr).round() as i64;
            let seg_len = (m_end - m_start) as usize;
            let fade_in = idx > 0;
            let fade_out = idx + 1 < segments.len();

            for i in 0..seg_len {
                let dst_frame = m_start + i as i64;
                if dst_frame < 0 || dst_frame as usize >= total_frames {
                    continue;
                }
                if dst_frame < valid_lo_frame || dst_frame >= valid_hi_frame {
                    continue;
                }
                let src_frame = donor_start + i as i64;

                let mut gain = 1.0_f32;
                if fade_in && xfade > 0 && i < xfade {
                    let t = (i as f32 + 0.5) / xfade as f32;
                    gain *= (t * std::f32::consts::FRAC_PI_2).sin();
                }
                if fade_out && xfade > 0 && seg_len > xfade && i >= seg_len - xfade {
                    let pos = seg_len - 1 - i;
                    let t = (pos as f32 + 0.5) / xfade as f32;
                    gain *= (t * std::f32::consts::FRAC_PI_2).sin();
                }

                for c in 0..channels {
                    let s = if src_frame >= 0 && (src_frame as usize) < pcm.frames() {
                        pcm.samples[src_frame as usize * channels + c]
                    } else {
                        0.0
                    };
                    out[dst_frame as usize * channels + c] += s * gain;
                }
            }
        }
        out
    }

    #[test]
    fn output_length_matches_master_duration() {
        let sr = 16_000u32;
        let donor_secs = 10.0_f32;
        let donor: Vec<f32> = (0..(donor_secs * sr as f32) as usize)
            .map(|i| (i as f32 / sr as f32).sin() * 0.1)
            .collect();

        let map = OffsetMap {
            segments: vec![Segment {
                master_start_s: 0.0,
                master_end_s: 5.0,
                donor_offset_s: 0.0,
            }],
            master_duration_s: 5.0,
            anchor_count: 1,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 5.0,
            boundary_guards: Vec::new(),
        };
        let segs = build_segments(&map);
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        let out = render_via_stream(
            &donor,
            1,
            sr,
            &segs,
            map.master_duration_s as f64,
            map.valid_master_start_s as f64,
            map.valid_master_end_s as f64,
            0.020,
            &cfg,
        );
        assert_eq!(out.len(), 5 * sr as usize);
    }

    #[test]
    fn master_silence_snap_picks_centred_silence() {
        // Boundary at 100 s, master silence [99.0, 101.0]. Width 2 > |Δ|=1, so the
        // snap is the silence centre = 100.0. Δ=-1 → gap_s=1.
        let silences = vec![SilenceInterval {
            start_s: 99.0,
            end_s: 101.0,
        }];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let decisions = master_snap_per_boundary(&map, &silences, 30.0);
        assert_eq!(decisions.len(), 1);
        let s = decisions[0].expect("expected master snap");
        assert!((s.snap_master_s - 100.0).abs() < 1e-6);
        assert!((s.gap_s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn master_silence_too_narrow_is_rejected() {
        // Width 0.5 < |Δ|=1 → reject.
        let silences = vec![SilenceInterval {
            start_s: 99.75,
            end_s: 100.25,
        }];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let decisions = master_snap_per_boundary(&map, &silences, 30.0);
        assert!(decisions[0].is_none());
    }

    #[test]
    fn classify_falls_back_to_at_boundary() {
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let segs = build_segments(&map);
        let strategies = classify_strategies(&map, &segs, &[None], &[], 30.0);
        match strategies[0] {
            SpliceStrategy::AtBoundary { gap_s } => assert!((gap_s - 1.0).abs() < 1e-6),
            other => panic!("expected AtBoundary, got {other:?}"),
        }
    }

    #[test]
    fn classify_prefers_master_silence_over_dub_silence() {
        let master = vec![SilenceInterval {
            start_s: 99.0,
            end_s: 101.0,
        }];
        let dub = vec![SilenceInterval {
            start_s: 105.0,
            end_s: 107.0,
        }];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 100.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 100.0,
                    master_end_s: 200.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 200.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 200.0,
            boundary_guards: Vec::new(),
        };
        let segs = build_segments(&map);
        let master_decisions = master_snap_per_boundary(&map, &master, 30.0);
        let strategies = classify_strategies(&map, &segs, &master_decisions, &dub, 30.0);
        assert!(matches!(
            strategies[0],
            SpliceStrategy::InMasterSilence { .. }
        ));
    }

    #[test]
    fn segment_geometry_inserts_silence_gap_centred_on_snap() {
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 100.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 100.0,
                master_end_s: 200.0,
                donor_offset_s: -1.0,
            },
        ];
        let strategies = vec![SpliceStrategy::InMasterSilence {
            snap_master_s: 100.0,
            gap_s: 1.0,
        }];
        apply_segment_geometry(&mut segs, &strategies, 0.020);
        assert!((segs[0].master_end_s - 99.5).abs() < 1e-6);
        assert!((segs[1].master_start_s - 100.5).abs() < 1e-6);
    }

    #[test]
    fn hardcut_overlap_avoids_zero_dip() {
        // Two adjacent segments meeting via HardCut (gap_s = 0). With the overlap
        // fix, the renderer's fade-out and fade-in produce equal-power summing
        // (sum gain ≈ 1) over the crossfade window — no near-silent dip at the
        // splice frame.
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 100.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 100.0,
                master_end_s: 200.0,
                donor_offset_s: 0.0,
            },
        ];
        let strategies = vec![SpliceStrategy::AtBoundary { gap_s: 0.0 }];
        apply_segment_geometry(&mut segs, &strategies, 0.020);
        // After overlap, segs[0].master_end_s is 100 + 0.010, segs[1].master_start_s
        // is 100 - 0.010 — the segments overlap by 20 ms on the master timeline.
        assert!(
            (segs[0].master_end_s - 100.010).abs() < 1e-6,
            "segs[0].master_end_s = {}",
            segs[0].master_end_s
        );
        assert!(
            (segs[1].master_start_s - 99.990).abs() < 1e-6,
            "segs[1].master_start_s = {}",
            segs[1].master_start_s
        );
    }

    /// Defaults aligned with the CLI/`SpliceConfig` defaults so tests construct
    /// realistic configs without spelling out every field.
    fn test_splice_cfg() -> SpliceConfig {
        SpliceConfig {
            silence_db: -45.0,
            silence_min_ms: 200,
            snap_radius_s: 30.0,
            crossfade_ms: 10,
            smooth_gaps: true,
            gap_fill_margin_s: 1.0,
            speech_db: -25.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            keep_tail: false,
        }
    }

    /// Spawn `rubberband --version` to detect whether the binary is on PATH. Tests
    /// that actually call `stretch_to_duration` short-circuit when this returns
    /// false so they pass on dev machines without a local rubberband.
    fn rubberband_available() -> bool {
        std::process::Command::new("rubberband")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// Build a synthetic donor buffer + two AdjSegments for a gap fixture and run it
    /// through the production streaming render + `--smooth-gaps` path.
    fn run_gap_fixture(
        sr: u32,
        pre_samples: &[f32],
        post_samples: &[f32],
        gap_s: f64,
        cfg: &SpliceConfig,
    ) -> Vec<f32> {
        let body_s = 5.0_f64;
        let total_s = body_s + gap_s + body_s;
        let gap_start_s = body_s;
        let gap_end_s = body_s + gap_s;
        let pre_n = pre_samples.len();
        let post_n = post_samples.len();
        let donor_total_n =
            ((total_s * sr as f64).round() as usize).max(pre_n + post_n + sr as usize);
        let mut donor = vec![0.0_f32; donor_total_n];
        let pre_donor_start = (gap_start_s * sr as f64).round() as usize - pre_n;
        donor[pre_donor_start..pre_donor_start + pre_n].copy_from_slice(pre_samples);
        let post_donor_start = (gap_start_s * sr as f64).round() as usize;
        let upper = (post_donor_start + post_n).min(donor.len());
        donor[post_donor_start..upper].copy_from_slice(&post_samples[..upper - post_donor_start]);

        let segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: gap_start_s,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: gap_end_s,
                master_end_s: total_s,
                donor_offset_s: -gap_s,
            },
        ];
        render_via_stream(&donor, 1, sr, &segs, total_s, 0.0, total_s, 0.010, cfg)
    }

    /// Compute mean abs amplitude in a master-time window of `out[]`.
    fn rms_window(out: &[f32], sr: u32, start_s: f64, end_s: f64) -> f32 {
        let lo = (start_s * sr as f64).round() as usize;
        let hi = ((end_s * sr as f64).round() as usize).min(out.len());
        if hi <= lo {
            return 0.0;
        }
        let sum_sq: f64 = out[lo..hi].iter().map(|&s| (s as f64) * (s as f64)).sum();
        ((sum_sq / (hi - lo) as f64).sqrt()) as f32
    }

    #[test]
    fn fill_gaps_speech_in_pre_leaves_silence() {
        let sr = 16_000u32;
        let n = sr as usize; // 1 s
                             // Speech: 200 Hz sine at amplitude 0.1 → RMS ≈ -23 dBFS, ZCR ≈ 0.025 → Speech.
        let pre: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr as f32).sin() * 0.1)
            .collect();
        // Ambient: alternating +/-0.01 → RMS -40 dBFS, ZCR ≈ 1.0 → Ambient.
        let post: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg);
        // Gap [5.0, 5.5] should remain digital zero — speech protection refuses
        // to stretch, leaving the rendered silence intact.
        let rms = rms_window(&out, sr, 5.05, 5.45);
        assert!(rms < 1e-6, "expected silent gap, got RMS={rms}");
    }

    #[test]
    fn fill_gaps_speech_in_post_leaves_silence() {
        let sr = 16_000u32;
        let n = sr as usize;
        let pre: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();
        let post: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 200.0 * i as f32 / sr as f32).sin() * 0.1)
            .collect();
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg);
        let rms = rms_window(&out, sr, 5.05, 5.45);
        assert!(rms < 1e-6, "expected silent gap, got RMS={rms}");
    }

    #[test]
    fn fill_gaps_digital_zero_short_circuits() {
        let sr = 16_000u32;
        let n = sr as usize;
        let pre = vec![0.0_f32; n];
        let post = vec![0.0_f32; n];
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg);
        // Both neighbours are digital zero → fill_gaps must skip. No rubberband
        // invoked (verifies the early return path works without the binary).
        let rms = rms_window(&out, sr, 5.05, 5.45);
        assert!(rms < 1e-6, "expected silent gap, got RMS={rms}");
    }

    #[test]
    fn fill_gaps_zero_margin_returns_immediately() {
        let sr = 16_000u32;
        let n = sr as usize;
        let pre: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();
        let post = pre.clone();
        let mut cfg_off = test_splice_cfg();
        cfg_off.smooth_gaps = false;
        let baseline = run_gap_fixture(sr, &pre, &post, 0.5, &cfg_off);

        let mut cfg_zero = test_splice_cfg();
        cfg_zero.gap_fill_margin_s = 0.0;
        let out = run_gap_fixture(sr, &pre, &post, 0.5, &cfg_zero);
        assert_eq!(out, baseline, "fill_gaps with margin=0 must be a no-op");
    }

    #[test]
    fn fill_gaps_ambient_neighbours_writes_into_gap() {
        if !rubberband_available() {
            eprintln!("skipping: rubberband not in PATH");
            return;
        }
        let sr = 16_000u32;
        let n = sr as usize;
        // Constant low-amplitude alternating signal → broadband Ambient.
        let pre: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 0.02 } else { -0.02 })
            .collect();
        let post = pre.clone();
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, 0.3, &cfg);
        // gap=0.3 < 2*M*(R-1)=0.4 → full coverage path. Gap region (excluding
        // tiny xfade edges) must contain stretched content.
        let rms = rms_window(&out, sr, 5.05, 5.25);
        assert!(
            rms > 1e-3,
            "expected stretched content in gap, got RMS={rms}"
        );
    }

    #[test]
    fn fill_gaps_ratio_cap_leaves_residual_middle() {
        if !rubberband_available() {
            eprintln!("skipping: rubberband not in PATH");
            return;
        }
        let sr = 16_000u32;
        let margin_n = sr as usize; // 1 s margin
                                    // Wide ambient buffer either side.
        let pre: Vec<f32> = (0..margin_n)
            .map(|i| if i % 2 == 0 { 0.02 } else { -0.02 })
            .collect();
        let post = pre.clone();
        // gap = 1.0 s > 2*M*(R-1) = 0.4 s coverage → 0.6 s residual silence.
        let gap_s = 1.0;
        let cfg = test_splice_cfg();
        let out = run_gap_fixture(sr, &pre, &post, gap_s, &cfg);
        // Just inside the gap, near pre's extension end (gap_start + ~0.15 s):
        // stretched content should still be present.
        let rms_pre_ext = rms_window(&out, sr, 5.05, 5.15);
        assert!(
            rms_pre_ext > 1e-3,
            "pre-side extension should have content, got RMS={rms_pre_ext}"
        );
        // Middle of the gap (after the fade-out, before fade-in): residual silence.
        let rms_mid = rms_window(&out, sr, 5.30, 5.70);
        assert!(
            rms_mid < 1e-6,
            "residual middle should be silent, got RMS={rms_mid}"
        );
    }

    #[test]
    fn at_boundary_renders_silence_gap_for_negative_delta() {
        let sr = 16_000u32;
        let donor: Vec<f32> = (0..(20.0 * sr as f32) as usize).map(|_| 0.5).collect();
        let segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 9.5, // 0.5 s gap inserted by AtBoundary { gap_s = 1.0 }
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 10.5,
                master_end_s: 20.0,
                donor_offset_s: -1.0,
            },
        ];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        let out = render_via_stream(&donor, 1, sr, &segs, 20.0, 0.0, 20.0, 0.020, &cfg);
        // Mid-gap at master 10s — must be silent.
        let f = (10.0 * sr as f32) as usize;
        assert_eq!(out[f], 0.0);
        // Bodies should be ~0.5.
        assert!((out[(5.0 * sr as f32) as usize] - 0.5).abs() < 1e-3);
        assert!((out[(15.0 * sr as f32) as usize] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn streaming_render_matches_in_memory_reference_bit_for_bit() {
        // Stereo 16 kHz, 4 s total (64,000 frames > 3 * STREAM_BLOCK_FRAMES) with:
        // - muted lead-in [0, 0.2s) and tail-out [3.8, 4.0s)
        // - HardCut crossfade overlap placed right across STREAM_BLOCK_FRAMES (16384 / 16000 = 1.024 s)
        // - Silence gap [2.5, 2.8s)
        let sr = 16_000u32;
        let channels = 2u16;
        let donor_frames = (5.0 * sr as f64) as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels as usize);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor.push((2.0 * std::f32::consts::PI * 330.0 * t).sin() * 0.4);
            donor.push((2.0 * std::f32::consts::PI * 550.0 * t).cos() * 0.3);
        }

        let boundary_at_block = STREAM_BLOCK_FRAMES as f64 / sr as f64; // exact block edge!
        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: boundary_at_block,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: boundary_at_block,
                master_end_s: 2.65,
                donor_offset_s: 0.25,
            },
            AdjSegment {
                master_start_s: 2.65,
                master_end_s: 4.0,
                donor_offset_s: -0.05,
            },
        ];
        let strategies = vec![
            SpliceStrategy::AtBoundary { gap_s: 0.0 },
            SpliceStrategy::AtBoundary { gap_s: 0.3 },
        ];
        let xfade_s = 0.020;
        apply_segment_geometry(&mut segs, &strategies, xfade_s);

        let pcm = Pcm {
            samples: donor.clone(),
            spec: float_spec(channels, sr),
        };
        let expected = render_reference(&pcm, &segs, 4.0, 0.2, 3.8, xfade_s);

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        let actual = render_via_stream(&donor, channels, sr, &segs, 4.0, 0.2, 3.8, xfade_s, &cfg);

        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual, expected, "streaming render must match reference bit-for-bit");
    }

    #[test]
    fn apply_to_dubs_sequential_uses_local_dub_silence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);
        let frames = 10 * sr as usize;

        // Track 1: silent around donor t=[4.0, 5.5] (mutual silence for off_a=0, off_b=-0.5 at master t=5.0)
        // Track 2: continuous tone everywhere (falls back to AtBoundary)
        let mut dub1 = vec![0.3_f32; frames];
        for f in (4 * sr as usize)..(5 * sr as usize + sr as usize / 2) {
            dub1[f] = 0.0;
        }
        let dub2 = vec![0.4_f32; frames];

        let dub1_path = dir.path().join("donor_dub_1.wav");
        let dub2_path = dir.path().join("donor_dub_2.wav");
        wav::write_interleaved_f32(&dub1_path, &dub1, &spec).unwrap();
        wav::write_interleaved_f32(&dub2_path, &dub2, &spec).unwrap();

        let dubs = vec![
            ExtractedDub {
                donor_index: 1,
                wav: dub1_path,
            },
            ExtractedDub {
                donor_index: 2,
                wav: dub2_path,
            },
        ];
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 5.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 5.0,
                    master_end_s: 10.0,
                    donor_offset_s: -0.5,
                },
            ],
            master_duration_s: 10.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 10.0,
            boundary_guards: Vec::new(),
        };
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.snap_radius_s = 2.0;

        let reporter = NullReporter;
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &reporter).unwrap();
        assert_eq!(synced.len(), 2);
        assert_eq!(synced[0].donor_index, 1);
        assert_eq!(synced[1].donor_index, 2);

        let out1 = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        let out2 = wav::read_interleaved_f32(&synced[1].wav).unwrap();
        assert_eq!(out1.frames(), 10 * sr as usize);
        assert_eq!(out2.frames(), 10 * sr as usize);
        // Both tracks have a 0.5 s gap centred at 5.0 s (master 5.0 s must be zero).
        assert_eq!(out1.samples[5 * sr as usize], 0.0);
        assert_eq!(out2.samples[5 * sr as usize], 0.0);
    }

    #[test]
    fn keep_tail_copies_last_segment_offset_and_preserves_lead_in_silence() {
        // Stereo 16 kHz, 4.0 s total (64,000 frames > 3 * STREAM_BLOCK_FRAMES)
        // Lead-in: [0.0..0.2s), Tail-out: [2.5..4.0s)
        // Last valid segment uses donor_offset_s = +0.5 s.
        let sr = 16_000u32;
        let channels = 2usize;
        let donor_frames = 5 * sr as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            donor.push((2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.4 + 0.1);
            donor.push((2.0 * std::f32::consts::PI * 330.0 * t).cos() * 0.3 - 0.1);
        }

        let segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 1.5,
                donor_offset_s: 0.1,
            },
            AdjSegment {
                master_start_s: 1.5,
                master_end_s: 4.0,
                donor_offset_s: 0.5,
            },
        ];

        // Default (keep_tail = false): tail-out [2.5..4.0s) is silenced.
        let mut cfg_silence = test_splice_cfg();
        cfg_silence.smooth_gaps = false;
        cfg_silence.keep_tail = false;
        let out_silenced = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            4.0,
            0.2,
            2.5,
            0.010,
            &cfg_silence,
        );
        let tail_start = (2.5 * sr as f64).round() as usize;
        let lead_end = (0.2 * sr as f64).round() as usize;
        assert!(
            out_silenced[tail_start * channels..].iter().all(|&s| s == 0.0),
            "tail-out must be silenced when keep_tail is false"
        );
        assert!(
            out_silenced[..lead_end * channels].iter().all(|&s| s == 0.0),
            "lead-in must be silenced when keep_tail is false"
        );

        // With keep_tail = true: lead-in stays silent, tail-out copies donor at offset +0.5 s.
        let mut cfg_keep = test_splice_cfg();
        cfg_keep.smooth_gaps = false;
        cfg_keep.keep_tail = true;
        let out_kept = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            4.0,
            0.2,
            2.5,
            0.010,
            &cfg_keep,
        );
        assert!(
            out_kept[..lead_end * channels].iter().all(|&s| s == 0.0),
            "lead-in must remain silenced even when keep_tail is true"
        );

        let offset_frames = (0.5 * sr as f64).round() as usize;
        let total_frames = 4 * sr as usize;
        for f in tail_start..total_frames {
            let src_f = f + offset_frames;
            for c in 0..channels {
                assert_eq!(
                    out_kept[f * channels + c],
                    donor[src_f * channels + c],
                    "tail frame {f} ch {c} should match donor frame {src_f}"
                );
            }
        }
    }

    #[test]
    fn keep_tail_silences_only_after_donor_wav_ends() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 16_000u32;
        let spec = float_spec(1, sr);

        // Donor WAV is 4.0 s long with non-zero signal throughout.
        let donor_frames = 4 * sr as usize;
        let donor: Vec<f32> = (0..donor_frames)
            .map(|f| 0.25 + 0.15 * (f as f32 / sr as f32).sin())
            .collect();
        let dub_path = dir.path().join("donor_dub_1.wav");
        wav::write_interleaved_f32(&dub_path, &donor, &spec).unwrap();

        let dubs = vec![ExtractedDub {
            donor_index: 1,
            wav: dub_path,
        }];
        // Master is 5.0 s, valid_end_s = 2.5 s, last segment donor_offset_s = +0.5 s.
        // Master [2.5..3.5s) maps to donor [3.0..4.0s) (available -> kept).
        // Master [3.5..5.0s) maps to donor [4.0..5.5s) (past donor EOF -> silenced).
        let map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 1.5,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 1.5,
                    master_end_s: 5.0,
                    donor_offset_s: 0.5,
                },
            ],
            master_duration_s: 5.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 2.5,
            boundary_guards: Vec::new(),
        };

        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.keep_tail = true;

        let reporter = NullReporter;
        let synced = apply_to_dubs(&dubs, &map, &[], dir.path(), &cfg, &reporter).unwrap();
        let out = wav::read_interleaved_f32(&synced[0].wav).unwrap();
        assert_eq!(out.frames(), 5 * sr as usize);

        let tail_start = (2.5 * sr as f64).round() as usize;
        let eof_master = (3.5 * sr as f64).round() as usize;
        let offset_frames = (0.5 * sr as f64).round() as usize;

        for f in tail_start..eof_master {
            assert_eq!(
                out.samples[f],
                donor[f + offset_frames],
                "expected donor audio before EOF at master frame {f}"
            );
        }
        assert!(
            out.samples[eof_master..].iter().all(|&s| s == 0.0),
            "expected silence after donor WAV ends at master t=3.5s"
        );
    }

    #[test]
    fn keep_tail_extends_last_segment_past_valid_end_if_truncated() {
        // Even if the last AdjSegment ended at valid_end_s (< master_duration_s),
        // keep_tail continues using its donor_offset_s until master_duration_s.
        let sr = 16_000u32;
        let donor_frames = 5 * sr as usize;
        let donor: Vec<f32> = (0..donor_frames)
            .map(|f| 0.3 + 0.1 * ((f as f32) * 0.01).cos())
            .collect();
        let segs = vec![AdjSegment {
            master_start_s: 0.0,
            master_end_s: 2.0,
            donor_offset_s: 0.25,
        }];
        let mut cfg = test_splice_cfg();
        cfg.smooth_gaps = false;
        cfg.keep_tail = true;

        let out = render_via_stream(&donor, 1, sr, &segs, 4.0, 0.0, 2.0, 0.010, &cfg);
        let offset_frames = (0.25 * sr as f64).round() as usize;
        for f in (2 * sr as usize)..(4 * sr as usize) {
            assert_eq!(out[f], donor[f + offset_frames]);
        }
    }

    #[test]
    fn fast_linear_block_splice_matches_reference_bit_exact_with_51_and_keep_tail() {
        // 5.1 (6 ch) 16 kHz, 8.0 s (128,000 frames = ~7.8 STREAM_BLOCK_FRAMES) so
        // full pure-linear blocks, pure-silence blocks (lead-in + InMasterSilence gap
        // + tail-out), HardCut crossfades, and --keep-tail past EOF are all exercised.
        let sr = 16_000u32;
        let channels = 6usize;
        let donor_frames = (7.2 * sr as f64) as usize;
        let mut donor = Vec::with_capacity(donor_frames * channels);
        for f in 0..donor_frames {
            let t = f as f32 / sr as f32;
            for c in 0..channels {
                let freq = 180.0 + 70.0 * c as f32;
                donor.push((2.0 * std::f32::consts::PI * freq * t).sin() * 0.25 + 0.05);
            }
        }

        let mut segs = vec![
            AdjSegment {
                master_start_s: 0.0,
                master_end_s: 3.0,
                donor_offset_s: 0.0,
            },
            AdjSegment {
                master_start_s: 3.0,
                master_end_s: 5.5,
                donor_offset_s: 0.3,
            },
            AdjSegment {
                master_start_s: 5.5,
                master_end_s: 8.0,
                donor_offset_s: -0.9,
            },
        ];
        // Boundary 0: HardCut overlap; Boundary 1: InMasterSilence with 1.2 s gap (> 1 full block!).
        let strategies = vec![
            SpliceStrategy::AtBoundary { gap_s: 0.0 },
            SpliceStrategy::InMasterSilence {
                snap_master_s: 5.5,
                gap_s: 1.2,
            },
        ];
        let xfade_s = 0.015;
        apply_segment_geometry(&mut segs, &strategies, xfade_s);

        let pcm = Pcm {
            samples: donor.clone(),
            spec: float_spec(channels as u16, sr),
        };

        // Mode A: keep_tail = false (lead-in [0, 1.2s) and tail-out [7.0, 8.0s) silenced).
        let expected_silenced = render_reference(&pcm, &segs, 8.0, 1.2, 7.0, xfade_s);
        let mut cfg_silenced = test_splice_cfg();
        cfg_silenced.smooth_gaps = false;
        cfg_silenced.keep_tail = false;
        let actual_silenced = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            8.0,
            1.2,
            7.0,
            xfade_s,
            &cfg_silenced,
        );
        assert_eq!(actual_silenced.len(), expected_silenced.len());
        for (idx, (a, e)) in actual_silenced
            .iter()
            .zip(expected_silenced.iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "keep_tail=false bit mismatch at sample {idx}: {a} vs {e}"
            );
        }

        // Mode B: keep_tail = true (tail [7.0, 8.0s) continues at last segment offset).
        let expected_kept = render_reference(&pcm, &segs, 8.0, 1.2, 8.0, xfade_s);
        let mut cfg_kept = test_splice_cfg();
        cfg_kept.smooth_gaps = false;
        cfg_kept.keep_tail = true;
        let actual_kept = render_via_stream(
            &donor,
            channels as u16,
            sr,
            &segs,
            8.0,
            1.2,
            7.0,
            xfade_s,
            &cfg_kept,
        );
        assert_eq!(actual_kept.len(), expected_kept.len());
        for (idx, (a, e)) in actual_kept.iter().zip(expected_kept.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "keep_tail=true bit mismatch at sample {idx}: {a} vs {e}"
            );
        }
    }

    /// Requirement (c): Anchor safety lock prevents master-silence snap and dub
    /// fallback snap from crossing confirmed flanking anchors OR pulling a
    /// ~15–20s interior cut back to the file-opening silence at `t = 0.0`, even
    /// when `--snap-radius-s` is 30.0.
    #[test]
    fn snap_safety_lock_blocks_crossing_anchors_and_opening_silence() {
        use crate::correlation::BoundaryAnchorGuard;

        // Short 18s recap [0..18s] (offset 0.0s) followed by main episode [18..120s]
        // (offset -1.0s), with confirmed anchors centered at 13.0s and 23.0s.
        let guarded_map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 18.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 18.0,
                    master_end_s: 120.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 120.0,
            anchor_count: 10,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 120.0,
            boundary_guards: vec![BoundaryAnchorGuard {
                prev_anchor_start_s: 8.0,
                prev_anchor_window_s: 10.0, // center = 13.0s -> lo = 13.5s
                next_anchor_start_s: 18.0,
                next_anchor_window_s: 10.0, // center = 23.0s -> hi = 22.5s
            }],
        };

        // 1. Silences outside the anchor lock (at t=0..3s opening, t=9..12s before
        //    prev anchor, and t=25..28s past next anchor) must ALL be rejected
        //    even with snap_radius_s = 30.0!
        let forbidden_master_silences = vec![
            SilenceInterval {
                start_s: 0.0,
                end_s: 3.0,
            },
            SilenceInterval {
                start_s: 9.0,
                end_s: 12.0,
            },
            SilenceInterval {
                start_s: 25.0,
                end_s: 28.0,
            },
        ];
        let master_decisions =
            master_snap_per_boundary(&guarded_map, &forbidden_master_silences, 30.0);
        assert!(
            master_decisions[0].is_none(),
            "master snap must NOT cross confirmed anchors or pull to t=0.0, got {:?}",
            master_decisions[0]
        );

        // Dub mutual silence fallback must enforce the EXACT same anchor lock and
        // fall back cleanly to AtBoundary when only out-of-bounds dub silences exist.
        let forbidden_dub_silences = vec![
            SilenceInterval {
                start_s: 0.0,
                end_s: 3.5,
            },
            SilenceInterval {
                start_s: 7.0,
                end_s: 12.5,
            },
            SilenceInterval {
                start_s: 24.0,
                end_s: 29.0,
            },
        ];
        let segs = build_segments(&guarded_map);
        let strategies = classify_strategies(
            &guarded_map,
            &segs,
            &master_decisions,
            &forbidden_dub_silences,
            30.0,
        );
        assert!(
            matches!(strategies[0], SpliceStrategy::AtBoundary { .. }),
            "dub fallback must NOT cross confirmed anchors or pull to t=0.0, got {:?}",
            strategies[0]
        );

        // 2. When a valid silence DOES exist inside [13.5, 22.5], both master snap
        //    and dub fallback accept it cleanly!
        let valid_master_silences = vec![
            SilenceInterval {
                start_s: 0.0,
                end_s: 3.0,
            },
            SilenceInterval {
                start_s: 17.5,
                end_s: 19.5, // center 18.5s inside [13.5, 22.5]
            },
        ];
        let master_ok = master_snap_per_boundary(&guarded_map, &valid_master_silences, 30.0);
        let snap = master_ok[0].expect("valid silence between anchors should be accepted");
        assert!((snap.snap_master_s - 18.5).abs() < 1e-6);

        let valid_dub_silences = vec![SilenceInterval {
            start_s: 16.5,
            end_s: 20.5, // covers t'+0 and t'-1 for t'=18.0
        }];
        let dub_ok =
            classify_strategies(&guarded_map, &segs, &[None], &valid_dub_silences, 30.0);
        match dub_ok[0] {
            SpliceStrategy::InDubSilence { snap_master_s, .. } => {
                assert!(
                    (13.5..=22.5).contains(&snap_master_s),
                    "dub snap {snap_master_s} escaped anchor guard"
                );
            }
            other => panic!("expected InDubSilence inside guard, got {other:?}"),
        }

        // 3. Even WITHOUT boundary_guards (e.g. legacy/synthetic map), an interior
        //    cut around 16s must NEVER be pulled into the file-opening silence at t=0.0!
        let unguarded_map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 16.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 16.0,
                    master_end_s: 120.0,
                    donor_offset_s: -1.0,
                },
            ],
            master_duration_s: 120.0,
            anchor_count: 2,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 120.0,
            boundary_guards: Vec::new(),
        };
        let opening_only = vec![SilenceInterval {
            start_s: 0.0,
            end_s: 3.0, // center 1.5s, distance 14.5s <= 30.0s radius!
        }];
        let unguarded_master = master_snap_per_boundary(&unguarded_map, &opening_only, 30.0);
        assert!(
            unguarded_master[0].is_none(),
            "interior cut at 16s must NEVER snap to file-opening silence [0..3s], got {:?}",
            unguarded_master[0]
        );
        let unguarded_segs = build_segments(&unguarded_map);
        let unguarded_dub = classify_strategies(
            &unguarded_map,
            &unguarded_segs,
            &unguarded_master,
            &opening_only,
            30.0,
        );
        assert!(
            matches!(unguarded_dub[0], SpliceStrategy::AtBoundary { .. }),
            "dub fallback must NEVER snap an interior cut to file-opening silence [0..3s], got {:?}",
            unguarded_dub[0]
        );
    }
}
