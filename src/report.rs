//! Run summary + detailed offset-map report.
//!
//! [`RunSummary`] is the high-level digest that always gets emitted at the end of
//! every pipeline run (CLI: prints to stderr; GUI: rendered as a final card; both
//! via [`crate::progress::PipelineEvent::RunSummary`]).
//!
//! [`OffsetMapReport`] is the detailed structure written to disk when the user
//! passes `--report <path>`. Format is dispatched on the path's extension:
//! - `.html`/`.htm` → styled HTML with summary block + per-segment table
//! - `.csv`         → header comment block + per-segment CSV rows
//! - `.json`        → pretty JSON dump of the whole [`OffsetMapReport`]
//! - other          → defaults to CSV
//!
//! The report is intentionally derivable from [`OffsetMap`] + master silences +
//! the cli config, with no per-dub coupling — the same report describes every dub
//! synced from a given master/donor pair.

use crate::audio::vad::SilenceInterval;
use crate::correlation::{OffsetMap, RejectedBreakdown, RejectedReason};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Maximum number of rejected windows displayed inline in terminal diagnostics
/// before collapsing the remainder into `+N more`.
pub const MAX_DISPLAYED_REJECTED: usize = 8;

/// One rejected correlation window serialized into `--report` JSON and
/// formatted into `[6-7/7]` / `─── run summary ───` diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectedWindowRow {
    pub master_s: f32,
    pub timecode: String,
    pub reason: RejectedReason,
    #[serde(default)]
    pub measured_offset_s: Option<f32>,
}

/// One candidate segment jump suppressed by `--max-segment-jump-s`, serialized
/// into `--report` JSON and formatted into console warnings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuppressedJumpRow {
    pub master_time_s: f32,
    pub timecode: String,
    pub delta_s: f32,
    pub max_segment_jump_s: f32,
    pub suggested_max_segment_jump_s: u32,
    #[serde(default)]
    pub window_count: usize,
    #[serde(default)]
    pub source: String,
}

/// One rescued reordered (non-monotonic donor order) scene serialized into
/// `--report` JSON and summarized in `[6-7/7]` / `─── run summary ───`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReorderedSceneRow {
    pub segment_index: usize,
    pub master_start_s: f32,
    pub master_end_s: f32,
    pub donor_start_s: f32,
    pub donor_end_s: f32,
    pub offset_s: f32,
    pub master_range: String,
    pub donor_range: String,
}

/// Build report rows for any rescued reordered scenes recorded on `map`.
pub fn build_reordered_scene_rows(map: &OffsetMap) -> Vec<ReorderedSceneRow> {
    map.reordered_scenes()
        .iter()
        .map(|s| ReorderedSceneRow {
            segment_index: s.segment_index,
            master_start_s: s.master_start_s,
            master_end_s: s.master_end_s,
            donor_start_s: s.donor_start_s,
            donor_end_s: s.donor_end_s,
            offset_s: s.offset_s,
            master_range: format!(
                "{}..{}",
                format_master_timecode(f64::from(s.master_start_s)),
                format_master_timecode(f64::from(s.master_end_s))
            ),
            donor_range: format!(
                "{}..{}",
                format_master_timecode(f64::from(s.donor_start_s)),
                format_master_timecode(f64::from(s.donor_end_s))
            ),
        })
        .collect()
}

/// Format a master-timeline timestamp as `MM:SS` for `< 3600s` (e.g. `14:22`)
/// or `HH:MM:SS` for `>= 3600s` (e.g. `01:08:15`).
pub fn format_master_timecode(seconds: f64) -> String {
    let total_s = seconds.max(0.0).round() as u64;
    let s = total_s % 60;
    if total_s >= 3600 {
        let h = total_s / 3600;
        let m = (total_s % 3600) / 60;
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        let m = total_s / 60;
        format!("{m:02}:{s:02}")
    }
}

/// Compute a practical suggested `--max-segment-jump-s` flag value from the
/// largest suppressed jump magnitude (`ceil(|max_delta_s| + 5.0)`).
pub fn suggested_max_segment_jump_s(max_abs_delta_s: f32) -> u32 {
    (f64::from(max_abs_delta_s.abs()) + 5.0).ceil().max(1.0) as u32
}

/// Convert lightweight [`OffsetMap`] rejected-window diagnostics into
/// report-ready rows with formatted timecodes.
pub fn build_rejected_window_rows(map: &OffsetMap) -> Vec<RejectedWindowRow> {
    map.diagnostics
        .rejected_windows
        .iter()
        .map(|w| RejectedWindowRow {
            master_s: w.master_s,
            timecode: format_master_timecode(f64::from(w.master_s)),
            reason: w.reason,
            measured_offset_s: w.measured_offset_s,
        })
        .collect()
}

/// Convert lightweight [`OffsetMap`] suppressed-jump diagnostics into
/// report-ready rows with formatted timecodes and suggested jump limits.
pub fn build_suppressed_jump_rows(map: &OffsetMap) -> Vec<SuppressedJumpRow> {
    map.diagnostics
        .suppressed_jumps
        .iter()
        .map(|ev| SuppressedJumpRow {
            master_time_s: ev.master_time_s,
            timecode: format_master_timecode(f64::from(ev.master_time_s)),
            delta_s: ev.delta_s,
            max_segment_jump_s: ev.max_segment_jump_s,
            suggested_max_segment_jump_s: suggested_max_segment_jump_s(ev.delta_s),
            window_count: ev.window_count,
            source: ev.source.as_str().to_string(),
        })
        .collect()
}

fn sort_rejected_for_display(windows: &[RejectedWindowRow]) -> Vec<&RejectedWindowRow> {
    let mut refs: Vec<&RejectedWindowRow> = windows.iter().collect();
    refs.sort_by(|a, b| {
        a.reason
            .display_priority()
            .cmp(&b.reason.display_priority())
            .then_with(|| a.master_s.total_cmp(&b.master_s))
    });
    refs
}

/// Format prioritized rejected windows for the `Rejected at:` summary line
/// (`outlier` and `low-conf` first, `silent` last, capped at 8 items with `+N more`).
pub fn format_rejected_summary_list(windows: &[RejectedWindowRow]) -> String {
    let sorted = sort_rejected_for_display(windows);
    let mut parts: Vec<String> = sorted
        .iter()
        .take(MAX_DISPLAYED_REJECTED)
        .map(|w| match (w.reason, w.measured_offset_s) {
            (RejectedReason::Outlier, Some(off)) => {
                format!("{} (outlier {:+.1}s)", w.timecode, off)
            }
            (reason, _) => format!("{} ({})", w.timecode, reason.as_str()),
        })
        .collect();
    if sorted.len() > MAX_DISPLAYED_REJECTED {
        parts.push(format!("+{} more", sorted.len() - MAX_DISPLAYED_REJECTED));
    }
    parts.join(", ")
}

/// Format prioritized rejected windows for the `[6-7/7]` header bracket list
/// (`outlier` and `low-conf` first, `silent` last, capped at 8 items with `+N more`).
pub fn format_rejected_header_list(windows: &[RejectedWindowRow]) -> String {
    let sorted = sort_rejected_for_display(windows);
    let mut parts: Vec<String> = sorted
        .iter()
        .take(MAX_DISPLAYED_REJECTED)
        .map(|w| match (w.reason, w.measured_offset_s) {
            (RejectedReason::Outlier, Some(off)) => {
                format!("{} outlier {:+.1}s", w.timecode, off)
            }
            (reason, _) => format!("{} {}", w.timecode, reason.as_str()),
        })
        .collect();
    if sorted.len() > MAX_DISPLAYED_REJECTED {
        parts.push(format!("+{} more", sorted.len() - MAX_DISPLAYED_REJECTED));
    }
    parts.join(", ")
}

/// Format the `! Jump limit:` alert line emitted at the opening of `[6-7/7]`
/// when one or more candidate jumps were suppressed by `--max-segment-jump-s`.
pub fn format_suppressed_jumps_alert(jumps: &[SuppressedJumpRow]) -> Option<String> {
    let max_ev = jumps
        .iter()
        .max_by(|a, b| a.delta_s.abs().total_cmp(&b.delta_s.abs()))?;
    let noun = if jumps.len() == 1 { "jump" } else { "jumps" };
    let suggested = suggested_max_segment_jump_s(max_ev.delta_s);
    Some(format!(
        "! Jump limit: {} {} suppressed (max {:+.3}s at {} > --max-segment-jump-s {:.1} — consider --max-segment-jump-s {})",
        jumps.len(),
        noun,
        max_ev.delta_s,
        max_ev.timecode,
        max_ev.max_segment_jump_s,
        suggested
    ))
}

/// Format the `Suppressed jumps:` line emitted in `─── run summary ───`
/// ONLY when one or more real coherent jumps were suppressed (`None` when `0`).
pub fn format_suppressed_jumps_summary_line(jumps: &[SuppressedJumpRow]) -> Option<String> {
    let max_ev = jumps
        .iter()
        .max_by(|a, b| a.delta_s.abs().total_cmp(&b.delta_s.abs()))?;
    let suggested = suggested_max_segment_jump_s(max_ev.delta_s);
    Some(format!(
        "Suppressed jumps: {} (max {:+.3}s at {} > --max-segment-jump-s {:.1} — try --max-segment-jump-s {})",
        jumps.len(),
        max_ev.delta_s,
        max_ev.timecode,
        max_ev.max_segment_jump_s,
        suggested
    ))
}

/// Build the 0..2 concise diagnostic lines emitted once at the opening of
/// `[6-7/7]` (or `[6/7]`), right after the phase header and before `0%..100%`.
pub fn format_splice_header_diagnostics(map: &OffsetMap) -> Vec<String> {
    let mut lines = Vec::new();
    let total = map.anchor_count + map.rejected_count;
    let bd = map.diagnostics.rejected_breakdown;
    if map.rejected_count > 0 {
        let rows = build_rejected_window_rows(map);
        let list = format_rejected_header_list(&rows);
        if list.is_empty() {
            lines.push(format!(
                "Anchors check: {}/{} kept — {} rejected ({} silent, {} low-conf, {} outlier)",
                map.anchor_count, total, map.rejected_count, bd.silent, bd.low_conf, bd.outlier
            ));
        } else {
            lines.push(format!(
                "Anchors check: {}/{} kept — {} rejected ({} silent, {} low-conf, {} outlier) [{}]",
                map.anchor_count,
                total,
                map.rejected_count,
                bd.silent,
                bd.low_conf,
                bd.outlier,
                list
            ));
        }
    }
    let jumps = build_suppressed_jump_rows(map);
    if let Some(alert) = format_suppressed_jumps_alert(&jumps) {
        lines.push(alert);
    }
    let reordered = build_reordered_scene_rows(map);
    if !reordered.is_empty() {
        lines.push(format!("Reordered segments: {}", reordered.len()));
        for r in &reordered {
            lines.push(format!(
                "Reordered scene rescued: master {} <- donor {} (offset {:+.2}s)",
                r.master_range, r.donor_range, r.offset_s
            ));
        }
    }
    lines
}

/// One unmapped master footage region filled from the original master audio track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MasterFilledInterval {
    /// Region kind: `"recap"` (opening), `"extra"` (mid-episode extended scene),
    /// `"ambience"` (Master ambience bridge replacing digital zeros in `--fill-extended-scenes`),
    /// or `"tail"` (post-donor-EOF tail).
    pub kind: String,
    pub start_s: f64,
    pub end_s: f64,
    pub duration_s: f64,
    /// Speech-gated RMS level-matching gain (dB) applied to this Master audio fill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain_db: Option<f32>,
    /// Effective equal-power entry crossfade (`Dub -> Master`) in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_xfade_ms: Option<f32>,
    /// Effective equal-power exit crossfade (`Master -> Dub`) in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_xfade_ms: Option<f32>,
}

/// Format a master-timeline timestamp as `MM:SS.d` for `< 3600s` (e.g. `27:10.9`)
/// or `HH:MM:SS.d` for `>= 3600s` (e.g. `01:08:15.4`).
pub fn format_timestamp_tenths(seconds: f64) -> String {
    let total_tenths = (seconds.max(0.0) * 10.0).round() as u64;
    let tenths = total_tenths % 10;
    let total_s = total_tenths / 10;
    let s = total_s % 60;
    if total_s >= 3600 {
        let h = total_s / 3600;
        let m = (total_s % 3600) / 60;
        format!("{h:02}:{m:02}:{s:02}.{tenths}")
    } else {
        let m = total_s / 60;
        format!("{m:02}:{s:02}.{tenths}")
    }
}

/// Format a timestamp in seconds as `mm:ss.mmm` (or `hh:mm:ss.mmm` when >= 60 min).
pub fn format_timestamp_ms(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    if total_m >= 60 {
        let h = total_m / 60;
        let m = total_m % 60;
        format!("{h:02}:{m:02}:{s:02}.{ms:03}")
    } else {
        format!("{total_m:02}:{s:02}.{ms:03}")
    }
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Per-phase wall-clock breakdown (seconds) recorded in `RunSummary` and
/// `--report` JSON for end-to-end performance profiling.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseTimings {
    pub preflight_s: f64,
    pub extract_anchors_s: f64,
    pub extract_dubs_s: f64,
    pub fps_normalize_s: f64,
    pub correlate_sliding_s: f64,
    pub correlate_refine_s: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub correlate_keep_pitch_retry_s: f64,
    pub correlate_total_s: f64,
    pub splice_and_remux_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub master_duration_s: f32,
    pub master_fps: f64,
    pub donor_fps: Option<f64>,
    pub fps_stretch_ratio: Option<f64>,
    pub pal_pitch_applied: bool,
    /// User explicitly disabled the auto fps-normalize via
    /// `--disable-fps-normalize` / GUI "Disabled" mode. When true the donor was
    /// not probed for fps and no stretch was applied, regardless of any actual
    /// fps mismatch.
    #[serde(default)]
    pub auto_fps_disabled: bool,
    /// User-supplied fps ratio override via `--force-fps-ratio` / GUI "Manual
    /// ratio" mode. Some(r) means the ratio came from the user, not a probe.
    /// `1.0` is functionally equivalent to `auto_fps_disabled = true` but still
    /// recorded here for traceability.
    #[serde(default)]
    pub forced_fps_ratio: Option<f64>,
    /// User-supplied donor frame rate override via `--donor-fps`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forced_donor_fps: Option<f64>,
    /// True when the FPS stretch ratio was inferred purely from audio (envelope
    /// auto-detection for video-less inputs, or post-correlation linear drift).
    #[serde(default, skip_serializing_if = "is_false")]
    pub audio_fps_detected: bool,
    /// Initial FPS ratio (from container metadata or `[4/7]`) before `[5/7]`
    /// automatic residual drift / wrong-FPS-header refinement updated it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_fps_ratio: Option<f64>,
    /// Measured residual linear drift slope `d(offset)/d(master_time)` (s/s)
    /// when `[5/7]` automatic drift refinement applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_residual_slope: Option<f64>,
    /// Matched rational FPS snap label (e.g. `"25000/24024 (24.975/24)"` or `"1:1"`)
    /// when `[5/7]` refinement snapped to a standard cinema/broadcast ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_snap_label: Option<String>,
    /// Source of `[5/7]` automatic FPS refinement (`"residual_linear_drift"` or
    /// `"audio_fps_fallback"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_correction_source: Option<String>,
    pub anchor_only_validation: bool,
    pub total_anchors: usize,
    pub kept_anchors: usize,
    pub rejected_anchors: usize,
    #[serde(default)]
    pub rejected_breakdown: RejectedBreakdown,
    #[serde(default, skip_serializing)]
    pub rejected_windows: Vec<RejectedWindowRow>,
    #[serde(default, skip_serializing)]
    pub suppressed_jumps: Vec<SuppressedJumpRow>,
    pub segments: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub reordered_segments: usize,
    pub low_confidence_pct: f32,
    pub max_jump_s: Option<f32>,
    pub max_jump_at_master_s: Option<f32>,
    pub master_snap_count: usize,
    pub fallback_required_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_boundaries_master_s: Vec<f32>,
    pub total_silence_inserted_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master_recap_filled_s: Option<f64>,
    #[serde(default, skip_serializing)]
    pub master_filled_intervals: Vec<MasterFilledInterval>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master_anchor_track: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_anchor_track: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_dub_tracks: Option<Vec<u32>>,
    /// Compensated inter-track offset `t_dub - t_anchor` (milliseconds, in the
    /// `OffsetMap` time domain) detected between the first dub track and the
    /// donor anchor track inside the donor container, when `|offset| >= 20 ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dub_to_anchor_offset_ms: Option<f64>,
    /// Linear inter-track clock drift (`ppm`) between donor dub and donor anchor
    /// when a statistically significant slope (`>= 10 ms` span) was compensated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dub_to_anchor_drift_ppm: Option<f64>,
    /// Estimated useful upper frequency (Hz) of the master anchor PCM (when
    /// inspected at `>= 12 kHz`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master_bw_hz: Option<f32>,
    /// Estimated useful upper frequency (Hz) of the donor anchor PCM (when
    /// inspected at `>= 12 kHz`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_bw_hz: Option<f32>,
    /// True when low-bandwidth / brickwall audio triggered automatic 2× anchor
    /// decimation (`16 kHz -> 8 kHz`) before correlation.
    #[serde(default)]
    pub auto_band_limit_applied: bool,
    /// Effective anchor sample rate (Hz) used during correlation (e.g. `8000`
    /// when auto band-limit triggered, or `16000` for full-band tracks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_anchor_rate: Option<u32>,
    pub output_file: PathBuf,
    pub elapsed_s: f64,
    /// Per-phase wall-clock breakdown (seconds) for performance diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_timings_s: Option<PhaseTimings>,
}

impl RunSummary {
    /// One-line strings suitable for the chat-panel summary card and the CLI's
    /// end-of-run banner. The first line is always the elapsed wall-clock time so
    /// the eye can find it instantly when scanning a log.
    pub fn human_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.push(format!(
            "Total runtime: {} ({:.1}s of master)",
            format_duration(self.elapsed_s),
            self.master_duration_s
        ));
        // Mode prevails over probe results: a forced/disabled run says so up
        // front, the auto path falls back to the (donor_fps, stretch_ratio) tuple.
        if self.auto_fps_disabled {
            out.push(format!(
                "FPS: auto-normalize disabled by user (master {:.3})",
                self.master_fps
            ));
        } else if let Some(r) = self.forced_fps_ratio {
            if self.fps_stretch_ratio.is_some() {
                let pitch_note = if self.pal_pitch_applied {
                    " + PAL pitch correction"
                } else {
                    ""
                };
                out.push(format!(
                    "FPS: forced ratio {r:.4} (stretch applied{pitch_note})",
                ));
            } else {
                out.push(format!(
                    "FPS: forced ratio {r:.6} (no stretch — within 0.005% of identity)",
                ));
            }
        } else if let Some(d) = self.forced_donor_fps {
            if let Some(r) = self.fps_stretch_ratio {
                let pitch_note = if self.pal_pitch_applied {
                    " + PAL pitch correction"
                } else {
                    ""
                };
                out.push(format!(
                    "FPS: master {:.3} vs donor {:.3} (forced --donor-fps) → stretched ratio {:.6}{pitch_note}",
                    self.master_fps, d, r,
                ));
            } else {
                out.push(format!(
                    "FPS: master {:.3} = donor {:.3} (forced --donor-fps, no stretch)",
                    self.master_fps, d,
                ));
            }
        } else if self.audio_fps_detected {
            let pitch_note = if self.pal_pitch_applied {
                " + PAL pitch correction"
            } else {
                ""
            };
            let refine_note = match (
                self.initial_fps_ratio,
                self.drift_snap_label.as_deref(),
                self.drift_correction_source.as_deref(),
            ) {
                (Some(init), Some(snap), _) => {
                    format!(" [refined from {init:.6}, snap {snap}]")
                }
                (Some(init), None, Some(_)) => {
                    format!(" [refined from {init:.6}, continuous]")
                }
                _ => String::new(),
            };
            match (self.donor_fps, self.fps_stretch_ratio) {
                (Some(d), Some(r)) => out.push(format!(
                    "FPS: master {:.3} vs donor {:.3} (audio-detected) → stretched ratio {:.6}{pitch_note}{refine_note}",
                    self.master_fps, d, r
                )),
                (None, Some(r)) => out.push(format!(
                    "FPS: audio-detected ratio {:.6} (master/donor without video stream){pitch_note}{refine_note}",
                    r
                )),
                (Some(d), None) => out.push(format!(
                    "FPS: master {:.3} = donor {:.3} (audio-detected, no stretch){refine_note}",
                    self.master_fps, d
                )),
                (None, None) => out.push(format!(
                    "FPS: master {:.3} (audio-detected, no stretch){refine_note}",
                    self.master_fps
                )),
            }
        } else {
            match (self.donor_fps, self.fps_stretch_ratio) {
                (Some(d), Some(r)) => out.push(format!(
                    "FPS: master {:.3} vs donor {:.3} → stretched ratio {:.6}{}",
                    self.master_fps,
                    d,
                    r,
                    if self.pal_pitch_applied {
                        " + PAL pitch correction"
                    } else {
                        ""
                    }
                )),
                (Some(d), None) => out.push(format!(
                    "FPS: master {:.3} = donor {:.3} (no stretch)",
                    self.master_fps, d
                )),
                (None, Some(r)) => out.push(format!(
                    "FPS: master {:.3} (donor has no video stream) → stretched ratio {:.6}",
                    self.master_fps, r
                )),
                (None, None) => out.push(format!(
                    "FPS: master {:.3} (donor has no video stream)",
                    self.master_fps
                )),
            }
        }
        if self.auto_band_limit_applied {
            let rate = self.effective_anchor_rate.unwrap_or(8_000);
            let m_bw = self
                .master_bw_hz
                .map(|v| format!("{v:.0} Hz"))
                .unwrap_or_else(|| "n/a".to_string());
            let d_bw = self
                .donor_bw_hz
                .map(|v| format!("{v:.0} Hz"))
                .unwrap_or_else(|| "n/a".to_string());
            out.push(format!(
                "Anchor rate: {rate} Hz (auto band-limit: master {m_bw}, donor {d_bw})"
            ));
        }
        let kept_pct = if self.total_anchors > 0 {
            100.0 * self.kept_anchors as f32 / self.total_anchors as f32
        } else {
            0.0
        };
        out.push(format!(
            "Anchors: {}/{} kept ({:.1}%), {} rejected ({} silent, {} low-conf, {} outlier)",
            self.kept_anchors,
            self.total_anchors,
            kept_pct,
            self.rejected_anchors,
            self.rejected_breakdown.silent,
            self.rejected_breakdown.low_conf,
            self.rejected_breakdown.outlier,
        ));
        if let Some(sup_line) = format_suppressed_jumps_summary_line(&self.suppressed_jumps) {
            out.push(sup_line);
        }
        out.push(format!("Segments: {}", self.segments));
        if self.reordered_segments > 0 {
            out.push(format!("Reordered segments: {}", self.reordered_segments));
        }
        if let (Some(mag), Some(at)) = (self.max_jump_s, self.max_jump_at_master_s) {
            out.push(format!("Largest jump: {:+.3}s at master t={:.2}s", mag, at));
        }
        if self.fallback_required_count > 0 && !self.fallback_boundaries_master_s.is_empty() {
            let stamps: Vec<String> = self
                .fallback_boundaries_master_s
                .iter()
                .map(|&t| format_timestamp_tenths(f64::from(t)))
                .collect();
            out.push(format!(
                "Splices: {} into master silence, {} need per-dub fallback [{}]",
                self.master_snap_count,
                self.fallback_required_count,
                stamps.join(", ")
            ));
        } else {
            out.push(format!(
                "Splices: {} into master silence, {} need per-dub fallback",
                self.master_snap_count, self.fallback_required_count
            ));
        }
        if self.total_silence_inserted_s > 0.001 {
            out.push(format!(
                "Total silence inserted: {:.3}s",
                self.total_silence_inserted_s
            ));
        }
        if let Some(off_ms) = self.dub_to_anchor_offset_ms {
            if let Some(ppm) = self.dub_to_anchor_drift_ppm.filter(|p| p.abs() >= 0.5) {
                out.push(format!(
                    "Dub-to-anchor offset: {:+.1} ms ({:+.1} ppm drift compensated)",
                    off_ms, ppm
                ));
            } else {
                out.push(format!(
                    "Dub-to-anchor offset: {:+.1} ms (compensated)",
                    off_ms
                ));
            }
        }
        if !self.master_filled_intervals.is_empty() {
            let total_from_intervals: f64 = self
                .master_filled_intervals
                .iter()
                .map(|iv| iv.duration_s)
                .sum();
            let total_filled = self
                .master_recap_filled_s
                .filter(|&v| v > 0.0)
                .unwrap_or(total_from_intervals);
            let spans: Vec<String> = self
                .master_filled_intervals
                .iter()
                .map(|iv| {
                    format!(
                        "{} {}..{}",
                        iv.kind,
                        format_timestamp_ms(iv.start_s),
                        format_timestamp_ms(iv.end_s)
                    )
                })
                .collect();
            out.push(format!(
                "Master audio filled: {:.3}s [{}]",
                total_filled,
                spans.join(", ")
            ));
        } else if let Some(filled_s) = self.master_recap_filled_s.filter(|&v| v > 0.0) {
            out.push(format!("Master audio filled: {:.3}s", filled_s));
        } else {
            out.push("Master audio filled: 0.000s".to_string());
        }
        if self.anchor_only_validation {
            out.push("Mode: anchor-only validation (no dubs synced)".to_string());
        }
        out.push(format!("Output: {}", self.output_file.display()));
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentRow {
    pub index: usize,
    pub master_start_s: f32,
    pub master_end_s: f32,
    pub duration_s: f32,
    pub donor_offset_s: f32,
    pub jump_from_prev_s: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryRow {
    pub index: usize,
    pub boundary_master_s: f32,
    pub delta_s: f32,
    pub master_silence_used: bool,
    pub master_silence_at_s: Option<f32>,
    pub master_silence_width_s: Option<f32>,
    pub gap_s: f32,
    /// Exact master timestamp where the per-dub splice was effectively applied
    /// (populated once dub splicing completes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_cut_master_s: Option<f32>,
}

/// One measured M&E inter-track probe point serialized inside
/// [`DubAnchorProbeReport`] in `--report` JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubAnchorProbeRow {
    pub donor_time_s: f64,
    pub lag_ms: f64,
    pub confidence: f32,
    pub peak_to_second: f32,
    pub valid: bool,
    pub inlier: bool,
}

/// Detailed diagnostic block for `Donor Dub <-> Donor Anchor` inter-track
/// offset/drift compensation, serialized into `--report` JSON when present.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DubAnchorProbeReport {
    pub donor_dub_track: u32,
    pub donor_anchor_track: u32,
    pub model: String,
    pub offset_at_zero_ms: f64,
    pub median_offset_ms: f64,
    pub drift_ppm: f64,
    pub inlier_count: usize,
    pub valid_count: usize,
    pub probe_count: usize,
    pub probes: Vec<DubAnchorProbeRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffsetMapReport {
    pub summary: RunSummary,
    pub segments: Vec<SegmentRow>,
    pub boundaries: Vec<BoundaryRow>,
    #[serde(default)]
    pub master_filled_intervals: Vec<MasterFilledInterval>,
    #[serde(default)]
    pub rejected_breakdown: RejectedBreakdown,
    #[serde(default)]
    pub rejected_windows: Vec<RejectedWindowRow>,
    #[serde(default)]
    pub suppressed_jumps: Vec<SuppressedJumpRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reordered_scenes: Vec<ReorderedSceneRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dub_to_anchor_probe: Option<DubAnchorProbeReport>,
}

impl OffsetMapReport {
    /// Build a detailed report from the offset map + master-anchor silences. This
    /// captures the same per-boundary decision the splicer makes for the master
    /// side (master-silence snap or fall back to per-dub silence).
    pub fn build(
        summary: RunSummary,
        map: &OffsetMap,
        master_silences: &[SilenceInterval],
        snap_radius_s: f32,
    ) -> Self {
        let segments = build_segment_rows(map);
        let boundaries = build_boundary_rows(map, master_silences, f64::from(snap_radius_s));
        let master_filled_intervals = summary.master_filled_intervals.clone();
        let rejected_breakdown = if summary.rejected_breakdown.total() > 0 {
            summary.rejected_breakdown
        } else {
            map.diagnostics.rejected_breakdown
        };
        let rejected_windows = if !summary.rejected_windows.is_empty() {
            summary.rejected_windows.clone()
        } else {
            build_rejected_window_rows(map)
        };
        let suppressed_jumps = if !summary.suppressed_jumps.is_empty() {
            summary.suppressed_jumps.clone()
        } else {
            build_suppressed_jump_rows(map)
        };
        let reordered_scenes = build_reordered_scene_rows(map);
        Self {
            summary,
            segments,
            boundaries,
            master_filled_intervals,
            rejected_breakdown,
            rejected_windows,
            suppressed_jumps,
            reordered_scenes,
            dub_to_anchor_probe: None,
        }
    }

    /// Populate each boundary's `effective_cut_master_s` from the actual per-dub
    /// cut timestamps applied during splicing.
    pub fn apply_effective_cuts(&mut self, cuts_master_s: &[f64]) {
        for (row, &cut_s) in self.boundaries.iter_mut().zip(cuts_master_s.iter()) {
            row.effective_cut_master_s = Some(cut_s as f32);
        }
    }

    /// Attach detailed inter-track probe diagnostics for the primary compensated
    /// donor dub track (serialized as optional `dub_to_anchor_probe` in JSON).
    pub fn set_dub_to_anchor_probe(&mut self, probe: DubAnchorProbeReport) {
        self.dub_to_anchor_probe = Some(probe);
    }
}

fn build_segment_rows(map: &OffsetMap) -> Vec<SegmentRow> {
    let mut rows = Vec::with_capacity(map.segments.len());
    let mut prev_offset: Option<f32> = None;
    for (i, seg) in map.segments.iter().enumerate() {
        let jump = prev_offset.map(|p| seg.donor_offset_s - p);
        rows.push(SegmentRow {
            index: i,
            master_start_s: seg.master_start_s,
            master_end_s: seg.master_end_s,
            duration_s: seg.master_end_s - seg.master_start_s,
            donor_offset_s: seg.donor_offset_s,
            jump_from_prev_s: jump,
        });
        prev_offset = Some(seg.donor_offset_s);
    }
    rows
}

fn build_boundary_rows(
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    snap_radius_s: f64,
) -> Vec<BoundaryRow> {
    if map.segments.len() < 2 {
        return Vec::new();
    }
    let mut rows = Vec::with_capacity(map.segments.len() - 1);
    for i in 0..map.segments.len() - 1 {
        let boundary = map.segments[i].master_end_s;
        let delta = map.segments[i + 1].donor_offset_s - map.segments[i].donor_offset_s;
        let snap = crate::sync::applier::best_master_silence_for_boundary(
            map,
            i,
            master_silences,
            snap_radius_s,
        );
        let gap_s = if map.boundary_has_independent_edges(i) {
            map.active_interval_gap_s(i)
        } else if delta < 0.0 {
            delta.abs()
        } else {
            0.0
        };
        rows.push(BoundaryRow {
            index: i,
            boundary_master_s: boundary,
            delta_s: delta,
            master_silence_used: snap.is_some(),
            master_silence_at_s: snap.map(|s| s.0 as f32),
            master_silence_width_s: snap.map(|s| s.1 as f32),
            gap_s,
            effective_cut_master_s: None,
        });
    }
    rows
}

/// Write `report` to `path`. Format dispatched on extension; unknown extensions
/// fall back to CSV.
pub fn write_report(path: &Path, report: &OffsetMapReport) -> std::io::Result<()> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("html" | "htm") => write_html(path, report),
        Some("json") => write_json(path, report),
        _ => write_csv(path, report),
    }
}

fn write_csv(path: &Path, report: &OffsetMapReport) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    // Header comment block — survived by every common CSV consumer (lines starting
    // with `#` are skipped by pandas/awk-with-flag, ignored as data by Excel).
    for line in report.summary.human_lines() {
        writeln!(f, "# {line}")?;
    }
    writeln!(f, "#")?;
    writeln!(
        f,
        "section,index,master_start_s,master_end_s,duration_s,donor_offset_s,jump_from_prev_s,boundary_master_s,delta_s,master_silence_used,master_silence_at_s,master_silence_width_s,gap_s"
    )?;
    for s in &report.segments {
        writeln!(
            f,
            "segment,{},{},{},{},{},{},,,,,,",
            s.index,
            s.master_start_s,
            s.master_end_s,
            s.duration_s,
            s.donor_offset_s,
            s.jump_from_prev_s
                .map(|v| format!("{v}"))
                .unwrap_or_default()
        )?;
    }
    for b in &report.boundaries {
        writeln!(
            f,
            "boundary,{},,,,,,{},{},{},{},{},{}",
            b.index,
            b.boundary_master_s,
            b.delta_s,
            b.master_silence_used,
            b.master_silence_at_s
                .map(|v| format!("{v}"))
                .unwrap_or_default(),
            b.master_silence_width_s
                .map(|v| format!("{v}"))
                .unwrap_or_default(),
            b.gap_s
        )?;
    }
    Ok(())
}

fn write_json(path: &Path, report: &OffsetMapReport) -> std::io::Result<()> {
    let f = std::fs::File::create(path)?;
    serde_json::to_writer_pretty(f, report).map_err(std::io::Error::other)
}

fn write_html(path: &Path, report: &OffsetMapReport) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    let title = format!("dubsync report — {}", report.summary.output_file.display());
    writeln!(
        f,
        "<!doctype html>\n<html lang=\"en\"><head>\n\
         <meta charset=\"utf-8\">\n\
         <title>{}</title>\n\
         <style>\n\
         body {{ font-family: -apple-system, system-ui, sans-serif; margin: 24px; max-width: 980px; }}\n\
         h1 {{ font-size: 1.4em; margin-bottom: 0.2em; }}\n\
         .summary ul {{ list-style: none; padding-left: 0; }}\n\
         .summary li {{ padding: 2px 0; }}\n\
         table {{ border-collapse: collapse; margin-top: 12px; font-size: 0.92em; }}\n\
         th, td {{ border: 1px solid #ddd; padding: 4px 8px; text-align: right; }}\n\
         th {{ background: #f4f4f4; font-weight: 600; }}\n\
         tr:nth-child(even) td {{ background: #fbfbfb; }}\n\
         .yes {{ color: #2a8a4f; font-weight: 600; }}\n\
         .no {{ color: #b04848; font-weight: 600; }}\n\
         .num {{ font-variant-numeric: tabular-nums; }}\n\
         </style>\n\
         </head><body>",
        html_escape(&title)
    )?;

    writeln!(
        f,
        "<h1>dubsync report</h1>\n<section class=\"summary\"><ul>"
    )?;
    for line in report.summary.human_lines() {
        writeln!(f, "<li>{}</li>", html_escape(&line))?;
    }
    writeln!(f, "</ul></section>")?;

    writeln!(
        f,
        "<h2>Segments</h2>\n<table>\n<thead><tr>\
         <th>#</th><th>master_start_s</th><th>master_end_s</th>\
         <th>duration_s</th><th>donor_offset_s</th><th>jump_from_prev_s</th>\
         </tr></thead>\n<tbody>"
    )?;
    for s in &report.segments {
        let jump = s
            .jump_from_prev_s
            .map(|v| format!("{v:+.3}"))
            .unwrap_or_else(|| "—".to_string());
        writeln!(
            f,
            "<tr class=\"num\"><td>{}</td><td>{:.3}</td><td>{:.3}</td><td>{:.3}</td><td>{:+.3}</td><td>{}</td></tr>",
            s.index, s.master_start_s, s.master_end_s, s.duration_s, s.donor_offset_s, jump
        )?;
    }
    writeln!(f, "</tbody></table>")?;

    if !report.boundaries.is_empty() {
        writeln!(
            f,
            "<h2>Boundaries</h2>\n<table>\n<thead><tr>\
             <th>#</th><th>boundary_master_s</th><th>delta_s</th>\
             <th>master_silence_used</th><th>master_silence_at_s</th>\
             <th>master_silence_width_s</th><th>gap_s</th>\
             </tr></thead>\n<tbody>"
        )?;
        for b in &report.boundaries {
            let used = if b.master_silence_used {
                "<span class=\"yes\">yes</span>"
            } else {
                "<span class=\"no\">fallback</span>"
            };
            let at = b
                .master_silence_at_s
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "—".to_string());
            let width = b
                .master_silence_width_s
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "—".to_string());
            writeln!(
                f,
                "<tr class=\"num\"><td>{}</td><td>{:.3}</td><td>{:+.3}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.3}</td></tr>",
                b.index, b.boundary_master_s, b.delta_s, used, at, width, b.gap_s
            )?;
        }
        writeln!(f, "</tbody></table>")?;
    }

    writeln!(f, "</body></html>")?;
    Ok(())
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

fn format_duration(seconds: f64) -> String {
    let total = seconds.max(0.0);
    let m = (total / 60.0) as u64;
    let s = total - (m as f64 * 60.0);
    if m > 0 {
        format!("{m}m{s:.1}s")
    } else {
        format!("{s:.1}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::correlation::Segment;

    fn fake_summary(output: PathBuf) -> RunSummary {
        RunSummary {
            master_duration_s: 1830.5,
            master_fps: 24.0,
            donor_fps: Some(25.0),
            fps_stretch_ratio: Some(25.0 / 24.0),
            pal_pitch_applied: true,
            auto_fps_disabled: false,
            forced_fps_ratio: None,
            forced_donor_fps: None,
            audio_fps_detected: false,
            initial_fps_ratio: None,
            drift_residual_slope: None,
            drift_snap_label: None,
            drift_correction_source: None,
            anchor_only_validation: false,
            total_anchors: 122,
            kept_anchors: 119,
            rejected_anchors: 3,
            rejected_breakdown: RejectedBreakdown {
                silent: 3,
                low_conf: 0,
                outlier: 0,
            },
            rejected_windows: Vec::new(),
            suppressed_jumps: Vec::new(),
            segments: 4,
            reordered_segments: 0,
            low_confidence_pct: 2.5,
            max_jump_s: Some(-1.250),
            max_jump_at_master_s: Some(305.4),
            master_snap_count: 2,
            fallback_required_count: 1,
            fallback_boundaries_master_s: Vec::new(),
            total_silence_inserted_s: 3.250,
            master_recap_filled_s: None,
            master_filled_intervals: Vec::new(),
            master_file: Some("/tmp/master.mkv".to_string()),
            donor_file: Some("/tmp/donor.mkv".to_string()),
            master_anchor_track: Some(1),
            donor_anchor_track: Some(2),
            donor_dub_tracks: Some(vec![1]),
            dub_to_anchor_offset_ms: None,
            dub_to_anchor_drift_ppm: None,
            master_bw_hz: None,
            donor_bw_hz: None,
            auto_band_limit_applied: false,
            effective_anchor_rate: None,
            output_file: output,
            elapsed_s: 312.7,
            phase_timings_s: None,
        }
    }

    fn fake_map() -> OffsetMap {
        OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 0.0,
                    master_end_s: 305.0,
                    donor_offset_s: 0.0,
                },
                Segment {
                    master_start_s: 305.0,
                    master_end_s: 1830.5,
                    donor_offset_s: -1.25,
                },
            ],
            master_duration_s: 1830.5,
            anchor_count: 119,
            rejected_count: 3,
            suppressed_jumps: 0,
            valid_master_start_s: 0.0,
            valid_master_end_s: 1830.5,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        }
    }

    #[test]
    fn html_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.html");
        let report = OffsetMapReport::build(
            fake_summary(PathBuf::from("/tmp/out.mkv")),
            &fake_map(),
            &[],
            30.0,
        );
        write_report(&path, &report).unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("<title>dubsync report"));
        assert!(content.contains("<h1>dubsync report"));
        assert!(content.contains("Segments"));
        assert!(content.contains("305.000"));
    }

    #[test]
    fn csv_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.csv");
        let report = OffsetMapReport::build(
            fake_summary(PathBuf::from("/tmp/out.mkv")),
            &fake_map(),
            &[],
            30.0,
        );
        write_report(&path, &report).unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.starts_with("# Total runtime:"));
        assert!(content.contains("section,index,master_start_s"));
        assert!(content.contains("segment,0,0,305"));
    }

    #[test]
    fn unknown_extension_falls_back_to_csv() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.weird");
        let report = OffsetMapReport::build(
            fake_summary(PathBuf::from("/tmp/out.mkv")),
            &fake_map(),
            &[],
            30.0,
        );
        write_report(&path, &report).unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("section,index,master_start_s"));
    }

    #[test]
    fn json_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.json");
        let mut report = OffsetMapReport::build(
            fake_summary(PathBuf::from("/tmp/out.mkv")),
            &fake_map(),
            &[],
            30.0,
        );
        report.apply_effective_cuts(&[305.42]);
        write_report(&path, &report).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&path).unwrap()).unwrap();
        assert_eq!(parsed["summary"]["segments"], 4);
        assert_eq!(parsed["segments"].as_array().unwrap().len(), 2);
        let eff = parsed["boundaries"][0]["effective_cut_master_s"]
            .as_f64()
            .expect("effective_cut_master_s must serialize when populated");
        assert!((eff - 305.42).abs() < 1e-3);

        // Verify new input metadata fields round-trip cleanly through JSON.
        assert_eq!(parsed["summary"]["master_file"], "/tmp/master.mkv");
        assert_eq!(parsed["summary"]["donor_file"], "/tmp/donor.mkv");
        assert_eq!(parsed["summary"]["master_anchor_track"], 1);
        assert_eq!(parsed["summary"]["donor_anchor_track"], 2);
        assert_eq!(parsed["summary"]["donor_dub_tracks"], serde_json::json!([1]));

        let deserialized: OffsetMapReport =
            serde_json::from_reader(std::fs::File::open(&path).unwrap()).unwrap();
        assert_eq!(
            deserialized.summary.master_file.as_deref(),
            Some("/tmp/master.mkv")
        );
        assert_eq!(
            deserialized.summary.donor_file.as_deref(),
            Some("/tmp/donor.mkv")
        );
        assert_eq!(deserialized.summary.master_anchor_track, Some(1));
        assert_eq!(deserialized.summary.donor_anchor_track, Some(2));
        assert_eq!(deserialized.summary.donor_dub_tracks, Some(vec![1]));
    }

    #[test]
    fn json_omits_none_input_metadata_and_reads_legacy_reports() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy_report.json");
        let mut summary = fake_summary(PathBuf::from("/tmp/out.mkv"));
        summary.master_file = None;
        summary.donor_file = None;
        summary.master_anchor_track = None;
        summary.donor_anchor_track = None;
        summary.donor_dub_tracks = None;

        let report = OffsetMapReport::build(summary, &fake_map(), &[], 30.0);
        write_report(&path, &report).unwrap();

        let raw = std::fs::read_to_string(&path).unwrap();
        for key in [
            "master_recap_filled_s",
            "master_file",
            "donor_file",
            "master_anchor_track",
            "donor_anchor_track",
            "donor_dub_tracks",
        ] {
            assert!(
                !raw.contains(key),
                "None metadata field `{key}` must be omitted from JSON"
            );
        }

        let deserialized: OffsetMapReport = serde_json::from_str(&raw).unwrap();
        assert_eq!(deserialized.summary.master_recap_filled_s, None);
        assert_eq!(deserialized.summary.master_file, None);
        assert_eq!(deserialized.summary.donor_file, None);
        assert_eq!(deserialized.summary.master_anchor_track, None);
        assert_eq!(deserialized.summary.donor_anchor_track, None);
        assert_eq!(deserialized.summary.donor_dub_tracks, None);
        assert_eq!(deserialized.summary.segments, 4);
    }

    #[test]
    fn human_lines_emit_eta_and_anchors() {
        let s = fake_summary(PathBuf::from("/tmp/out.mkv"));
        let lines = s.human_lines();
        assert!(lines.iter().any(|l| l.starts_with("Total runtime:")));
        assert!(lines.iter().any(|l| l.contains("FPS:")));
        assert!(lines.iter().any(|l| l.contains("Anchors:")));
        assert!(lines.iter().any(|l| l.contains("Largest jump:")));
    }

    #[test]
    fn master_recap_filled_json_and_human_lines() {
        let dir = tempfile::tempdir().unwrap();

        // Case 1: Single opening recap filled from Master (211.375s) -> exact formatting + JSON array.
        let mut s_filled = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s_filled.total_silence_inserted_s = 0.0;
        s_filled.master_recap_filled_s = Some(211.375);
        s_filled.master_filled_intervals = vec![MasterFilledInterval {
            kind: "recap".to_string(),
            start_s: 0.0,
            end_s: 211.375,
            duration_s: 211.375,
            gain_db: None,
            left_xfade_ms: None,
            right_xfade_ms: None,
        }];
        let lines_filled = s_filled.human_lines();
        assert!(
            !lines_filled
                .iter()
                .any(|l| l.starts_with("Total silence inserted:")),
            "silence line must be omitted when total_silence_inserted_s == 0.0"
        );
        assert!(
            lines_filled
                .iter()
                .any(|l| l == "Master audio filled: 211.375s [recap 00:00.000..03:31.375]"),
            "expected exact recap summary line, got {lines_filled:?}"
        );
        let path_filled = dir.path().join("filled.json");
        let report_filled = OffsetMapReport::build(s_filled, &fake_map(), &[], 30.0);
        write_report(&path_filled, &report_filled).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&path_filled).unwrap()).unwrap();
        assert_eq!(parsed["summary"]["total_silence_inserted_s"], 0.0);
        assert!(
            (parsed["summary"]["master_recap_filled_s"].as_f64().unwrap() - 211.375).abs() < 1e-6
        );
        let arr = parsed["master_filled_intervals"]
            .as_array()
            .expect("master_filled_intervals must be serialized as JSON array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["kind"], "recap");
        assert_eq!(arr[0]["start_s"], 0.0);
        assert_eq!(arr[0]["end_s"], 211.375);
        assert_eq!(arr[0]["duration_s"], 211.375);

        // Case 2: Combined recap + mid-episode extra + post-EOF tail (>= 60 min hh:mm:ss.mmm).
        let mut s_multi = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s_multi.total_silence_inserted_s = 0.0;
        s_multi.master_recap_filled_s = Some(235.875);
        s_multi.master_filled_intervals = vec![
            MasterFilledInterval {
                kind: "recap".to_string(),
                start_s: 0.0,
                end_s: 211.375,
                duration_s: 211.375,
                gain_db: None,
                left_xfade_ms: None,
                right_xfade_ms: None,
            },
            MasterFilledInterval {
                kind: "extra".to_string(),
                start_s: 24.0 * 60.0 + 10.5,
                end_s: 24.0 * 60.0 + 25.0,
                duration_s: 14.5,
                gain_db: None,
                left_xfade_ms: None,
                right_xfade_ms: None,
            },
            MasterFilledInterval {
                kind: "tail".to_string(),
                start_s: 3600.0 + 125.25,
                end_s: 3600.0 + 135.25,
                duration_s: 10.0,
                gain_db: None,
                left_xfade_ms: None,
                right_xfade_ms: None,
            },
        ];
        let lines_multi = s_multi.human_lines();
        assert!(
            lines_multi.iter().any(|l| {
                l == "Master audio filled: 235.875s [recap 00:00.000..03:31.375, extra 24:10.500..24:25.000, tail 01:02:05.250..01:02:15.250]"
            }),
            "expected multi-interval recap/extra/tail line, got {lines_multi:?}"
        );
        let path_multi = dir.path().join("multi.json");
        let report_multi = OffsetMapReport::build(s_multi, &fake_map(), &[], 30.0);
        write_report(&path_multi, &report_multi).unwrap();
        let parsed_multi: OffsetMapReport =
            serde_json::from_reader(std::fs::File::open(&path_multi).unwrap()).unwrap();
        assert_eq!(parsed_multi.master_filled_intervals.len(), 3);
        assert_eq!(parsed_multi.master_filled_intervals[0].kind, "recap");
        assert_eq!(parsed_multi.master_filled_intervals[1].kind, "extra");
        assert_eq!(parsed_multi.master_filled_intervals[2].kind, "tail");

        // Case 3: No master fill -> always prints `Master audio filled: 0.000s`, empty JSON array.
        let mut s_silent = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s_silent.total_silence_inserted_s = 70.188;
        s_silent.master_recap_filled_s = None;
        s_silent.master_filled_intervals = Vec::new();
        let lines_silent = s_silent.human_lines();
        assert!(
            lines_silent
                .iter()
                .any(|l| l == "Total silence inserted: 70.188s"),
            "expected 'Total silence inserted: 70.188s', got {lines_silent:?}"
        );
        assert!(
            lines_silent
                .iter()
                .any(|l| l == "Master audio filled: 0.000s"),
            "Master audio filled: 0.000s must always be emitted when none filled, got {lines_silent:?}"
        );
        let path_silent = dir.path().join("silent.json");
        let report_silent = OffsetMapReport::build(s_silent, &fake_map(), &[], 30.0);
        write_report(&path_silent, &report_silent).unwrap();
        let raw_silent = std::fs::read_to_string(&path_silent).unwrap();
        assert!(!raw_silent.contains("master_recap_filled_s"));
        let parsed_silent: serde_json::Value = serde_json::from_str(&raw_silent).unwrap();
        assert_eq!(
            parsed_silent["master_filled_intervals"]
                .as_array()
                .unwrap()
                .len(),
            0
        );

        // Case 4: Populated gain_db / xfade fields are omitted from terminal summary
        //         but preserved intact in the `--report` JSON output.
        let mut s_with_gain = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s_with_gain.total_silence_inserted_s = 0.0;
        s_with_gain.master_recap_filled_s = Some(66.569);
        s_with_gain.master_filled_intervals = vec![
            MasterFilledInterval {
                kind: "recap".to_string(),
                start_s: 0.0,
                end_s: 38.169,
                duration_s: 38.169,
                gain_db: Some(-3.4),
                left_xfade_ms: None,
                right_xfade_ms: Some(120.0),
            },
            MasterFilledInterval {
                kind: "extra".to_string(),
                start_s: 754.5,
                end_s: 782.9,
                duration_s: 28.4,
                gain_db: Some(4.2),
                left_xfade_ms: Some(110.0),
                right_xfade_ms: Some(25.0),
            },
        ];
        let lines_with_gain = s_with_gain.human_lines();
        let filled_line = lines_with_gain
            .iter()
            .find(|l| l.starts_with("Master audio filled:"))
            .expect("expected Master audio filled line");
        assert_eq!(
            filled_line,
            "Master audio filled: 66.569s [recap 00:00.000..00:38.169, extra 12:34.500..13:02.900]"
        );
        assert!(
            !filled_line.contains("dB") && !filled_line.contains("xfade"),
            "terminal summary must not print gain/xfade details, got: {filled_line}"
        );
        let path_with_gain = dir.path().join("with_gain.json");
        let report_with_gain = OffsetMapReport::build(s_with_gain, &fake_map(), &[], 30.0);
        write_report(&path_with_gain, &report_with_gain).unwrap();
        let parsed_with_gain: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&path_with_gain).unwrap()).unwrap();
        let ivs = parsed_with_gain["master_filled_intervals"]
            .as_array()
            .expect("master_filled_intervals must be serialized as JSON array");
        assert_eq!(ivs.len(), 2);
        assert!((ivs[0]["gain_db"].as_f64().unwrap() - (-3.4)).abs() < 1e-4);
        assert!(ivs[0].get("left_xfade_ms").is_none());
        assert!((ivs[0]["right_xfade_ms"].as_f64().unwrap() - 120.0).abs() < 1e-4);
        assert!((ivs[1]["gain_db"].as_f64().unwrap() - 4.2).abs() < 1e-4);
        assert!((ivs[1]["left_xfade_ms"].as_f64().unwrap() - 110.0).abs() < 1e-4);
        assert!((ivs[1]["right_xfade_ms"].as_f64().unwrap() - 25.0).abs() < 1e-4);
    }

    #[test]
    fn master_timecode_formats_mm_ss_and_hh_mm_ss() {
        assert_eq!(format_master_timecode(0.0), "00:00");
        assert_eq!(format_master_timecode(375.0), "06:15");
        assert_eq!(format_master_timecode(862.0), "14:22");
        assert_eq!(format_master_timecode(1122.0), "18:42");
        assert_eq!(format_master_timecode(3599.0), "59:59");
        assert_eq!(format_master_timecode(3600.0), "01:00:00");
        assert_eq!(format_master_timecode(4095.0), "01:08:15");
    }

    #[test]
    fn rejected_list_prioritizes_outlier_and_low_conf_and_truncates_at_8() {
        // 11 rejected windows: 9 silent (early timestamps), 1 low-conf, 1 outlier (late timestamp).
        // Even though silent windows occur earlier, outlier and low-conf MUST sort first,
        // and the terminal display must cap at 8 items + "+3 more".
        let mut rows = Vec::new();
        for i in 0..9 {
            let t = (i as f32 + 1.0) * 60.0;
            rows.push(RejectedWindowRow {
                master_s: t,
                timecode: format_master_timecode(f64::from(t)),
                reason: RejectedReason::Silent,
                measured_offset_s: None,
            });
        }
        rows.push(RejectedWindowRow {
            master_s: 1122.0,
            timecode: format_master_timecode(1122.0),
            reason: RejectedReason::Outlier,
            measured_offset_s: Some(22.4),
        });
        rows.push(RejectedWindowRow {
            master_s: 4095.0,
            timecode: format_master_timecode(4095.0),
            reason: RejectedReason::LowConf,
            measured_offset_s: None,
        });

        let summary_list = format_rejected_summary_list(&rows);
        assert_eq!(
            summary_list,
            "18:42 (outlier +22.4s), 01:08:15 (low-conf), 01:00 (silent), 02:00 (silent), 03:00 (silent), 04:00 (silent), 05:00 (silent), 06:00 (silent), +3 more"
        );

        let header_list = format_rejected_header_list(&rows);
        assert_eq!(
            header_list,
            "18:42 outlier +22.4s, 01:08:15 low-conf, 01:00 silent, 02:00 silent, 03:00 silent, 04:00 silent, 05:00 silent, 06:00 silent, +3 more"
        );
    }

    #[test]
    fn summary_header_and_report_json_emit_rejected_and_suppressed_jumps() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s.total_anchors = 207;
        s.kept_anchors = 203;
        s.rejected_anchors = 4;
        s.rejected_breakdown = RejectedBreakdown {
            silent: 4,
            low_conf: 0,
            outlier: 0,
        };
        s.rejected_windows = vec![
            RejectedWindowRow {
                master_s: 375.0,
                timecode: "06:15".to_string(),
                reason: RejectedReason::Silent,
                measured_offset_s: None,
            },
            RejectedWindowRow {
                master_s: 862.0,
                timecode: "14:22".to_string(),
                reason: RejectedReason::Silent,
                measured_offset_s: None,
            },
            RejectedWindowRow {
                master_s: 1750.0,
                timecode: "29:10".to_string(),
                reason: RejectedReason::Silent,
                measured_offset_s: None,
            },
            RejectedWindowRow {
                master_s: 2385.0,
                timecode: "39:45".to_string(),
                reason: RejectedReason::Silent,
                measured_offset_s: None,
            },
        ];
        s.suppressed_jumps = Vec::new();

        let lines_zero = s.human_lines();
        assert!(
            lines_zero
                .iter()
                .any(|l| l == "Anchors: 203/207 kept (98.1%), 4 rejected (4 silent, 0 low-conf, 0 outlier)"),
            "unexpected Anchors line: {lines_zero:?}"
        );
        assert!(
            !lines_zero.iter().any(|l| l.starts_with("Rejected at:")),
            "terminal summary must omit 'Rejected at:' line, got {lines_zero:?}"
        );
        assert!(
            !lines_zero.iter().any(|l| l.starts_with("Suppressed jumps:")),
            "terminal summary must omit 'Suppressed jumps:' when 0, got {lines_zero:?}"
        );

        // Now add a suppressed jump > 15.0s (+22.400s at 18:42 -> suggest 28).
        s.suppressed_jumps = vec![SuppressedJumpRow {
            master_time_s: 1122.0,
            timecode: "18:42".to_string(),
            delta_s: 22.4,
            max_segment_jump_s: 15.0,
            suggested_max_segment_jump_s: suggested_max_segment_jump_s(22.4),
            window_count: 4,
            source: "transition_limit".to_string(),
        }];
        let lines_jump = s.human_lines();
        assert!(
            lines_jump.iter().any(|l| {
                l == "Suppressed jumps: 1 (max +22.400s at 18:42 > --max-segment-jump-s 15.0 — try --max-segment-jump-s 28)"
            }),
            "expected suppressed jumps suggestion line, got {lines_jump:?}"
        );

        let alert = format_suppressed_jumps_alert(&s.suppressed_jumps).unwrap();
        assert_eq!(
            alert,
            "! Jump limit: 1 jump suppressed (max +22.400s at 18:42 > --max-segment-jump-s 15.0 — consider --max-segment-jump-s 28)"
        );

        // JSON report additive fields round-trip cleanly alongside existing fields.
        let path = dir.path().join("diag_report.json");
        let report = OffsetMapReport::build(s, &fake_map(), &[], 30.0);
        write_report(&path, &report).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(&path).unwrap()).unwrap();
        assert_eq!(parsed["rejected_breakdown"]["silent"], 4);
        assert_eq!(parsed["rejected_breakdown"]["low_conf"], 0);
        assert_eq!(parsed["rejected_breakdown"]["outlier"], 0);
        assert_eq!(parsed["rejected_windows"].as_array().unwrap().len(), 4);
        assert_eq!(parsed["rejected_windows"][0]["master_s"], 375.0);
        assert_eq!(parsed["rejected_windows"][0]["timecode"], "06:15");
        assert_eq!(parsed["rejected_windows"][0]["reason"], "silent");
        assert!(parsed["rejected_windows"][0]["measured_offset_s"].is_null());
        assert_eq!(parsed["suppressed_jumps"].as_array().unwrap().len(), 1);
        assert_eq!(parsed["suppressed_jumps"][0]["timecode"], "18:42");
        assert_eq!(
            parsed["suppressed_jumps"][0]["suggested_max_segment_jump_s"],
            28
        );
        // Existing top-level and summary keys stay intact.
        assert_eq!(parsed["summary"]["segments"], 4);
        assert_eq!(parsed["segments"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn report_reordered_independent_edges_boundary_has_zero_gap_s_and_dub_offset_summary() {
        let mut map = OffsetMap {
            segments: vec![
                Segment {
                    master_start_s: 68.085,
                    master_end_s: 127.509,
                    donor_offset_s: 116.299,
                },
                Segment {
                    master_start_s: 127.509,
                    master_end_s: 312.105,
                    donor_offset_s: -127.508,
                },
            ],
            master_duration_s: 312.105,
            anchor_count: 100,
            rejected_count: 0,
            suppressed_jumps: 0,
            valid_master_start_s: 68.085,
            valid_master_end_s: 312.105,
            boundary_guards: Vec::new(),
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        map.set_independent_edge_boundary(0, 127.509, 127.509);

        let mut s = fake_summary(PathBuf::from("/tmp/expanse_out.mkv"));
        s.dub_to_anchor_offset_ms = Some(384.5);
        s.dub_to_anchor_drift_ppm = Some(-16.1);

        let lines = s.human_lines();
        assert!(
            lines
                .iter()
                .any(|l| l == "Dub-to-anchor offset: +384.5 ms (-16.1 ppm drift compensated)"),
            "expected dub-to-anchor offset summary line, got {lines:?}"
        );

        let report = OffsetMapReport::build(s, &map, &[], 30.0);
        assert_eq!(report.boundaries.len(), 1);
        assert!(
            (report.boundaries[0].delta_s - (-243.807)).abs() < 0.01,
            "delta_s should still record the -243.807s donor jump"
        );
        assert_eq!(
            report.boundaries[0].gap_s, 0.0,
            "reordered independent-edges boundary must report gap_s = 0.0, not |delta_s|"
        );
    }

    #[test]
    fn json_dub_to_anchor_probe_omitted_when_none_and_round_trips_when_present() {
        let dir = tempfile::tempdir().unwrap();
        let path_none = dir.path().join("no_probe.json");
        let report_none = OffsetMapReport::build(
            fake_summary(PathBuf::from("/tmp/out.mkv")),
            &fake_map(),
            &[],
            30.0,
        );
        write_report(&path_none, &report_none).unwrap();
        let json_none: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path_none).unwrap()).unwrap();
        assert!(
            json_none.get("dub_to_anchor_probe").is_none(),
            "dub_to_anchor_probe must be omitted when None"
        );

        let path_some = dir.path().join("with_probe.json");
        let mut report_some = OffsetMapReport::build(
            fake_summary(PathBuf::from("/tmp/out.mkv")),
            &fake_map(),
            &[],
            30.0,
        );
        let probe = DubAnchorProbeReport {
            donor_dub_track: 1,
            donor_anchor_track: 2,
            model: "linear".to_string(),
            offset_at_zero_ms: -227.7,
            median_offset_ms: -235.8,
            drift_ppm: -6.32,
            inlier_count: 6,
            valid_count: 6,
            probe_count: 9,
            probes: vec![
                DubAnchorProbeRow {
                    donor_time_s: 238.56,
                    lag_ms: -229.05,
                    confidence: 42.5,
                    peak_to_second: 6.1,
                    valid: true,
                    inlier: true,
                },
                DubAnchorProbeRow {
                    donor_time_s: 499.48,
                    lag_ms: 28.5,
                    confidence: 5.9,
                    peak_to_second: 1.03,
                    valid: false,
                    inlier: false,
                },
            ],
        };
        report_some.set_dub_to_anchor_probe(probe.clone());
        write_report(&path_some, &report_some).unwrap();
        let text = std::fs::read_to_string(&path_some).unwrap();
        let parsed: OffsetMapReport = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed.dub_to_anchor_probe, Some(probe));
    }

    #[test]
    fn human_lines_and_json_highlight_audio_detected_and_forced_donor_fps() {
        let mut s = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s.master_fps = 24.0;
        s.donor_fps = Some(24_000.0 / 1001.0);
        s.fps_stretch_ratio = Some(1000.0 / 1001.0);
        s.audio_fps_detected = true;
        let lines = s.human_lines();
        assert!(
            lines
                .iter()
                .any(|l| l.contains("audio-detected") && l.contains("23.976") && l.contains("0.999001")),
            "expected audio-detected FPS summary line, got {lines:?}"
        );
        let json: serde_json::Value = serde_json::to_value(&s).unwrap();
        assert_eq!(json.get("audio_fps_detected"), Some(&serde_json::json!(true)));

        // Master without video stream: donor_fps is None, stretch_ratio is Some.
        s.donor_fps = None;
        let lines_no_vid = s.human_lines();
        assert!(
            lines_no_vid
                .iter()
                .any(|l| l.contains("audio-detected ratio 0.999001") && l.contains("without video stream")),
            "expected videoless audio-detected FPS line, got {lines_no_vid:?}"
        );

        // Forced --donor-fps
        s.audio_fps_detected = false;
        s.forced_donor_fps = Some(24_000.0 / 1001.0);
        let lines_forced = s.human_lines();
        assert!(
            lines_forced
                .iter()
                .any(|l| l.contains("forced --donor-fps") && l.contains("23.976")),
            "expected forced --donor-fps line, got {lines_forced:?}"
        );
    }

    #[test]
    fn phase_timings_s_round_trips_in_json_and_omits_when_none() {
        let mut s = fake_summary(PathBuf::from("/tmp/out.mkv"));
        let json_none: serde_json::Value = serde_json::to_value(&s).unwrap();
        assert!(
            json_none.get("phase_timings_s").is_none(),
            "phase_timings_s must be omitted when None"
        );

        let pt = PhaseTimings {
            preflight_s: 0.42,
            extract_anchors_s: 12.5,
            extract_dubs_s: 0.05,
            fps_normalize_s: 14.3,
            correlate_sliding_s: 88.2,
            correlate_refine_s: 4.1,
            correlate_keep_pitch_retry_s: 0.0,
            correlate_total_s: 92.4,
            splice_and_remux_s: 110.8,
        };
        s.phase_timings_s = Some(pt.clone());
        let json_some = serde_json::to_string(&s).unwrap();
        assert!(
            !json_some.contains("correlate_keep_pitch_retry_s"),
            "zero keep_pitch_retry_s should be omitted from JSON"
        );
        let parsed: RunSummary = serde_json::from_str(&json_some).unwrap();
        assert_eq!(parsed.phase_timings_s, Some(pt));
    }

    #[test]
    fn anchor_bandwidth_fields_round_trip_and_format_only_when_applied() {
        let mut s = fake_summary(PathBuf::from("/tmp/out.mkv"));
        s.master_bw_hz = Some(7_400.0);
        s.donor_bw_hz = Some(7_400.0);
        s.auto_band_limit_applied = false;
        s.effective_anchor_rate = Some(16_000);
        assert!(
            !s.human_lines().iter().any(|l| l.starts_with("Anchor rate:")),
            "full-band runs must not add Anchor rate clutter to human_lines"
        );
        let j_full: serde_json::Value = serde_json::to_value(&s).unwrap();
        assert_eq!(j_full["master_bw_hz"], serde_json::json!(7400.0));
        assert_eq!(j_full["donor_bw_hz"], serde_json::json!(7400.0));
        assert_eq!(j_full["auto_band_limit_applied"], serde_json::json!(false));
        assert_eq!(j_full["effective_anchor_rate"], serde_json::json!(16000));

        s.donor_bw_hz = Some(6_400.0);
        s.auto_band_limit_applied = true;
        s.effective_anchor_rate = Some(8_000);
        let lines = s.human_lines();
        assert!(
            lines
                .iter()
                .any(|l| l.contains("Anchor rate: 8000 Hz") && l.contains("6400 Hz")),
            "auto band-limit line missing from human_lines: {lines:?}"
        );
        let round: RunSummary =
            serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert!(round.auto_band_limit_applied);
        assert_eq!(round.effective_anchor_rate, Some(8_000));
        assert_eq!(round.donor_bw_hz, Some(6_400.0));
    }
}
