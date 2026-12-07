//! dubsync core pipeline as a library, used by both the CLI binary
//! (`src/bin/dubsync.rs`) and the GUI binary (`src/bin/dubsync_gui.rs`).
//!
//! The single high-level entry point is [`run_pipeline`]: it takes a fully-resolved
//! [`cli::RunConfig`] (built either from `clap` or from GUI form fields) and runs
//! every phase from extraction through remux, returning the final output path.

use anyhow::{anyhow, Context, Result};
use std::path::PathBuf;

pub mod audio;
pub mod binpath;
pub mod cli;
pub mod correlation;
pub mod error;
pub mod ffmpeg;
pub mod ffprobe;
pub mod interactive;
pub mod progress;
pub mod report;
pub mod subtitle;
pub mod sync;
pub mod tempdir;

#[cfg(feature = "gui")]
pub mod gui;

use audio::vad::SilenceInterval;
use cli::RunConfig;
use correlation::OffsetMap;
use ffmpeg::{ExtractedAnchors, ExtractedDonorSub, ExtractedDub};
use progress::{PhaseId, PipelineEvent, ProgressReporter};
use report::{OffsetMapReport, RunSummary};
use sync::SyncedDub;
use tempdir::Workspace;

/// Mono anchor PCM buffers streamed directly from FFmpeg `s16le` pipes
/// (zero temporary anchor WAV files written to disk).
struct AnchorPcm {
    master_samples: Vec<f32>,
    donor_samples: Vec<f32>,
    sample_rate: u32,
}

impl AnchorPcm {
    fn master_duration_s(&self) -> f64 {
        self.master_samples.len() as f64 / f64::from(self.sample_rate.max(1))
    }

    fn donor_duration_s(&self) -> f64 {
        self.donor_samples.len() as f64 / f64::from(self.sample_rate.max(1))
    }
}

/// Initialise `tracing-subscriber` with `RUST_LOG`-compatible filtering.
/// Both binaries call this at startup; idempotent enough that a second call from a
/// test harness simply errors silently.
pub fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt().with_env_filter(filter).with_target(false).try_init();
}

/// Run every dubsync phase end-to-end. Returns the path of the produced MKV on
/// success. The caller is responsible for tracing-subscriber initialisation and for
/// any user-facing "done" output.
///
/// `reporter` receives a `PhaseStarted`/`PhaseFinished` (or `PhaseFailed`) event at
/// every phase boundary plus throttled `PhaseProgress` updates inside the long
/// phases (correlation, fps-stretch, splice, remux). Tracing events still flow
/// through the standard subscriber for free-form line logging.
pub fn run_pipeline(mut cfg: RunConfig, reporter: &dyn ProgressReporter) -> Result<PathBuf> {
    let started = std::time::Instant::now();
    apply_cfg_overrides(&mut cfg);

    // Validate codec × donor channel count before doing any work. Catches
    // "ac3 + 7.1 source" upfront so a config typo fails in <1 s instead of
    // after a 30-minute pipeline run, and captures lightweight ffprobe metadata
    // (`sample_rate`, `channels`) for deferred `[6/7]` direct-pipe streaming.
    let donor_audio_streams =
        validate_codec_against_channels(&cfg).context("output codec validation failed")?;
    // Validate explicit donor subtitle picks (existence + non-image-based).
    validate_donor_subs(&cfg).context("donor subtitle validation failed")?;

    if let Some(n) = cfg.threads {
        // build_global is idempotent across the same process — we ignore the second
        // call's error so the GUI's run-twice scenario doesn't fail.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global();
    }

    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::Workspace,
        title: "Preparing workspace".into(),
        eta_hint: None,
        detail: None,
    });
    let workspace =
        match Workspace::new(cfg.temp_dir.as_deref(), cfg.keep_temp).context("create workspace") {
            Ok(w) => w,
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::Workspace,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        };
    tracing::info!(workspace = %workspace.path().display(), "workspace ready");
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::Workspace,
        summary: Some(format!("temp dir: {}", workspace.path().display())),
    });

    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::ExtractAnchors,
        title: "Extracting anchor tracks".into(),
        eta_hint: None,
        detail: Some(format!(
            "master #{} + donor #{}",
            cfg.master_anchor_track, cfg.donor_anchor_track
        )),
    });
    let mut anchors = match extract_anchors_only(&cfg).context("anchor extraction failed") {
        Ok(a) => a,
        Err(e) => {
            reporter.emit(PipelineEvent::PhaseFailed {
                id: PhaseId::ExtractAnchors,
                error: format!("{e:#}"),
            });
            return Err(e);
        }
    };
    tracing::info!(
        master_samples = anchors.master_samples.len(),
        donor_samples = anchors.donor_samples.len(),
        sample_rate = anchors.sample_rate,
        "anchors extracted via parallel s16le pipes (0 temp PCM written)"
    );
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::ExtractAnchors,
        summary: Some("parallel s16le pipes (0 temp PCM)".into()),
    });

    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::ExtractDubs,
        title: format!("Probing {} dub track(s)", cfg.donor_dub_tracks.len()),
        eta_hint: None,
        detail: Some(format!("{:?}", cfg.donor_dub_tracks)),
    });
    let direct_pipe_tracks =
        resolve_direct_pipe_tracks(&cfg.donor_dub_tracks, &donor_audio_streams);
    let total_dubs = cfg.donor_dub_tracks.len().max(1);
    reporter.emit(PipelineEvent::PhaseProgress {
        id: PhaseId::ExtractDubs,
        fraction: 1.0,
        detail: Some(format!(
            "{}/{total_dubs} tracks (deferred to splice)",
            cfg.donor_dub_tracks.len()
        )),
    });
    tracing::info!(
        dub_count = cfg.donor_dub_tracks.len(),
        direct_pipe_ready = direct_pipe_tracks.is_some(),
        "dub audio extraction deferred to [6/7]"
    );
    // Forced subtitle extraction shares the ExtractDubs card — tiny SRT text
    // files that run in well under a second per track.
    let donor_selected_subs = match extract_donor_selected_subs(&cfg, &workspace)
        .context("donor subtitle extraction failed")
    {
        Ok(s) => s,
        Err(e) => {
            reporter.emit(PipelineEvent::PhaseFailed {
                id: PhaseId::ExtractDubs,
                error: format!("{e:#}"),
            });
            return Err(e);
        }
    };
    let summary = if donor_selected_subs.is_empty() {
        format!("{} track(s) (deferred to splice)", cfg.donor_dub_tracks.len())
    } else {
        format!(
            "{} track(s) (deferred to splice) + {} sub(s)",
            cfg.donor_dub_tracks.len(),
            donor_selected_subs.len()
        )
    };
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::ExtractDubs,
        summary: Some(summary),
    });

    let mut fps_info =
        match fps_normalize_donor(&cfg, &mut anchors, &donor_audio_streams, reporter)
            .context("fps-normalize phase failed")
        {
            Ok(fps) => fps,
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::FpsNormalize,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        };

    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::Correlate,
        title: "Correlating anchors".into(),
        eta_hint: None,
        detail: Some(format!(
            "window {:.0}s, max-drift {:.0}s",
            cfg.correlation_window_s, cfg.max_drift_s
        )),
    });
    let allow_post_drift_detect =
        matches!(cfg.fps_mode, cli::FpsMode::Auto) && fps_info.stretch_ratio.is_none();
    let (offset_map, master_silences, detected_drift, master_anchor_windows) = match build_offset_map(
        &cfg,
        anchors,
        &workspace,
        fps_info.master_fps,
        allow_post_drift_detect,
        reporter,
    )
    .context("correlation phase failed")
    {
        Ok(quad) => quad,
        Err(e) => {
            reporter.emit(PipelineEvent::PhaseFailed {
                id: PhaseId::Correlate,
                error: format!("{e:#}"),
            });
            return Err(e);
        }
    };
    if let Some(est) = detected_drift {
        fps_info.stretch_ratio = Some(est.ratio);
        tracing::info!(
            ratio = format!("{:.6}", est.ratio),
            "post-correlation drift ratio recorded — will be applied on demand in [6/7]"
        );
    }
    log_offset_map(&offset_map, cfg.keep_tail);
    let correlate_summary = match detected_drift {
        Some(est) => format!(
            "{} segment(s), {} anchors kept (auto drift ratio {:.6})",
            offset_map.segments.len(),
            offset_map.anchor_count,
            est.ratio
        ),
        None => format!(
            "{} segment(s), {} anchors kept",
            offset_map.segments.len(),
            offset_map.anchor_count
        ),
    };
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::Correlate,
        summary: Some(correlate_summary),
    });

    let use_direct_pipe = offset_map.segments.len() == 1 && direct_pipe_tracks.is_some();
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::Splice,
        title: "Splicing dubs onto master timeline".into(),
        eta_hint: None,
        detail: Some(if use_direct_pipe {
            format!("{} track(s) (direct pipe)", cfg.donor_dub_tracks.len())
        } else {
            format!("{} track(s)", cfg.donor_dub_tracks.len())
        }),
    });
    let splice_cfg = sync::SpliceConfig {
        silence_db: cfg.silence_db,
        silence_min_ms: cfg.silence_min_ms,
        snap_radius_s: cfg.snap_radius_s,
        crossfade_ms: cfg.crossfade_ms,
        smooth_gaps: cfg.smooth_gaps,
        fill_recap_from_master: cfg.fill_recap_from_master,
        master_recap_source: Some(sync::applier::MasterRecapSource {
            master_file: cfg.master_file.clone(),
            master_anchor_track: cfg.master_anchor_track,
        }),
        gap_fill_margin_s: cfg.gap_fill_margin_s,
        speech_db: cfg.speech_db,
        gap_fill_max_ratio: cfg.gap_fill_max_ratio,
        gap_fill_silence_fade_ms: cfg.gap_fill_silence_fade_ms,
        keep_tail: cfg.keep_tail,
        master_anchor_wav: None,
        master_anchor_windows,
        direct_encode: Some(sync::DirectEncodeConfig {
            codec: cfg.dub_codec,
            bitrate_override_kbps: cfg.dub_bitrate_kbps,
            opus_complexity: cfg.opus_complexity,
            audio_filter: None,
        }),
    };
    let decode_threads = cfg.threads.map(|n| (n as u32).clamp(1, 4)).or(Some(4));
    let (synced, extracted_dubs_for_cleanup) = if let (true, Some(tracks)) =
        (offset_map.segments.len() == 1, direct_pipe_tracks.as_deref())
    {
        match sync::apply_to_dubs_direct_pipe(
            &cfg.donor_file,
            tracks,
            &offset_map,
            workspace.path(),
            &splice_cfg,
            fps_info.stretch_ratio,
            cfg.keep_pitch,
            decode_threads,
            reporter,
        )
        .context("direct-pipe sync application failed")
        {
            Ok(s) => (s, Vec::new()),
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::Splice,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        }
    } else {
        // Fallback for multi-segment episodes (`Segments > 1`, requiring random-access
        // silence scans / `--smooth-gaps` / splice crossfades) or missing probe metadata:
        // extract donor dubs on demand now that anchor PCM buffers have been freed.
        let dubs = match extract_dubs_on_demand(
            &cfg,
            &donor_audio_streams,
            fps_info.stretch_ratio,
            decode_threads,
            &workspace,
            reporter,
        )
        .context("on-demand dub extraction failed")
        {
            Ok(d) => d,
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::Splice,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        };
        match sync::apply_to_dubs(
            &dubs,
            &offset_map,
            &master_silences,
            workspace.path(),
            &splice_cfg,
            reporter,
        )
        .context("sync application failed")
        {
            Ok(s) => (s, dubs),
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::Splice,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        }
    };
    tracing::info!(
        count = synced.len(),
        direct_pipe = use_direct_pipe,
        "dubs synced"
    );
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::Splice,
        summary: Some(if use_direct_pipe {
            format!("{} track(s) (direct pipe, 0 temp PCM)", synced.len())
        } else {
            format!("{} track(s)", synced.len())
        }),
    });

    // Free any heavy intermediate WAVs extracted on demand for multi-segment
    // fallback BEFORE spawning the [7/7] FFmpeg remux so Android kernel page
    // cache is immediately available for the final MKV mux.
    let no_anchor_wavs = ExtractedAnchors {
        master_anchor_wav: PathBuf::new(),
        donor_anchor_wav: PathBuf::new(),
    };
    cleanup_intermediate_wavs_before_remux(
        &no_anchor_wavs,
        &extracted_dubs_for_cleanup,
        &synced,
        cfg.keep_temp,
    );

    let total_duration_s = offset_map.master_duration_s as f64;
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::Remux,
        title: "Remuxing final MKV".into(),
        eta_hint: None,
        detail: Some(format!(
            "master video copy + {} dub(s) {}",
            synced.len(),
            cfg.dub_codec.as_token().to_uppercase()
        )),
    });
    if let Err(e) = remux_final(
        &cfg,
        &synced,
        total_duration_s,
        reporter,
        &donor_selected_subs,
        &offset_map,
        &workspace,
    )
    .context("remux phase failed")
    {
        reporter.emit(PipelineEvent::PhaseFailed {
            id: PhaseId::Remux,
            error: format!("{e:#}"),
        });
        return Err(e);
    }
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::Remux,
        summary: Some(format!("wrote {}", cfg.output_file.display())),
    });

    let master_recap_filled_s = synced
        .first()
        .map(|d| d.master_recap_filled_s)
        .unwrap_or(0.0);
    let summary = build_run_summary(
        &cfg,
        &fps_info,
        &offset_map,
        &master_silences,
        master_recap_filled_s,
        started,
    );

    // Optional detailed report file.
    if let Some(report_path) = cfg.report_path.as_ref() {
        let mut report = OffsetMapReport::build(
            summary.clone(),
            &offset_map,
            &master_silences,
            cfg.snap_radius_s,
        );
        if let Some(first_dub) = synced.first() {
            report.apply_effective_cuts(&first_dub.effective_cuts_master_s);
        }
        match report::write_report(report_path, &report) {
            Ok(()) => tracing::info!(path = %report_path.display(), "report written"),
            Err(e) => {
                tracing::warn!(path = %report_path.display(), error = %e, "failed to write report")
            }
        }
    }

    reporter.emit(PipelineEvent::RunSummary(Box::new(summary)));

    Ok(cfg.output_file.clone())
}

/// Roll up the cross-phase data into the [`RunSummary`] struct used by reporters.
fn build_run_summary(
    cfg: &RunConfig,
    fps: &FpsInfo,
    map: &OffsetMap,
    master_silences: &[SilenceInterval],
    master_recap_filled_s: f64,
    started: std::time::Instant,
) -> RunSummary {
    let total_anchors = map.anchor_count + map.rejected_count;
    let low_confidence_pct = if total_anchors > 0 {
        100.0 * map.rejected_count as f32 / total_anchors as f32
    } else {
        0.0
    };

    // Largest interior offset jump (max |Δ| where Δ = next.offset - this.offset).
    let mut max_jump_s: Option<f32> = None;
    let mut max_jump_at_master_s: Option<f32> = None;
    for w in map.segments.windows(2) {
        let delta = w[1].donor_offset_s - w[0].donor_offset_s;
        if max_jump_s
            .map(|cur| delta.abs() > cur.abs())
            .unwrap_or(true)
        {
            max_jump_s = Some(delta);
            max_jump_at_master_s = Some(w[0].master_end_s);
        }
    }

    // Per-boundary master-silence availability + total silence inserted
    // (including any negative lead-in silence when segments[0].donor_offset_s < 0).
    let mut master_snap_count = 0usize;
    let mut fallback_required_count = 0usize;
    let mut total_silence_inserted_s = 0.0_f32;
    if let Some(first) = map.segments.first() {
        let lead_in_silence = (-first.donor_offset_s).max(0.0);
        if lead_in_silence > 0.0 {
            total_silence_inserted_s += lead_in_silence.min(map.master_duration_s);
        }
    }
    if map.segments.len() >= 2 {
        let radius = f64::from(cfg.snap_radius_s);
        for i in 0..map.segments.len() - 1 {
            let delta = f64::from(map.segments[i + 1].donor_offset_s)
                - f64::from(map.segments[i].donor_offset_s);
            let needed = delta.abs();
            // Silence inserted only when donor falls behind master (Δ < 0); for Δ ≥ 0
            // the splicer hard-cuts and the donor jumps forward, no gap.
            if delta < 0.0 {
                total_silence_inserted_s += needed as f32;
            }
            if sync::applier::best_master_silence_for_boundary(map, i, master_silences, radius)
                .is_some()
            {
                master_snap_count += 1;
            } else {
                fallback_required_count += 1;
            }
        }
    }

    if master_recap_filled_s > 0.0 {
        total_silence_inserted_s =
            (total_silence_inserted_s - master_recap_filled_s as f32).max(0.0);
        if total_silence_inserted_s < 0.0005 {
            total_silence_inserted_s = 0.0;
        }
    }
    let master_recap_filled_s = (master_recap_filled_s > 0.0).then_some(master_recap_filled_s);

    RunSummary {
        master_duration_s: map.master_duration_s,
        master_fps: fps.master_fps,
        donor_fps: fps.donor_fps,
        fps_stretch_ratio: fps.stretch_ratio,
        pal_pitch_applied: fps.pal_pitch_applied,
        auto_fps_disabled: cfg.fps_mode.is_disabled(),
        forced_fps_ratio: cfg.fps_mode.forced_ratio(),
        anchor_only_validation: cfg.anchor_only_validation,
        total_anchors,
        kept_anchors: map.anchor_count,
        rejected_anchors: map.rejected_count,
        segments: map.segments.len(),
        low_confidence_pct,
        max_jump_s,
        max_jump_at_master_s,
        master_snap_count,
        fallback_required_count,
        total_silence_inserted_s,
        master_recap_filled_s,
        master_file: Some(cfg.master_file.to_string_lossy().into_owned()),
        donor_file: Some(cfg.donor_file.to_string_lossy().into_owned()),
        master_anchor_track: Some(cfg.master_anchor_track),
        donor_anchor_track: Some(cfg.donor_anchor_track),
        donor_dub_tracks: Some(cfg.donor_dub_tracks.clone()),
        output_file: cfg.output_file.clone(),
        elapsed_s: started.elapsed().as_secs_f64(),
    }
}

/// Apply CLI-driven config tweaks that change which dubs end up processed:
/// - `--anchor-only-validation` collapses the dub list to just the donor anchor and
///   forces solo-dub + include-donor-anchor so the output MKV ships only the synced
///   donor anchor (the canonical A/B-against-master form).
/// - `--include-donor-anchor` prepends the donor anchor to the dub list.
/// - `--solo-dub` truncates to one track.
///
/// Pre-pipeline guard: refuse `--dub-codec ac3` / `eac3` when any donor dub
/// has more channels than the codec can carry (ffmpeg caps both at 6). The
/// error message names the offending track and suggests `flac`, which always
/// preserves the full layout.
fn validate_codec_against_channels(cfg: &RunConfig) -> Result<Vec<ffprobe::AudioStream>> {
    let max = cfg.dub_codec.max_channels();
    let donor_streams = ffprobe::list_audio_streams(&cfg.donor_file)?;
    for &idx in &cfg.donor_dub_tracks {
        if let Some(s) = donor_streams.iter().find(|s| s.index == idx) {
            if s.channels > max {
                return Err(anyhow!(
                    "donor track #{} has {} channels but codec `{}` only supports up to {} — \
                     use `--dub-codec flac` to keep the full layout",
                    idx,
                    s.channels,
                    cfg.dub_codec.ffmpeg_name(),
                    max
                ));
            }
        }
    }
    Ok(donor_streams)
}

/// Resolve lightweight `(donor_index, sample_rate, channels)` metadata for every
/// requested donor dub track from `ffprobe` output (zero audio decoding). Returns
/// `None` if any track lacks valid stream metadata, triggering the safe disk fallback.
fn resolve_direct_pipe_tracks(
    requested: &[u32],
    donor_streams: &[ffprobe::AudioStream],
) -> Option<Vec<sync::DirectPipeDubTrack>> {
    let mut out = Vec::with_capacity(requested.len());
    for &idx in requested {
        let s = donor_streams.iter().find(|s| s.index == idx)?;
        let sr = s.sample_rate.trim().parse::<u32>().ok().filter(|&r| r > 0)?;
        let ch = u16::try_from(s.channels).ok().filter(|&c| c > 0)?;
        out.push(sync::DirectPipeDubTrack {
            donor_index: idx,
            sample_rate: sr,
            channels: ch,
        });
    }
    Some(out)
}

/// Pre-pipeline guard for `--include-donor-subs <IDX[,IDX...]>` (Phase C of
/// the subtitle work). Each explicitly requested donor sub index must:
/// 1. Exist in the donor's subtitle stream list.
/// 2. Be a text-based codec we can time-shift — image-based subs (PGS,
///    DVD-SUB, DVB-SUB) need OCR which is out of scope.
///
/// Empty list short-circuits to Ok without probing — the auto-forced path
/// has its own runtime warn-and-skip for image-based picks, so we don't need
/// to validate when only that path is active.
fn validate_donor_subs(cfg: &RunConfig) -> Result<()> {
    if cfg.donor_subs_explicit.is_empty() {
        return Ok(());
    }
    let streams = ffprobe::list_subtitle_streams(&cfg.donor_file)?;
    for &idx in &cfg.donor_subs_explicit {
        let Some(s) = streams.iter().find(|s| s.index == idx) else {
            let available: Vec<u32> = streams.iter().map(|s| s.index).collect();
            return Err(anyhow!(
                "donor subtitle track #{idx} does not exist — donor has subtitle indices {available:?}"
            ));
        };
        if s.is_image_based() {
            return Err(anyhow!(
                "donor subtitle track #{} is `{}` (image-based) — can't be \
                 time-shifted (would need OCR). Drop it from `--include-donor-subs` \
                 and re-run; use `--include-donor-forced-subs` to auto-detect \
                 text-based forced tracks instead.",
                idx,
                s.codec_name
            ));
        }
    }
    Ok(())
}

/// All three mutate `cfg` in place because downstream stages read the adjusted
/// dub list.
fn apply_cfg_overrides(cfg: &mut RunConfig) {
    if cfg.anchor_only_validation {
        cfg.donor_dub_tracks = vec![cfg.donor_anchor_track];
        cfg.include_donor_anchor = true;
        cfg.solo_dub = true;
        tracing::info!(
            track = cfg.donor_anchor_track,
            "anchor-only validation: only the donor anchor will be synced + remuxed"
        );
        return;
    }
    if cfg.include_donor_anchor && !cfg.donor_dub_tracks.contains(&cfg.donor_anchor_track) {
        tracing::info!(
            track = cfg.donor_anchor_track,
            "include-donor-anchor: synced donor anchor will REPLACE master anchor in output"
        );
        cfg.donor_dub_tracks.insert(0, cfg.donor_anchor_track);
    }
    if cfg.solo_dub && cfg.donor_dub_tracks.len() > 1 {
        let dropped: Vec<u32> = cfg.donor_dub_tracks.split_off(1);
        tracing::warn!(
            kept = cfg.donor_dub_tracks[0],
            dropped = ?dropped,
            "solo-dub: keeping only the first selected dub; other dubs will not be processed"
        );
    }
}

fn format_tail_out_log(valid_end_s: f32, master_duration_s: f32, keep_tail: bool) -> String {
    if keep_tail {
        format!(
            "  tail-out [{valid_end_s:.2}..{master_duration_s:.2}s] has no correlation evidence — keeping donor tail (--keep-tail, using last segment offset)"
        )
    } else {
        format!(
            "  tail-out [{valid_end_s:.2}..{master_duration_s:.2}s] has no correlation evidence — synced dubs will be SILENCED there"
        )
    }
}

fn log_offset_map(map: &OffsetMap, keep_tail: bool) {
    let total_kept = map.anchor_count;
    let total = total_kept + map.rejected_count;
    let pct_kept = if total > 0 {
        100.0 * total_kept as f32 / total as f32
    } else {
        0.0
    };
    tracing::info!(
        segments = map.segments.len(),
        master_duration_s = format!("{:.2}", map.master_duration_s),
        anchors_kept = total_kept,
        anchors_rejected = map.rejected_count,
        anchors_kept_pct = format!("{:.1}", pct_kept),
        valid_start_s = format!("{:.2}", map.valid_master_start_s),
        valid_end_s = format!("{:.2}", map.valid_master_end_s),
        "offset map built"
    );

    let muted_lead = map.valid_master_start_s;
    let muted_tail = map.master_duration_s - map.valid_master_end_s;
    if muted_lead > 0.5 {
        tracing::info!(
            "  lead-in [0.00..{:.2}s] has no correlation evidence — synced dubs will be SILENCED there",
            map.valid_master_start_s
        );
    }
    if muted_tail > 0.5 {
        tracing::info!(
            "{}",
            format_tail_out_log(map.valid_master_end_s, map.master_duration_s, keep_tail)
        );
    }

    let mut prev_offset: Option<f32> = None;
    for (i, seg) in map.segments.iter().enumerate() {
        let dur = seg.master_end_s - seg.master_start_s;
        match prev_offset {
            None => {
                tracing::info!(
                    "  seg #{i}: master {:>8.2}..{:>8.2}s ({:>6.2}s)  offset {:+.3}s",
                    seg.master_start_s,
                    seg.master_end_s,
                    dur,
                    seg.donor_offset_s
                );
            }
            Some(prev) => {
                let delta = seg.donor_offset_s - prev;
                tracing::info!(
                    "  seg #{i}: master {:>8.2}..{:>8.2}s ({:>6.2}s)  offset {:+.3}s  jump {:+.3}s",
                    seg.master_start_s,
                    seg.master_end_s,
                    dur,
                    seg.donor_offset_s,
                    delta
                );
            }
        }
        prev_offset = Some(seg.donor_offset_s);
    }
}

/// Remove heavy intermediate WAVs extracted in `[1/7]`–`[5/7]` (master anchor,
/// donor anchor, and donor dub WAVs) right after `[6/7]` completes and BEFORE
/// launching the `[7/7]` FFmpeg remux, freeing hundreds of MiB of Android kernel
/// page cache for the final MKV mux.
///
/// Respects `--keep-temp` (no-op when `keep_temp == true`) and defensively skips
/// any path still referenced by `synced`.
fn cleanup_intermediate_wavs_before_remux(
    anchors: &ExtractedAnchors,
    dubs: &[ExtractedDub],
    synced: &[SyncedDub],
    keep_temp: bool,
) -> usize {
    if keep_temp {
        return 0;
    }
    let mut removed = 0usize;
    let mut freed_bytes = 0u64;
    let candidates = std::iter::once(anchors.master_anchor_wav.as_path())
        .chain(std::iter::once(anchors.donor_anchor_wav.as_path()))
        .chain(dubs.iter().map(|d| d.wav.as_path()));
    for path in candidates {
        if path.as_os_str().is_empty() {
            continue;
        }
        if synced.iter().any(|s| s.wav.as_path() == path) {
            continue;
        }
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        match std::fs::remove_file(path) {
            Ok(()) => {
                removed += 1;
                freed_bytes += size;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "failed to remove intermediate WAV before remux"
                );
            }
        }
    }
    if removed > 0 {
        tracing::info!(
            files = removed,
            freed_mib = format!("{:.1}", freed_bytes as f64 / (1024.0 * 1024.0)),
            "removed intermediate WAVs before [7/7] remux"
        );
    }
    removed
}

#[allow(clippy::too_many_arguments)]
fn remux_final(
    cfg: &RunConfig,
    synced: &[SyncedDub],
    total_duration_s: f64,
    reporter: &dyn ProgressReporter,
    donor_selected_subs: &[ExtractedDonorSub],
    offset_map: &OffsetMap,
    workspace: &Workspace,
) -> Result<()> {
    let master_streams = ffprobe::list_audio_streams(&cfg.master_file)?;
    let donor_streams = ffprobe::list_audio_streams(&cfg.donor_file)?;

    let (master_anchor_track, master_anchor_lang) = if cfg.include_donor_anchor || cfg.solo_dub {
        (None, None)
    } else {
        let lang = master_streams
            .iter()
            .find(|s| s.index == cfg.master_anchor_track)
            .and_then(|s| s.language())
            .map(str::to_owned);
        (Some(cfg.master_anchor_track), lang)
    };

    let mut for_remux: Vec<ffmpeg::DubForRemux> = Vec::with_capacity(synced.len());
    let mut bitrate_per_dub: Vec<Option<u32>> = Vec::with_capacity(synced.len());
    for s in synced {
        let donor_meta = donor_streams.iter().find(|d| d.index == s.donor_index);
        // Resolve "user override → per-codec/per-channel default → None" once
        // per dub. FLAC always yields None; lossy codecs return Some unless the
        // donor channels are zero (treated as no info → encoder default).
        let channels = donor_meta.map(|d| d.channels).unwrap_or(0);
        let bitrate = cfg
            .dub_bitrate_kbps
            .or_else(|| cfg.dub_codec.default_bitrate_kbps(channels));
        bitrate_per_dub.push(bitrate);
        for_remux.push(ffmpeg::DubForRemux {
            synced: s,
            language: donor_meta.and_then(|d| d.language()).map(str::to_owned),
            title: donor_meta.and_then(|d| d.title()).map(str::to_owned),
        });
    }

    // Phase B: shift extracted donor forced subs through the offset map and
    // write each shifted .srt to disk so ffmpeg can pick it up as a new input.
    // Fast (text manipulation, milliseconds for an hour-long episode), so no
    // separate chat-panel card.
    let mut donor_synced_subs: Vec<ffmpeg::DonorSyncedSub> =
        Vec::with_capacity(donor_selected_subs.len());
    for sub in donor_selected_subs {
        let raw = std::fs::read_to_string(&sub.srt_path)
            .with_context(|| format!("read donor sub {}", sub.srt_path.display()))?;
        let events = subtitle::srt::parse(&raw)
            .with_context(|| format!("parse donor sub {}", sub.srt_path.display()))?;
        let shifted = subtitle::apply_offset_map(&events, offset_map);
        let shifted_text = subtitle::srt::serialize(&shifted);
        let shifted_path = workspace.child(&format!("donor_sub_{}_synced.srt", sub.donor_index));
        std::fs::write(&shifted_path, shifted_text)
            .with_context(|| format!("write shifted donor sub {}", shifted_path.display()))?;
        tracing::info!(
            track = sub.donor_index,
            input_events = events.len(),
            shifted_events = shifted.len(),
            out = %shifted_path.display(),
            "shifted donor forced subtitle"
        );
        donor_synced_subs.push(ffmpeg::DonorSyncedSub {
            srt_path: shifted_path,
            language: sub.language.clone(),
            title: sub.title.clone(),
            forced: sub.forced,
            default: sub.default,
        });
    }

    let progress_cb = move |frac: f32| {
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::Remux,
            fraction: frac,
            detail: None,
        });
    };

    ffmpeg::remux(
        &cfg.master_file,
        master_anchor_track,
        master_anchor_lang.as_deref(),
        &for_remux,
        &cfg.output_file,
        Some(total_duration_s),
        &progress_cb,
        cfg.dub_codec,
        &bitrate_per_dub,
        cfg.opus_complexity,
        cfg.keep_master_subs,
        &donor_synced_subs,
    )
    .context("ffmpeg remux invocation")?;
    Ok(())
}

fn build_offset_map(
    cfg: &RunConfig,
    anchors: AnchorPcm,
    workspace: &Workspace,
    master_fps: f64,
    allow_post_drift_detect: bool,
    reporter: &dyn ProgressReporter,
) -> Result<(
    OffsetMap,
    Vec<SilenceInterval>,
    Option<correlation::offset_map::LinearDriftEstimate>,
    Vec<Option<sync::MasterAnchorWindow>>,
)> {
    let AnchorPcm {
        master_samples,
        donor_samples,
        sample_rate: master_sr,
    } = anchors;
    let donor_sr = master_sr;

    // Throttle Correlate progress emissions: correlate_sliding calls our callback
    // once per FFT window (hundreds for an hour-long episode) but the GUI / CLI
    // only need ~10 updates per second. We coalesce by tracking the last emitted
    // integer percent across all rayon worker threads.
    let last_pct = std::sync::atomic::AtomicI32::new(-1);
    let progress_cb = |frac: f32| {
        let pct = (frac * 100.0).clamp(0.0, 100.0) as i32;
        let prev = last_pct.load(std::sync::atomic::Ordering::Relaxed);
        if pct == prev {
            return;
        }
        // CAS so concurrent workers don't all emit for the same percent.
        if last_pct
            .compare_exchange(
                prev,
                pct,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::Correlate,
            fraction: frac,
            detail: None,
        });
    };

    let hop_s = cfg.correlation_window_s * 0.5;
    let mut raw = correlation::correlate_sliding(
        &master_samples,
        &donor_samples,
        master_sr,
        cfg.correlation_window_s,
        hop_s,
        cfg.max_drift_s,
        &progress_cb,
    );

    if cfg.keep_temp {
        dump_json(&workspace.child("anchors.json"), &raw, "anchors.json");

        let master_onsets = audio::peaks::detect_onsets(&master_samples, master_sr, 12.0, 0.5);
        let donor_onsets = audio::peaks::detect_onsets(&donor_samples, donor_sr, 12.0, 0.5);
        tracing::info!(
            master_onsets = master_onsets.len(),
            donor_onsets = donor_onsets.len(),
            "onset detection complete"
        );
        dump_json(
            &workspace.child("master_onsets.json"),
            &master_onsets,
            "master_onsets.json",
        );
        dump_json(
            &workspace.child("donor_onsets.json"),
            &donor_onsets,
            "donor_onsets.json",
        );
    }

    let detected_drift = if allow_post_drift_detect {
        let est = correlation::offset_map::detect_linear_drift(&raw, 6.0);
        if let Some(d) = est {
            tracing::info!(
                slope = format!("{:+.6}", d.slope),
                ratio = format!("{:.6}", d.ratio),
                anchors_used = d.anchors_used,
                runs_used = d.runs_used,
                residual_const_s = format!("{:.4}", d.residual_const_s),
                residual_linear_s = format!("{:.4}", d.residual_linear_s),
                "post-correlation linear drift detected — correcting anchor offsets mathematically before segmentation"
            );
            correlation::offset_map::correct_anchors_for_drift(&mut raw, d.ratio);
        }
        est
    } else {
        None
    };

    let master_duration_s = master_samples.len() as f32 / master_sr as f32;
    let mut map = OffsetMap::build(
        &raw,
        master_fps as f32,
        master_duration_s,
        cfg.correlation_window_s,
        6.0,
        cfg.max_segment_jump_s,
    )
    .context("offset-map construction failed")?;

    let donor_scale_ratio = detected_drift.map(|d| d.ratio).unwrap_or(1.0);
    map.collapse_spurious_lead_in_staircase(
        &master_samples,
        &donor_samples,
        master_sr,
        &raw,
        master_fps as f32,
        cfg.correlation_window_s,
        6.0,
        donor_scale_ratio,
    );

    let half_hop_s = cfg.correlation_window_s * 0.25;
    let traces = match detected_drift {
        Some(d) => map.refine_transitions_with_ratio(
            &master_samples,
            &donor_samples,
            master_sr,
            half_hop_s,
            d.ratio,
        ),
        None => map.refine_transitions(&master_samples, &donor_samples, master_sr, half_hop_s),
    };
    map.update_boundary_guards(&raw, master_fps as f32, cfg.correlation_window_s, 6.0);
    drop(raw);
    // Donor anchor PCM is no longer needed once transitions are refined.
    drop(donor_samples);

    // Master-anchor silence detection. This is the primary signal the splicer uses to
    // place each segment boundary in a moment that is *visually and audibly* silent in
    // the master video — so the inserted silence gap (Δ<0) or hard cut (Δ≥0) is
    // imperceptible regardless of dialog state.
    let master_silences = audio::vad::detect_silence_mono(
        &master_samples,
        master_sr,
        cfg.silence_db,
        cfg.silence_min_ms as f32 / 1000.0,
    );
    // Capture compact local master slices around positive-delta boundaries for [6/7]
    // (after donor_samples has already been dropped, and right before dropping master_samples).
    let master_anchor_windows = sync::extract_master_boundary_windows(
        &map,
        &master_samples,
        master_sr,
        &master_silences,
        cfg.snap_radius_s,
    );
    // Master anchor PCM is no longer needed once master_silences & local windows are built.
    drop(master_samples);
    tracing::info!(
        intervals = master_silences.len(),
        threshold_db = cfg.silence_db,
        min_ms = cfg.silence_min_ms,
        "master-anchor silence detected"
    );

    if cfg.keep_temp {
        dump_json(
            &workspace.child("transition_traces.json"),
            &traces,
            "transition_traces.json",
        );

        let dump_path = workspace.child("offset_map.json");
        if let Err(e) = map.dump_json(&dump_path) {
            tracing::warn!(error = %e, "failed to dump offset_map.json");
        } else {
            tracing::info!(path = %dump_path.display(), "offset_map.json written");
        }

        dump_json(
            &workspace.child("master_silences.json"),
            &master_silences,
            "master_silences.json",
        );
    }
    Ok((map, master_silences, detected_drift, master_anchor_windows))
}

/// Extract ONLY `master_anchor` and `donor_anchor` concurrently via `s16le` pipes
/// directly into RAM (`AnchorPcm`), without decoding or writing any `dub_pcm`
/// temporary file to `$TMPDIR` during `[2/7]`.
fn extract_anchors_only(cfg: &RunConfig) -> Result<AnchorPcm> {
    // Lightweight duration probes let each pipe reader pre-allocate Vec<f32> to its
    // final capacity in one shot, eliminating 2x doubling reallocations on 168 MiB buffers.
    let (master_est_dur_s, donor_est_dur_s) = std::thread::scope(|scope| {
        let m = scope.spawn(|| ffprobe::probe_duration_s(&cfg.master_file).ok().flatten());
        let d = scope.spawn(|| ffprobe::probe_duration_s(&cfg.donor_file).ok().flatten());
        (m.join().unwrap_or(None), d.join().unwrap_or(None))
    });

    // Two single-stream anchor FFmpeg processes run in parallel on distinct input MKVs;
    // grant 3 threads each (or half of `--threads` clamped to 1..=3) for fast decoding
    // with zero temporary anchor or dub WAV written to disk.
    let anchor_threads = cfg
        .threads
        .map(|n| (n / 2).clamp(1, 3) as u32)
        .unwrap_or(3);

    let (master_res, donor_res) = std::thread::scope(|scope| {
        let master_handle = scope.spawn(move || -> Result<Vec<f32>> {
            tracing::info!(
                track = cfg.master_anchor_track,
                rate = cfg.anchor_rate,
                threads = anchor_threads,
                est_dur_s = ?master_est_dur_s,
                "streaming master anchor via s16le pipe"
            );
            ffmpeg::extract_anchor_s16le_pipe_with_threads(
                &cfg.master_file,
                cfg.master_anchor_track,
                cfg.anchor_rate,
                Some(anchor_threads),
                master_est_dur_s,
            )
            .context("extract master anchor via s16le pipe")
        });

        let donor_handle = scope.spawn(move || -> Result<Vec<f32>> {
            tracing::info!(
                track = cfg.donor_anchor_track,
                rate = cfg.anchor_rate,
                threads = anchor_threads,
                est_dur_s = ?donor_est_dur_s,
                "streaming donor anchor via s16le pipe"
            );
            ffmpeg::extract_anchor_s16le_pipe_with_threads(
                &cfg.donor_file,
                cfg.donor_anchor_track,
                cfg.anchor_rate,
                Some(anchor_threads),
                donor_est_dur_s,
            )
            .context("extract donor anchor via s16le pipe")
        });

        let m = master_handle
            .join()
            .unwrap_or_else(|_| Err(anyhow!("master anchor extraction thread panicked")));
        let d = donor_handle
            .join()
            .unwrap_or_else(|_| Err(anyhow!("donor anchor extraction thread panicked")));
        (m, d)
    });

    let master_samples = master_res?;
    let donor_samples = donor_res?;

    Ok(AnchorPcm {
        master_samples,
        donor_samples,
        sample_rate: cfg.anchor_rate,
    })
}

/// Extract donor subtitle tracks selected via either the auto-forced filter
/// (`cfg.include_donor_forced_subs`) or the explicit index list
/// (`cfg.donor_subs_explicit`), as SRT files into the workspace. The two
/// sources compose as a UNION — a track that satisfies either condition is
/// extracted. Duplicates (forced + explicit on the same index) are deduped.
///
/// Image-based codecs (PGS / DVD-SUB / DVB-SUB) are detected via
/// [`ffprobe::SubtitleStream::is_image_based`]:
/// - When picked by **forced auto**, they're skipped with a warning (the user
///   asked for "all forced", not specifically a PGS track, so silent skip is
///   the right thing).
/// - When picked **explicitly**, [`validate_donor_subs`] (called earlier in
///   `run_pipeline`) has already rejected them with a clear error, so this
///   branch never sees them in the explicit case in practice.
///
/// Returns an empty Vec when neither selection mechanism is active. The
/// remux path treats an empty list as "no donor subs to mux", so this never
/// fails the pipeline on its own.
fn extract_donor_selected_subs(cfg: &RunConfig, ws: &Workspace) -> Result<Vec<ExtractedDonorSub>> {
    if !cfg.include_donor_forced_subs && cfg.donor_subs_explicit.is_empty() {
        return Ok(Vec::new());
    }
    let streams =
        ffprobe::list_subtitle_streams(&cfg.donor_file).context("list donor subtitle streams")?;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for s in &streams {
        let pick_forced = cfg.include_donor_forced_subs && s.is_forced();
        let pick_explicit = cfg.donor_subs_explicit.contains(&s.index);
        if !pick_forced && !pick_explicit {
            continue;
        }
        if !seen.insert(s.index) {
            continue;
        }
        if s.is_image_based() {
            // Validation already rejected explicit picks of image-based; this
            // branch only fires for forced-auto picks of PGS / DVD-SUB tracks.
            tracing::warn!(
                track = s.index,
                codec = %s.codec_name,
                "skipping forced donor sub: image-based codec needs OCR (not supported)"
            );
            continue;
        }
        let srt_path = ws.child(&format!("donor_sub_{}.srt", s.index));
        tracing::info!(
            track = s.index,
            codec = %s.codec_name,
            out = %srt_path.display(),
            forced = s.is_forced(),
            explicit = pick_explicit,
            "extracting donor subtitle"
        );
        ffmpeg::extract_subtitle(&cfg.donor_file, s.index, &srt_path)
            .with_context(|| format!("extract donor sub track {}", s.index))?;
        out.push(ExtractedDonorSub {
            donor_index: s.index,
            srt_path,
            language: s.language().map(str::to_owned),
            title: s.title().map(str::to_owned),
            forced: s.is_forced(),
            default: s.is_default(),
        });
    }
    Ok(out)
}

/// Extract donor dub tracks to temporary WAVs in `$TMPDIR` on demand at the start
/// of `[6/7]` when random-access splicing is required (`Segments > 1` or missing
/// stream probe metadata). Anchors have already been freed from RAM, so FFmpeg gets
/// full decoding threads and applies any active FPS stretch filter in a single pass.
fn extract_dubs_on_demand(
    cfg: &RunConfig,
    donor_streams: &[ffprobe::AudioStream],
    fps_stretch_ratio: Option<f64>,
    decode_threads: Option<u32>,
    ws: &Workspace,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<ExtractedDub>> {
    let total = cfg.donor_dub_tracks.len().max(1);
    let mut dubs = Vec::with_capacity(cfg.donor_dub_tracks.len());
    let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);

    for (i, &idx) in cfg.donor_dub_tracks.iter().enumerate() {
        let out = ws.child(&format!("donor_dub_{idx}.wav"));
        let stream_sr = donor_streams
            .iter()
            .find(|s| s.index == idx)
            .and_then(|s| s.sample_rate.trim().parse::<u32>().ok())
            .filter(|&sr| sr > 0);

        match (fps_stretch_ratio, stream_sr) {
            (Some(ratio), Some(in_sr)) => {
                let method = ffmpeg::select_fps_adjust_method(ratio, cfg.keep_pitch);
                let filter = ffmpeg::build_fps_audio_filter(in_sr, ratio, method, None);
                tracing::info!(
                    track = idx,
                    out = %out.display(),
                    ratio = format!("{ratio:.6}"),
                    filter = %filter,
                    threads = ?decode_threads,
                    "extracting dub on demand with FPS filter (multi-segment fallback)"
                );
                ffmpeg::extract_dub_with_filter(
                    &cfg.donor_file,
                    idx,
                    &out,
                    decode_threads,
                    dub_pcm,
                    Some(&filter),
                )
                .with_context(|| format!("extract dub track {idx} with FPS filter"))?;
                dubs.push(ExtractedDub {
                    donor_index: idx,
                    wav: out,
                });
            }
            (Some(ratio), None) => {
                let raw_out = ws.child(&format!("donor_dub_{idx}_raw.wav"));
                tracing::info!(
                    track = idx,
                    out = %raw_out.display(),
                    threads = ?decode_threads,
                    "extracting dub on demand (unprobed sample rate, will apply FPS pass)"
                );
                ffmpeg::extract_dub_with_options(
                    &cfg.donor_file,
                    idx,
                    &raw_out,
                    decode_threads,
                    dub_pcm,
                )
                .with_context(|| format!("extract dub track {idx}"))?;
                ffmpeg::adjust_fps_wav_with_pcm(
                    &raw_out,
                    &out,
                    ratio,
                    cfg.keep_pitch,
                    None,
                    dub_pcm,
                    &|_| {},
                )
                .with_context(|| format!("FPS adjust dub track {idx}"))?;
                if !cfg.keep_temp {
                    let _ = std::fs::remove_file(&raw_out);
                }
                dubs.push(ExtractedDub {
                    donor_index: idx,
                    wav: out,
                });
            }
            (None, _) => {
                tracing::info!(
                    track = idx,
                    out = %out.display(),
                    threads = ?decode_threads,
                    "extracting dub on demand (multi-segment fallback)"
                );
                ffmpeg::extract_dub_with_options(
                    &cfg.donor_file,
                    idx,
                    &out,
                    decode_threads,
                    dub_pcm,
                )
                .with_context(|| format!("extract dub track {idx}"))?;
                dubs.push(ExtractedDub {
                    donor_index: idx,
                    wav: out,
                });
            }
        }
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::Splice,
            fraction: ((i + 1) as f32 / (total * 2) as f32).clamp(0.0, 0.5),
            detail: Some(format!("extracted {}/{total} dub track(s)", i + 1)),
        });
    }
    Ok(dubs)
}

/// Ratios within ±0.005% of 1.0 are treated as identity (no speed adjustment).
/// Small enough to allow exact 23.976 <-> 24.000 (`1.001001` / `0.999001`) as
/// well as PAL/NTSC 23.976 <-> 25.000 (`1.0427083` / `0.95904`).
pub const FPS_IDENTITY_THRESHOLD: f64 = 0.00005;

/// Maximum divergence allowed between container `video_ratio = donor_fps / master_fps`
/// and the duration-implied ratio `master_dur / donor_dur` before rejecting
/// `video_ratio` as false telecine/pulldown metadata (e.g. 29.97 pulldown vs
/// 23.976 where `video_ratio = 1.25` while real durations match at `~1.00`).
pub const FPS_DURATION_DIVERGENCE_THRESHOLD: f64 = 0.08;

/// Compare container `video_ratio = donor_fps / master_fps` with the real audio
/// duration ratio `master_dur / donor_dur`. Because duration scales inversely
/// with fps (`duration = frames / fps`), true speed conversions such as PAL
/// 25 <-> 23.976 (~4.27%) match on both video fps and audio duration (even with
/// 1–2 min of credits/recap differences), whereas 29.97 pulldown vs 23.976
/// diverges by ~0.25.
///
/// Returns `Some(duration_ratio)` when `video_ratio` should be rejected.
pub fn should_reject_video_fps_ratio(
    video_ratio: f64,
    master_dur_s: f64,
    donor_dur_s: f64,
) -> Option<f64> {
    if master_dur_s <= 0.0
        || donor_dur_s <= 0.0
        || !master_dur_s.is_finite()
        || !donor_dur_s.is_finite()
    {
        return None;
    }
    let duration_ratio = master_dur_s / donor_dur_s;
    if (video_ratio - duration_ratio).abs() > FPS_DURATION_DIVERGENCE_THRESHOLD {
        Some(duration_ratio)
    } else {
        None
    }
}

/// FPS information captured by [`fps_normalize_donor`] — fed into the final
/// [`RunSummary`] for the post-run report. `stretch_ratio` is `Some` only when a
/// stretch actually ran; when None the donor played back at master speed already.
#[derive(Debug, Clone, Copy)]
struct FpsInfo {
    master_fps: f64,
    donor_fps: Option<f64>,
    stretch_ratio: Option<f64>,
    pal_pitch_applied: bool,
}

/// Helper: emit a "skip" card in one shot (Started + Finished back-to-back) for
/// the FpsNormalize phase. Used by every short-circuit path so the chat panel
/// always shows a card with a clear reason instead of nothing for the phase.
fn emit_fps_skip(reporter: &dyn ProgressReporter, title: &str, summary: &str) {
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::FpsNormalize,
        title: title.into(),
        eta_hint: None,
        detail: None,
    });
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::FpsNormalize,
        summary: Some(summary.into()),
    });
}

/// Branch on the user's chosen `FpsMode` and either skip the adjustment entirely
/// (Disabled, identity ratio, or false pulldown mismatch), or run
/// [`run_donor_anchor_stretch`] via streaming FFmpeg pipe.
///
/// Dub tracks are deferred to `[6/7]` so no temporary dub WAVs exist yet — the
/// returned `stretch_ratio` is applied directly in `[6/7]` (either in `DonorDubPipe`
/// for `Segments == 1` or during on-demand extraction for `Segments > 1`).
fn fps_normalize_donor(
    cfg: &RunConfig,
    anchors: &mut AnchorPcm,
    donor_streams: &[ffprobe::AudioStream],
    reporter: &dyn ProgressReporter,
) -> Result<FpsInfo> {
    let master_fps = ffprobe::probe_video_fps(&cfg.master_file)
        .ok()
        .flatten()
        .unwrap_or(25.0);

    match cfg.fps_mode {
        cli::FpsMode::Disabled => {
            // User explicitly opted out — don't even probe the donor; trust the
            // raw audio is already at master speed.
            emit_fps_skip(
                reporter,
                "FPS normalize: skipped",
                "disabled by --disable-fps-normalize",
            );
            Ok(FpsInfo {
                master_fps,
                donor_fps: None,
                stretch_ratio: None,
                pal_pitch_applied: false,
            })
        }
        cli::FpsMode::Forced(ratio) => {
            // Within 0.005% of 1.0 ≈ identity → still record as forced for the
            // summary, but skip the FPS adjustment pass.
            if (ratio - 1.0).abs() <= FPS_IDENTITY_THRESHOLD {
                emit_fps_skip(
                    reporter,
                    &format!("FPS normalize: skipped (forced ratio {ratio:.6})"),
                    "forced ratio is identity — no adjustment needed",
                );
                return Ok(FpsInfo {
                    master_fps,
                    donor_fps: Some(master_fps * ratio),
                    stretch_ratio: None,
                    pal_pitch_applied: false,
                });
            }
            let title = format!("Adjusting donor audio FPS (forced ratio {ratio:.6})");
            let method =
                run_donor_anchor_stretch(cfg, anchors, donor_streams, reporter, ratio, title)?;
            Ok(FpsInfo {
                master_fps,
                donor_fps: Some(master_fps * ratio),
                stretch_ratio: Some(ratio),
                pal_pitch_applied: cfg.pal_pitch_correction
                    && method == ffmpeg::FpsAdjustMethod::PureResample,
            })
        }
        cli::FpsMode::Auto => {
            // Probe donor; auto-adjust iff |ratio - 1| > 0.005% and video_ratio
            // does not diverge sharply from actual audio durations.
            let donor_fps = ffprobe::probe_video_fps(&cfg.donor_file).ok().flatten();
            let donor_fps = match donor_fps {
                Some(f) if f > 0.0 => f,
                _ => {
                    emit_fps_skip(
                        reporter,
                        "Checking fps",
                        "donor has no video stream — skipping",
                    );
                    return Ok(FpsInfo {
                        master_fps,
                        donor_fps: None,
                        stretch_ratio: None,
                        pal_pitch_applied: false,
                    });
                }
            };
            let ratio = donor_fps / master_fps;
            if (ratio - 1.0).abs() <= FPS_IDENTITY_THRESHOLD {
                emit_fps_skip(
                    reporter,
                    &format!("Checking fps ({master_fps:.3} vs {donor_fps:.3})"),
                    "no fps mismatch",
                );
                return Ok(FpsInfo {
                    master_fps,
                    donor_fps: Some(donor_fps),
                    stretch_ratio: None,
                    pal_pitch_applied: false,
                });
            }

            // Cross-check container video_ratio against real audio durations to
            // guard against false pulldown (e.g. 29.97 WEB-DL vs 23.976 BD where
            // video_ratio = 1.25 while duration_ratio ~ 1.00), while preserving
            // genuine PAL 25 <-> 23.976 (~4.27%) conversions.
            let master_dur_s = anchors.master_duration_s();
            let donor_dur_s = anchors.donor_duration_s();
            if master_dur_s > 0.0 && donor_dur_s > 0.0 {
                if let Some(dur_ratio) =
                    should_reject_video_fps_ratio(ratio, master_dur_s, donor_dur_s)
                {
                    tracing::warn!(
                        master_fps,
                        donor_fps,
                        video_ratio = format!("{ratio:.6}"),
                        duration_ratio = format!("{dur_ratio:.6}"),
                        master_dur_s = format!("{master_dur_s:.2}"),
                        donor_dur_s = format!("{donor_dur_s:.2}"),
                        "video FPS ratio diverges from real durations (likely pulldown/telecine) — assuming ratio 1.0 in [4/7]"
                    );
                    emit_fps_skip(
                        reporter,
                        &format!("Checking fps ({master_fps:.3} vs {donor_fps:.3})"),
                        &format!(
                            "rejected video ratio {ratio:.4} vs duration ratio {dur_ratio:.4} (likely pulldown) — assuming 1.0"
                        ),
                    );
                    return Ok(FpsInfo {
                        master_fps,
                        donor_fps: Some(donor_fps),
                        stretch_ratio: None,
                        pal_pitch_applied: false,
                    });
                }
            }

            let title = format!(
                "Adjusting donor audio FPS ({:.3} → {:.3} fps, ratio {:.6})",
                donor_fps, master_fps, ratio
            );
            let method =
                run_donor_anchor_stretch(cfg, anchors, donor_streams, reporter, ratio, title)?;
            Ok(FpsInfo {
                master_fps,
                donor_fps: Some(donor_fps),
                stretch_ratio: Some(ratio),
                pal_pitch_applied: cfg.pal_pitch_correction
                    && method == ffmpeg::FpsAdjustMethod::PureResample,
            })
        }
    }
}

/// Apply streaming FFmpeg FPS speed adjustment (`-threads 4`) to the donor anchor
/// via `s16le` pipe (freeing the previous `donor_samples` buffer FIRST so peak RSS
/// never increases and zero temporary WAV hits disk). Dub tracks receive the exact
/// same FPS filter on demand in `[6/7]`.
fn run_donor_anchor_stretch(
    cfg: &RunConfig,
    anchors: &mut AnchorPcm,
    donor_streams: &[ffprobe::AudioStream],
    reporter: &dyn ProgressReporter,
    ratio: f64,
    title: String,
) -> Result<ffmpeg::FpsAdjustMethod> {
    let anchor_in_dur_s = anchors.donor_duration_s();
    let method = ffmpeg::select_fps_adjust_method(ratio, cfg.keep_pitch);
    let method_label = match method {
        ffmpeg::FpsAdjustMethod::PureResample => "pure resample (asetrate/aresample)",
        ffmpeg::FpsAdjustMethod::KeepPitch => "pitch-preserving (atempo)",
    };
    let detail = format!("donor anchor ({:.1} min), {method_label}", anchor_in_dur_s / 60.0);
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::FpsNormalize,
        title,
        eta_hint: None,
        detail: Some(detail),
    });

    let anchor_in_sr = donor_streams
        .iter()
        .find(|s| s.index == cfg.donor_anchor_track)
        .and_then(|s| s.sample_rate.trim().parse::<u32>().ok())
        .filter(|&sr| sr > 0)
        .unwrap_or(48_000);
    let anchor_filter =
        ffmpeg::build_fps_audio_filter(anchor_in_sr, ratio, method, Some(cfg.anchor_rate));
    let est_stretched_dur_s = (anchor_in_dur_s * ratio).max(0.0);
    // Free the previous donor_samples buffer FIRST so peak RSS never increases.
    anchors.donor_samples = Vec::new();
    anchors.donor_samples = ffmpeg::extract_anchor_s16le_pipe_with_filter(
        &cfg.donor_file,
        cfg.donor_anchor_track,
        cfg.anchor_rate,
        Some(4),
        &anchor_filter,
        (est_stretched_dur_s > 0.0).then_some(est_stretched_dur_s),
    )
    .context("ffmpeg FPS adjust donor anchor via s16le pipe")?;

    reporter.emit(PipelineEvent::PhaseProgress {
        id: PhaseId::FpsNormalize,
        fraction: 1.0,
        detail: Some("donor anchor adjusted (dubs deferred to [6/7])".into()),
    });

    let summary = format!(
        "adjusted donor anchor by ratio {ratio:.6} ({method_label}; dubs deferred to [6/7])"
    );
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::FpsNormalize,
        summary: Some(summary),
    });

    Ok(method)
}

/// Pretty-print `value` as JSON to `path`. Logs success or failure; never panics —
/// dumping diagnostic artifacts must not fail the actual sync run. Public so the GUI
/// can use it for its own diagnostic dumps.
pub fn dump_json<T: serde::Serialize>(path: &std::path::Path, value: &T, label: &str) {
    match std::fs::File::create(path) {
        Ok(f) => match serde_json::to_writer_pretty(f, value) {
            Ok(()) => tracing::info!(path = %path.display(), "{label} written"),
            Err(e) => tracing::warn!(error = %e, "failed to dump {label}"),
        },
        Err(e) => tracing::warn!(error = %e, "failed to create {label}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        format_tail_out_log, should_reject_video_fps_ratio, FPS_IDENTITY_THRESHOLD,
    };

    #[test]
    fn tail_out_log_message_reflects_keep_tail() {
        let silenced = format_tail_out_log(120.0, 150.0, false);
        assert!(silenced.contains("tail-out [120.00..150.00s]"));
        assert!(silenced.contains("SILENCED"));

        let kept = format_tail_out_log(120.0, 150.0, true);
        assert!(kept.contains("tail-out [120.00..150.00s]"));
        assert!(!kept.contains("SILENCED"));
        assert!(kept.contains("keeping donor tail"));
        assert!(kept.contains("--keep-tail"));
    }

    #[test]
    fn pulldown_guard_rejects_2997_pulldown_but_preserves_pal_and_24_fps() {
        // 29.97 WEB-DL with pulldown vs 23.976 BD: video_ratio = 1.25, same real duration (~2700s).
        let pulldown_ratio = (30_000.0 / 1001.0) / (24_000.0 / 1001.0); // 1.25
        assert!(
            should_reject_video_fps_ratio(pulldown_ratio, 2700.0, 2700.0).is_some(),
            "29.97 pulldown with matching duration must be rejected"
        );
        // Reverse pulldown (23.976 donor vs 29.97 master): video_ratio = 0.80, matching duration.
        assert!(
            should_reject_video_fps_ratio(1.0 / pulldown_ratio, 2700.0, 2700.0).is_some(),
            "reverse pulldown with matching duration must be rejected"
        );

        // Real PAL 25 fps donor vs 23.976 fps master: video_ratio = 1.0427083,
        // donor plays 4.27% faster so donor_dur = master_dur / 1.0427083.
        let pal_to_ntsc = 25.0 / (24_000.0 / 1001.0);
        let master_dur = 2700.0;
        let pal_donor_dur = master_dur / pal_to_ntsc;
        assert!(
            should_reject_video_fps_ratio(pal_to_ntsc, master_dur, pal_donor_dur).is_none(),
            "exact PAL 25 -> 23.976 must be accepted"
        );
        // Even with +90s recap/credits difference on a 45-min episode, still accepted!
        assert!(
            should_reject_video_fps_ratio(pal_to_ntsc, master_dur + 90.0, pal_donor_dur).is_none(),
            "PAL 25 -> 23.976 with 90s credits difference must still be accepted"
        );
        assert!(
            should_reject_video_fps_ratio(pal_to_ntsc, master_dur, pal_donor_dur + 90.0).is_none(),
            "PAL 25 -> 23.976 with 90s donor recap must still be accepted"
        );

        // Reverse: 23.976 donor vs PAL 25 master (ratio ≈ 0.95904).
        let ntsc_to_pal = (24_000.0 / 1001.0) / 25.0;
        assert!(
            should_reject_video_fps_ratio(ntsc_to_pal, pal_donor_dur, master_dur).is_none(),
            "exact 23.976 -> PAL 25 must be accepted"
        );

        // 24.000 <-> 23.976 (~0.1%) must be accepted AND above FPS_IDENTITY_THRESHOLD.
        let r24: f64 = 24.0 / (24_000.0 / 1001.0); // 1.001
        assert!((r24 - 1.0).abs() > FPS_IDENTITY_THRESHOLD);
        assert!((1.0 / r24 - 1.0).abs() > FPS_IDENTITY_THRESHOLD);
        assert!(should_reject_video_fps_ratio(r24, 2700.0, 2700.0 / r24).is_none());

        // Ratios within 0.005% are identity.
        assert!((1.00003_f64 - 1.0).abs() <= FPS_IDENTITY_THRESHOLD);
    }

    #[test]
    fn cleanup_intermediate_wavs_removes_heavy_wavs_before_remux_and_preserves_synced() {
        let dir = tempfile::tempdir().expect("tempdir");
        let master_anchor = dir.path().join("master_anchor_1.wav");
        let donor_anchor = dir.path().join("donor_anchor_1.wav");
        let donor_dub_2 = dir.path().join("donor_dub_2.wav");
        let donor_dub_3 = dir.path().join("donor_dub_3.wav");
        let synced_2 = dir.path().join("synced_dub_2.mka");
        let synced_3 = dir.path().join("synced_dub_3.eac3");

        for p in [
            &master_anchor,
            &donor_anchor,
            &donor_dub_2,
            &donor_dub_3,
            &synced_2,
            &synced_3,
        ] {
            std::fs::write(p, b"dummy audio payload").unwrap();
        }

        let anchors = super::ExtractedAnchors {
            master_anchor_wav: master_anchor.clone(),
            donor_anchor_wav: donor_anchor.clone(),
        };
        let dubs = vec![
            super::ExtractedDub {
                donor_index: 2,
                wav: donor_dub_2.clone(),
            },
            super::ExtractedDub {
                donor_index: 3,
                wav: donor_dub_3.clone(),
            },
        ];
        let synced = vec![
            super::SyncedDub {
                donor_index: 2,
                wav: synced_2.clone(),
                pre_encoded: true,
                effective_cuts_master_s: Vec::new(),
                master_recap_filled_s: 0.0,
            },
            super::SyncedDub {
                donor_index: 3,
                wav: synced_3.clone(),
                pre_encoded: true,
                effective_cuts_master_s: Vec::new(),
                master_recap_filled_s: 0.0,
            },
        ];

        // With --keep-temp, nothing is removed.
        assert_eq!(
            super::cleanup_intermediate_wavs_before_remux(&anchors, &dubs, &synced, true),
            0
        );
        assert!(master_anchor.exists());
        assert!(donor_anchor.exists());
        assert!(donor_dub_2.exists());
        assert!(donor_dub_3.exists());

        // Normal run: all intermediate WAVs are removed before [7/7], while encoded synced files stay intact.
        assert_eq!(
            super::cleanup_intermediate_wavs_before_remux(&anchors, &dubs, &synced, false),
            4
        );
        assert!(!master_anchor.exists());
        assert!(!donor_anchor.exists());
        assert!(!donor_dub_2.exists());
        assert!(!donor_dub_3.exists());
        assert!(synced_2.exists());
        assert!(synced_3.exists());
    }

    #[test]
    fn build_run_summary_subtracts_master_recap_filled_from_silence_inserted() {
        let cfg = crate::cli::RunConfig {
            master_file: std::path::PathBuf::from("/tmp/master.mkv"),
            donor_file: std::path::PathBuf::from("/tmp/donor.mkv"),
            master_anchor_track: 1,
            donor_anchor_track: 1,
            donor_dub_tracks: vec![2],
            output_file: std::path::PathBuf::from("/tmp/out.mkv"),
            keep_temp: false,
            keep_tail: false,
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            threads: None,
            silence_db: -45.0,
            silence_min_ms: 250,
            anchor_rate: 8000,
            correlation_window_s: 30.0,
            max_drift_s: 120.0,
            max_segment_jump_s: 0.25,
            snap_radius_s: 30.0,
            crossfade_ms: 10,
            smooth_gaps: true,
            fill_recap_from_master: true,
            gap_fill_margin_s: 1.0,
            speech_db: -35.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            pal_pitch_correction: true,
            keep_pitch: false,
            anchor_only_validation: false,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 5,
            fps_mode: crate::cli::FpsMode::Auto,
            keep_master_subs: true,
            include_donor_forced_subs: true,
            donor_subs_explicit: Vec::new(),
        };
        let fps = super::FpsInfo {
            master_fps: 23.976,
            donor_fps: Some(23.976),
            stretch_ratio: None,
            pal_pitch_applied: false,
        };
        let recap_s = 70.188_f64;
        let map = crate::correlation::OffsetMap {
            segments: vec![crate::correlation::Segment {
                master_start_s: 0.0,
                master_end_s: 3420.0,
                donor_offset_s: -(recap_s as f32),
            }],
            master_duration_s: 3420.0,
            anchor_count: 100,
            rejected_count: 2,
            suppressed_jumps: 0,
            valid_master_start_s: recap_s as f32,
            valid_master_end_s: 3420.0,
            boundary_guards: Vec::new(),
        };
        let started = std::time::Instant::now();

        // 1. Recap filled from Master (70.188s): total_silence_inserted_s == 0.0,
        //    silence line omitted, master_recap_filled_s == Some(70.188) + summary line emitted.
        let summary_filled = super::build_run_summary(&cfg, &fps, &map, &[], recap_s, started);
        assert_eq!(summary_filled.total_silence_inserted_s, 0.0);
        assert_eq!(summary_filled.master_recap_filled_s, Some(recap_s));
        let lines_filled = summary_filled.human_lines();
        assert!(
            !lines_filled
                .iter()
                .any(|l| l.starts_with("Total silence inserted:")),
            "silence line must be omitted when entire lead-in was filled from master: {lines_filled:?}"
        );
        assert!(
            lines_filled
                .iter()
                .any(|l| l == "Master recap filled: 70.188s"),
            "expected 'Master recap filled: 70.188s' in {lines_filled:?}"
        );

        // 2. --fill-recap-from-master false (or silence fallback): master_recap_filled_s == 0.0,
        //    total_silence_inserted_s stays 70.188s and master_recap_filled_s is None.
        let mut cfg_disabled = cfg.clone();
        cfg_disabled.fill_recap_from_master = false;
        let summary_silent =
            super::build_run_summary(&cfg_disabled, &fps, &map, &[], 0.0, started);
        assert!((summary_silent.total_silence_inserted_s - 70.188).abs() < 1e-3);
        assert_eq!(summary_silent.master_recap_filled_s, None);
        let lines_silent = summary_silent.human_lines();
        assert!(
            lines_silent
                .iter()
                .any(|l| l == "Total silence inserted: 70.188s"),
            "expected 'Total silence inserted: 70.188s' in {lines_silent:?}"
        );
        assert!(
            !lines_silent
                .iter()
                .any(|l| l.starts_with("Master recap filled:")),
            "Master recap filled line must be omitted on fallback/disabled: {lines_silent:?}"
        );

        // 3. Recap filled (70.188s) + real mid-episode negative gap (3.250s):
        //    only the remaining 3.250s is reported as silence inserted.
        let map_with_gap = crate::correlation::OffsetMap {
            segments: vec![
                crate::correlation::Segment {
                    master_start_s: 0.0,
                    master_end_s: 1200.0,
                    donor_offset_s: -(recap_s as f32),
                },
                crate::correlation::Segment {
                    master_start_s: 1200.0,
                    master_end_s: 3420.0,
                    donor_offset_s: -(recap_s as f32) - 3.250,
                },
            ],
            ..map
        };
        let summary_both =
            super::build_run_summary(&cfg, &fps, &map_with_gap, &[], recap_s, started);
        assert!((summary_both.total_silence_inserted_s - 3.250).abs() < 1e-3);
        assert_eq!(summary_both.master_recap_filled_s, Some(recap_s));
    }
}
