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
use report::{OffsetMapReport, PhaseTimings, RunSummary};
use sync::SyncedDub;
use tempdir::Workspace;

/// Mono anchor PCM buffers streamed directly from FFmpeg `s16le` pipes
/// (zero temporary anchor WAV files written to disk, half the RAM of `Vec<f32>`).
struct AnchorPcm {
    master_samples: Vec<i16>,
    donor_samples: Vec<i16>,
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

/// Compressed local `.mka` cache of one donor dub track stream-copied (`-c:a copy`)
/// during single-pass `[2/7]` extraction inside `$TMPDIR`.
#[derive(Debug, Clone)]
struct CachedMkaDub {
    donor_index: u32,
    mka_path: PathBuf,
    sample_rate: u32,
    channels: u16,
}

/// Donor dub track representation carried from `[2/7]`–`[3/7]` into `[6/7]`.
enum PreparedDubs {
    /// Compressed `.mka` stream-copy caches in `$TMPDIR` (~85–92% smaller than
    /// raw PCM WAV, 0% dub decode CPU in `[2/7]`).
    CachedMka(Vec<CachedMkaDub>),
    /// Fallback raw PCM WAVs (`RawS16Le`/`F32Le`) when a stream cannot be copied
    /// into `.mka` via `-c:a copy` or after on-demand multi-segment extraction.
    ExtractedWav(Vec<ExtractedDub>),
}

impl PreparedDubs {
    fn len(&self) -> usize {
        match self {
            Self::CachedMka(v) => v.len(),
            Self::ExtractedWav(v) => v.len(),
        }
    }

    fn as_cleanup_dubs(&self) -> Vec<ExtractedDub> {
        match self {
            Self::CachedMka(v) => v
                .iter()
                .map(|c| ExtractedDub {
                    donor_index: c.donor_index,
                    wav: c.mka_path.clone(),
                })
                .collect(),
            Self::ExtractedWav(v) => v.clone(),
        }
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

/// RAII cleanup guard for the decoupled `master_subs.mks` cache extracted during
/// `[2/7]`. Always removes the `.mks` file immediately when dropped (both on
/// remux completion and on any early error path).
struct MasterSubsMksGuard(Option<PathBuf>);

impl MasterSubsMksGuard {
    fn as_deref(&self) -> Option<&std::path::Path> {
        self.0.as_deref()
    }
}

impl Drop for MasterSubsMksGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Returns `true` when master subtitles should be stream-copied into a decoupled
/// `<workspace>/master_subs.mks` cache during `[2/7]` so sparse forced subtitle
/// tracks never cause FFmpeg's scheduler to skew video vs Opus interleaving.
fn should_decouple_master_subs(
    cfg: &RunConfig,
    master_subs: &[ffprobe::SubtitleStream],
) -> bool {
    cfg.keep_master_subs
        && !cfg.anchor_only_validation
        && ffmpeg::final_mux_container_format(&cfg.output_file) == Some("matroska")
        && !master_subs.is_empty()
        && master_subs
            .iter()
            .all(ffprobe::SubtitleStream::is_matroska_copyable)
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
    let mut phase_timings = PhaseTimings::default();
    let t_preflight = std::time::Instant::now();
    apply_cfg_overrides(&mut cfg);
    tracing::info!(
        recap = cfg.fill_recap_from_master,
        extended_scenes = cfg.fill_extended_scenes,
        reordered_scenes = cfg.reordered_scenes,
        "effective sync mode"
    );

    // Validate codec × donor channel count before doing any work. Catches
    // "ac3 + 7.1 source" upfront so a config typo fails in <1 s instead of
    // after a 30-minute pipeline run. Probe master audio and (when Matroska
    // output keeps master subs) master subtitle streams in parallel so both
    // anchor codecs and `.mks` eligibility are ready in [2/7] with zero added latency.
    let probe_master_subs = cfg.keep_master_subs
        && !cfg.anchor_only_validation
        && ffmpeg::final_mux_container_format(&cfg.output_file) == Some("matroska");
    let (donor_audio_streams_res, master_audio_streams, master_sub_streams) =
        std::thread::scope(|scope| {
            let d = scope.spawn(|| validate_codec_against_channels(&cfg));
            let m = scope.spawn(|| ffprobe::list_audio_streams(&cfg.master_file).ok());
            let s = scope.spawn(|| {
                if probe_master_subs {
                    ffprobe::list_subtitle_streams(&cfg.master_file).ok()
                } else {
                    None
                }
            });
            (
                d.join()
                    .unwrap_or_else(|_| Err(anyhow!("donor stream validation panicked"))),
                m.join().unwrap_or(None).unwrap_or_default(),
                s.join().unwrap_or(None).unwrap_or_default(),
            )
        });
    let donor_audio_streams =
        donor_audio_streams_res.context("output codec validation failed")?;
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

    let pre_probe_media = probe_media_info_before_extract(&cfg);
    let (_, donor_anchor_in_sr) =
        donor_anchor_stream_meta(&donor_audio_streams, cfg.donor_anchor_track);
    let donor_pre_stretch = plan_donor_anchor_pre_stretch(
        cfg.fps_mode,
        cfg.keep_pitch,
        cfg.anchor_rate,
        donor_anchor_in_sr,
        &pre_probe_media,
    );
    phase_timings.preflight_s = t_preflight.elapsed().as_secs_f64();

    let t_extract_anchors = std::time::Instant::now();
    let extract_detail = match &donor_pre_stretch {
        Some(plan) => format!(
            "master #{} + donor #{} (fused FPS ratio {:.6})",
            cfg.master_anchor_track, cfg.donor_anchor_track, plan.ratio
        ),
        None => format!(
            "master #{} + donor #{}",
            cfg.master_anchor_track, cfg.donor_anchor_track
        ),
    };
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::ExtractAnchors,
        title: "Extracting anchor tracks".into(),
        eta_hint: None,
        detail: Some(extract_detail),
    });
    let master_subs_mks_path = should_decouple_master_subs(&cfg, &master_sub_streams)
        .then(|| workspace.child("master_subs.mks"));
    let master_subs_clear_default = !master_sub_streams
        .iter()
        .any(ffprobe::SubtitleStream::is_default);
    let master_subs_mks_target = master_subs_mks_path.as_deref().map(|out_path| {
        ffmpeg::MasterSubsMksOutput {
            out_path,
            clear_default_flag: master_subs_clear_default,
        }
    });
    let (mut anchors, pre_extracted_dubs, extracted_master_subs_mks) =
        match extract_anchors_and_maybe_dubs(
            &cfg,
            &workspace,
            &master_audio_streams,
            &donor_audio_streams,
            &pre_probe_media,
            donor_pre_stretch.as_ref(),
            master_subs_mks_target,
        )
        .context("anchor extraction failed")
        {
            Ok(triple) => triple,
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::ExtractAnchors,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        };
    let master_subs_mks = MasterSubsMksGuard(extracted_master_subs_mks);
    tracing::info!(
        master_samples = anchors.master_samples.len(),
        donor_samples = anchors.donor_samples.len(),
        sample_rate = anchors.sample_rate,
        single_pass_dubs = pre_extracted_dubs.as_ref().map(PreparedDubs::len).unwrap_or(0),
        donor_fps_fused_ratio = donor_pre_stretch.as_ref().map(|p| format!("{:.6}", p.ratio)),
        "anchors extracted via parallel s16le pipes"
    );
    // Inspect anchor spectral bandwidth and, when `--anchor-rate` was not
    // passed explicitly and low-bandwidth / brickwall audio is detected,
    // decimate both anchor buffers 2× in-place (16 kHz -> 8 kHz) BEFORE [4/7]
    // audio-only FPS probing so:
    // - audio-only FPS detection sees clean 8 kHz audio without high-band
    //   channel-coupling / codec noise on 96k/DVD/VHS sources;
    // - AnchorPcm RAM is cut in half immediately after [2/7].
    let t_bw = std::time::Instant::now();
    let bw_report = audio::bandwidth::evaluate_and_apply_auto_band_limit(
        &mut anchors.master_samples,
        &mut anchors.donor_samples,
        &mut anchors.sample_rate,
        cfg.anchor_rate_explicit,
    );
    let bw_elapsed_ms = t_bw.elapsed().as_secs_f64() * 1000.0;
    tracing::info!(
        master_bw_hz = ?bw_report.master_bw_hz,
        donor_bw_hz = ?bw_report.donor_bw_hz,
        effective_bw_hz = ?bw_report.effective_bw_hz,
        auto_band_limit_applied = bw_report.auto_band_limit_applied,
        original_anchor_rate = bw_report.original_anchor_rate,
        effective_anchor_rate = bw_report.effective_anchor_rate,
        anchor_rate_explicit = cfg.anchor_rate_explicit,
        master_top_db = bw_report
            .master_detail
            .map(|d| format!("{:+.1}", d.top_subband_db)),
        donor_top_db = bw_report
            .donor_detail
            .map(|d| format!("{:+.1}", d.top_subband_db)),
        elapsed_ms = format!("{bw_elapsed_ms:.1}"),
        "anchor bandwidth inspection complete (pre-FPS)"
    );
    if bw_report.auto_band_limit_applied {
        let m_str = bw_report
            .master_bw_hz
            .map(|v| format!("{v:.0} Hz"))
            .unwrap_or_else(|| "n/a".to_string());
        let d_str = bw_report
            .donor_bw_hz
            .map(|v| format!("{v:.0} Hz"))
            .unwrap_or_else(|| "n/a".to_string());
        reporter.emit(PipelineEvent::PhaseNote {
            id: PhaseId::ExtractAnchors,
            line: format!(
                "Auto band-limit: low-bandwidth audio detected (master {m_str}, donor {d_str}) — decimated anchors {} → {} Hz",
                bw_report.original_anchor_rate, bw_report.effective_anchor_rate
            ),
        });
    }
    let anchor_summary = match (&pre_extracted_dubs, &donor_pre_stretch) {
        (Some(PreparedDubs::CachedMka(v)), Some(plan)) => Some(format!(
            "single-pass donor demux (+{} .mka cache(s), donor anchor FPS {:.6} fused)",
            v.len(),
            plan.ratio
        )),
        (Some(PreparedDubs::CachedMka(v)), None) => Some(format!(
            "single-pass donor demux (+{} .mka cache(s))",
            v.len()
        )),
        (Some(PreparedDubs::ExtractedWav(v)), Some(plan)) => Some(format!(
            "single-pass donor demux (+{} dub track(s), donor anchor FPS {:.6} fused)",
            v.len(),
            plan.ratio
        )),
        (Some(PreparedDubs::ExtractedWav(v)), None) => Some(format!(
            "single-pass donor demux (+{} dub track(s))",
            v.len()
        )),
        (None, Some(plan)) => Some(format!("donor anchor FPS {:.6} fused", plan.ratio)),
        (None, None) => None,
    };
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::ExtractAnchors,
        summary: anchor_summary,
    });
    phase_timings.extract_anchors_s = t_extract_anchors.elapsed().as_secs_f64();

    let t_extract_dubs = std::time::Instant::now();
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::ExtractDubs,
        title: format!("Extracting {} dub track(s)", cfg.donor_dub_tracks.len()),
        eta_hint: None,
        detail: Some(format!("{:?}", cfg.donor_dub_tracks)),
    });
    let mut dubs = match pre_extracted_dubs {
        Some(pre) => {
            let total = pre.len().max(1);
            let mode = match &pre {
                PreparedDubs::CachedMka(_) => "single-pass .mka cache",
                PreparedDubs::ExtractedWav(_) => "single-pass WAV",
            };
            reporter.emit(PipelineEvent::PhaseProgress {
                id: PhaseId::ExtractDubs,
                fraction: 1.0,
                detail: Some(format!("{}/{total} tracks ({mode})", pre.len())),
            });
            pre
        }
        None => match extract_dubs(&cfg, &workspace, reporter).context("dub extraction failed") {
            Ok(d) => PreparedDubs::ExtractedWav(d),
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::ExtractDubs,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        },
    };
    tracing::info!(dub_count = dubs.len(), "dubs extracted");
    // Forced subtitle extraction shares the ExtractDubs card — it's another
    // round of donor I/O and runs in well under a second per track.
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
        format!("{} track(s)", dubs.len())
    } else {
        format!(
            "{} track(s) + {} sub(s)",
            dubs.len(),
            donor_selected_subs.len()
        )
    };
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::ExtractDubs,
        summary: Some(summary),
    });
    phase_timings.extract_dubs_s = t_extract_dubs.elapsed().as_secs_f64();

    // Capture compact (~1.44 MiB) pre-decimated 8 kHz probe slices from the
    // native donor anchor BEFORE `fps_normalize_donor` / `build_offset_map_from_buffers`
    // stretches or drops `donor_samples`, eliminating 9 FFmpeg seeks over the
    // multi-GB donor MKV in `probe_dub_to_anchor_offset_with_cache`.
    let native_anchor_probe_cache = if !cfg.anchor_only_validation
        && donor_pre_stretch.is_none()
        && cfg
            .donor_dub_tracks
            .iter()
            .any(|&d| d != cfg.donor_anchor_track)
    {
        let dur_s = pre_probe_media.donor_est_dur_s.unwrap_or_else(|| {
            anchors.donor_samples.len() as f64 / f64::from(anchors.sample_rate.max(1))
        });
        sync::NativeAnchorProbeCache::from_native_anchor(
            &anchors.donor_samples,
            anchors.sample_rate,
            dur_s,
        )
    } else {
        None
    };

    let t_fps_normalize = std::time::Instant::now();
    let mut fps_info = match fps_normalize_donor(
        &cfg,
        &mut anchors,
        &mut dubs,
        &workspace,
        &donor_audio_streams,
        &pre_probe_media,
        donor_pre_stretch.as_ref(),
        reporter,
    )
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
    phase_timings.fps_normalize_s = t_fps_normalize.elapsed().as_secs_f64();

    let t_correlate_total = std::time::Instant::now();
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::Correlate,
        title: "Correlating anchors".into(),
        eta_hint: None,
        detail: Some(format!(
            "window {:.0}s, max-drift {:.0}s",
            cfg.correlation_window_s, cfg.max_drift_s
        )),
    });
    let initial_stretch_ratio_before_corr = fps_info.stretch_ratio;
    let initial_keep_pitch_before_corr = fps_info.keep_pitch;
    let allow_auto_fps_refinement = matches!(cfg.fps_mode, cli::FpsMode::Auto);
    let AnchorPcm {
        master_samples,
        donor_samples,
        sample_rate: anchor_sr,
    } = anchors;
    let mut corr_timings = (0.0_f64, 0.0_f64);
    let initial_corr_result = build_offset_map_from_buffers(
        &cfg,
        &master_samples,
        donor_samples,
        anchor_sr,
        donor_anchor_in_sr,
        &workspace,
        &mut fps_info,
        allow_auto_fps_refinement,
        &mut corr_timings,
        reporter,
    )
    .context("correlation phase failed");
    phase_timings.correlate_sliding_s = corr_timings.0;
    phase_timings.correlate_refine_s = corr_timings.1;

    // Automatic PureResample -> KeepPitch recovery for pitch-preserved PAL/NTSC
    // sources (e.g. 25 fps native series converted to 23.976 fps with pitch
    // preservation): runs ONLY AFTER Level A/B residual drift & wrong-FPS-header
    // correction has already had a chance to fix any speed error in memory.
    // Handles BOTH:
    //   1. Active `PureResample` stretch whose anchor lock degraded (< 80% active
    //      or < 4 kept anchors), AND
    //   2. A `>= 1%` ratio detected by Level A/B whose in-memory `PureResample`
    //      trial failed the fail-safe gate (`pending_keep_pitch_candidate`),
    //      including rescuing a baseline `1.0x` pass that yielded 0 usable anchors.
    // `donor_samples` has already been dropped inside `build_offset_map_from_buffers`,
    // so re-extracting the donor anchor with `atempo` never increases peak RSS.
    let pending_kp = if !cfg.keep_pitch && !fps_info.keep_pitch {
        fps_info.pending_keep_pitch_candidate.take()
    } else {
        fps_info.pending_keep_pitch_candidate = None;
        None
    };

    let run_keep_pitch_attempt =
        |ratio: f64,
         base_fps: FpsInfo,
         reporter: &dyn ProgressReporter|
         -> Result<(
            OffsetMap,
            Vec<SilenceInterval>,
            Vec<Option<sync::MasterAnchorWindow>>,
        )> {
            let (donor_anchor_codec, anchor_in_sr) =
                donor_anchor_stream_meta(&donor_audio_streams, cfg.donor_anchor_track);
            let kp_extract_sr = if bw_report.auto_band_limit_applied {
                bw_report.original_anchor_rate
            } else {
                anchor_sr
            };
            let kp_filter = ffmpeg::build_fps_audio_filter(
                anchor_in_sr,
                ratio,
                ffmpeg::FpsAdjustMethod::KeepPitch,
                Some(kp_extract_sr),
            );
            let est_stretched_dur_s =
                estimate_stretched_duration_s(pre_probe_media.donor_est_dur_s, ratio);
            let mut kp_donor_samples = ffmpeg::extract_anchor_s16le_pipe_with_filter(
                &cfg.donor_file,
                cfg.donor_anchor_track,
                kp_extract_sr,
                Some(4),
                &kp_filter,
                est_stretched_dur_s,
                donor_anchor_codec,
            )
            .context("KeepPitch (atempo) donor anchor re-extraction failed")?;
            if bw_report.auto_band_limit_applied {
                audio::bandwidth::decimate_2x_inplace(&mut kp_donor_samples);
            }
            let mut kp_corr_timings = (0.0_f64, 0.0_f64);
            let mut kp_fps_info = base_fps;
            kp_fps_info.stretch_ratio = Some(ratio);
            kp_fps_info.keep_pitch = true;
            kp_fps_info.pal_pitch_applied = false;
            kp_fps_info.pending_keep_pitch_candidate = None;
            build_offset_map_from_buffers(
                &cfg,
                &master_samples,
                kp_donor_samples,
                anchor_sr,
                donor_anchor_in_sr,
                &workspace,
                &mut kp_fps_info,
                false,
                &mut kp_corr_timings,
                reporter,
            )
            .context("KeepPitch (atempo) retry correlation failed")
        };

    let (offset_map, master_silences, master_anchor_windows) =
        match initial_corr_result {
            Ok((mut offset_map, mut master_silences, mut master_anchor_windows)) => {
                let kp_plan: Option<(f64, Option<PendingKeepPitchCandidate>)> =
                    if let Some(cand) = pending_kp {
                        Some((cand.final_ratio, Some(cand)))
                    } else if should_retry_fps_with_keep_pitch(
                        &fps_info,
                        cfg.keep_pitch,
                        &offset_map,
                    ) {
                        fps_info.stretch_ratio.map(|r| (r, None))
                    } else {
                        None
                    };

                if let Some((ratio, pending_cand)) = kp_plan {
                    let t_kp_retry = std::time::Instant::now();
                    let pure_kept = offset_map.anchor_count;
                    let pure_total = offset_map.anchor_count + offset_map.rejected_count;
                    let pure_active = active_anchors(&offset_map);
                    let pure_ratio_pct = active_kept_ratio(&offset_map) * 100.0;
                    if let Some(cand) = pending_cand {
                        tracing::warn!(
                            source = cand.source.as_str(),
                            snap_label = cand.snap_label.unwrap_or("continuous"),
                            baseline_kept = pure_kept,
                            baseline_active = pure_active,
                            baseline_ratio_pct = format!("{pure_ratio_pct:.1}%"),
                            ratio = format!("{ratio:.6}"),
                            "Level A/B PureResample trial failed gate on detected ratio {ratio:.6} — retrying donor anchor with KeepPitch (atempo) for pitch-preserved PAL/NTSC source"
                        );
                    } else {
                        tracing::warn!(
                            pure_kept,
                            pure_active,
                            pure_total,
                            pure_ratio_pct = format!("{pure_ratio_pct:.1}%"),
                            ratio = format!("{ratio:.6}"),
                            "PureResample (asetrate) anchor lock degraded ({pure_kept}/{pure_active} active = {pure_ratio_pct:.1}%) — retrying donor anchor with KeepPitch (atempo) for pitch-preserved PAL/NTSC source"
                        );
                    }
                    match run_keep_pitch_attempt(ratio, fps_info, reporter) {
                        Ok((kp_map, kp_silences, kp_windows)) => {
                            let kp_kept = kp_map.anchor_count;
                            let kp_total = kp_map.anchor_count + kp_map.rejected_count;
                            let kp_active = active_anchors(&kp_map);
                            let kp_ratio_pct = active_kept_ratio(&kp_map) * 100.0;
                            let promote = if pending_cand.is_some() {
                                should_accept_pending_keep_pitch_candidate(
                                    Some(&offset_map),
                                    &kp_map,
                                )
                            } else {
                                should_accept_keep_pitch_retry(&offset_map, &kp_map)
                            };
                            if promote {
                                let note = if let Some(cand) = pending_cand {
                                    let snap_desc = cand.snap_label.unwrap_or("continuous");
                                    format!(
                                        "Auto FPS correction promoted to KeepPitch (atempo) via {}: ratio {ratio:.6} ({snap_desc}), {pure_kept}/{pure_active} ({pure_ratio_pct:.1}%) -> {kp_kept}/{kp_active} ({kp_ratio_pct:.1}%) active anchors kept (pitch-preserved PAL/NTSC source)",
                                        cand.source.as_str()
                                    )
                                } else {
                                    format!(
                                        "Auto-switched FPS stretch PureResample (asetrate) -> KeepPitch (atempo): {pure_kept}/{pure_active} ({pure_ratio_pct:.1}%) -> {kp_kept}/{kp_active} ({kp_ratio_pct:.1}%) active anchors kept (pitch-preserved PAL/NTSC source)"
                                    )
                                };
                                tracing::info!(
                                    pure_kept,
                                    pure_active,
                                    pure_total,
                                    pure_ratio_pct = format!("{pure_ratio_pct:.1}%"),
                                    kp_kept,
                                    kp_active,
                                    kp_total,
                                    kp_ratio_pct = format!("{kp_ratio_pct:.1}%"),
                                    ratio = format!("{ratio:.6}"),
                                    "{note}"
                                );
                                reporter.emit(PipelineEvent::PhaseNote {
                                    id: PhaseId::Correlate,
                                    line: note,
                                });
                                offset_map = kp_map;
                                master_silences = kp_silences;
                                master_anchor_windows = kp_windows;
                                if let Some(cand) = pending_cand {
                                    apply_pending_keep_pitch_candidate_promotion(
                                        &mut fps_info,
                                        cand,
                                        &offset_map,
                                    );
                                } else {
                                    apply_keep_pitch_promotion(&mut fps_info);
                                }
                            } else {
                                tracing::info!(
                                    pure_kept,
                                    pure_active,
                                    pure_total,
                                    pure_ratio_pct = format!("{pure_ratio_pct:.1}%"),
                                    kp_kept,
                                    kp_active,
                                    kp_total,
                                    kp_ratio_pct = format!("{kp_ratio_pct:.1}%"),
                                    "KeepPitch (atempo) retry did not pass promotion gate — keeping original result"
                                );
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                error = %e,
                                "KeepPitch (atempo) retry failed — keeping original result"
                            );
                        }
                    }
                    phase_timings.correlate_keep_pitch_retry_s =
                        t_kp_retry.elapsed().as_secs_f64();
                }
                (offset_map, master_silences, master_anchor_windows)
            }
            Err(initial_err) => {
                if let Some(cand) = pending_kp {
                    let t_kp_retry = std::time::Instant::now();
                    let ratio = cand.final_ratio;
                    tracing::warn!(
                        source = cand.source.as_str(),
                        snap_label = cand.snap_label.unwrap_or("continuous"),
                        ratio = format!("{ratio:.6}"),
                        "Baseline 1.0x correlation yielded no usable anchors, but Level A/B detected ratio {ratio:.6} — attempting KeepPitch (atempo) rescue"
                    );
                    let rescue = run_keep_pitch_attempt(ratio, fps_info, reporter);
                    phase_timings.correlate_keep_pitch_retry_s =
                        t_kp_retry.elapsed().as_secs_f64();
                    match rescue {
                        Ok((kp_map, kp_silences, kp_windows))
                            if should_accept_pending_keep_pitch_candidate(None, &kp_map) =>
                        {
                            let kp_kept = kp_map.anchor_count;
                            let kp_active = active_anchors(&kp_map);
                            let kp_ratio_pct = active_kept_ratio(&kp_map) * 100.0;
                            let snap_desc = cand.snap_label.unwrap_or("continuous");
                            let note = format!(
                                "Auto FPS correction rescued with KeepPitch (atempo) via {}: ratio {ratio:.6} ({snap_desc}), 0 -> {kp_kept}/{kp_active} ({kp_ratio_pct:.1}%) active anchors kept (pitch-preserved PAL/NTSC source)",
                                cand.source.as_str()
                            );
                            tracing::info!(
                                kp_kept,
                                kp_active,
                                kp_ratio_pct = format!("{kp_ratio_pct:.1}%"),
                                ratio = format!("{ratio:.6}"),
                                "{note}"
                            );
                            reporter.emit(PipelineEvent::PhaseNote {
                                id: PhaseId::Correlate,
                                line: note,
                            });
                            apply_pending_keep_pitch_candidate_promotion(
                                &mut fps_info,
                                cand,
                                &kp_map,
                            );
                            (kp_map, kp_silences, kp_windows)
                        }
                        Ok((kp_map, _, _)) => {
                            tracing::warn!(
                                kp_kept = kp_map.anchor_count,
                                kp_active = active_anchors(&kp_map),
                                ratio = format!("{ratio:.6}"),
                                "KeepPitch (atempo) rescue did not pass promotion gate — aborting correlation"
                            );
                            reporter.emit(PipelineEvent::PhaseFailed {
                                id: PhaseId::Correlate,
                                error: format!("{initial_err:#}"),
                            });
                            return Err(initial_err);
                        }
                        Err(kp_err) => {
                            tracing::warn!(
                                error = %kp_err,
                                "KeepPitch (atempo) rescue failed — aborting correlation"
                            );
                            reporter.emit(PipelineEvent::PhaseFailed {
                                id: PhaseId::Correlate,
                                error: format!("{initial_err:#}"),
                            });
                            return Err(initial_err);
                        }
                    }
                } else {
                    reporter.emit(PipelineEvent::PhaseFailed {
                        id: PhaseId::Correlate,
                        error: format!("{initial_err:#}"),
                    });
                    return Err(initial_err);
                }
            }
        };
    // Master anchor PCM is no longer needed once [5/7] (and any KeepPitch retry) finishes.
    drop(master_samples);

    // Reconcile the rare `ExtractedWav` fallback path at most ONCE with the final
    // `(stretch_ratio, keep_pitch)` so dubs are never double-resampled.
    // (`PreparedDubs::CachedMka` caches are raw stream copies stretched in a single
    // pass inside `[6-7/7]` via `DonorDubPipe` / `WindowedDonorPipe`.)
    let fps_ratio_changed = match (initial_stretch_ratio_before_corr, fps_info.stretch_ratio) {
        (None, None) => false,
        (Some(a), Some(b)) => (a - b).abs() > 1e-9,
        _ => true,
    };
    if fps_ratio_changed || fps_info.keep_pitch != initial_keep_pitch_before_corr {
        if let PreparedDubs::ExtractedWav(ref mut wavs) = dubs {
            let res = if initial_stretch_ratio_before_corr.is_none() {
                if let Some(final_ratio) = fps_info.stretch_ratio {
                    run_dubs_fps_adjust(
                        &cfg,
                        wavs,
                        &workspace,
                        reporter,
                        final_ratio,
                        fps_info.keep_pitch,
                    )
                    .context("post-correlation dub FPS drift adjustment failed")
                } else {
                    Ok(())
                }
            } else {
                reextract_dub_wavs_with_fps(
                    &cfg,
                    wavs,
                    &workspace,
                    &donor_audio_streams,
                    fps_info.stretch_ratio,
                    fps_info.keep_pitch,
                )
                .context("re-extract dub WAVs with final FPS ratio failed")
            };
            if let Err(e) = res {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::Correlate,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        }
    }
    log_offset_map(&offset_map, cfg.keep_tail);
    for ext in offset_map.accepted_extended_jumps() {
        let note = format!(
            "Extended cut jump accepted: {:+.3}s at {} (--fill-extended-scenes)",
            ext.delta_s,
            report::format_timestamp_tenths(f64::from(ext.master_time_s))
        );
        tracing::info!(
            delta_s = format!("{:+.3}", ext.delta_s),
            master_time_s = format!("{:.3}", ext.master_time_s),
            coherent_windows = ext.window_count,
            "{note}"
        );
        reporter.emit(PipelineEvent::PhaseNote {
            id: PhaseId::Correlate,
            line: note,
        });
    }
    // Probe for systematic Donor Dub <-> Donor Anchor inter-track offsets (e.g.
    // a dub muxed +380 ms behind the donor's own English anchor). Both streams
    // are read in the NATIVE donor time domain from `cfg.donor_file` and then
    // converted into the OffsetMap's time domain via `effective_fps_stretch_ratio`
    // when FPS stretch is active. Skipped with zero I/O for `--anchor-only-validation`
    // or when `dub_track == donor_anchor_track`.
    let mut dub_track_offsets = std::collections::BTreeMap::new();
    let mut dub_track_probe_reports = std::collections::BTreeMap::new();
    if !cfg.anchor_only_validation {
        let donor_native_dur_s = pre_probe_media
            .donor_est_dur_s
            .or_else(|| ffprobe::probe_duration_s(&cfg.donor_file).ok().flatten())
            .unwrap_or(0.0);
        for &dub_idx in &cfg.donor_dub_tracks {
            if dub_idx == cfg.donor_anchor_track {
                continue;
            }
            let track_sr = donor_audio_streams
                .iter()
                .find(|s| s.index == dub_idx)
                .and_then(|s| s.sample_rate.parse::<u32>().ok())
                .filter(|&sr| sr > 0)
                .unwrap_or(48_000);
            let eff_fps_ratio = fps_info
                .stretch_ratio
                .map(|ratio| {
                    let method = ffmpeg::select_fps_adjust_method(ratio, fps_info.keep_pitch);
                    ffmpeg::effective_fps_stretch_ratio(track_sr, ratio, method)
                })
                .unwrap_or(1.0);
            let cached_dub_mka = match &dubs {
                PreparedDubs::CachedMka(list) => list
                    .iter()
                    .find(|c| c.donor_index == dub_idx)
                    .map(|c| c.mka_path.as_path()),
                PreparedDubs::ExtractedWav(_) => None,
            };
            if let Some((est, probe_report)) = sync::probe_dub_to_anchor_offset_with_cache(
                &cfg.donor_file,
                cfg.donor_anchor_track,
                dub_idx,
                donor_native_dur_s,
                eff_fps_ratio,
                cached_dub_mka,
                native_anchor_probe_cache.as_ref(),
            ) {
                let note = if est.drift_ppm().abs() >= 0.5 {
                    format!(
                        "Donor dub #{dub_idx} vs anchor #{} offset: {:+.1} ms ({:+.1} ppm drift, {}/{} probes) — auto-compensated",
                        cfg.donor_anchor_track,
                        est.median_offset_s * 1000.0,
                        est.drift_ppm(),
                        est.inlier_count,
                        est.probe_count
                    )
                } else {
                    format!(
                        "Donor dub #{dub_idx} vs anchor #{} offset: {:+.1} ms ({}/{} probes) — auto-compensated",
                        cfg.donor_anchor_track,
                        est.median_offset_s * 1000.0,
                        est.inlier_count,
                        est.probe_count
                    )
                };
                reporter.emit(PipelineEvent::PhaseNote {
                    id: PhaseId::Correlate,
                    line: note,
                });
                dub_track_offsets.insert(dub_idx, est);
                dub_track_probe_reports.insert(dub_idx, probe_report);
            }
        }
    }

    drop(native_anchor_probe_cache);
    correlation::gcc_phat::clear_fft_planner_cache();
    correlation::gcc_phat::purge_allocator_memory();
    let correlate_summary = match fps_info.drift_refinement {
        Some(ref info) => {
            if (info.final_ratio - 1.0).abs() < 1e-6 {
                format!(
                    "{} segment(s), {} anchors kept (auto FPS reset to 1.000000 from {:.6})",
                    offset_map.segments.len(),
                    offset_map.anchor_count,
                    info.initial_ratio
                )
            } else {
                format!(
                    "{} segment(s), {} anchors kept (auto drift ratio {:.6})",
                    offset_map.segments.len(),
                    offset_map.anchor_count,
                    info.final_ratio
                )
            }
        }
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
    phase_timings.correlate_total_s = t_correlate_total.elapsed().as_secs_f64();

    let t_splice_and_remux = std::time::Instant::now();
    let master_anchor_channels = master_audio_streams
        .iter()
        .find(|s| s.index == cfg.master_anchor_track)
        .map(|s| s.channels)
        .filter(|&c| c > 0);
    let splice_cfg = sync::SpliceConfig {
        silence_db: cfg.silence_db,
        silence_min_ms: cfg.silence_min_ms,
        snap_radius_s: cfg.snap_radius_s,
        crossfade_ms: cfg.crossfade_ms,
        smooth_gaps: cfg.smooth_gaps,
        fill_recap_from_master: cfg.fill_recap_from_master,
        fill_extended_scenes: cfg.fill_extended_scenes,
        reordered_scenes: cfg.reordered_scenes,
        master_recap_source: Some(sync::applier::MasterRecapSource {
            master_file: cfg.master_file.clone(),
            master_anchor_track: cfg.master_anchor_track,
            master_channels: master_anchor_channels,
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
        dub_track_offsets: dub_track_offsets.clone(),
    };

    let total_duration_s = offset_map.master_duration_s as f64;
    let use_fused_mux = dubs.len() == 1 && !cfg.no_fused_mux;
    let splice_diag_lines = report::format_splice_header_diagnostics(&offset_map);

    let synced = if use_fused_mux {
        reporter.emit(PipelineEvent::PhaseStarted {
            id: PhaseId::SpliceAndRemux,
            title: "Splicing, encoding and muxing final MKV".into(),
            eta_hint: None,
            detail: Some(format!(
                "single-pass master video copy + 1 dub {}",
                cfg.dub_codec.as_token().to_uppercase()
            )),
        });
        for line in &splice_diag_lines {
            reporter.emit(PipelineEvent::PhaseNote {
                id: PhaseId::SpliceAndRemux,
                line: line.clone(),
            });
        }
        let fused_res = run_fused_splice_and_remux(
            &cfg,
            &dubs,
            &offset_map,
            &master_silences,
            &splice_cfg,
            &fps_info,
            &donor_selected_subs,
            master_subs_mks.as_deref(),
            master_sub_streams.len(),
            &workspace,
            total_duration_s,
            reporter,
        );
        // Clean up decoupled `master_subs.mks` immediately after fused remux
        // finishes (both on success and before returning on error).
        drop(master_subs_mks);
        let one_synced = match fused_res {
            Ok(s) => s,
            Err(e) => {
                reporter.emit(PipelineEvent::PhaseFailed {
                    id: PhaseId::SpliceAndRemux,
                    error: format!("{e:#}"),
                });
                return Err(e);
            }
        };
        let no_anchor_wavs = ExtractedAnchors {
            master_anchor_wav: PathBuf::new(),
            donor_anchor_wav: PathBuf::new(),
        };
        let cleanup_dubs = dubs.as_cleanup_dubs();
        let synced_vec = vec![one_synced];
        cleanup_intermediate_wavs_before_remux(
            &no_anchor_wavs,
            &cleanup_dubs,
            &synced_vec,
            cfg.keep_temp,
        );
        tracing::info!(
            out = %cfg.output_file.display(),
            "single-pass fused [6-7/7] splice + encode + MKV mux complete"
        );
        reporter.emit(PipelineEvent::PhaseFinished {
            id: PhaseId::SpliceAndRemux,
            summary: Some(format!("wrote {}", cfg.output_file.display())),
        });
        synced_vec
    } else {
        reporter.emit(PipelineEvent::PhaseStarted {
            id: PhaseId::Splice,
            title: "Splicing dubs onto master timeline".into(),
            eta_hint: None,
            detail: Some(format!("{} track(s)", dubs.len())),
        });
        for line in &splice_diag_lines {
            reporter.emit(PipelineEvent::PhaseNote {
                id: PhaseId::Splice,
                line: line.clone(),
            });
        }
        let synced = match &dubs {
            PreparedDubs::CachedMka(cached) if offset_map.segments.len() == 1 => {
                // Fast-Path (`Segments == 1`): decode local `$TMPDIR/donor_dub_<track>.mka`
                // from `t = 0` via `DonorDubPipe` in 64 KiB chunks directly into `PipeAudioEncoder`,
                // running decode and encode in parallel across separate CPU cores with 0 PCM WAV on disk.
                let pipe_tracks: Vec<sync::DirectPipeDubTrack> = cached
                    .iter()
                    .map(|c| resolve_live_mka_dub_track(&cfg, c))
                    .collect();
                let decode_threads = cfg
                    .threads
                    .map(|n| (n as u32).clamp(1, 4))
                    .or(Some(2));
                match sync::apply_to_dubs_direct_pipe(
                    &pipe_tracks,
                    &offset_map,
                    workspace.path(),
                    &splice_cfg,
                    fps_info.stretch_ratio,
                    fps_info.keep_pitch,
                    decode_threads,
                    reporter,
                )
                .context("sync application failed (local pipe fast-path)")
                {
                    Ok(s) => s,
                    Err(e) => {
                        reporter.emit(PipelineEvent::PhaseFailed {
                            id: PhaseId::Splice,
                            error: format!("{e:#}"),
                        });
                        return Err(e);
                    }
                }
            }
            PreparedDubs::CachedMka(cached) => {
                // Multi-segment 100% streaming path (`Segments > 1`):
                // Stream each local `$TMPDIR/donor_dub_<track>.mka` via re-seekable
                // `WindowedDonorPipe` (`< 2 MiB` ring RAM + direct `.mka` `-ss` re-seek on
                // backward or > 30 s jumps) directly into `PipeAudioEncoder` with JIT
                // `per-dub fallback` resolution and 0 bytes of `.wav` ever created on disk.
                let pipe_tracks: Vec<sync::DirectPipeDubTrack> = cached
                    .iter()
                    .map(|c| resolve_live_mka_dub_track(&cfg, c))
                    .collect();
                let decode_threads = cfg
                    .threads
                    .map(|n| (n as u32).clamp(1, 4))
                    .or(Some(2));
                match sync::apply_to_dubs_multi_segment_pipe(
                    &pipe_tracks,
                    &offset_map,
                    &master_silences,
                    workspace.path(),
                    &splice_cfg,
                    fps_info.stretch_ratio,
                    fps_info.keep_pitch,
                    decode_threads,
                    reporter,
                )
                .context("sync application failed (multi-segment re-seekable windowed pipe)")
                {
                    Ok(s) => s,
                    Err(e) => {
                        reporter.emit(PipelineEvent::PhaseFailed {
                            id: PhaseId::Splice,
                            error: format!("{e:#}"),
                        });
                        return Err(e);
                    }
                }
            }
            PreparedDubs::ExtractedWav(wavs) => match sync::apply_to_dubs(
                wavs,
                &offset_map,
                &master_silences,
                workspace.path(),
                &splice_cfg,
                reporter,
            )
            .context("sync application failed")
            {
                Ok(s) => s,
                Err(e) => {
                    reporter.emit(PipelineEvent::PhaseFailed {
                        id: PhaseId::Splice,
                        error: format!("{e:#}"),
                    });
                    return Err(e);
                }
            },
        };
        tracing::info!(count = synced.len(), "dubs synced");
        reporter.emit(PipelineEvent::PhaseFinished {
            id: PhaseId::Splice,
            summary: Some(format!("{} track(s)", synced.len())),
        });

        // Free any remaining intermediate WAVs / `.mka` caches before spawning the
        // [7/7] FFmpeg remux so Android kernel page cache is immediately available
        // for the final MKV mux.
        let no_anchor_wavs = ExtractedAnchors {
            master_anchor_wav: PathBuf::new(),
            donor_anchor_wav: PathBuf::new(),
        };
        let cleanup_dubs = dubs.as_cleanup_dubs();
        cleanup_intermediate_wavs_before_remux(&no_anchor_wavs, &cleanup_dubs, &synced, cfg.keep_temp);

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
        let remux_res = remux_final(
            &cfg,
            &synced,
            total_duration_s,
            reporter,
            &donor_selected_subs,
            master_subs_mks.as_deref(),
            &offset_map,
            &workspace,
        )
        .context("remux phase failed");
        // Clean up decoupled `master_subs.mks` immediately after remux finishes
        // (both on success and on error).
        drop(master_subs_mks);
        if let Err(e) = remux_res {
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
        synced
    };
    phase_timings.splice_and_remux_s = t_splice_and_remux.elapsed().as_secs_f64();

    let master_recap_filled_s = synced
        .first()
        .map(|d| d.master_recap_filled_s)
        .unwrap_or(0.0);
    let master_filled_intervals = synced
        .first()
        .map(|d| d.master_filled_intervals.clone())
        .unwrap_or_default();
    let primary_dub_offset = synced
        .first()
        .and_then(|d| dub_track_offsets.get(&d.donor_index))
        .copied();
    let primary_dub_probe_report = synced
        .first()
        .and_then(|d| dub_track_probe_reports.remove(&d.donor_index));
    let mut summary = build_run_summary(
        &cfg,
        &fps_info,
        &offset_map,
        &master_silences,
        master_recap_filled_s,
        master_filled_intervals,
        started,
    );
    summary.dub_to_anchor_offset_ms = primary_dub_offset.map(|o| o.median_offset_s * 1000.0);
    summary.dub_to_anchor_drift_ppm = primary_dub_offset
        .map(|o| o.drift_ppm())
        .filter(|p| p.abs() >= 0.5);
    summary.master_bw_hz = bw_report.master_bw_hz;
    summary.donor_bw_hz = bw_report.donor_bw_hz;
    summary.auto_band_limit_applied = bw_report.auto_band_limit_applied;
    summary.effective_anchor_rate = Some(bw_report.effective_anchor_rate);
    tracing::info!(
        preflight_s = format!("{:.2}", phase_timings.preflight_s),
        extract_anchors_s = format!("{:.2}", phase_timings.extract_anchors_s),
        extract_dubs_s = format!("{:.2}", phase_timings.extract_dubs_s),
        fps_normalize_s = format!("{:.2}", phase_timings.fps_normalize_s),
        correlate_sliding_s = format!("{:.2}", phase_timings.correlate_sliding_s),
        correlate_refine_s = format!("{:.2}", phase_timings.correlate_refine_s),
        correlate_kp_retry_s = format!("{:.2}", phase_timings.correlate_keep_pitch_retry_s),
        correlate_total_s = format!("{:.2}", phase_timings.correlate_total_s),
        splice_and_remux_s = format!("{:.2}", phase_timings.splice_and_remux_s),
        total_s = format!("{:.2}", summary.elapsed_s),
        "phase timings breakdown"
    );
    summary.phase_timings_s = Some(phase_timings);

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
        if let Some(probe_report) = primary_dub_probe_report {
            report.set_dub_to_anchor_probe(probe_report);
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
    master_filled_intervals: Vec<report::MasterFilledInterval>,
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
    let mut fallback_boundaries_master_s = Vec::new();
    let mut lead_in_silence_s = 0.0_f32;
    let mut interior_silence_s = 0.0_f32;
    let mut tail_silence_s = 0.0_f32;
    let is_non_linear = map.is_non_linear();
    if let Some(first) = map.segments.first() {
        let mut lead_in_silence = (-first.donor_offset_s).max(0.0);
        if is_non_linear && first.master_start_s > 0.05 {
            lead_in_silence = lead_in_silence.max(first.master_start_s);
        }
        if cfg.fill_recap_from_master {
            if let Some(intro_end) = map.donor_intro_end_master_s {
                lead_in_silence = lead_in_silence.max(intro_end);
            }
        }
        if lead_in_silence > 0.0 {
            lead_in_silence_s = lead_in_silence.min(map.master_duration_s);
        }
    }
    if is_non_linear && !cfg.keep_tail {
        if let Some(last) = map.segments.last() {
            let tail_gap = (map.master_duration_s - last.master_end_s).max(0.0);
            if tail_gap >= 0.20 {
                tail_silence_s = tail_gap;
            }
        }
    }
    if map.segments.len() >= 2 {
        let radius = f64::from(cfg.snap_radius_s);
        for i in 0..map.segments.len() - 1 {
            let delta = f64::from(map.segments[i + 1].donor_offset_s)
                - f64::from(map.segments[i].donor_offset_s);
            let needed = delta.abs();
            if map.boundary_has_independent_edges(i) {
                let w_gap = (map.segments[i + 1].master_start_s - map.segments[i].master_end_s)
                    .max(0.0);
                if w_gap >= 0.20 {
                    interior_silence_s += w_gap;
                }
            } else if is_non_linear {
                let w_gap = (map.segments[i + 1].master_start_s - map.segments[i].master_end_s)
                    .max(0.0);
                if w_gap >= 0.20 {
                    interior_silence_s += w_gap;
                } else if delta < 0.0 {
                    // Closed continuous-offset bridge with micro negative delta (`<= 150 ms`):
                    // applier inserts `|delta|` inside the snapped silence.
                    interior_silence_s += needed as f32;
                }
            } else if delta < 0.0 {
                // Legacy linear mode: silence inserted only when donor falls behind master (Δ < 0).
                interior_silence_s += needed as f32;
            }
            if sync::applier::best_master_silence_for_boundary(map, i, master_silences, radius)
                .is_some()
            {
                master_snap_count += 1;
            } else {
                fallback_required_count += 1;
                fallback_boundaries_master_s.push(map.segments[i].master_end_s);
            }
        }
    }

    let mut total_silence_inserted_s = if !master_filled_intervals.is_empty() {
        let recap_filled: f32 = master_filled_intervals
            .iter()
            .filter(|iv| iv.kind == "recap")
            .map(|iv| iv.duration_s as f32)
            .sum();
        let extra_filled: f32 = master_filled_intervals
            .iter()
            .filter(|iv| iv.kind == "extra" || iv.kind == "ambience")
            .map(|iv| iv.duration_s as f32)
            .sum();
        // When dub speech-tail protection extends a dubbed segment's exit edge by up to
        // 1.20 s into an adjacent `extra`/`ambience` gap, `[g0 .. iv.start_s]` is filled
        // by active PT-BR dubbing (not digital silence!) and `[iv.start_s .. g1]` is filled
        // by Master audio — credit that extended dub tail so it isn't miscounted as silence.
        let mut dub_tail_filled: f32 = 0.0;
        if map.segments.len() >= 2 && (is_non_linear || map.segments.iter().enumerate().any(|(i, _)| i + 1 < map.segments.len() && map.boundary_has_independent_edges(i))) {
            for i in 0..map.segments.len() - 1 {
                let g0 = f64::from(map.segments[i].master_end_s);
                let g1 = f64::from(map.segments[i + 1].master_start_s);
                if g1 - g0 >= 0.20 {
                    if let Some(iv) = master_filled_intervals.iter().find(|iv| {
                        (iv.kind == "extra" || iv.kind == "ambience")
                            && iv.start_s > g0 + 0.005
                            && iv.start_s <= g0 + 1.25
                            && iv.start_s < g1
                            && iv.end_s >= g1 - 0.15
                    }) {
                        dub_tail_filled += (iv.start_s - g0) as f32;
                    }
                }
            }
        }
        let tail_filled: f32 = master_filled_intervals
            .iter()
            .filter(|iv| iv.kind == "tail")
            .map(|iv| iv.duration_s as f32)
            .sum();
        (lead_in_silence_s - recap_filled).max(0.0)
            + (interior_silence_s - extra_filled - dub_tail_filled).max(0.0)
            + (tail_silence_s - tail_filled).max(0.0)
    } else {
        (lead_in_silence_s + interior_silence_s + tail_silence_s - master_recap_filled_s as f32)
            .max(0.0)
    };
    if total_silence_inserted_s < 0.0005 {
        total_silence_inserted_s = 0.0;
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
        forced_donor_fps: cfg.fps_mode.forced_donor_fps(),
        audio_fps_detected: fps.audio_fps_detected,
        initial_fps_ratio: fps.drift_refinement.map(|d| d.initial_ratio),
        drift_residual_slope: fps.drift_refinement.map(|d| d.measured_slope),
        drift_snap_label: fps
            .drift_refinement
            .and_then(|d| d.snap_label.map(str::to_owned)),
        drift_correction_source: fps
            .drift_refinement
            .map(|d| d.source.as_str().to_owned()),
        anchor_only_validation: cfg.anchor_only_validation,
        total_anchors,
        kept_anchors: map.anchor_count,
        rejected_anchors: map.rejected_count,
        rejected_breakdown: map.diagnostics.rejected_breakdown,
        rejected_windows: report::build_rejected_window_rows(map),
        suppressed_jumps: report::build_suppressed_jump_rows(map),
        segments: map.segments.len(),
        reordered_segments: map.reordered_scenes().len(),
        low_confidence_pct,
        max_jump_s,
        max_jump_at_master_s,
        master_snap_count,
        fallback_required_count,
        fallback_boundaries_master_s,
        total_silence_inserted_s,
        master_recap_filled_s,
        master_filled_intervals,
        master_file: Some(cfg.master_file.to_string_lossy().into_owned()),
        donor_file: Some(cfg.donor_file.to_string_lossy().into_owned()),
        master_anchor_track: Some(cfg.master_anchor_track),
        donor_anchor_track: Some(cfg.donor_anchor_track),
        donor_dub_tracks: Some(cfg.donor_dub_tracks.clone()),
        dub_to_anchor_offset_ms: None,
        dub_to_anchor_drift_ppm: None,
        master_bw_hz: None,
        donor_bw_hz: None,
        auto_band_limit_applied: false,
        effective_anchor_rate: Some(cfg.anchor_rate),
        output_file: cfg.output_file.clone(),
        elapsed_s: started.elapsed().as_secs_f64(),
        phase_timings_s: None,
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

/// Shift extracted donor subtitle tracks through `offset_map` and write each
/// synced `.srt` into `workspace`. Shared by both single-pass fused `[6-7/7]`
/// and classic two-stage `[7/7]` remuxing.
fn prepare_donor_synced_subs(
    donor_selected_subs: &[ExtractedDonorSub],
    offset_map: &OffsetMap,
    workspace: &Workspace,
) -> Result<Vec<ffmpeg::DonorSyncedSub>> {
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
    Ok(donor_synced_subs)
}

/// Thin progress-tracking adapter wrapping [`ffmpeg::PipeFusedMuxEncoder`] so
/// single-pass `[6-7/7]` emits smooth 1% progress updates without needing a
/// separate stdout progress pipe.
struct FusedProgressSink<'a, S: audio::wav::PcmBlockSink> {
    inner: S,
    channels: usize,
    total_frames: u64,
    written_frames: u64,
    last_pct: i32,
    reporter: &'a dyn ProgressReporter,
}

impl<'a, S: audio::wav::PcmBlockSink> FusedProgressSink<'a, S> {
    fn new(
        inner: S,
        channels: usize,
        total_frames: u64,
        reporter: &'a dyn ProgressReporter,
    ) -> Self {
        Self {
            inner,
            channels: channels.max(1),
            total_frames: total_frames.max(1),
            written_frames: 0,
            last_pct: -1,
            reporter,
        }
    }

    fn advance(&mut self, frames: usize) {
        self.written_frames = self.written_frames.saturating_add(frames as u64);
        let frac = (self.written_frames as f64 / self.total_frames as f64).clamp(0.0, 1.0) as f32;
        let pct = (frac * 100.0) as i32;
        if pct > self.last_pct {
            self.last_pct = pct;
            self.reporter.emit(PipelineEvent::PhaseProgress {
                id: PhaseId::SpliceAndRemux,
                fraction: frac,
                detail: None,
            });
        }
    }
}

impl<S: audio::wav::PcmBlockSink> audio::wav::PcmBlockSink for FusedProgressSink<'_, S> {
    fn write_raw_le_f32_bytes(&mut self, bytes: &[u8]) -> crate::error::Result<()> {
        self.inner.write_raw_le_f32_bytes(bytes)?;
        self.advance(bytes.len() / (4 * self.channels));
        Ok(())
    }

    fn write_raw_s16le_bytes(&mut self, bytes: &[u8]) -> crate::error::Result<()> {
        self.inner.write_raw_s16le_bytes(bytes)?;
        self.advance(bytes.len() / (2 * self.channels));
        Ok(())
    }

    fn write_samples(&mut self, samples: &[f32]) -> crate::error::Result<()> {
        self.inner.write_samples(samples)?;
        self.advance(samples.len() / self.channels);
        Ok(())
    }

    fn write_silence_frames(&mut self, frame_count: usize) -> crate::error::Result<()> {
        self.inner.write_silence_frames(frame_count)?;
        self.advance(frame_count);
        Ok(())
    }

    fn finalize(self) -> crate::error::Result<()> {
        let reporter = self.reporter;
        self.inner.finalize()?;
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::SpliceAndRemux,
            fraction: 1.0,
            detail: None,
        });
        Ok(())
    }
}

/// Build [`ffmpeg::FusedMuxConfig`] mirroring `remux_final`'s stream mapping,
/// metadata, bitrate resolution, and subtitle handling for a single dub track.
fn build_fused_mux_config(
    cfg: &RunConfig,
    donor_index: u32,
    fallback_channels: u32,
    master_subs_mks: Option<&std::path::Path>,
    master_sub_count: Option<usize>,
    donor_synced_subs: Vec<ffmpeg::DonorSyncedSub>,
) -> Result<ffmpeg::FusedMuxConfig> {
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

    let donor_meta = donor_streams.iter().find(|d| d.index == donor_index);
    let channels = donor_meta
        .map(|d| d.channels)
        .filter(|&c| c > 0)
        .unwrap_or(fallback_channels);
    let bitrate_kbps = cfg
        .dub_bitrate_kbps
        .or_else(|| cfg.dub_codec.default_bitrate_kbps(channels));

    Ok(ffmpeg::FusedMuxConfig {
        master_file: cfg.master_file.clone(),
        master_anchor_track,
        master_anchor_lang,
        donor_index,
        dub_language: donor_meta.and_then(|d| d.language()).map(str::to_owned),
        dub_title: donor_meta.and_then(|d| d.title()).map(str::to_owned),
        output_file: cfg.output_file.clone(),
        dub_codec: cfg.dub_codec,
        bitrate_kbps,
        opus_complexity: cfg.opus_complexity,
        audio_filter: None,
        keep_master_subs: cfg.keep_master_subs,
        master_sub_count,
        master_well_interleaved: None,
        master_subs_mks: master_subs_mks.map(std::path::Path::to_path_buf),
        donor_synced_subs,
    })
}

/// Verify that a local `$TMPDIR/donor_dub_<track>.mka` cache still exists and
/// is non-empty at `[6/7]` / `[6-7/7]` splice time.
///
/// If the cached `.mka` disappeared externally during long `[4-5/7]` correlation
/// (e.g. `$TMPDIR` cleanup), attempts a fast `-c:a copy` re-extraction back into
/// `c.mka_path`, and if that also fails falls back directly to streaming
/// `cfg.donor_file` (`stream_index = c.donor_index`, `remove_source_after = false`).
fn resolve_live_mka_dub_track(cfg: &RunConfig, c: &CachedMkaDub) -> sync::DirectPipeDubTrack {
    let exists_non_empty = std::fs::metadata(&c.mka_path)
        .map(|m| m.len() > 0)
        .unwrap_or(false);
    if exists_non_empty {
        return sync::DirectPipeDubTrack {
            donor_index: c.donor_index,
            source_path: c.mka_path.clone(),
            stream_index: 0,
            sample_rate: c.sample_rate,
            channels: c.channels,
            remove_source_after: !cfg.keep_temp,
        };
    }

    tracing::warn!(
        track = c.donor_index,
        mka_path = %c.mka_path.display(),
        donor_file = %cfg.donor_file.display(),
        "local .mka cache missing or empty before [6-7/7] splice — attempting -c:a copy recovery"
    );
    match ffmpeg::copy_donor_dub_to_mka(&cfg.donor_file, c.donor_index, &c.mka_path) {
        Ok(()) => {
            tracing::info!(
                track = c.donor_index,
                mka_path = %c.mka_path.display(),
                "recovered missing local .mka cache via -c:a copy"
            );
            sync::DirectPipeDubTrack {
                donor_index: c.donor_index,
                source_path: c.mka_path.clone(),
                stream_index: 0,
                sample_rate: c.sample_rate,
                channels: c.channels,
                remove_source_after: !cfg.keep_temp,
            }
        }
        Err(e) => {
            tracing::warn!(
                track = c.donor_index,
                mka_path = %c.mka_path.display(),
                donor_file = %cfg.donor_file.display(),
                error = %e,
                "failed to recover local .mka cache — falling back to reading donor file directly"
            );
            sync::DirectPipeDubTrack {
                donor_index: c.donor_index,
                source_path: cfg.donor_file.clone(),
                stream_index: c.donor_index,
                sample_rate: c.sample_rate,
                channels: c.channels,
                remove_source_after: false,
            }
        }
    }
}

/// Run the single-pass fused `[6-7/7]` splice + encode + MKV mux stage for a
/// single dub track. Automatically uses parallel block-wise `libopus` encoding
/// + RFC 7845 Ogg Opus stitching + stream-copy Matroska remux when eligible,
/// falling back transparently to the single-stream PCM pipe muxer otherwise.
#[allow(clippy::too_many_arguments)]
fn run_fused_splice_and_remux(
    cfg: &RunConfig,
    dubs: &PreparedDubs,
    offset_map: &OffsetMap,
    master_silences: &[SilenceInterval],
    splice_cfg: &sync::SpliceConfig,
    fps_info: &FpsInfo,
    donor_selected_subs: &[ExtractedDonorSub],
    master_subs_mks: Option<&std::path::Path>,
    master_sub_count: usize,
    workspace: &Workspace,
    total_duration_s: f64,
    reporter: &dyn ProgressReporter,
) -> Result<SyncedDub> {
    let donor_synced_subs =
        prepare_donor_synced_subs(donor_selected_subs, offset_map, workspace)?;
    let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);
    let decode_threads = cfg
        .threads
        .map(|n| (n as u32).clamp(1, 4))
        .or(Some(2));

    // Resolve single dub descriptor once so both parallel Opus and single-stream
    // fallback share the exact same metadata, runtime `.mka` recovery, and cleanup behaviour.
    let (donor_input, sample_rate, channels, donor_index, mka_to_remove, resolved_mka_track) =
        match dubs {
            PreparedDubs::CachedMka(cached) => {
                let c = &cached[0];
                let track = resolve_live_mka_dub_track(cfg, c);
                let remove_path = track
                    .remove_source_after
                    .then(|| track.source_path.clone());
                (
                    sync::ParallelOpusDonorInput::CachedMka(track.clone()),
                    c.sample_rate,
                    c.channels,
                    c.donor_index,
                    remove_path,
                    Some(track),
                )
            }
            PreparedDubs::ExtractedWav(wavs) => {
                let dub = &wavs[0];
                let info = audio::wav::probe_frames(&dub.wav)
                    .with_context(|| format!("probe dub WAV {}", dub.wav.display()))?;
                (
                    sync::ParallelOpusDonorInput::ExtractedWav {
                        donor_index: dub.donor_index,
                        wav_path: dub.wav.clone(),
                        sample_rate: info.sample_rate,
                        channels: info.channels,
                    },
                    info.sample_rate,
                    info.channels,
                    dub.donor_index,
                    None,
                    None,
                )
            }
        };

    let fps_filter_active: Option<&str> = if fps_info.stretch_ratio.is_some() {
        Some("fps_stretch")
    } else {
        splice_cfg
            .direct_encode
            .as_ref()
            .and_then(|e| e.audio_filter.as_deref())
            .filter(|s| !s.is_empty())
    };
    let os_par = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let thread_cap = cfg.threads.or_else(|| {
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    });
    // Respect explicit `cfg.threads` / `RAYON_NUM_THREADS` cap while keeping
    // Android 7-core cpusets eligible for `W = 4` workers (when cap >= 4).
    let avail_par = match thread_cap {
        Some(1) => 1,
        Some(t) if t < 4 => (t * 2).min(5), // maps t=2..3 -> W=2 (capped below by effective_workers)
        _ => os_par,
    };

    match sync::check_parallel_opus_eligibility(
        cfg.dub_codec,
        sample_rate,
        cfg.no_fused_mux,
        fps_filter_active,
        total_duration_s,
        avail_par,
    ) {
        sync::ParallelOpusEligibility::Eligible {
            target_blocks,
            total_frames,
        } => {
            let effective_workers = match thread_cap {
                Some(t) => target_blocks.min(t).max(2),
                None => target_blocks,
            };
            let fused_cfg = build_fused_mux_config(
                cfg,
                donor_index,
                channels as u32,
                master_subs_mks,
                Some(master_sub_count),
                donor_synced_subs.clone(),
            )?;
            let progress = sync::ParallelOpusProgress::new(total_frames, reporter);
            match sync::encode_dub_parallel_opus_stitched(
                &donor_input,
                offset_map,
                master_silences,
                workspace.path(),
                splice_cfg,
                fused_cfg.bitrate_kbps,
                cfg.opus_complexity,
                effective_workers,
                total_frames,
                &progress,
            )
            .context("parallel block-wise libopus [6-7/7] encode/stitch failed")?
            {
                sync::ParallelOpusOutcome::Stitched {
                    stitched_opus_path,
                    synced_meta,
                    blocks_used,
                    ..
                } => {
                    // Always delete `dub_stitched_<track>.opus` and `donor_dub_<track>.mka`
                    // (when `!keep_temp`) on completion OR on error.
                    struct TempFileCleanup(Vec<PathBuf>);
                    impl Drop for TempFileCleanup {
                        fn drop(&mut self) {
                            for p in &self.0 {
                                let _ = std::fs::remove_file(p);
                            }
                        }
                    }
                    let mut cleanup_paths = vec![stitched_opus_path.clone()];
                    if let Some(mka) = mka_to_remove.clone() {
                        // Free `.mka` cache immediately before final MKV remux.
                        let _ = std::fs::remove_file(&mka);
                        cleanup_paths.push(mka);
                    }
                    let _cleanup_guard = TempFileCleanup(cleanup_paths);

                    ffmpeg::remux_fused_preencoded_dub(
                        &fused_cfg,
                        &stitched_opus_path,
                        Some(total_duration_s),
                        &|remux_frac| progress.update_remux_fraction(remux_frac),
                    )
                    .context("final MKV remux of parallel-encoded Opus failed")?;

                    tracing::info!(
                        out = %cfg.output_file.display(),
                        blocks = blocks_used,
                        "parallel block-wise libopus [6-7/7] encode + stitch + MKV remux complete"
                    );
                    return Ok(synced_meta);
                }
                sync::ParallelOpusOutcome::Fallback { reason } => {
                    tracing::info!(
                        reason = %reason,
                        "parallel block-wise libopus [6-7/7] falling back to single-stream PCM pipe"
                    );
                }
            }
        }
        sync::ParallelOpusEligibility::Ineligible { reason } => {
            tracing::info!(
                reason = %reason,
                "parallel block-wise libopus [6-7/7] skipped — using single-stream PCM pipe"
            );
        }
    }

    match dubs {
        PreparedDubs::CachedMka(cached) => {
            let c = &cached[0];
            let fused_cfg = build_fused_mux_config(
                cfg,
                c.donor_index,
                c.channels as u32,
                master_subs_mks,
                Some(master_sub_count),
                donor_synced_subs,
            )?;
            let encoder =
                ffmpeg::PipeFusedMuxEncoder::spawn(&fused_cfg, c.sample_rate, c.channels)
                    .context("spawn single-pass fused [6-7/7] encoder + MKV muxer")?;
            let total_frames = (total_duration_s * c.sample_rate as f64).round().max(1.0) as u64;
            let sink = FusedProgressSink::new(encoder, c.channels as usize, total_frames, reporter);
            let track = resolved_mka_track.unwrap_or_else(|| resolve_live_mka_dub_track(cfg, c));
            if offset_map.segments.len() == 1 {
                sync::apply_to_dub_direct_pipe_to_sink(
                    &track,
                    offset_map,
                    splice_cfg,
                    dub_pcm,
                    fps_info.stretch_ratio,
                    fps_info.keep_pitch,
                    decode_threads,
                    sink,
                )
                .context("single-pass fused [6-7/7] splice + remux failed (single-segment)")
            } else {
                sync::apply_to_dub_multi_segment_pipe_to_sink(
                    &track,
                    offset_map,
                    master_silences,
                    workspace.path(),
                    splice_cfg,
                    dub_pcm,
                    fps_info.stretch_ratio,
                    fps_info.keep_pitch,
                    decode_threads,
                    sink,
                )
                .context("single-pass fused [6-7/7] splice + remux failed (multi-segment)")
            }
        }
        PreparedDubs::ExtractedWav(wavs) => {
            let dub = &wavs[0];
            let fused_cfg = build_fused_mux_config(
                cfg,
                dub.donor_index,
                channels as u32,
                master_subs_mks,
                Some(master_sub_count),
                donor_synced_subs,
            )?;
            let encoder =
                ffmpeg::PipeFusedMuxEncoder::spawn(&fused_cfg, sample_rate, channels)
                    .context("spawn single-pass fused [6-7/7] encoder + MKV muxer")?;
            let total_frames = (total_duration_s * sample_rate as f64).round().max(1.0) as u64;
            let sink =
                FusedProgressSink::new(encoder, channels as usize, total_frames, reporter);
            sync::apply_to_dub_wav_to_sink(
                dub,
                offset_map,
                master_silences,
                workspace.path(),
                splice_cfg,
                sink,
            )
            .context("single-pass fused [6-7/7] splice + remux failed (WAV)")
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn remux_final(
    cfg: &RunConfig,
    synced: &[SyncedDub],
    total_duration_s: f64,
    reporter: &dyn ProgressReporter,
    donor_selected_subs: &[ExtractedDonorSub],
    master_subs_mks: Option<&std::path::Path>,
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

    let donor_synced_subs =
        prepare_donor_synced_subs(donor_selected_subs, offset_map, workspace)?;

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
        master_subs_mks,
        &donor_synced_subs,
    )
    .context("ffmpeg remux invocation")?;
    Ok(())
}

/// Maximum active kept-anchor fraction after the first `correlate_sliding` pass
/// that allows Level B (`detect_audio_fps_ratio` fallback) when FPS came from
/// container video metadata (a ~4% video header lie destroys or fragments 30–45 s
/// GCC-PHAT correlation windows; healthy aligned tracks routinely sit at 80–100%).
const LEVEL_B_TRIGGER_MAX_KEPT_RATIO: f64 = 0.45;

/// Pure fail-safe gate deciding whether an in-memory Level A (residual linear
/// drift) or Level B (wrong container FPS header) refinement genuinely improved
/// sliding correlation over the pre-refinement baseline.
#[allow(clippy::too_many_arguments)]
fn accept_drift_refinement(
    source: DriftRefinementSource,
    kept_before: usize,
    active_before: usize,
    segs_before: usize,
    mad_const_before_s: Option<f64>,
    kept_after: usize,
    active_after: usize,
    segs_after: usize,
    mad_const_after_s: Option<f64>,
    map_after_valid: bool,
) -> bool {
    if !map_after_valid || kept_after < correlation::offset_map::MIN_VALID_ANCHORS_FOR_DRIFT {
        return false;
    }
    let frac_before = if active_before > 0 {
        kept_before as f64 / active_before as f64
    } else {
        0.0
    };
    let frac_after = if active_after > 0 {
        kept_after as f64 / active_after as f64
    } else {
        0.0
    };

    match source {
        DriftRefinementSource::ResidualLinearDrift => {
            // Never accept a refinement that materially degrades anchor lock.
            let retention_preserved =
                kept_after * 100 >= kept_before * 85 || frac_after + 0.05 >= frac_before;
            if !retention_preserved {
                return false;
            }
            let retention_gain =
                frac_after >= frac_before + 0.08 && kept_after >= kept_before.saturating_add(5);
            let mad_improved_for_staircase = mad_const_before_s
                .zip(mad_const_after_s)
                .map_or(true, |(b, a)| a < b * 0.65 || (b - a) >= 0.025);
            let staircase_collapsed = segs_before >= 2
                && segs_after > 0
                && segs_after < segs_before
                && mad_improved_for_staircase;
            let clear_mad_collapse = mad_const_before_s
                .zip(mad_const_after_s)
                .is_some_and(|(b, a)| a < b * 0.55 && (b - a) >= 0.020);
            retention_gain || staircase_collapsed || clear_mad_collapse
        }
        DriftRefinementSource::AudioFpsFallback => {
            let strong_gain =
                kept_after >= kept_before.saturating_add(5) && frac_after >= frac_before + 0.08;
            let rescued_from_zero =
                kept_before <= 3 && kept_after >= 8 && frac_after >= 0.05;
            strong_gain || rescued_from_zero
        }
    }
}

/// Two-level automatic residual drift (Level A) and wrong-container-FPS-header
/// (Level B) detector & in-memory refiner executed immediately after the first
/// `correlate_sliding` pass — strictly BEFORE `correlate_refine` and BEFORE
/// `KeepPitch` retry.
///
/// - Never overrides `--force-fps-ratio`, `--donor-fps`, or `--disable-fps-normalize`.
/// - Runs at most ONCE per pipeline execution (zero loop risk).
/// - Resamples `donor_samples` in-place via `resample_pure_inplace` (2 MiB stripe,
///   no buffer duplication) and rolls back in-place if the fail-safe gate rejects.
#[allow(clippy::too_many_arguments)]
fn maybe_refine_fps_in_memory_after_sliding(
    cfg: &RunConfig,
    master_samples: &[i16],
    donor_samples: &mut Vec<i16>,
    anchor_sr: u32,
    donor_anchor_in_sr: u32,
    fps_info: &mut FpsInfo,
    raw: &mut Vec<correlation::sliding::AnchorPoint>,
    silent_flags: &mut Vec<bool>,
    allow_auto_fps_refinement: bool,
    progress_cb: &(dyn Fn(f32) + Sync),
    reporter: &dyn ProgressReporter,
) -> Option<DriftRefinementInfo> {
    if !allow_auto_fps_refinement || !matches!(cfg.fps_mode, cli::FpsMode::Auto) {
        return None;
    }

    const MIN_CONF: f32 = 6.0;
    let raw_kept_before = raw
        .iter()
        .filter(|&&a| correlation::offset_map::anchor_passes_quality(a, MIN_CONF))
        .count();
    let silent_before = silent_flags.iter().filter(|&&s| s).count();
    let active_before = raw.len().saturating_sub(silent_before).max(raw_kept_before);
    let raw_active_frac_before = if active_before > 0 {
        raw_kept_before as f64 / active_before as f64
    } else {
        0.0
    };
    let master_duration_s = master_samples.len() as f32 / anchor_sr as f32;
    let map_before = OffsetMap::build_with_options(
        raw,
        silent_flags,
        fps_info.master_fps as f32,
        master_duration_s,
        cfg.correlation_window_s,
        MIN_CONF,
        cfg.max_segment_jump_s,
        cfg.fill_extended_scenes,
    )
    .ok();
    let segs_before = map_before.as_ref().map(|m| m.segments.len()).unwrap_or(0);
    let map_kept_before = map_before.as_ref().map(|m| m.anchor_count).unwrap_or(0);
    let map_active_frac_before = if active_before > 0 {
        map_kept_before as f64 / active_before as f64
    } else {
        0.0
    };
    let initial_ratio = fps_info.stretch_ratio.unwrap_or(1.0);

    struct DriftCandidate {
        source: DriftRefinementSource,
        residual_factor: f64,
        final_ratio: f64,
        measured_slope: f64,
        snap_label: Option<&'static str>,
        mad_const_before_hint: Option<f64>,
    }

    // Level A: Residual linear drift (~0.025%..5%) estimated directly on raw sliding anchors.
    let mut candidate: Option<DriftCandidate> =
        correlation::offset_map::detect_linear_drift_with_snap(raw, MIN_CONF, initial_ratio).map(
            |snapped| DriftCandidate {
                source: DriftRefinementSource::ResidualLinearDrift,
                residual_factor: snapped.residual_factor,
                final_ratio: snapped.final_ratio,
                measured_slope: snapped.raw.slope,
                snap_label: snapped.snap_label,
                mad_const_before_hint: Some(snapped.raw.residual_const_s),
            },
        );

    // Level B: Container video FPS header lying by ~4% (25 <-> 23.976/24) when
    // `[4/7]` used container video metadata (i.e. `detect_audio_fps_ratio` did NOT
    // run in `[4/7]`). Triggered when:
    //   - Level A found nothing AND either raw OR post-OffsetMap retention collapsed
    //     (< 15% — catches ramps where 80+ raw outliers hid 2.8% real map retention!), OR
    //   - Level A emitted an unsnapped coarse slope (>= 1.5%, `snap_label == None`),
    //     cross-checking against 50 Hz pitch-invariant envelopes to recover the exact
    //     PAL/NTSC rational instead of a noisy continuous slope.
    let low_retention_for_level_b = raw_active_frac_before < LEVEL_B_TRIGGER_MAX_KEPT_RATIO
        || map_active_frac_before < LEVEL_B_TRIGGER_MAX_KEPT_RATIO
        || (segs_before >= 4 && map_active_frac_before < 0.70)
        || raw_kept_before < correlation::offset_map::MIN_VALID_ANCHORS_FOR_DRIFT;
    let unsnapped_coarse_level_a = candidate.as_ref().is_some_and(|c| {
        c.snap_label.is_none()
            && c.measured_slope.abs() >= correlation::offset_map::COARSE_DRIFT_MIN_SLOPE
    });
    if fps_info.video_fps_metadata_used
        && ((candidate.is_none() && low_retention_for_level_b) || unsnapped_coarse_level_a)
    {
        let t_lvl_b = std::time::Instant::now();
        tracing::info!(
            initial_ratio = format!("{initial_ratio:.6}"),
            raw_kept_before,
            map_kept_before,
            active_before,
            raw_kept_pct = format!("{:.1}%", raw_active_frac_before * 100.0),
            map_kept_pct = format!("{:.1}%", map_active_frac_before * 100.0),
            unsnapped_coarse_level_a,
            "Level B check: low sliding/map retention or unsnapped coarse slope with container-metadata FPS — probing 50 Hz audio envelopes"
        );
        if let Some(est) =
            correlation::detect_audio_fps_ratio(master_samples, donor_samples, anchor_sr)
        {
            let (residual_factor, final_ratio, snap_label) =
                match correlation::offset_map::snap_standard_fps_ratio(initial_ratio, est.ratio) {
                    Some((label, res, fin)) => (res, fin, Some(label)),
                    None => (est.ratio, initial_ratio * est.ratio, Some(est.standard_label)),
                };
            let measured_slope = (1.0 / residual_factor) - 1.0;
            tracing::info!(
                initial_ratio = format!("{initial_ratio:.6}"),
                residual_factor = format!("{residual_factor:.8}"),
                final_ratio = format!("{final_ratio:.8}"),
                snap_label = snap_label.unwrap_or("continuous"),
                audio_fps_label = est.standard_label,
                inliers = est.inliers_used,
                runs = est.runs_used,
                mad_linear_ms = format!("{:.1}", est.mad_linear_s * 1000.0),
                probe_ms = format!("{:.1}", t_lvl_b.elapsed().as_secs_f64() * 1000.0),
                "Level B audio-FPS fallback detected speed mismatch against container metadata"
            );
            candidate = Some(DriftCandidate {
                source: DriftRefinementSource::AudioFpsFallback,
                residual_factor,
                final_ratio,
                measured_slope,
                snap_label,
                mad_const_before_hint: None,
            });
        } else {
            tracing::debug!(
                probe_ms = format!("{:.1}", t_lvl_b.elapsed().as_secs_f64() * 1000.0),
                "Level B audio-FPS fallback found no speed mismatch"
            );
        }
    }

    let cand = candidate?;
    if !cand.residual_factor.is_finite()
        || cand.residual_factor <= 0.0
        || (cand.residual_factor - 1.0).abs() < 1e-6
    {
        return None;
    }

    let final_is_identity = (cand.final_ratio - 1.0).abs() < 1e-6;
    let final_ratio_clean = if final_is_identity {
        1.0
    } else {
        cand.final_ratio
    };
    let final_stretch_ratio = (!final_is_identity).then_some(final_ratio_clean);

    // Match the exact effective ratio `[6-7/7]` FFmpeg `asetrate`/`atempo` will apply
    // so anchor correlation and final dub playback stay locked to < 0.1 ms over hours.
    let work_sr = donor_anchor_in_sr.max(48_000);
    let eff_initial = match fps_info.stretch_ratio {
        Some(r) => {
            let m = if fps_info.keep_pitch {
                ffmpeg::FpsAdjustMethod::KeepPitch
            } else {
                ffmpeg::select_fps_adjust_method(r, false)
            };
            ffmpeg::effective_fps_stretch_ratio(work_sr, r, m)
        }
        None => 1.0,
    };
    let eff_final = match final_stretch_ratio {
        Some(fr) => {
            let m = ffmpeg::select_fps_adjust_method(fr, cfg.keep_pitch);
            ffmpeg::effective_fps_stretch_ratio(work_sr, fr, m)
        }
        None => 1.0,
    };
    let in_mem_factor = eff_final / eff_initial;
    if !in_mem_factor.is_finite()
        || in_mem_factor <= 0.0
        || (in_mem_factor - 1.0).abs() < 1e-9
    {
        return None;
    }

    let mad_const_before = cand
        .mad_const_before_hint
        .or_else(|| correlation::offset_map::measure_anchor_piecewise_const_mad(raw, MIN_CONF));

    let t_resample = std::time::Instant::now();
    audio::bandwidth::resample_pure_inplace(donor_samples, in_mem_factor);
    let resample_ms = t_resample.elapsed().as_secs_f64() * 1000.0;

    let hop_s = cfg.correlation_window_s * 0.5;
    let t_retry_sliding = std::time::Instant::now();
    let (refined_raw, refined_silent) = correlation::correlate_sliding_with_options(
        master_samples,
        donor_samples,
        anchor_sr,
        cfg.correlation_window_s,
        hop_s,
        cfg.max_drift_s,
        cfg.fill_extended_scenes,
        progress_cb,
    );
    let retry_sliding_s = t_retry_sliding.elapsed().as_secs_f64();

    let raw_kept_after = refined_raw
        .iter()
        .filter(|&&a| correlation::offset_map::anchor_passes_quality(a, MIN_CONF))
        .count();
    let silent_after = refined_silent.iter().filter(|&&s| s).count();
    let active_after = refined_raw
        .len()
        .saturating_sub(silent_after)
        .max(raw_kept_after);
    let map_after = OffsetMap::build_with_options(
        &refined_raw,
        &refined_silent,
        fps_info.master_fps as f32,
        master_duration_s,
        cfg.correlation_window_s,
        MIN_CONF,
        cfg.max_segment_jump_s,
        cfg.fill_extended_scenes,
    )
    .ok();
    let segs_after = map_after.as_ref().map(|m| m.segments.len()).unwrap_or(0);
    let map_kept_after = map_after.as_ref().map(|m| m.anchor_count).unwrap_or(0);
    let mad_const_after =
        correlation::offset_map::measure_anchor_piecewise_const_mad(&refined_raw, MIN_CONF);

    // Prevent an unsnapped continuous slope from exploding the offset map into a
    // drifting staircase (e.g. 13 -> 69 segments with residual MAD > 150 ms).
    let staircase_explosion = cand.snap_label.is_none()
        && segs_before > 0
        && segs_after > segs_before.saturating_mul(2)
        && segs_after >= 15
        && mad_const_after.is_some_and(|m| m > 0.150);

    let accepted = !staircase_explosion
        && accept_drift_refinement(
            cand.source,
            map_kept_before,
            active_before,
            segs_before,
            mad_const_before,
            map_kept_after,
            active_after,
            segs_after,
            mad_const_after,
            map_after.is_some(),
        );

    if !accepted {
        tracing::warn!(
            source = cand.source.as_str(),
            initial_ratio = format!("{initial_ratio:.6}"),
            candidate_final_ratio = format!("{final_ratio_clean:.8}"),
            residual_factor = format!("{:.8}", cand.residual_factor),
            snap_label = cand.snap_label.unwrap_or("continuous"),
            map_kept_before,
            raw_kept_before,
            active_before,
            map_kept_after,
            raw_kept_after,
            active_after,
            segs_before,
            segs_after,
            staircase_explosion,
            mad_const_before_ms = mad_const_before.map(|v| format!("{:.1}", v * 1000.0)),
            mad_const_after_ms = mad_const_after.map(|v| format!("{:.1}", v * 1000.0)),
            "in-memory FPS/drift refinement rejected by fail-safe gate — restoring original anchor buffer"
        );
        // When Level A or Level B detected a >= 1% speed mismatch and in-memory
        // PureResample failed the gate (likely because shifting pitch by ±4.2%
        // destroyed GCC-PHAT on a pitch-preserved PAL/NTSC source), do NOT throw
        // away the candidate: queue a KeepPitch (`atempo`) retry before falling back.
        if !cfg.keep_pitch
            && !fps_info.keep_pitch
            && final_stretch_ratio
                .is_some_and(|r| (r - 1.0).abs() >= AUTO_KEEP_PITCH_MIN_RATIO_DELTA)
            && ffmpeg::select_fps_adjust_method(final_ratio_clean, false)
                == ffmpeg::FpsAdjustMethod::PureResample
        {
            fps_info.pending_keep_pitch_candidate = Some(PendingKeepPitchCandidate {
                source: cand.source,
                initial_ratio,
                residual_factor: cand.residual_factor,
                final_ratio: final_ratio_clean,
                measured_slope: cand.measured_slope,
                snap_label: cand.snap_label,
                anchors_before: map_kept_before,
                active_before,
                segments_before: segs_before,
                mad_const_before_s: mad_const_before,
            });
            tracing::info!(
                source = cand.source.as_str(),
                candidate_final_ratio = format!("{final_ratio_clean:.8}"),
                snap_label = cand.snap_label.unwrap_or("continuous"),
                "PureResample trial failed gate on >=1% detected ratio — queuing KeepPitch (atempo) retry"
            );
        }
        audio::bandwidth::resample_pure_inplace(donor_samples, 1.0 / in_mem_factor);
        return None;
    }

    *raw = refined_raw;
    *silent_flags = refined_silent;

    fps_info.stretch_ratio = final_stretch_ratio;
    fps_info.audio_fps_detected = true;
    fps_info.donor_fps = Some(if final_is_identity {
        fps_info.master_fps
    } else {
        fps_info.master_fps * final_ratio_clean
    });
    if let Some(fr) = final_stretch_ratio {
        let method = ffmpeg::select_fps_adjust_method(fr, cfg.keep_pitch);
        fps_info.keep_pitch = method == ffmpeg::FpsAdjustMethod::KeepPitch;
        fps_info.pal_pitch_applied =
            cfg.pal_pitch_correction && method == ffmpeg::FpsAdjustMethod::PureResample;
    } else {
        fps_info.keep_pitch = cfg.keep_pitch;
        fps_info.pal_pitch_applied = false;
    }

    let kept_before = map_kept_before;
    let kept_after = map_kept_after;
    let info = DriftRefinementInfo {
        source: cand.source,
        initial_ratio,
        residual_factor: cand.residual_factor,
        final_ratio: final_ratio_clean,
        measured_slope: cand.measured_slope,
        snap_label: cand.snap_label,
        anchors_before: kept_before,
        anchors_after: kept_after,
        active_before,
        active_after,
        segments_before: segs_before,
        segments_after: segs_after,
        mad_const_before_s: mad_const_before,
        mad_const_after_s: mad_const_after,
    };
    fps_info.drift_refinement = Some(info);
    fps_info.pending_keep_pitch_candidate = None;

    let snap_desc = match cand.snap_label {
        Some(lbl) => format!("snap {lbl}"),
        None => "continuous".to_string(),
    };
    let final_desc = if final_is_identity {
        "1.000000 (no stretch)".to_string()
    } else {
        format!("{final_ratio_clean:.8}")
    };
    let note = match cand.source {
        DriftRefinementSource::ResidualLinearDrift => format!(
            "Auto drift correction: initial ratio {initial_ratio:.6} × residual {:.6} (slope {:+.3} ms/s, {snap_desc}) → final ratio {final_desc} (anchors {kept_before}/{active_before} → {kept_after}/{active_after}, segments {segs_before} → {segs_after})",
            cand.residual_factor,
            cand.measured_slope * 1000.0,
        ),
        DriftRefinementSource::AudioFpsFallback => format!(
            "Auto FPS header correction (Level B): initial ratio {initial_ratio:.6} × residual {:.6} ({snap_desc}) → final ratio {final_desc} (anchors {kept_before}/{active_before} → {kept_after}/{active_after}, segments {segs_before} → {segs_after})",
            cand.residual_factor,
        ),
    };
    tracing::info!(
        source = cand.source.as_str(),
        initial_ratio = format!("{initial_ratio:.6}"),
        measured_slope_ms_per_s = format!("{:+.4}", cand.measured_slope * 1000.0),
        residual_factor = format!("{:.8}", cand.residual_factor),
        in_mem_factor = format!("{in_mem_factor:.8}"),
        final_ratio = format!("{final_ratio_clean:.8}"),
        final_is_identity,
        snap_label = cand.snap_label.unwrap_or("continuous"),
        anchors_before = format!("{kept_before}/{active_before}"),
        anchors_after = format!("{kept_after}/{active_after}"),
        segments_before = segs_before,
        segments_after = segs_after,
        mad_const_before_ms = mad_const_before.map(|v| format!("{:.1}", v * 1000.0)),
        mad_const_after_ms = mad_const_after.map(|v| format!("{:.1}", v * 1000.0)),
        resample_ms = format!("{resample_ms:.1}"),
        retry_sliding_s = format!("{retry_sliding_s:.2}"),
        "{note}"
    );
    reporter.emit(PipelineEvent::PhaseNote {
        id: PhaseId::Correlate,
        line: note,
    });

    Some(info)
}

#[cfg(test)]
fn build_offset_map(
    cfg: &RunConfig,
    anchors: AnchorPcm,
    workspace: &Workspace,
    master_fps: f64,
    allow_auto_fps_refinement: bool,
    reporter: &dyn ProgressReporter,
) -> Result<(
    OffsetMap,
    Vec<SilenceInterval>,
    Option<DriftRefinementInfo>,
    Vec<Option<sync::MasterAnchorWindow>>,
)> {
    let AnchorPcm {
        master_samples,
        donor_samples,
        sample_rate,
    } = anchors;
    let mut dummy_timings = (0.0_f64, 0.0_f64);
    let mut fps_info = FpsInfo {
        master_fps,
        donor_fps: Some(master_fps),
        stretch_ratio: None,
        pal_pitch_applied: false,
        keep_pitch: cfg.keep_pitch,
        audio_fps_detected: false,
        video_fps_metadata_used: allow_auto_fps_refinement,
        drift_refinement: None,
            pending_keep_pitch_candidate: None,
    };
    let (map, silences, windows) = build_offset_map_from_buffers(
        cfg,
        &master_samples,
        donor_samples,
        sample_rate,
        48_000,
        workspace,
        &mut fps_info,
        allow_auto_fps_refinement,
        &mut dummy_timings,
        reporter,
    )?;
    Ok((map, silences, fps_info.drift_refinement, windows))
}

#[allow(clippy::too_many_arguments)]
fn build_offset_map_from_buffers(
    cfg: &RunConfig,
    master_samples: &[i16],
    mut donor_samples: Vec<i16>,
    master_sr: u32,
    donor_anchor_in_sr: u32,
    workspace: &Workspace,
    fps_info: &mut FpsInfo,
    allow_auto_fps_refinement: bool,
    stage_timings_s: &mut (f64, f64),
    reporter: &dyn ProgressReporter,
) -> Result<(
    OffsetMap,
    Vec<SilenceInterval>,
    Vec<Option<sync::MasterAnchorWindow>>,
)> {
    let donor_sr = master_sr;
    let master_fps = fps_info.master_fps;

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
    let t_sliding = std::time::Instant::now();
    let (mut raw, mut silent_flags) = correlation::correlate_sliding_with_options(
        &master_samples,
        &donor_samples,
        master_sr,
        cfg.correlation_window_s,
        hop_s,
        cfg.max_drift_s,
        cfg.fill_extended_scenes,
        &progress_cb,
    );

    // Two-level residual drift (Level A) and wrong-container-FPS-header (Level B)
    // detection & in-memory resampling — strictly BEFORE `correlate_refine` and
    // BEFORE `KeepPitch` retry.
    last_pct.store(-1, std::sync::atomic::Ordering::Relaxed);
    let _drift_refinement = maybe_refine_fps_in_memory_after_sliding(
        cfg,
        master_samples,
        &mut donor_samples,
        master_sr,
        donor_anchor_in_sr,
        fps_info,
        &mut raw,
        &mut silent_flags,
        allow_auto_fps_refinement,
        &progress_cb,
        reporter,
    );
    stage_timings_s.0 = t_sliding.elapsed().as_secs_f64();
    let t_refine = std::time::Instant::now();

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

    let master_duration_s = master_samples.len() as f32 / master_sr as f32;
    // `donor_samples` is already in the final time domain (including after any
    // Level A / Level B in-memory `resample_pure_inplace` refinement).
    let donor_scale_ratio = 1.0_f64;
    // Global non-monotonic / reordered-scene search is strictly opt-in via `--reordered-scenes`.
    // Default mode and standalone `--fill-extended-scenes` remain strictly monotonic.
    let non_linear_enabled = cfg.reordered_scenes;

    let (mut map, used_full_global_scan) = if non_linear_enabled {
        let outcome = correlation::build_hybrid_non_linear_map(
            &master_samples,
            &donor_samples,
            &raw,
            &silent_flags,
            correlation::GlobalMapConfig {
                sample_rate: master_sr,
                frame_rate: master_fps as f32,
                correlation_window_s: cfg.correlation_window_s,
                max_drift_s: cfg.max_drift_s,
                max_segment_jump_s: cfg.max_segment_jump_s,
                min_confidence: 6.0,
                silence_db: cfg.silence_db,
                speech_db: cfg.speech_db,
                donor_scale_ratio,
                allow_extended_scenes: cfg.fill_extended_scenes,
            },
        )
        .context("offset-map construction failed")?;
        if outcome.used_full_global_scan {
            reporter.emit(PipelineEvent::PhaseNote {
                id: PhaseId::Correlate,
                line: format!(
                    "Global non-linear scan: {} segments mapped ({} reordered, {} bridges healed)",
                    outcome.map.segments.len(),
                    outcome.map.reordered_scenes().len(),
                    outcome.bridges_healed
                ),
            });
        } else if outcome.orphan_blocks_rescued > 0 {
            reporter.emit(PipelineEvent::PhaseNote {
                id: PhaseId::Correlate,
                line: format!(
                    "Global orphan rescue: {} block(s) rescued ({} reordered)",
                    outcome.orphan_blocks_rescued,
                    outcome.map.reordered_scenes().len()
                ),
            });
        }
        (outcome.map, outcome.used_full_global_scan)
    } else {
        let map = OffsetMap::build_with_options(
            &raw,
            &silent_flags,
            master_fps as f32,
            master_duration_s,
            cfg.correlation_window_s,
            6.0,
            cfg.max_segment_jump_s,
            cfg.fill_extended_scenes,
        )
        .context("offset-map construction failed")?;
        (map, false)
    };

    if !used_full_global_scan && !map.is_non_linear() {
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
    }
    if cfg.fill_recap_from_master {
        map.detect_incompatible_donor_intro(
            &master_samples,
            &donor_samples,
            master_sr,
            cfg.speech_db,
            donor_scale_ratio,
        );
    }

    // Master-anchor silence detection (only allocates a few KiB of SilenceInterval
    // structs on the already-loaded mono buffer). Computed right before transition
    // refinement so wide neutral `[last_a .. first_b]` gaps snap cleanly into the
    // real master-anchor silence valley without re-scanning later.
    let master_silences = audio::vad::detect_silence_mono(
        master_samples,
        master_sr,
        cfg.silence_db,
        cfg.silence_min_ms as f32 / 1000.0,
    );

    let half_hop_s = cfg.correlation_window_s * 0.25;
    let traces = map.refine_transitions_with_options_ex(
        master_samples,
        &donor_samples,
        master_sr,
        half_hop_s,
        donor_scale_ratio,
        cfg.silence_db,
        cfg.speech_db,
        &master_silences,
        cfg.fill_extended_scenes,
        cfg.keep_temp,
    );
    if !used_full_global_scan && !map.is_non_linear() {
        map.update_boundary_guards(&raw, master_fps as f32, cfg.correlation_window_s, 6.0);
        let removed_islands = map.suppress_post_refinement_unanchored_symmetric_islands(
            master_samples,
            &donor_samples,
            master_sr,
            &raw,
            master_fps as f32,
            cfg.correlation_window_s,
            6.0,
            donor_scale_ratio,
            &master_silences,
            cfg.snap_radius_s,
        );
        if removed_islands > 0 {
            tracing::info!(
                used_full_global_scan,
                is_non_linear = map.is_non_linear(),
                segments_after = map.segments.len(),
                removed_islands,
                donor_scale_ratio = format!("{:.6}", donor_scale_ratio),
                "post-refinement unanchored symmetric island pass completed"
            );
            map.update_boundary_guards(&raw, master_fps as f32, cfg.correlation_window_s, 6.0);
        } else {
            tracing::debug!(
                used_full_global_scan,
                is_non_linear = map.is_non_linear(),
                segments_after = map.segments.len(),
                removed_islands,
                donor_scale_ratio = format!("{:.6}", donor_scale_ratio),
                "post-refinement unanchored symmetric island pass completed"
            );
        }
        map.refresh_anchor_diagnostics(
            &raw,
            &silent_flags,
            master_fps as f32,
            cfg.correlation_window_s,
            6.0,
            cfg.max_segment_jump_s,
        );
    } else {
        tracing::debug!(
            used_full_global_scan,
            is_non_linear = map.is_non_linear(),
            segments = map.segments.len(),
            "skipping post-refinement unanchored symmetric island pass (non-linear or full global scan)"
        );
        if cfg.reordered_scenes && map.is_non_linear() {
            let cleanup_stats = map.deduplicate_and_prune_reordered_segments(
                master_samples,
                &donor_samples,
                master_sr,
                donor_scale_ratio,
            );
            if cleanup_stats.total_modified() > 0 {
                tracing::info!(
                    evicted_clones = cleanup_stats.collisions.evicted_clones,
                    trimmed_clones = cleanup_stats.collisions.trimmed_clones,
                    evicted_cluster_companions =
                        cleanup_stats.collisions.evicted_cluster_companions,
                    pruned_micro_islands = cleanup_stats.pruned_micro_islands,
                    segments_after = map.segments.len(),
                    "resolved duplicate Donor-interval collisions and micro-islands in --reordered-scenes mode"
                );
            }
            let donor_dur_logical_s = (donor_samples.len() as f32 / master_sr as f32)
                * donor_scale_ratio.max(0.5) as f32;
            let accepted_anchors: Vec<correlation::sliding::AnchorPoint> = raw
                .iter()
                .enumerate()
                .filter_map(|(idx, &a)| {
                    (!silent_flags.get(idx).copied().unwrap_or(false)).then_some(a)
                })
                .collect();
            let gap_stats = map.close_reordered_continuous_gaps_with_audio(
                donor_dur_logical_s,
                donor_scale_ratio,
                &master_silences,
                cfg.snap_radius_s,
                &accepted_anchors,
                6.0,
                cfg.keep_tail,
                master_samples,
                &donor_samples,
                master_sr,
                cfg.silence_db,
            );
            if gap_stats.merged_gaps > 0
                || gap_stats.bridged_gaps > 0
                || gap_stats.extended_head
                || gap_stats.extended_tail
            {
                tracing::info!(
                    merged_gaps = gap_stats.merged_gaps,
                    bridged_gaps = gap_stats.bridged_gaps,
                    bridged_in_master_silence = gap_stats.bridged_in_master_silence,
                    extended_head = gap_stats.extended_head,
                    extended_tail = gap_stats.extended_tail,
                    segments_after = map.segments.len(),
                    "closed continuous unanchored gaps in --reordered-scenes mode"
                );
            }
        }
        // Refresh reordered scene coordinates after edge refinement so reported
        // timestamps match the refined segment bounds exactly.
        map.diagnostics.reordered_scenes =
            correlation::detect_reordered_scenes(&map.segments, donor_scale_ratio);
    }
    for r in map.reordered_scenes() {
        let note = format!(
            "Reordered scene rescued: master {}..{} <- donor {}..{} (offset {:+.2}s)",
            report::format_master_timecode(f64::from(r.master_start_s)),
            report::format_master_timecode(f64::from(r.master_end_s)),
            report::format_master_timecode(f64::from(r.donor_start_s)),
            report::format_master_timecode(f64::from(r.donor_end_s)),
            r.offset_s
        );
        tracing::info!("{}", note);
        reporter.emit(PipelineEvent::PhaseNote {
            id: PhaseId::Correlate,
            line: note,
        });
    }
    drop(silent_flags);
    drop(raw);
    // Donor anchor PCM is no longer needed once transitions are refined.
    drop(donor_samples);
    correlation::gcc_phat::clear_fft_planner_cache();
    correlation::gcc_phat::purge_allocator_memory();
    stage_timings_s.1 = t_refine.elapsed().as_secs_f64();

    // Capture compact local master slices around positive-delta boundaries for [6/7]
    // (after donor_samples has already been dropped).
    let master_anchor_windows = sync::extract_master_boundary_windows(
        &map,
        master_samples,
        master_sr,
        &master_silences,
        cfg.snap_radius_s,
    );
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
    Ok((map, master_silences, master_anchor_windows))
}

fn resolve_cached_mka_track_meta(
    donor_index: u32,
    mka_path: &std::path::Path,
    donor_streams: &[ffprobe::AudioStream],
) -> Option<(u32, u16)> {
    let from_donor = donor_streams.iter().find(|s| s.index == donor_index).and_then(|s| {
        let sr = s.sample_rate.trim().parse::<u32>().ok().filter(|&v| v > 0)?;
        let ch = u16::try_from(s.channels).ok().filter(|&v| v > 0)?;
        Some((sr, ch))
    });
    if from_donor.is_some() {
        return from_donor;
    }
    ffprobe::list_audio_streams(mka_path)
        .ok()
        .and_then(|streams| streams.into_iter().next())
        .and_then(|s| {
            let sr = s.sample_rate.trim().parse::<u32>().ok().filter(|&v| v > 0)?;
            let ch = u16::try_from(s.channels).ok().filter(|&v| v > 0)?;
            Some((sr, ch))
        })
}

/// Pre-probed container FPS and duration metadata gathered in parallel before `[2/7]`
/// so donor anchor extraction can fuse FPS normalization directly into `[2/7]` and
/// `[4/7]` can reuse the probed FPS values without re-running `ffprobe`.
#[derive(Debug, Clone, Copy)]
struct PreProbeMediaInfo {
    /// Effective master frame rate for offset-map frame-threshold calculations
    /// (`master_video_fps.unwrap_or(25.0)`).
    master_fps: f64,
    /// Actual probed master video stream FPS (`None` if the master file has no
    /// video stream, e.g. audio-only reference).
    master_video_fps: Option<f64>,
    donor_fps: Option<f64>,
    master_est_dur_s: Option<f64>,
    donor_est_dur_s: Option<f64>,
}

/// Plan to fuse donor-anchor FPS normalization directly into `[2/7]` extraction.
#[derive(Debug, Clone)]
struct DonorAnchorPreStretch {
    ratio: f64,
    method: ffmpeg::FpsAdjustMethod,
    audio_filter: String,
    /// True for `FpsMode::Auto` (ratio came from container video FPS and must be
    /// re-validated against real decoded anchor durations in `[4/7]`). False for
    /// `FpsMode::Forced`.
    needs_post_decode_pulldown_check: bool,
}

/// Resolve the donor anchor stream's codec name and sample rate (defaulting to
/// `48_000 Hz` when missing) from the already-probed `ffprobe::AudioStream` list.
fn donor_anchor_stream_meta(
    donor_streams: &[ffprobe::AudioStream],
    donor_anchor_track: u32,
) -> (Option<&str>, u32) {
    let stream = donor_streams.iter().find(|s| s.index == donor_anchor_track);
    let codec = stream.map(|s| s.codec_name.as_str());
    let sr = stream
        .and_then(|s| s.sample_rate.trim().parse::<u32>().ok())
        .filter(|&sr| sr > 0)
        .unwrap_or(48_000);
    (codec, sr)
}

/// Compute the expected stretched anchor duration (`dur * ratio`) used for
/// upfront `Vec<f32>` pre-allocation in `[2/7]` and `[4/7]`.
fn estimate_stretched_duration_s(dur_s: Option<f64>, ratio: f64) -> Option<f64> {
    dur_s
        .map(|d| (d * ratio).max(0.0))
        .filter(|&d| d.is_finite() && d > 0.0)
}

/// Probe container video FPS and durations in parallel before `[2/7]`, respecting
/// `cfg.fps_mode` (never probes donor video FPS when `Disabled` or `Forced`).
fn probe_media_info_before_extract(cfg: &RunConfig) -> PreProbeMediaInfo {
    let probe_donor_fps = matches!(cfg.fps_mode, cli::FpsMode::Auto);
    let (master_fps_opt, donor_fps_opt, master_est_dur_s, donor_est_dur_s) =
        std::thread::scope(|scope| {
            let mf = scope.spawn(|| ffprobe::probe_video_fps(&cfg.master_file).ok().flatten());
            let df = scope.spawn(move || {
                if probe_donor_fps {
                    ffprobe::probe_video_fps(&cfg.donor_file).ok().flatten()
                } else {
                    None
                }
            });
            let md = scope.spawn(|| ffprobe::probe_duration_s(&cfg.master_file).ok().flatten());
            let dd = scope.spawn(|| ffprobe::probe_duration_s(&cfg.donor_file).ok().flatten());
            (
                mf.join().unwrap_or(None),
                df.join().unwrap_or(None),
                md.join().unwrap_or(None),
                dd.join().unwrap_or(None),
            )
        });
    let master_video_fps = master_fps_opt.filter(|&f| f > 0.0);
    PreProbeMediaInfo {
        master_fps: master_video_fps.unwrap_or(25.0),
        master_video_fps,
        donor_fps: donor_fps_opt.filter(|&f| f > 0.0),
        master_est_dur_s,
        donor_est_dur_s,
    }
}

/// Decide before `[2/7]` whether the donor anchor should be FPS-stretched directly
/// during `[2/7]` extraction.
fn plan_donor_anchor_pre_stretch(
    fps_mode: cli::FpsMode,
    keep_pitch: bool,
    anchor_rate: u32,
    donor_anchor_in_sr: u32,
    media: &PreProbeMediaInfo,
) -> Option<DonorAnchorPreStretch> {
    match fps_mode {
        cli::FpsMode::Disabled => None,
        cli::FpsMode::Forced(ratio) => {
            if !ratio.is_finite()
                || ratio <= 0.0
                || (ratio - 1.0).abs() <= FPS_IDENTITY_THRESHOLD
            {
                return None;
            }
            let method = ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
            let audio_filter = ffmpeg::build_fps_audio_filter(
                donor_anchor_in_sr,
                ratio,
                method,
                Some(anchor_rate),
            );
            Some(DonorAnchorPreStretch {
                ratio,
                method,
                audio_filter,
                needs_post_decode_pulldown_check: false,
            })
        }
        cli::FpsMode::DonorFps(donor_fps) => {
            // Only pre-stretch directly when the master has a real probed video FPS;
            // if master has no video stream, defer to [4/7] (audio-only FPS detection).
            let master_fps = media.master_video_fps?;
            let ratio = donor_fps / master_fps;
            if !ratio.is_finite()
                || ratio <= 0.0
                || (ratio - 1.0).abs() <= FPS_IDENTITY_THRESHOLD
            {
                return None;
            }
            let method = ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
            let audio_filter = ffmpeg::build_fps_audio_filter(
                donor_anchor_in_sr,
                ratio,
                method,
                Some(anchor_rate),
            );
            Some(DonorAnchorPreStretch {
                ratio,
                method,
                audio_filter,
                needs_post_decode_pulldown_check: false,
            })
        }
        cli::FpsMode::Auto => {
            let master_fps = media.master_video_fps?;
            let donor_fps = media.donor_fps?;
            let ratio = donor_fps / master_fps;
            if !ratio.is_finite()
                || ratio <= 0.0
                || (ratio - 1.0).abs() <= FPS_IDENTITY_THRESHOLD
            {
                return None;
            }
            // Pre-stretch in [2/7] only when BOTH container durations are available
            // and pass the pulldown guard. If either duration is missing or rejected,
            // leave [4/7] to evaluate using the decoded durations (existing behaviour).
            let (Some(m_dur), Some(d_dur)) = (media.master_est_dur_s, media.donor_est_dur_s)
            else {
                return None;
            };
            if let Some(dur_ratio) = should_reject_video_fps_ratio(ratio, m_dur, d_dur) {
                tracing::info!(
                    master_fps = media.master_fps,
                    donor_fps,
                    video_ratio = format!("{ratio:.6}"),
                    duration_ratio = format!("{dur_ratio:.6}"),
                    master_container_dur_s = format!("{m_dur:.2}"),
                    donor_container_dur_s = format!("{d_dur:.2}"),
                    "pre-check rejected video FPS ratio against container durations (likely pulldown) — deferring to [4/7]"
                );
                return None;
            }
            let method = ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
            let audio_filter = ffmpeg::build_fps_audio_filter(
                donor_anchor_in_sr,
                ratio,
                method,
                Some(anchor_rate),
            );
            Some(DonorAnchorPreStretch {
                ratio,
                method,
                audio_filter,
                needs_post_decode_pulldown_check: true,
            })
        }
    }
}

fn extract_anchors_and_maybe_dubs(
    cfg: &RunConfig,
    ws: &Workspace,
    master_streams: &[ffprobe::AudioStream],
    donor_streams: &[ffprobe::AudioStream],
    media: &PreProbeMediaInfo,
    donor_pre_stretch: Option<&DonorAnchorPreStretch>,
    master_subs_mks_target: Option<ffmpeg::MasterSubsMksOutput<'_>>,
) -> Result<(AnchorPcm, Option<PreparedDubs>, Option<PathBuf>)> {
    let master_anchor_codec = master_streams
        .iter()
        .find(|s| s.index == cfg.master_anchor_track)
        .map(|s| s.codec_name.as_str());
    let (donor_anchor_codec, _) = donor_anchor_stream_meta(donor_streams, cfg.donor_anchor_track);

    let master_est_dur_s = media.master_est_dur_s;
    let donor_anchor_af = donor_pre_stretch.map(|p| p.audio_filter.as_str());
    let donor_est_dur_s = match donor_pre_stretch {
        Some(plan) => estimate_stretched_duration_s(media.donor_est_dur_s, plan.ratio),
        None => media.donor_est_dur_s,
    };

    // Extract master anchor (plus optional zero-I/O `master_subs.mks` subtitle
    // cache in the exact same demux pass) and donor (single-pass s16le anchor
    // pipe + compressed `.mka` `-c:a copy` dub caches) concurrently on two
    // distinct input MKVs using `-threads 2` each.
    let (master_res, donor_res) = std::thread::scope(|scope| {
        let master_handle = scope.spawn(move || -> Result<(Vec<i16>, Option<PathBuf>)> {
            let downmix_mono = ffmpeg::supports_native_mono_downmix(master_anchor_codec);
            tracing::info!(
                track = cfg.master_anchor_track,
                codec = master_anchor_codec.unwrap_or("unknown"),
                rate = cfg.anchor_rate,
                downmix_mono,
                filter_size = ffmpeg::ANCHOR_RESAMPLE_FILTER_SIZE,
                est_dur_s = ?master_est_dur_s,
                decouple_subs_mks = master_subs_mks_target.is_some(),
                "streaming master anchor via s16le pipe"
            );
            ffmpeg::extract_anchor_s16le_pipe_with_master_subs(
                &cfg.master_file,
                cfg.master_anchor_track,
                cfg.anchor_rate,
                Some(2),
                master_est_dur_s,
                master_anchor_codec,
                master_subs_mks_target,
            )
            .context("extract master anchor via s16le pipe")
        });

        let donor_handle = scope.spawn(move || -> Result<(Vec<i16>, Option<PreparedDubs>)> {
            let extract_standalone_donor_anchor = |label: &str| -> Result<Vec<i16>> {
                let downmix_mono = ffmpeg::supports_native_mono_downmix(donor_anchor_codec);
                tracing::info!(
                    track = cfg.donor_anchor_track,
                    codec = donor_anchor_codec.unwrap_or("unknown"),
                    rate = cfg.anchor_rate,
                    downmix_mono,
                    filter_size = ffmpeg::ANCHOR_RESAMPLE_FILTER_SIZE,
                    fps_fused = donor_anchor_af.is_some(),
                    est_dur_s = ?donor_est_dur_s,
                    "{label}"
                );
                match donor_anchor_af {
                    Some(af) => ffmpeg::extract_anchor_s16le_pipe_with_filter(
                        &cfg.donor_file,
                        cfg.donor_anchor_track,
                        cfg.anchor_rate,
                        Some(2),
                        af,
                        donor_est_dur_s,
                        donor_anchor_codec,
                    ),
                    None => ffmpeg::extract_anchor_s16le_pipe_with_threads(
                        &cfg.donor_file,
                        cfg.donor_anchor_track,
                        cfg.anchor_rate,
                        Some(2),
                        donor_est_dur_s,
                        donor_anchor_codec,
                    ),
                }
                .context("extract donor anchor via s16le pipe")
            };

            if !cfg.donor_dub_tracks.is_empty() {
                let mka_targets: Vec<(u32, PathBuf)> = cfg
                    .donor_dub_tracks
                    .iter()
                    .map(|&idx| (idx, ws.child(&format!("donor_dub_{idx}.mka"))))
                    .collect();
                let mka_outputs: Vec<ffmpeg::DonorDubOutput<'_>> = mka_targets
                    .iter()
                    .map(|(idx, path)| ffmpeg::DonorDubOutput {
                        stream_index: *idx,
                        out_path: path.as_path(),
                    })
                    .collect();

                match ffmpeg::extract_donor_single_pass_pipe_copy_mka(
                    &cfg.donor_file,
                    cfg.donor_anchor_track,
                    cfg.anchor_rate,
                    &mka_outputs,
                    Some(2),
                    donor_est_dur_s,
                    donor_anchor_codec,
                    donor_anchor_af,
                ) {
                    Ok(donor_samples) => {
                        let mut cached = Vec::with_capacity(mka_targets.len());
                        let mut total_mka_bytes = 0u64;
                        let mut meta_ok = true;
                        for (donor_index, mka_path) in &mka_targets {
                            if let Some((sample_rate, channels)) = resolve_cached_mka_track_meta(
                                *donor_index,
                                mka_path,
                                donor_streams,
                            ) {
                                total_mka_bytes +=
                                    std::fs::metadata(mka_path).map(|m| m.len()).unwrap_or(0);
                                cached.push(CachedMkaDub {
                                    donor_index: *donor_index,
                                    mka_path: mka_path.clone(),
                                    sample_rate,
                                    channels,
                                });
                            } else {
                                meta_ok = false;
                                break;
                            }
                        }
                        if meta_ok {
                            tracing::info!(
                                tracks = cached.len(),
                                mka_mib = format!("{:.2}", total_mka_bytes as f64 / (1024.0 * 1024.0)),
                                "cached compressed donor dub stream(s) as local .mka (-c:a copy)"
                            );
                            return Ok((donor_samples, Some(PreparedDubs::CachedMka(cached))));
                        }
                        tracing::warn!(
                            "failed to resolve audio metadata for .mka cache — falling back to PCM WAV extraction"
                        );
                        for (_, path) in &mka_targets {
                            let _ = std::fs::remove_file(path);
                        }
                        return Ok((donor_samples, None));
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "single-pass .mka stream copy failed — falling back to PCM WAV extraction"
                        );
                        for (_, path) in &mka_targets {
                            let _ = std::fs::remove_file(path);
                        }
                    }
                }

                // Transparent fallback: single-pass PCM WAV extraction (`RawS16Le`/`F32Le`).
                let dub_targets: Vec<(u32, PathBuf)> = cfg
                    .donor_dub_tracks
                    .iter()
                    .map(|&idx| (idx, ws.child(&format!("donor_dub_{idx}.wav"))))
                    .collect();
                let dub_outputs: Vec<ffmpeg::DonorDubOutput<'_>> = dub_targets
                    .iter()
                    .map(|(idx, path)| ffmpeg::DonorDubOutput {
                        stream_index: *idx,
                        out_path: path.as_path(),
                    })
                    .collect();

                let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);
                match ffmpeg::extract_donor_single_pass_pipe_with_options(
                    &cfg.donor_file,
                    cfg.donor_anchor_track,
                    cfg.anchor_rate,
                    &dub_outputs,
                    Some(2),
                    dub_pcm,
                    donor_est_dur_s,
                    donor_anchor_codec,
                    donor_anchor_af,
                ) {
                    Ok(donor_samples) => Ok((
                        donor_samples,
                        Some(PreparedDubs::ExtractedWav(
                            dub_targets
                                .into_iter()
                                .map(|(donor_index, wav)| ExtractedDub { donor_index, wav })
                                .collect(),
                        )),
                    )),
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "single-pass donor WAV fallback failed — falling back to standalone anchor pipe + sequential dubs"
                        );
                        for (_, path) in &dub_targets {
                            let _ = std::fs::remove_file(path);
                        }
                        let donor_samples = extract_standalone_donor_anchor(
                            "streaming donor anchor via s16le pipe (fallback)",
                        )?;
                        Ok((donor_samples, None))
                    }
                }
            } else {
                let donor_samples =
                    extract_standalone_donor_anchor("streaming donor anchor via s16le pipe")?;
                Ok((donor_samples, None))
            }
        });

        let m = master_handle
            .join()
            .unwrap_or_else(|_| Err(anyhow!("master anchor extraction thread panicked")));
        let d = donor_handle
            .join()
            .unwrap_or_else(|_| Err(anyhow!("donor extraction thread panicked")));
        (m, d)
    });

    let (master_samples, master_subs_mks) = master_res?;
    // Ensure a freshly created `master_subs.mks` is cleaned up immediately if
    // the concurrent donor extraction fails.
    let mut mks_guard = MasterSubsMksGuard(master_subs_mks);
    let (donor_samples, pre_extracted_dubs) = donor_res?;
    let master_subs_mks = mks_guard.0.take();

    Ok((
        AnchorPcm {
            master_samples,
            donor_samples,
            sample_rate: cfg.anchor_rate,
        },
        pre_extracted_dubs,
        master_subs_mks,
    ))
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

fn extract_dubs(
    cfg: &RunConfig,
    ws: &Workspace,
    reporter: &dyn ProgressReporter,
) -> Result<Vec<ExtractedDub>> {
    let total = cfg.donor_dub_tracks.len().max(1);
    let mut dubs = Vec::with_capacity(cfg.donor_dub_tracks.len());
    let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);
    for (i, &idx) in cfg.donor_dub_tracks.iter().enumerate() {
        let out = ws.child(&format!("donor_dub_{idx}.wav"));
        tracing::info!(track = idx, out = %out.display(), "extracting dub");
        ffmpeg::extract_dub_with_options(&cfg.donor_file, idx, &out, Some(2), dub_pcm)
            .with_context(|| format!("extract dub track {idx}"))?;
        dubs.push(ExtractedDub {
            donor_index: idx,
            wav: out,
        });
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::ExtractDubs,
            fraction: (i + 1) as f32 / total as f32,
            detail: Some(format!("{}/{total} tracks", i + 1)),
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

/// Minimum `|ratio - 1.0|` (1.0%) required before considering an automatic
/// `PureResample -> KeepPitch` retry. Covers genuine pitch-shift FPS conversions
/// (e.g. PAL 25 ↔ 24 = 4.17%, 25 ↔ 23.976 = 4.27%) while skipping sub-percent
/// pull-down ratios like 23.976 ↔ 24.000 (0.10% = 1.7 cents) where `atempo`
/// cannot improve pitch/correlation and would double `[5/7]` runtime for nothing.
const AUTO_KEEP_PITCH_MIN_RATIO_DELTA: f64 = 0.01;

/// Minimum active (non-silent) anchors required before considering an automatic
/// `PureResample -> KeepPitch` correlation retry.
const AUTO_KEEP_PITCH_MIN_ACTIVE_ANCHORS: usize = 6;
/// Maximum active (non-silent) kept-anchor fraction under `PureResample` that
/// triggers an automatic `KeepPitch` retry (`80%`).
const AUTO_KEEP_PITCH_TRIGGER_MAX_KEPT_RATIO: f64 = 0.80;
/// Absolute kept-anchor floor under `PureResample` below which a `KeepPitch`
/// retry is triggered even on shorter episodes.
const AUTO_KEEP_PITCH_TRIGGER_MIN_KEPT_ABS: usize = 4;
/// Minimum active (non-silent) kept-anchor fraction required to promote a
/// `KeepPitch` retry over `PureResample` (`35%`).
const AUTO_KEEP_PITCH_ACCEPT_MIN_KEPT_RATIO: f64 = 0.35;
/// Minimum active kept-anchor ratio improvement (+12 percentage points) required
/// to promote a `KeepPitch` retry over `PureResample`.
const AUTO_KEEP_PITCH_ACCEPT_MIN_RATIO_GAIN: f64 = 0.12;
/// Minimum absolute gain in kept anchors required to promote a `KeepPitch` retry.
const AUTO_KEEP_PITCH_ACCEPT_MIN_GAIN_ABS: usize = 5;

/// Origin of `[5/7]` automatic in-memory FPS/drift refinement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DriftRefinementSource {
    /// Level A: robust linear drift slope estimated directly on sliding anchors.
    ResidualLinearDrift,
    /// Level B: 50 Hz log-RMS audio-only FPS fallback when container video FPS
    /// metadata lied (~4% speed mismatch) and sliding retention collapsed.
    AudioFpsFallback,
}

impl DriftRefinementSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::ResidualLinearDrift => "residual_linear_drift",
            Self::AudioFpsFallback => "audio_fps_fallback",
        }
    }
}

/// Summary of an accepted `[5/7]` in-memory FPS/drift refinement.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
struct DriftRefinementInfo {
    source: DriftRefinementSource,
    initial_ratio: f64,
    residual_factor: f64,
    final_ratio: f64,
    measured_slope: f64,
    snap_label: Option<&'static str>,
    anchors_before: usize,
    anchors_after: usize,
    active_before: usize,
    active_after: usize,
    segments_before: usize,
    segments_after: usize,
    mad_const_before_s: Option<f64>,
    mad_const_after_s: Option<f64>,
}

/// Candidate `>= 1%` FPS ratio detected by Level A or Level B whose in-memory
/// `PureResample` trial failed the fail-safe gate (typically because shifting
/// pitch by ±4.2% destroyed GCC-PHAT on a pitch-preserved PAL/NTSC source).
/// Queued so `run_pipeline` evaluates `KeepPitch` (`atempo`) at this exact
/// `final_ratio` once `donor_samples` has been dropped (zero extra peak RSS).
#[derive(Debug, Clone, Copy)]
struct PendingKeepPitchCandidate {
    source: DriftRefinementSource,
    initial_ratio: f64,
    residual_factor: f64,
    final_ratio: f64,
    measured_slope: f64,
    snap_label: Option<&'static str>,
    anchors_before: usize,
    active_before: usize,
    segments_before: usize,
    mad_const_before_s: Option<f64>,
}

/// FPS information captured by [`fps_normalize_donor`] (and potentially refined
/// in `[5/7]` by Level A/B drift/FPS correction or promoted to `keep_pitch = true`
/// if automatic `PureResample -> KeepPitch` fallback wins) — fed into `[6-7/7]`
/// dub filters, `ScoutFpsSeekSpec` (`LazyScoutPipe`), and the final [`RunSummary`]
/// / `--report`. `stretch_ratio` is `Some` only when a stretch is needed; when
/// `None` the donor plays back at master speed with zero resampling.
#[derive(Debug, Clone, Copy)]
struct FpsInfo {
    master_fps: f64,
    donor_fps: Option<f64>,
    stretch_ratio: Option<f64>,
    pal_pitch_applied: bool,
    keep_pitch: bool,
    audio_fps_detected: bool,
    /// True when `[4/7]` resolved FPS from container video metadata (i.e.
    /// `detect_audio_fps_ratio` did NOT run in `[4/7]`), enabling `[5/7]`
    /// Level B audio-FPS fallback on catastrophic sliding retention.
    video_fps_metadata_used: bool,
    /// Recorded when `[5/7]` Level A or Level B refined the FPS ratio in-memory.
    drift_refinement: Option<DriftRefinementInfo>,
    /// Queued when Level A or Level B detected a `>= 1%` ratio whose in-memory
    /// `PureResample` trial failed the fail-safe gate, so `run_pipeline` tries
    /// `KeepPitch` (`atempo`) before giving up and falling back to `1.0`.
    pending_keep_pitch_candidate: Option<PendingKeepPitchCandidate>,
}

/// Active (non-silent) anchor count used as the fair denominator for `KeepPitch`
/// fallback gates (prevents long mute/black-screen episodes from falsely looking
/// degraded).
fn active_anchors(map: &OffsetMap) -> usize {
    let total_anchors = map.anchor_count + map.rejected_count;
    let silent_anchors = map.diagnostics.rejected_breakdown.silent;
    total_anchors.saturating_sub(silent_anchors)
}

/// Kept-anchor ratio over active (non-silent) anchors (`0.0` when `active == 0`).
fn active_kept_ratio(map: &OffsetMap) -> f64 {
    let active = active_anchors(map);
    if active == 0 {
        0.0
    } else {
        map.anchor_count as f64 / active as f64
    }
}

/// Returns `true` when `[5/7]` correlation using automatic `PureResample`
/// (`asetrate`) degraded below 80% active anchors (or `< 4` kept anchors) to
/// retry with pitch-preserving `KeepPitch` (`atempo`) — e.g. pitch-corrected
/// PAL/NTSC sources where both releases share the same pitch despite a ~4.27%
/// speed difference.
fn should_retry_fps_with_keep_pitch(
    fps_info: &FpsInfo,
    user_keep_pitch: bool,
    map: &OffsetMap,
) -> bool {
    if user_keep_pitch || fps_info.keep_pitch {
        return false;
    }
    let Some(ratio) = fps_info.stretch_ratio else {
        return false;
    };
    if (ratio - 1.0).abs() < AUTO_KEEP_PITCH_MIN_RATIO_DELTA {
        return false;
    }
    if ffmpeg::select_fps_adjust_method(ratio, false) != ffmpeg::FpsAdjustMethod::PureResample {
        return false;
    }
    let active = active_anchors(map);
    if active < AUTO_KEEP_PITCH_MIN_ACTIVE_ANCHORS {
        return false;
    }
    let kept = map.anchor_count;
    let kept_ratio = active_kept_ratio(map);
    kept_ratio < AUTO_KEEP_PITCH_TRIGGER_MAX_KEPT_RATIO
        || kept < AUTO_KEEP_PITCH_TRIGGER_MIN_KEPT_ABS
}

/// Promotion gate: accept a `KeepPitch` retry ONLY when it clears all three
/// non-silent quality criteria (`kp_ratio >= 35%`, `+12 pp` over `PureResample`,
/// and at least `+5` kept anchors — comparing against `pure_kept` normalized to
/// `kp_active` so a clean `KeepPitch` lock with fewer dense opening fallback
/// windows, e.g. `24/40 (60%) -> 25/25 (100%)`, is never penalized for locking
/// immediately), so mismatched/wrong-episode inputs or marginal noise never
/// falsely switch methods.
fn should_accept_keep_pitch_retry(pure_map: &OffsetMap, kp_map: &OffsetMap) -> bool {
    let kp_active = active_anchors(kp_map);
    if kp_active == 0 {
        return false;
    }
    let pure_kept = pure_map.anchor_count;
    let kp_kept = kp_map.anchor_count;
    let pure_ratio = active_kept_ratio(pure_map);
    let kp_ratio = active_kept_ratio(kp_map);
    let pure_equiv_kept = (pure_ratio * kp_active as f64).round() as usize;
    let abs_gain_ok = kp_kept >= pure_kept.saturating_add(AUTO_KEEP_PITCH_ACCEPT_MIN_GAIN_ABS)
        || (kp_active >= AUTO_KEEP_PITCH_MIN_ACTIVE_ANCHORS
            && kp_kept >= pure_equiv_kept.saturating_add(AUTO_KEEP_PITCH_ACCEPT_MIN_GAIN_ABS));
    kp_ratio >= AUTO_KEEP_PITCH_ACCEPT_MIN_KEPT_RATIO
        && kp_ratio >= pure_ratio + AUTO_KEEP_PITCH_ACCEPT_MIN_RATIO_GAIN
        && abs_gain_ok
}

/// Promote `FpsInfo` in-place after an accepted `PureResample -> KeepPitch`
/// fallback so `[6-7/7]` dub filters, `ScoutFpsSeekSpec` (`LazyScoutPipe`), and
/// `--report` (`pal_pitch_applied = false`) stay 100% consistent.
fn apply_keep_pitch_promotion(fps_info: &mut FpsInfo) {
    fps_info.keep_pitch = true;
    fps_info.pal_pitch_applied = false;
}

/// Gate deciding whether a `KeepPitch` (`atempo`) retry on a queued Level A/B
/// candidate (`>= 1%` ratio whose `PureResample` trial failed) should be promoted.
fn should_accept_pending_keep_pitch_candidate(
    baseline_map: Option<&OffsetMap>,
    kp_map: &OffsetMap,
) -> bool {
    match baseline_map {
        Some(base) => should_accept_keep_pitch_retry(base, kp_map),
        None => {
            let kp_active = active_anchors(kp_map);
            kp_active > 0
                && kp_map.anchor_count >= correlation::offset_map::MIN_VALID_ANCHORS_FOR_DRIFT
                && active_kept_ratio(kp_map) >= AUTO_KEEP_PITCH_ACCEPT_MIN_KEPT_RATIO
        }
    }
}

/// Promote `FpsInfo` in-place when a queued Level A/B `KeepPitch` (`atempo`)
/// candidate passes the promotion gate, propagating `(Some(final_ratio), keep_pitch = true)`
/// cleanly in a single pass to `[6-7/7]` and `--report`.
fn apply_pending_keep_pitch_candidate_promotion(
    fps_info: &mut FpsInfo,
    cand: PendingKeepPitchCandidate,
    kp_map: &OffsetMap,
) {
    fps_info.stretch_ratio = Some(cand.final_ratio);
    fps_info.audio_fps_detected = true;
    fps_info.donor_fps = Some(fps_info.master_fps * cand.final_ratio);
    apply_keep_pitch_promotion(fps_info);
    fps_info.pending_keep_pitch_candidate = None;
    fps_info.drift_refinement = Some(DriftRefinementInfo {
        source: cand.source,
        initial_ratio: cand.initial_ratio,
        residual_factor: cand.residual_factor,
        final_ratio: cand.final_ratio,
        measured_slope: cand.measured_slope,
        snap_label: cand.snap_label,
        anchors_before: cand.anchors_before,
        anchors_after: kp_map.anchor_count,
        active_before: cand.active_before,
        active_after: active_anchors(kp_map),
        segments_before: cand.segments_before,
        segments_after: kp_map.segments.len(),
        mad_const_before_s: cand.mad_const_before_s,
        mad_const_after_s: None,
    });
}

/// Rare fallback helper: when dub tracks were already extracted & stretched as
/// WAVs (because `.mka` caching was unavailable) and `[5/7]` changed the final
/// FPS ratio or promoted to `KeepPitch`, re-extract each dub track directly from
/// `cfg.donor_file` with the single final FPS filter (or no filter if `ratio`
/// snapped back to `None` / `1.0`) so dubs are NEVER double-resampled.
fn reextract_dub_wavs_with_fps(
    cfg: &RunConfig,
    wavs: &mut [ExtractedDub],
    workspace: &Workspace,
    donor_streams: &[ffprobe::AudioStream],
    ratio: Option<f64>,
    keep_pitch: bool,
) -> Result<()> {
    if wavs.is_empty() {
        return Ok(());
    }
    let stretched_dir = workspace.child("stretched");
    if !stretched_dir.exists() {
        std::fs::create_dir_all(&stretched_dir).context("create stretched workspace dir")?;
    }
    let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);
    for dub in wavs.iter_mut() {
        let (_, in_sr) = donor_anchor_stream_meta(donor_streams, dub.donor_index);
        let af_opt = ratio.map(|r| {
            let method = ffmpeg::select_fps_adjust_method(r, keep_pitch);
            ffmpeg::build_fps_audio_filter(in_sr, r, method, None)
        });
        let suffix = match (ratio.is_some(), keep_pitch) {
            (false, _) => "unfiltered",
            (true, true) => "keep_pitch",
            (true, false) => "refined_fps",
        };
        let out_path = stretched_dir.join(format!("donor_dub_{}_{suffix}.wav", dub.donor_index));
        ffmpeg::extract_dub_with_filter(
            &cfg.donor_file,
            dub.donor_index,
            &out_path,
            Some(4),
            dub_pcm,
            af_opt.as_deref(),
        )
        .with_context(|| format!("ffmpeg final-FPS dub WAV re-extract track #{}", dub.donor_index))?;
        let old_path = std::mem::replace(&mut dub.wav, out_path);
        if !cfg.keep_temp && old_path != dub.wav {
            let _ = std::fs::remove_file(&old_path);
        }
    }
    Ok(())
}

#[cfg(test)]
fn reextract_dub_wavs_with_keep_pitch(
    cfg: &RunConfig,
    wavs: &mut [ExtractedDub],
    workspace: &Workspace,
    donor_streams: &[ffprobe::AudioStream],
    ratio: f64,
) -> Result<()> {
    reextract_dub_wavs_with_fps(cfg, wavs, workspace, donor_streams, Some(ratio), true)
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

/// Result of re-validating a donor anchor that was pre-stretched in `[2/7]`
/// against the actual decoded durations in `[4/7]`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PreStretchValidation {
    /// Ratio matches decoded durations (or `FpsMode::Forced` bypassed the
    /// pulldown guard). Keep `anchors.donor_samples` and skip anchor stretch.
    Accepted { unstretched_donor_dur_s: f64 },
    /// Decoded duration contradicted container metadata (false pulldown/telecine):
    /// discard `anchors.donor_samples` and re-extract donor anchor without FPS filter.
    RejectedPulldown {
        unstretched_donor_dur_s: f64,
        duration_ratio: f64,
    },
}

/// Reconstruct the original (unstretched) donor duration from the decoded
/// pre-stretched anchor duration (`unstretched = decoded_stretched / ratio`,
/// since `ratio = target_duration / input_duration`) and re-run
/// [`should_reject_video_fps_ratio`].
fn validate_pre_stretched_donor_anchor(
    ratio: f64,
    master_decoded_dur_s: f64,
    donor_stretched_decoded_dur_s: f64,
    needs_pulldown_check: bool,
) -> PreStretchValidation {
    let unstretched_donor_dur_s = if ratio.is_finite() && ratio > 0.0 {
        donor_stretched_decoded_dur_s / ratio
    } else {
        donor_stretched_decoded_dur_s
    };
    if needs_pulldown_check && master_decoded_dur_s > 0.0 && unstretched_donor_dur_s > 0.0 {
        if let Some(duration_ratio) =
            should_reject_video_fps_ratio(ratio, master_decoded_dur_s, unstretched_donor_dur_s)
        {
            return PreStretchValidation::RejectedPulldown {
                unstretched_donor_dur_s,
                duration_ratio,
            };
        }
    }
    PreStretchValidation::Accepted {
        unstretched_donor_dur_s,
    }
}

fn fps_adjust_method_label(method: ffmpeg::FpsAdjustMethod) -> &'static str {
    match method {
        ffmpeg::FpsAdjustMethod::PureResample => "pure resample (asetrate/aresample)",
        ffmpeg::FpsAdjustMethod::KeepPitch => "pitch-preserving (atempo)",
    }
}

/// Branch on the user's chosen `FpsMode` and either skip the adjustment entirely
/// (Disabled, identity ratio, or false pulldown mismatch), reuse a donor anchor
/// already FPS-stretched during `[2/7]` (re-validated against decoded durations
/// with safe pulldown fallback), or run [`run_donor_stretch`] via streaming FFmpeg.
///
/// Returns the FPS info used downstream (offset-map jump threshold, `[5/7]` linear
/// drift guard, `[6/7]` dub stretching, and the final run summary / `--report`).
#[allow(clippy::too_many_arguments)]
fn fps_normalize_donor(
    cfg: &RunConfig,
    anchors: &mut AnchorPcm,
    dubs: &mut PreparedDubs,
    workspace: &Workspace,
    donor_streams: &[ffprobe::AudioStream],
    media: &PreProbeMediaInfo,
    pre_stretch: Option<&DonorAnchorPreStretch>,
    reporter: &dyn ProgressReporter,
) -> Result<FpsInfo> {
    let master_fps = media.master_fps;
    let has_unstretched_dub_wavs =
        matches!(dubs, PreparedDubs::ExtractedWav(wavs) if !wavs.is_empty());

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
                keep_pitch: cfg.keep_pitch,
                audio_fps_detected: false,
                video_fps_metadata_used: false,
                drift_refinement: None,
            pending_keep_pitch_candidate: None,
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
                    donor_fps: media.master_video_fps.map(|mf| mf * ratio),
                    stretch_ratio: None,
                    pal_pitch_applied: false,
                    keep_pitch: cfg.keep_pitch,
                    audio_fps_detected: false,
                    video_fps_metadata_used: false,
                    drift_refinement: None,
            pending_keep_pitch_candidate: None,
                });
            }
            let title = format!("Adjusting donor audio FPS (forced ratio {ratio:.6})");
            let method = if let Some(plan) = pre_stretch {
                let method_label = fps_adjust_method_label(plan.method);
                if has_unstretched_dub_wavs {
                    run_donor_stretch(
                        cfg,
                        anchors,
                        dubs,
                        workspace,
                        donor_streams,
                        reporter,
                        plan.ratio,
                        title,
                        true,
                    )?
                } else {
                    tracing::info!(
                        ratio = format!("{:.6}", plan.ratio),
                        method = ?plan.method,
                        "donor anchor FPS stretch already fused in [2/7] — skipping anchor re-extraction in [4/7]"
                    );
                    emit_fps_skip(
                        reporter,
                        &title,
                        &format!(
                            "anchor stretch already fused in [2/7] ({method_label}; dubs stretched in [6/7])"
                        ),
                    );
                    plan.method
                }
            } else {
                run_donor_stretch(
                    cfg,
                    anchors,
                    dubs,
                    workspace,
                    donor_streams,
                    reporter,
                    ratio,
                    title,
                    false,
                )?
            };
            Ok(FpsInfo {
                master_fps,
                donor_fps: media.master_video_fps.map(|mf| mf * ratio),
                stretch_ratio: Some(ratio),
                pal_pitch_applied: cfg.pal_pitch_correction
                    && method == ffmpeg::FpsAdjustMethod::PureResample,
                keep_pitch: method == ffmpeg::FpsAdjustMethod::KeepPitch,
                audio_fps_detected: false,
                video_fps_metadata_used: false,
                drift_refinement: None,
            pending_keep_pitch_candidate: None,
            })
        }
        cli::FpsMode::DonorFps(donor_fps) => {
            if let Some(mf) = media.master_video_fps {
                let ratio = donor_fps / mf;
                if !ratio.is_finite()
                    || ratio <= 0.0
                    || (ratio - 1.0).abs() <= FPS_IDENTITY_THRESHOLD
                {
                    emit_fps_skip(
                        reporter,
                        &format!("Checking fps ({mf:.3} vs {donor_fps:.3}, --donor-fps)"),
                        "no fps mismatch",
                    );
                    return Ok(FpsInfo {
                        master_fps: mf,
                        donor_fps: Some(donor_fps),
                        stretch_ratio: None,
                        pal_pitch_applied: false,
                        keep_pitch: cfg.keep_pitch,
                        audio_fps_detected: false,
                        video_fps_metadata_used: false,
                        drift_refinement: None,
            pending_keep_pitch_candidate: None,
                    });
                }
                let title = format!(
                    "Adjusting donor audio FPS ({donor_fps:.3} → {mf:.3} fps, --donor-fps ratio {ratio:.6})"
                );
                let method = if let Some(plan) = pre_stretch {
                    let method_label = fps_adjust_method_label(plan.method);
                    if has_unstretched_dub_wavs {
                        run_donor_stretch(
                            cfg,
                            anchors,
                            dubs,
                            workspace,
                            donor_streams,
                            reporter,
                            plan.ratio,
                            title,
                            true,
                        )?
                    } else {
                        tracing::info!(
                            master_fps = mf,
                            donor_fps,
                            ratio = format!("{:.6}", plan.ratio),
                            method = ?plan.method,
                            "donor anchor FPS stretch (--donor-fps) already fused in [2/7] — skipping anchor re-extraction in [4/7]"
                        );
                        emit_fps_skip(
                            reporter,
                            &title,
                            &format!(
                                "anchor stretch already fused in [2/7] ({method_label}; dubs stretched in [6/7])"
                            ),
                        );
                        plan.method
                    }
                } else {
                    run_donor_stretch(
                        cfg,
                        anchors,
                        dubs,
                        workspace,
                        donor_streams,
                        reporter,
                        ratio,
                        title,
                        false,
                    )?
                };
                Ok(FpsInfo {
                    master_fps: mf,
                    donor_fps: Some(donor_fps),
                    stretch_ratio: Some(ratio),
                    pal_pitch_applied: cfg.pal_pitch_correction
                        && method == ffmpeg::FpsAdjustMethod::PureResample,
                    keep_pitch: method == ffmpeg::FpsAdjustMethod::KeepPitch,
                    audio_fps_detected: false,
                    video_fps_metadata_used: false,
                    drift_refinement: None,
            pending_keep_pitch_candidate: None,
                })
            } else {
                tracing::warn!(
                    donor_fps,
                    "master has no video stream — cannot form donor_fps/master_fps from --donor-fps alone; trying audio-only FPS detection"
                );
                if let Some(est) = correlation::detect_audio_fps_ratio(
                    &anchors.master_samples,
                    &anchors.donor_samples,
                    anchors.sample_rate,
                ) {
                    let title = format!(
                        "Adjusting donor audio FPS (audio-detected ratio {:.6}, {})",
                        est.ratio, est.standard_label
                    );
                    let method = run_donor_stretch(
                        cfg,
                        anchors,
                        dubs,
                        workspace,
                        donor_streams,
                        reporter,
                        est.ratio,
                        title,
                        false,
                    )?;
                    Ok(FpsInfo {
                        master_fps,
                        donor_fps: Some(donor_fps),
                        stretch_ratio: Some(est.ratio),
                        pal_pitch_applied: cfg.pal_pitch_correction
                            && method == ffmpeg::FpsAdjustMethod::PureResample,
                        keep_pitch: method == ffmpeg::FpsAdjustMethod::KeepPitch,
                        audio_fps_detected: true,
                        video_fps_metadata_used: false,
                        drift_refinement: None,
            pending_keep_pitch_candidate: None,
                    })
                } else {
                    emit_fps_skip(
                        reporter,
                        "Checking fps (--donor-fps)",
                        "master has no video stream — audio FPS check found no mismatch",
                    );
                    Ok(FpsInfo {
                        master_fps,
                        donor_fps: Some(donor_fps),
                        stretch_ratio: None,
                        pal_pitch_applied: false,
                        keep_pitch: cfg.keep_pitch,
                        audio_fps_detected: false,
                        video_fps_metadata_used: false,
                        drift_refinement: None,
            pending_keep_pitch_candidate: None,
                    })
                }
            }
        }
        cli::FpsMode::Auto => {
            // If either donor or master lacks a video stream, attempt low-RAM
            // 50 Hz log-RMS audio-only FPS detection on the already-decoded
            // `AnchorPcm` buffers before giving up.
            let (Some(master_video_fps), Some(donor_fps)) =
                (media.master_video_fps, media.donor_fps)
            else {
                let missing_label = match (media.master_video_fps, media.donor_fps) {
                    (Some(_), None) => "donor has no video stream",
                    (None, Some(_)) => "master has no video stream",
                    (None, None) => "master and donor have no video stream",
                    (Some(_), Some(_)) => unreachable!(),
                };
                if let Some(est) = correlation::detect_audio_fps_ratio(
                    &anchors.master_samples,
                    &anchors.donor_samples,
                    anchors.sample_rate,
                ) {
                    let inferred_donor_fps = media.master_video_fps.map(|mf| mf * est.ratio);
                    tracing::info!(
                        missing = missing_label,
                        ratio = format!("{:.6}", est.ratio),
                        raw_ratio = format!("{:.6}", est.raw_ratio),
                        standard_label = est.standard_label,
                        inferred_donor_fps = ?inferred_donor_fps,
                        inliers = est.inliers_used,
                        runs = est.runs_used,
                        span_s = format!("{:.1}", est.span_s),
                        mad_const_ms = format!("{:.1}", est.mad_const_s * 1000.0),
                        mad_linear_ms = format!("{:.1}", est.mad_linear_s * 1000.0),
                        "audio-only FPS auto-detection found speed mismatch"
                    );
                    let title = match inferred_donor_fps {
                        Some(d_fps) => format!(
                            "Adjusting donor audio FPS (audio-detected {d_fps:.3} fps, ratio {:.6}, {})",
                            est.ratio, est.standard_label
                        ),
                        None => format!(
                            "Adjusting donor audio FPS (audio-detected ratio {:.6}, {})",
                            est.ratio, est.standard_label
                        ),
                    };
                    let method = run_donor_stretch(
                        cfg,
                        anchors,
                        dubs,
                        workspace,
                        donor_streams,
                        reporter,
                        est.ratio,
                        title,
                        false,
                    )?;
                    let note = match inferred_donor_fps {
                        Some(d_fps) => format!(
                            "Audio-detected donor FPS: {d_fps:.3} fps (ratio {:.6}, {}, {} inliers across {} run(s), MAD {:.0}ms → {:.0}ms)",
                            est.ratio,
                            est.standard_label,
                            est.inliers_used,
                            est.runs_used,
                            est.mad_const_s * 1000.0,
                            est.mad_linear_s * 1000.0,
                        ),
                        None => format!(
                            "Audio-detected FPS ratio: {:.6} ({}, {} inliers across {} run(s), MAD {:.0}ms → {:.0}ms)",
                            est.ratio,
                            est.standard_label,
                            est.inliers_used,
                            est.runs_used,
                            est.mad_const_s * 1000.0,
                            est.mad_linear_s * 1000.0,
                        ),
                    };
                    reporter.emit(PipelineEvent::PhaseNote {
                        id: PhaseId::FpsNormalize,
                        line: note,
                    });
                    return Ok(FpsInfo {
                        master_fps,
                        donor_fps: inferred_donor_fps,
                        stretch_ratio: Some(est.ratio),
                        pal_pitch_applied: cfg.pal_pitch_correction
                            && method == ffmpeg::FpsAdjustMethod::PureResample,
                        keep_pitch: method == ffmpeg::FpsAdjustMethod::KeepPitch,
                        audio_fps_detected: true,
                        video_fps_metadata_used: false,
                        drift_refinement: None,
            pending_keep_pitch_candidate: None,
                    });
                }
                emit_fps_skip(
                    reporter,
                    "Checking fps",
                    &format!("{missing_label} — audio FPS check found no mismatch"),
                );
                return Ok(FpsInfo {
                    master_fps,
                    donor_fps: media.donor_fps,
                    stretch_ratio: None,
                    pal_pitch_applied: false,
                    keep_pitch: cfg.keep_pitch,
                    audio_fps_detected: false,
                    video_fps_metadata_used: false,
                    drift_refinement: None,
            pending_keep_pitch_candidate: None,
                });
            };
            let master_fps = master_video_fps;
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
                    keep_pitch: cfg.keep_pitch,
                    audio_fps_detected: false,
                    video_fps_metadata_used: true,
                    drift_refinement: None,
            pending_keep_pitch_candidate: None,
                });
            }

            if let Some(plan) = pre_stretch {
                match validate_pre_stretched_donor_anchor(
                    plan.ratio,
                    anchors.master_duration_s(),
                    anchors.donor_duration_s(),
                    plan.needs_post_decode_pulldown_check,
                ) {
                    PreStretchValidation::Accepted {
                        unstretched_donor_dur_s,
                    } => {
                        let title = format!(
                            "Adjusting donor audio FPS ({:.3} → {:.3} fps, ratio {:.6})",
                            donor_fps, master_fps, plan.ratio
                        );
                        let method_label = fps_adjust_method_label(plan.method);
                        let method = if has_unstretched_dub_wavs {
                            run_donor_stretch(
                                cfg,
                                anchors,
                                dubs,
                                workspace,
                                donor_streams,
                                reporter,
                                plan.ratio,
                                title,
                                true,
                            )?
                        } else {
                            tracing::info!(
                                master_fps,
                                donor_fps,
                                ratio = format!("{:.6}", plan.ratio),
                                method = ?plan.method,
                                master_dur_s = format!("{:.2}", anchors.master_duration_s()),
                                unstretched_donor_dur_s = format!("{unstretched_donor_dur_s:.2}"),
                                "donor anchor FPS stretch already fused in [2/7] — skipping anchor re-extraction in [4/7]"
                            );
                            emit_fps_skip(
                                reporter,
                                &title,
                                &format!(
                                    "anchor stretch already fused in [2/7] ({method_label}; dubs stretched in [6/7])"
                                ),
                            );
                            plan.method
                        };
                        return Ok(FpsInfo {
                            master_fps,
                            donor_fps: Some(donor_fps),
                            stretch_ratio: Some(plan.ratio),
                            pal_pitch_applied: cfg.pal_pitch_correction
                                && method == ffmpeg::FpsAdjustMethod::PureResample,
                            keep_pitch: method == ffmpeg::FpsAdjustMethod::KeepPitch,
                            audio_fps_detected: false,
                            video_fps_metadata_used: true,
                            drift_refinement: None,
            pending_keep_pitch_candidate: None,
                        });
                    }
                    PreStretchValidation::RejectedPulldown {
                        unstretched_donor_dur_s,
                        duration_ratio,
                    } => {
                        tracing::warn!(
                            master_fps,
                            donor_fps,
                            video_ratio = format!("{:.6}", plan.ratio),
                            duration_ratio = format!("{duration_ratio:.6}"),
                            master_dur_s = format!("{:.2}", anchors.master_duration_s()),
                            unstretched_donor_dur_s = format!("{unstretched_donor_dur_s:.2}"),
                            "decoded durations contradicted container metadata (likely pulldown/telecine) — discarding fused [2/7] anchor stretch and re-extracting unfiltered donor anchor"
                        );
                        reporter.emit(PipelineEvent::PhaseStarted {
                            id: PhaseId::FpsNormalize,
                            title: format!("Checking fps ({master_fps:.3} vs {donor_fps:.3})"),
                            eta_hint: None,
                            detail: Some(format!(
                                "pulldown fallback: re-extracting unfiltered donor anchor (video ratio {:.4} vs duration ratio {:.4})",
                                plan.ratio, duration_ratio
                            )),
                        });
                        // Free the pre-stretched buffer BEFORE spawning FFmpeg so peak RSS never increases.
                        let (donor_anchor_codec, _) =
                            donor_anchor_stream_meta(donor_streams, cfg.donor_anchor_track);
                        let was_auto_decimated = anchors.sample_rate < cfg.anchor_rate
                            && cfg.anchor_rate == anchors.sample_rate.saturating_mul(2);
                        let extract_sr = if was_auto_decimated {
                            cfg.anchor_rate
                        } else {
                            anchors.sample_rate
                        };
                        anchors.donor_samples = Vec::new();
                        anchors.donor_samples = ffmpeg::extract_anchor_s16le_pipe_with_threads(
                            &cfg.donor_file,
                            cfg.donor_anchor_track,
                            extract_sr,
                            Some(4),
                            (unstretched_donor_dur_s > 0.0).then_some(unstretched_donor_dur_s),
                            donor_anchor_codec,
                        )
                        .context("fallback re-extract unfiltered donor anchor after pulldown rejection")?;
                        if was_auto_decimated {
                            audio::bandwidth::decimate_2x_inplace(&mut anchors.donor_samples);
                        }
                        reporter.emit(PipelineEvent::PhaseFinished {
                            id: PhaseId::FpsNormalize,
                            summary: Some(format!(
                                "rejected video ratio {:.4} vs duration ratio {:.4} (likely pulldown) — re-extracted unfiltered donor anchor, assuming 1.0",
                                plan.ratio, duration_ratio
                            )),
                        });
                        return Ok(FpsInfo {
                            master_fps,
                            donor_fps: Some(donor_fps),
                            stretch_ratio: None,
                            pal_pitch_applied: false,
                            keep_pitch: cfg.keep_pitch,
                            audio_fps_detected: false,
                            video_fps_metadata_used: true,
                            drift_refinement: None,
            pending_keep_pitch_candidate: None,
                        });
                    }
                }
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
                        keep_pitch: cfg.keep_pitch,
                        audio_fps_detected: false,
                        video_fps_metadata_used: true,
                        drift_refinement: None,
            pending_keep_pitch_candidate: None,
                    });
                }
            }

            let title = format!(
                "Adjusting donor audio FPS ({:.3} → {:.3} fps, ratio {:.6})",
                donor_fps, master_fps, ratio
            );
            let method = run_donor_stretch(
                cfg,
                anchors,
                dubs,
                workspace,
                donor_streams,
                reporter,
                ratio,
                title,
                false,
            )?;
            Ok(FpsInfo {
                master_fps,
                donor_fps: Some(donor_fps),
                stretch_ratio: Some(ratio),
                pal_pitch_applied: cfg.pal_pitch_correction
                    && method == ffmpeg::FpsAdjustMethod::PureResample,
                keep_pitch: method == ffmpeg::FpsAdjustMethod::KeepPitch,
                audio_fps_detected: false,
                video_fps_metadata_used: true,
                drift_refinement: None,
            pending_keep_pitch_candidate: None,
            })
        }
    }
}

/// Apply streaming FFmpeg FPS speed adjustment (`-threads 4`) to the donor anchor
/// (re-streamed directly via `s16le` pipe after freeing the un-adjusted donor anchor
/// buffer so peak RSS never increases and zero anchor WAV hits disk — skipped when
/// `anchor_already_stretched` is true) and every extracted dub WAV (preserving all
/// original channels and native sample rate).
#[allow(clippy::too_many_arguments)]
fn run_donor_stretch(
    cfg: &RunConfig,
    anchors: &mut AnchorPcm,
    dubs: &mut PreparedDubs,
    workspace: &Workspace,
    donor_streams: &[ffprobe::AudioStream],
    reporter: &dyn ProgressReporter,
    ratio: f64,
    title: String,
    anchor_already_stretched: bool,
) -> Result<ffmpeg::FpsAdjustMethod> {
    struct Job {
        in_path: PathBuf,
        out_path: PathBuf,
        in_dur_s: f64,
    }

    let anchor_in_dur_s = if anchor_already_stretched {
        0.0
    } else {
        anchors.donor_duration_s()
    };
    let mut jobs: Vec<Job> = Vec::new();
    let mut total_in_duration_s: f64 = anchor_in_dur_s;

    if let PreparedDubs::ExtractedWav(ref wavs) = dubs {
        let stretched_dir = workspace.child("stretched");
        if !stretched_dir.exists() {
            std::fs::create_dir_all(&stretched_dir).context("create stretched workspace dir")?;
        }
        jobs.reserve(wavs.len());
        for dub in wavs.iter() {
            let info = audio::wav::probe_frames(&dub.wav)
                .with_context(|| format!("probe WAV {}", dub.wav.display()))?;
            let in_dur_s = info.frames as f64 / info.sample_rate.max(1) as f64;
            let stem = dub
                .wav
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("stretched");
            let out_path = stretched_dir.join(format!("{stem}_stretched.wav"));
            jobs.push(Job {
                in_path: dub.wav.clone(),
                out_path,
                in_dur_s,
            });
            total_in_duration_s += in_dur_s;
        }
    }

    let method = ffmpeg::select_fps_adjust_method(ratio, cfg.keep_pitch);
    let method_label = fps_adjust_method_label(method);
    let total_files = if anchor_already_stretched {
        jobs.len()
    } else {
        1 + jobs.len()
    };
    let detail = format!(
        "{} file(s), {:.1} min total, {method_label}",
        total_files,
        total_in_duration_s / 60.0,
    );
    reporter.emit(PipelineEvent::PhaseStarted {
        id: PhaseId::FpsNormalize,
        title,
        eta_hint: None,
        detail: Some(detail),
    });

    let total_dur_denom = total_in_duration_s.max(1e-6);
    let mut completed_dur_s = 0.0;

    // 1. Stretch the donor anchor unless it was already fused into [2/7].
    //
    // For `PureResample` (`!keep_pitch && |ratio - 1| <= 0.05`), resample the
    // already-decoded (and, when low-bandwidth, already 2× Kaiser-decimated)
    // in-memory `anchors.donor_samples` in-place using our 32-tap Kaiser-sinc
    // resampler at the exact `effective_fps_stretch_ratio` matching `[2/7]` and
    // `[6-7/7]`:
    // - Eliminates re-reading/re-decoding the donor file over FUSE (~40 s saved);
    // - Preserves exact `[2/7]` stereo->mono downmix parity (avoids `-downmix:0 mono`
    //   mismatch against fused `--donor-fps` extraction) and 31-tap Kaiser AA parity;
    // - Uses only a 2 MiB stripe buffer (zero duplicate track allocation).
    //
    // For `KeepPitch` (`atempo`), re-stream via FFmpeg after freeing the old buffer
    // first so peak RSS never increases, matching `anchors.sample_rate` (and the
    // 2× Kaiser AA filter when auto band-limit was applied).
    if !anchor_already_stretched {
        let (donor_anchor_codec, anchor_in_sr) =
            donor_anchor_stream_meta(donor_streams, cfg.donor_anchor_track);
        match method {
            ffmpeg::FpsAdjustMethod::PureResample => {
                let t_resample = std::time::Instant::now();
                let in_samples = anchors.donor_samples.len();
                let eff_ratio = ffmpeg::effective_fps_stretch_ratio(
                    anchor_in_sr.max(48_000),
                    ratio,
                    method,
                );
                audio::bandwidth::resample_pure_inplace(&mut anchors.donor_samples, eff_ratio);
                tracing::info!(
                    ratio = format!("{ratio:.6}"),
                    eff_ratio = format!("{eff_ratio:.9}"),
                    sample_rate = anchors.sample_rate,
                    in_samples,
                    out_samples = anchors.donor_samples.len(),
                    elapsed_ms = format!("{:.1}", t_resample.elapsed().as_secs_f64() * 1000.0),
                    "FPS-stretched donor anchor in-place via Kaiser-sinc PureResample"
                );
            }
            ffmpeg::FpsAdjustMethod::KeepPitch => {
                let was_auto_decimated = anchors.sample_rate < cfg.anchor_rate
                    && cfg.anchor_rate == anchors.sample_rate.saturating_mul(2);
                let extract_sr = if was_auto_decimated {
                    cfg.anchor_rate
                } else {
                    anchors.sample_rate
                };
                let anchor_filter =
                    ffmpeg::build_fps_audio_filter(anchor_in_sr, ratio, method, Some(extract_sr));
                let est_stretched_dur_s =
                    estimate_stretched_duration_s(Some(anchor_in_dur_s), ratio);
                anchors.donor_samples = Vec::new();
                anchors.donor_samples = ffmpeg::extract_anchor_s16le_pipe_with_filter(
                    &cfg.donor_file,
                    cfg.donor_anchor_track,
                    extract_sr,
                    Some(4),
                    &anchor_filter,
                    est_stretched_dur_s,
                    donor_anchor_codec,
                )
                .context("ffmpeg FPS adjust donor anchor via s16le pipe")?;
                if was_auto_decimated {
                    audio::bandwidth::decimate_2x_inplace(&mut anchors.donor_samples);
                }
            }
        }

        completed_dur_s = anchor_in_dur_s;
        reporter.emit(PipelineEvent::PhaseProgress {
            id: PhaseId::FpsNormalize,
            fraction: (completed_dur_s / total_dur_denom).clamp(0.0, 1.0) as f32,
            detail: Some(format!("1/{total_files} files")),
        });
    }

    // 2. Stretch each dub WAV in streaming fashion.
    let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);
    for (idx, job) in jobs.iter().enumerate() {
        let base_dur = completed_dur_s;
        let job_dur = job.in_dur_s;
        let file_idx = if anchor_already_stretched {
            idx + 1
        } else {
            idx + 2
        };
        let progress_fn = |frac: f32| {
            let overall = ((base_dur + job_dur * f64::from(frac)) / total_dur_denom).clamp(0.0, 1.0)
                as f32;
            reporter.emit(PipelineEvent::PhaseProgress {
                id: PhaseId::FpsNormalize,
                fraction: overall,
                detail: Some(format!("{file_idx}/{total_files} files")),
            });
        };
        ffmpeg::adjust_fps_wav_with_pcm(
            &job.in_path,
            &job.out_path,
            ratio,
            cfg.keep_pitch,
            None,
            dub_pcm,
            &progress_fn,
        )
        .with_context(|| format!("ffmpeg FPS adjust {}", job.in_path.display()))?;
        completed_dur_s += job_dur;
    }

    for job in &jobs {
        if !job.out_path.exists() {
            return Err(anyhow!(
                "ffmpeg FPS adjustment did not produce expected output: {}",
                job.out_path.display()
            ));
        }
    }

    if let PreparedDubs::ExtractedWav(ref mut wavs) = dubs {
        for (dub, job) in wavs.iter_mut().zip(jobs.iter()) {
            dub.wav = job.out_path.clone();
        }
    }

    if !cfg.keep_temp {
        for job in &jobs {
            let _ = std::fs::remove_file(&job.in_path);
        }
    }

    let summary = if anchor_already_stretched {
        format!(
            "anchor stretch fused in [2/7]; adjusted {} dub WAV(s) by ratio {:.6} ({method_label})",
            jobs.len(),
            ratio,
        )
    } else {
        format!(
            "adjusted {} file(s) by ratio {:.6} ({method_label})",
            total_files,
            ratio,
        )
    };
    reporter.emit(PipelineEvent::PhaseFinished {
        id: PhaseId::FpsNormalize,
        summary: Some(summary),
    });

    Ok(method)
}

/// Apply streaming FFmpeg FPS adjustment (`-threads 4`) ONLY to the extracted dub
/// WAVs after post-correlation linear drift detection in [5/7].
///
/// Called after anchor PCM buffers have been dropped from RAM so peak memory does
/// not increase, and without repeating correlation on the anchor track.
fn run_dubs_fps_adjust(
    cfg: &RunConfig,
    dubs: &mut [ExtractedDub],
    workspace: &Workspace,
    reporter: &dyn ProgressReporter,
    ratio: f64,
    keep_pitch: bool,
) -> Result<()> {
    if dubs.is_empty() {
        return Ok(());
    }
    let stretched_dir = workspace.child("stretched");
    if !stretched_dir.exists() {
        std::fs::create_dir_all(&stretched_dir).context("create stretched workspace dir")?;
    }

    let method = ffmpeg::select_fps_adjust_method(ratio, keep_pitch);
    tracing::info!(
        tracks = dubs.len(),
        ratio = format!("{ratio:.6}"),
        ?method,
        keep_pitch,
        "resampling dub WAVs for post-correlation linear drift correction"
    );

    let dub_pcm = ffmpeg::DubPcmFormat::for_codec(cfg.dub_codec);
    let mut out_paths: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(dubs.len());
    let total = dubs.len();
    for (idx, dub) in dubs.iter().enumerate() {
        let stem = dub
            .wav
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dub");
        let out_path = stretched_dir.join(format!("{stem}_drift.wav"));
        let progress_fn = |frac: f32| {
            let overall = ((idx as f32 + frac) / total as f32).clamp(0.0, 1.0);
            reporter.emit(PipelineEvent::PhaseProgress {
                id: PhaseId::Correlate,
                fraction: overall,
                detail: Some(format!("drift-adjust dub {}/{total}", idx + 1)),
            });
        };
        ffmpeg::adjust_fps_wav_with_pcm(
            &dub.wav,
            &out_path,
            ratio,
            keep_pitch,
            None,
            dub_pcm,
            &progress_fn,
        )
        .with_context(|| format!("ffmpeg post-drift adjust {}", dub.wav.display()))?;
        if !out_path.exists() {
            return Err(anyhow!(
                "ffmpeg post-drift adjustment did not produce expected output: {}",
                out_path.display()
            ));
        }
        out_paths.push((dub.wav.clone(), out_path));
    }

    for (dub, (old_path, new_path)) in dubs.iter_mut().zip(out_paths) {
        dub.wav = new_path;
        if !cfg.keep_temp {
            let _ = std::fs::remove_file(&old_path);
        }
    }

    Ok(())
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
                master_filled_intervals: Vec::new(),
            },
            super::SyncedDub {
                donor_index: 3,
                wav: synced_3.clone(),
                pre_encoded: true,
                effective_cuts_master_s: Vec::new(),
                master_recap_filled_s: 0.0,
                master_filled_intervals: Vec::new(),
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
            anchor_rate_explicit: false,
            correlation_window_s: 30.0,
            max_drift_s: 120.0,
            max_segment_jump_s: 0.25,
            snap_radius_s: 30.0,
            crossfade_ms: 10,
            smooth_gaps: true,
            fill_recap_from_master: true,
            fill_extended_scenes: false,
            reordered_scenes: false,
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
            no_fused_mux: false,
        };
        let fps = super::FpsInfo {
            master_fps: 23.976,
            donor_fps: Some(23.976),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: false,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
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
            donor_intro_end_master_s: None,
            diagnostics: Default::default(),
        };
        let started = std::time::Instant::now();

        // 1. Recap filled from Master (70.188s): total_silence_inserted_s == 0.0,
        //    silence line omitted, master_recap_filled_s == Some(70.188) + detailed summary line emitted.
        let recap_intervals = vec![crate::report::MasterFilledInterval {
            kind: "recap".to_string(),
            start_s: 0.0,
            end_s: recap_s,
            duration_s: recap_s,
            gain_db: None,
            left_xfade_ms: None,
            right_xfade_ms: None,
        }];
        let summary_filled = super::build_run_summary(
            &cfg,
            &fps,
            &map,
            &[],
            recap_s,
            recap_intervals,
            started,
        );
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
                .any(|l| l == "Master audio filled: 70.188s [recap 00:00.000..01:10.188]"),
            "expected 'Master audio filled: 70.188s [recap 00:00.000..01:10.188]' in {lines_filled:?}"
        );

        // 2. --fill-recap-from-master false (or silence fallback): master_recap_filled_s == 0.0,
        //    total_silence_inserted_s stays 70.188s and summary always emits `Master audio filled: 0.000s`.
        let mut cfg_disabled = cfg.clone();
        cfg_disabled.fill_recap_from_master = false;
        let summary_silent = super::build_run_summary(
            &cfg_disabled,
            &fps,
            &map,
            &[],
            0.0,
            Vec::new(),
            started,
        );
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
            lines_silent
                .iter()
                .any(|l| l == "Master audio filled: 0.000s"),
            "Master audio filled: 0.000s must always be shown when none filled: {lines_silent:?}"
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
        let summary_both = super::build_run_summary(
            &cfg,
            &fps,
            &map_with_gap,
            &[],
            recap_s,
            vec![crate::report::MasterFilledInterval {
                kind: "recap".to_string(),
                start_s: 0.0,
                end_s: recap_s,
                duration_s: recap_s,
                gain_db: None,
                left_xfade_ms: None,
                right_xfade_ms: None,
            }],
            started,
        );
        assert!((summary_both.total_silence_inserted_s - 3.250).abs() < 1e-3);
        assert_eq!(summary_both.master_recap_filled_s, Some(recap_s));
    }

    /// Part 4 end-to-end integration test:
    /// Run the full `run_pipeline` on real FFmpeg-generated MKVs twice:
    /// 1. Single-pass fused `[6-7/7]` (`no_fused_mux: false`)
    /// 2. Classic two-stage `[6/7]` + `[7/7]` (`no_fused_mux: true`)
    /// Verifies exact parity of output streams (video, master anchor, Opus dub, subtitles),
    /// metadata (language, title), dispositions, durations, `--report` JSON, and that
    /// fused mode emits `PhaseId::SpliceAndRemux` without creating intermediate `.mka` dubs.
    #[test]
    fn fused_single_pass_mux_matches_classic_two_stage_streams_metadata_and_report() {
        use std::sync::Mutex;

        if !crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return;
        }

        struct RecordingReporter {
            phases: Mutex<Vec<crate::progress::PhaseId>>,
        }
        impl crate::progress::ProgressReporter for RecordingReporter {
            fn emit(&self, ev: crate::progress::PipelineEvent) {
                if let crate::progress::PipelineEvent::PhaseStarted { id, .. } = ev {
                    self.phases.lock().unwrap().push(id);
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let sr = 48_000u32;
        let dur_s = 22usize;

        // Deterministic broadband audio so sliding GCC-PHAT locks cleanly at offset = 0.0 s.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_sample = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state as u32) as f32 / u32::MAX as f32) * 0.6 - 0.3
        };
        let n_frames = dur_s * sr as usize;
        let mut anchor_pcm = Vec::with_capacity(n_frames * 2);
        let mut dub_pcm = Vec::with_capacity(n_frames * 2);
        for f in 0..n_frames {
            let s = next_sample();
            anchor_pcm.push(s);
            anchor_pcm.push(s * 0.9);
            let t = f as f32 / sr as f32;
            dub_pcm.push((2.0 * std::f32::consts::PI * 260.0 * t).sin() * 0.35);
            dub_pcm.push((2.0 * std::f32::consts::PI * 330.0 * t).cos() * 0.30);
        }
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let anchor_wav = dir.path().join("anchor.wav");
        let dub_wav = dir.path().join("dub.wav");
        crate::audio::wav::write_interleaved_f32(&anchor_wav, &anchor_pcm, &spec).unwrap();
        crate::audio::wav::write_interleaved_f32(&dub_wav, &dub_pcm, &spec).unwrap();

        let sub_srt = dir.path().join("master.srt");
        std::fs::write(&sub_srt, "1\n00:00:01,000 --> 00:00:03,000\nHello world\n\n").unwrap();

        let master_mkv = dir.path().join("master.mkv");
        let st_m = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=22",
                "-i",
            ])
            .arg(&anchor_wav)
            .arg("-i")
            .arg(&sub_srt)
            .args([
                "-map", "0:v", "-map", "1:a", "-map", "2:s",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", "-b:a", "128k",
                "-c:s", "srt",
                "-metadata:s:a:0", "language=eng",
                "-metadata:s:s:0", "language=eng",
            ])
            .arg(&master_mkv)
            .status()
            .expect("mux master");
        assert!(st_m.success());

        let donor_mkv = dir.path().join("donor.mkv");
        let st_d = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=22",
                "-i",
            ])
            .arg(&dub_wav)
            .arg("-i")
            .arg(&anchor_wav)
            .args([
                "-map", "0:v", "-map", "1:a", "-map", "2:a",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a:0", "eac3", "-b:a:0", "192k",
                "-c:a:1", "eac3", "-b:a:1", "192k",
                "-metadata:s:a:0", "language=por",
                "-metadata:s:a:0", "title=Portuguese Dub",
                "-metadata:s:a:1", "language=eng",
            ])
            .arg(&donor_mkv)
            .status()
            .expect("mux donor");
        assert!(st_d.success());

        let make_cfg = |out_mkv: std::path::PathBuf,
                        report: std::path::PathBuf,
                        tmp: std::path::PathBuf,
                        no_fused_mux: bool| {
            crate::cli::RunConfig {
                master_file: master_mkv.clone(),
                donor_file: donor_mkv.clone(),
                master_anchor_track: 1,
                donor_anchor_track: 2,
                donor_dub_tracks: vec![1],
                output_file: out_mkv,
                keep_temp: false,
                keep_tail: true,
                include_donor_anchor: false,
                solo_dub: false,
                temp_dir: Some(tmp),
                threads: Some(2),
                silence_db: -35.0,
                silence_min_ms: 120,
                anchor_rate: 8_000,
                anchor_rate_explicit: false,
                correlation_window_s: 10.0,
                max_drift_s: 5.0,
                max_segment_jump_s: 5.0,
                snap_radius_s: 5.0,
                crossfade_ms: 10,
                smooth_gaps: true,
                fill_recap_from_master: true,
            fill_extended_scenes: false,
            reordered_scenes: false,
                gap_fill_margin_s: 0.5,
                speech_db: -34.0,
                gap_fill_max_ratio: 1.1,
                gap_fill_silence_fade_ms: 30,
                pal_pitch_correction: false,
                keep_pitch: false,
                anchor_only_validation: false,
                report_path: Some(report),
                dub_codec: crate::cli::DubCodec::Opus,
                dub_bitrate_kbps: Some(128),
                opus_complexity: 0,
                fps_mode: crate::cli::FpsMode::Auto,
                keep_master_subs: true,
                include_donor_forced_subs: false,
                donor_subs_explicit: Vec::new(),
                no_fused_mux,
            }
        };

        let out_fused = dir.path().join("out_fused.mkv");
        let rep_fused = dir.path().join("report_fused.json");
        let tmp_fused = dir.path().join("tmp_fused");
        let rec_fused = RecordingReporter {
            phases: Mutex::new(Vec::new()),
        };
        crate::run_pipeline(
            make_cfg(out_fused.clone(), rep_fused.clone(), tmp_fused, false),
            &rec_fused,
        )
        .expect("fused pipeline");

        let out_classic = dir.path().join("out_classic.mkv");
        let rep_classic = dir.path().join("report_classic.json");
        let tmp_classic = dir.path().join("tmp_classic");
        let rec_classic = RecordingReporter {
            phases: Mutex::new(Vec::new()),
        };
        crate::run_pipeline(
            make_cfg(out_classic.clone(), rep_classic.clone(), tmp_classic, true),
            &rec_classic,
        )
        .expect("classic pipeline");

        // Verify phase structure.
        let p_fused = rec_fused.phases.lock().unwrap().clone();
        let p_classic = rec_classic.phases.lock().unwrap().clone();
        assert!(p_fused.contains(&crate::progress::PhaseId::SpliceAndRemux));
        assert!(!p_fused.contains(&crate::progress::PhaseId::Splice));
        assert!(!p_fused.contains(&crate::progress::PhaseId::Remux));
        assert!(p_classic.contains(&crate::progress::PhaseId::Splice));
        assert!(p_classic.contains(&crate::progress::PhaseId::Remux));
        assert!(!p_classic.contains(&crate::progress::PhaseId::SpliceAndRemux));

        // Verify exact stream / codec / language / title / disposition parity via ffprobe.
        let fused_audio = crate::ffprobe::list_audio_streams(&out_fused).expect("probe fused");
        let classic_audio = crate::ffprobe::list_audio_streams(&out_classic).expect("probe classic");
        assert_eq!(fused_audio.len(), 2);
        assert_eq!(fused_audio.len(), classic_audio.len());
        for (a, b) in fused_audio.iter().zip(classic_audio.iter()) {
            assert_eq!(a.codec_name, b.codec_name);
            assert_eq!(a.channels, b.channels);
            assert_eq!(a.sample_rate, b.sample_rate);
            assert_eq!(a.language(), b.language());
            assert_eq!(a.title(), b.title());
        }
        assert_eq!(fused_audio[1].codec_name, "opus");
        assert_eq!(fused_audio[1].language(), Some("por"));
        assert_eq!(fused_audio[1].title(), Some("Portuguese Dub"));

        let fused_subs = crate::ffprobe::list_subtitle_streams(&out_fused).expect("probe subs");
        let classic_subs = crate::ffprobe::list_subtitle_streams(&out_classic).expect("probe subs");
        assert_eq!(fused_subs.len(), 1);
        assert_eq!(fused_subs.len(), classic_subs.len());

        // Verify `--report` JSON parity.
        let jf: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rep_fused).unwrap()).unwrap();
        let jc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rep_classic).unwrap()).unwrap();
        assert_eq!(jf["segments"], jc["segments"]);
        assert_eq!(jf["summary"]["segments"], jc["summary"]["segments"]);
        assert_eq!(
            jf["summary"]["total_silence_inserted_s"],
            jc["summary"]["total_silence_inserted_s"]
        );
    }

    #[test]
    fn build_offset_map_separates_default_extended_and_reordered_modes() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let sr = 4_000u32;
        let s = sr as usize;
        let make_scene = |seed: u64, dur_s: usize| -> Vec<i16> {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut out = Vec::with_capacity(dur_s * s);
            for i in 0..dur_s * s {
                let t = i as f32 / sr as f32;
                let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 2.7 * t).sin().abs();
                let v = rng.gen_range(-0.35_f32..0.35) * env;
                out.push((v * 32_768.0).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16);
            }
            out
        };

        // Donor order: [A(35s), B(35s), C(35s), D(35s)] = 140s
        // Master order: [A(35s), D(35s), C(35s), B(35s)] = 140s
        // Swapped scenes D (offset +70s) and B (offset -70s) exceed max_drift_s = 20s.
        let scene_a = make_scene(0xA101, 35);
        let scene_b = make_scene(0xB202, 35);
        let scene_c = make_scene(0xC303, 35);
        let scene_d = make_scene(0xD404, 35);

        let mut donor = Vec::with_capacity(140 * s);
        donor.extend_from_slice(&scene_a);
        donor.extend_from_slice(&scene_b);
        donor.extend_from_slice(&scene_c);
        donor.extend_from_slice(&scene_d);

        let mut master = Vec::with_capacity(140 * s);
        master.extend_from_slice(&scene_a);
        master.extend_from_slice(&scene_d);
        master.extend_from_slice(&scene_c);
        master.extend_from_slice(&scene_b);

        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let make_cfg = |fill_extended_scenes: bool, reordered_scenes: bool| crate::cli::RunConfig {
            master_file: dir.path().join("m.mkv"),
            donor_file: dir.path().join("d.mkv"),
            master_anchor_track: 1,
            donor_anchor_track: 1,
            donor_dub_tracks: vec![2],
            output_file: dir.path().join("o.mkv"),
            keep_temp: false,
            keep_tail: false,
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            threads: Some(2),
            silence_db: -35.0,
            silence_min_ms: 120,
            anchor_rate: sr,
            anchor_rate_explicit: false,
            correlation_window_s: 16.0,
            max_drift_s: 20.0,
            max_segment_jump_s: 15.0,
            snap_radius_s: 15.0,
            crossfade_ms: 10,
            smooth_gaps: true,
            fill_recap_from_master: true,
            fill_extended_scenes,
            reordered_scenes,
            gap_fill_margin_s: 0.6,
            speech_db: -34.0,
            gap_fill_max_ratio: 1.1,
            gap_fill_silence_fade_ms: 30,
            pal_pitch_correction: false,
            keep_pitch: false,
            anchor_only_validation: false,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 0,
            fps_mode: crate::cli::FpsMode::Disabled,
            keep_master_subs: true,
            include_donor_forced_subs: false,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
        };
        let reporter = crate::progress::NullReporter;

        // 1. Default mode: strictly monotonic (never activates global non-monotonic search).
        let (map_default, _, _, _) = super::build_offset_map(
            &make_cfg(false, false),
            super::AnchorPcm {
                master_samples: master.clone(),
                donor_samples: donor.clone(),
                sample_rate: sr,
            },
            &ws,
            24.0,
            false,
            &reporter,
        )
        .expect("default map");
        assert!(
            !map_default.is_non_linear(),
            "default mode must stay strictly monotonic"
        );
        assert!(
            map_default.reordered_scenes().is_empty(),
            "default mode must not run reordered-scene rescue"
        );

        // 2. `--fill-extended-scenes` alone: strictly monotonic (skips global non-monotonic search).
        let (map_ext_only, _, _, _) = super::build_offset_map(
            &make_cfg(true, false),
            super::AnchorPcm {
                master_samples: master.clone(),
                donor_samples: donor.clone(),
                sample_rate: sr,
            },
            &ws,
            24.0,
            false,
            &reporter,
        )
        .expect("extended-only map");
        assert!(
            !map_ext_only.is_non_linear(),
            "--fill-extended-scenes alone must stay strictly monotonic"
        );
        assert!(
            map_ext_only.reordered_scenes().is_empty(),
            "--fill-extended-scenes alone must not run reordered-scene rescue"
        );

        // 3. `--reordered-scenes` alone: activates global non-monotonic rescue!
        let (map_reord_only, _, _, _) = super::build_offset_map(
            &make_cfg(false, true),
            super::AnchorPcm {
                master_samples: master.clone(),
                donor_samples: donor.clone(),
                sample_rate: sr,
            },
            &ws,
            24.0,
            false,
            &reporter,
        )
        .expect("reordered-only map");
        assert!(
            map_reord_only.is_non_linear(),
            "--reordered-scenes alone must activate non-monotonic mapping"
        );
        assert!(
            !map_reord_only.reordered_scenes().is_empty(),
            "--reordered-scenes alone must rescue swapped scenes, got segs={:?}",
            map_reord_only.segments
        );

        // 4. `--fill-extended-scenes --reordered-scenes`: activates non-monotonic rescue!
        let (map_both, _, _, _) = super::build_offset_map(
            &make_cfg(true, true),
            super::AnchorPcm {
                master_samples: master,
                donor_samples: donor,
                sample_rate: sr,
            },
            &ws,
            24.0,
            false,
            &reporter,
        )
        .expect("combined map");
        assert!(
            map_both.is_non_linear(),
            "--fill-extended-scenes --reordered-scenes must activate non-monotonic mapping"
        );
        assert!(
            !map_both.reordered_scenes().is_empty(),
            "--fill-extended-scenes --reordered-scenes must rescue swapped scenes, got segs={:?}",
            map_both.segments
        );
    }

    #[test]
    fn pre_stretch_plan_and_post_decode_validation_rules() {
        let pal_to_ntsc = 25.0 / (24_000.0 / 1001.0); // ~1.0427083
        let ntsc_to_pal = (24_000.0 / 1001.0) / 25.0; // ~0.959041
        let pulldown_ratio = (30_000.0 / 1001.0) / (24_000.0 / 1001.0); // 1.25

        // 1. Disabled mode never pre-stretches.
        let pal_media = super::PreProbeMediaInfo {
            master_fps: 24_000.0 / 1001.0,
            master_video_fps: Some(24_000.0 / 1001.0),
            donor_fps: Some(25.0),
            master_est_dur_s: Some(2700.0),
            donor_est_dur_s: Some(2700.0 / pal_to_ntsc),
        };
        assert!(super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Disabled,
            false,
            16_000,
            48_000,
            &pal_media,
        )
        .is_none());

        // 2. Auto mode with missing master or donor container duration defers to [4/7].
        let missing_donor_dur = super::PreProbeMediaInfo {
            donor_est_dur_s: None,
            ..pal_media
        };
        assert!(super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Auto,
            false,
            16_000,
            48_000,
            &missing_donor_dur,
        )
        .is_none());
        let missing_master_dur = super::PreProbeMediaInfo {
            master_est_dur_s: None,
            ..pal_media
        };
        assert!(super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Auto,
            false,
            16_000,
            48_000,
            &missing_master_dur,
        )
        .is_none());

        // 3. Auto mode rejects 29.97 pulldown in pre-check when container durations match (~1.0).
        let pulldown_media = super::PreProbeMediaInfo {
            master_fps: 24_000.0 / 1001.0,
            master_video_fps: Some(24_000.0 / 1001.0),
            donor_fps: Some(30_000.0 / 1001.0),
            master_est_dur_s: Some(2700.0),
            donor_est_dur_s: Some(2700.0),
        };
        assert!(super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Auto,
            false,
            16_000,
            48_000,
            &pulldown_media,
        )
        .is_none());

        // 4. Auto mode accepts genuine PAL 25 -> 23.976 and emits :filter_size=32 anchor filter.
        let plan_pure = super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Auto,
            false,
            16_000,
            48_000,
            &pal_media,
        )
        .expect("PAL 25 -> 23.976 should pre-stretch in [2/7]");
        assert!((plan_pure.ratio - pal_to_ntsc).abs() < 1e-9);
        assert_eq!(plan_pure.method, crate::ffmpeg::FpsAdjustMethod::PureResample);
        assert!(plan_pure.audio_filter.contains("aresample=16000:filter_size=32"));
        assert!(plan_pure.needs_post_decode_pulldown_check);

        // 5. Auto mode with --keep-pitch selects KeepPitch (atempo) + :filter_size=32.
        let plan_kp = super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Auto,
            true,
            16_000,
            48_000,
            &pal_media,
        )
        .expect("PAL 25 -> 23.976 with keep_pitch should pre-stretch");
        assert_eq!(plan_kp.method, crate::ffmpeg::FpsAdjustMethod::KeepPitch);
        assert!(plan_kp.audio_filter.contains("atempo="));
        assert!(plan_kp.audio_filter.contains("aresample=16000:filter_size=32"));

        // 6. Forced mode bypasses pulldown check even when durations are absent, and skips identity.
        assert!(super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Forced(1.0),
            false,
            16_000,
            48_000,
            &missing_donor_dur,
        )
        .is_none());
        let plan_forced = super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::Forced(pal_to_ntsc),
            false,
            16_000,
            48_000,
            &missing_donor_dur,
        )
        .expect("Forced non-identity ratio should pre-stretch");
        assert!(!plan_forced.needs_post_decode_pulldown_check);

        // 6b. DonorFps mode pre-stretches when master has video FPS (even when donor has no video),
        //     and defers to [4/7] when master has no video stream.
        let videoless_donor_media = super::PreProbeMediaInfo {
            master_fps: 24.0,
            master_video_fps: Some(24.0),
            donor_fps: None,
            master_est_dur_s: Some(10_288.0),
            donor_est_dur_s: Some(10_263.0),
        };
        let plan_donor_fps = super::plan_donor_anchor_pre_stretch(
            crate::cli::FpsMode::DonorFps(24_000.0 / 1001.0),
            false,
            16_000,
            48_000,
            &videoless_donor_media,
        )
        .expect("DonorFps(23.976) against 24.000 master should pre-stretch in [2/7]");
        assert!((plan_donor_fps.ratio - (1000.0 / 1001.0)).abs() < 1e-12);
        assert!(!plan_donor_fps.needs_post_decode_pulldown_check);

        let videoless_master_media = super::PreProbeMediaInfo {
            master_fps: 25.0,
            master_video_fps: None,
            donor_fps: None,
            master_est_dur_s: Some(10_288.0),
            donor_est_dur_s: Some(10_263.0),
        };
        assert!(
            super::plan_donor_anchor_pre_stretch(
                crate::cli::FpsMode::DonorFps(24_000.0 / 1001.0),
                false,
                16_000,
                48_000,
                &videoless_master_media,
            )
            .is_none(),
            "DonorFps must NOT divide by fallback master_fps=25.0 when master has no video stream"
        );

        // 7. Stretched duration capacity estimate matches `dur * ratio`.
        assert!(
            (super::estimate_stretched_duration_s(Some(2589.41), pal_to_ntsc).unwrap()
                - 2589.41 * pal_to_ntsc)
                .abs()
                < 1e-6
        );
        assert!(
            (super::estimate_stretched_duration_s(Some(2700.0), ntsc_to_pal).unwrap()
                - 2700.0 * ntsc_to_pal)
                .abs()
                < 1e-6
        );
        assert_eq!(super::estimate_stretched_duration_s(None, pal_to_ntsc), None);

        // 8. Post-decode revalidation reconstructs `unstretched = decoded_stretched / ratio`.
        // 23.976 -> 25.000 (ratio = 0.959041): donor 2700s stretched to 2589.41s.
        let stretched_ntsc_to_pal = 2700.0 * ntsc_to_pal;
        match super::validate_pre_stretched_donor_anchor(
            ntsc_to_pal,
            stretched_ntsc_to_pal,
            stretched_ntsc_to_pal,
            true,
        ) {
            super::PreStretchValidation::Accepted {
                unstretched_donor_dur_s,
            } => {
                assert!((unstretched_donor_dur_s - 2700.0).abs() < 1e-6);
            }
            other => panic!("expected Accepted for 23.976 -> 25.000, got {other:?}"),
        }

        // False pulldown where container lied: real audio 2700s was stretched by 1.25 -> 3375s.
        match super::validate_pre_stretched_donor_anchor(
            pulldown_ratio,
            2700.0,
            2700.0 * pulldown_ratio,
            true,
        ) {
            super::PreStretchValidation::RejectedPulldown {
                unstretched_donor_dur_s,
                duration_ratio,
            } => {
                assert!((unstretched_donor_dur_s - 2700.0).abs() < 1e-6);
                assert!((duration_ratio - 1.0).abs() < 1e-6);
            }
            other => panic!("expected RejectedPulldown for lied container duration, got {other:?}"),
        }
    }

    #[test]
    fn fps_normalize_donor_skips_stretch_when_fused_and_falls_back_on_pulldown() {
        use std::sync::Mutex;

        struct RecordingSummaries(Mutex<Vec<String>>);
        impl crate::progress::ProgressReporter for RecordingSummaries {
            fn emit(&self, ev: crate::progress::PipelineEvent) {
                if let crate::progress::PipelineEvent::PhaseFinished {
                    id: crate::progress::PhaseId::FpsNormalize,
                    summary: Some(s),
                } = ev
                {
                    self.0.lock().unwrap().push(s);
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let pal_to_ntsc = 25.0 / (24_000.0 / 1001.0);
        let sr = 16_000u32;

        // Path 1: Normal fused case — donor_file does NOT exist, proving run_donor_stretch
        // is completely skipped and anchors.donor_samples is preserved untouched.
        let mut cfg = crate::cli::RunConfig {
            master_file: dir.path().join("nonexistent_master.mkv"),
            donor_file: dir.path().join("nonexistent_donor.mkv"),
            master_anchor_track: 1,
            donor_anchor_track: 1,
            donor_dub_tracks: vec![2],
            output_file: dir.path().join("out.mkv"),
            keep_temp: false,
            keep_tail: false,
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            threads: Some(2),
            silence_db: -45.0,
            silence_min_ms: 200,
            anchor_rate: sr,
            anchor_rate_explicit: false,
            correlation_window_s: 30.0,
            max_drift_s: 60.0,
            max_segment_jump_s: 10.0,
            snap_radius_s: 30.0,
            crossfade_ms: 10,
            smooth_gaps: true,
            fill_recap_from_master: true,
            fill_extended_scenes: false,
            reordered_scenes: false,
            gap_fill_margin_s: 1.0,
            speech_db: -25.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            pal_pitch_correction: true,
            keep_pitch: false,
            anchor_only_validation: false,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 0,
            fps_mode: crate::cli::FpsMode::Auto,
            keep_master_subs: true,
            include_donor_forced_subs: false,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
        };

        let media_pal = super::PreProbeMediaInfo {
            master_fps: 24_000.0 / 1001.0,
            master_video_fps: Some(24_000.0 / 1001.0),
            donor_fps: Some(25.0),
            master_est_dur_s: Some(10.0),
            donor_est_dur_s: Some(10.0 / pal_to_ntsc),
        };
        let pre_plan = super::plan_donor_anchor_pre_stretch(
            cfg.fps_mode,
            cfg.keep_pitch,
            cfg.anchor_rate,
            48_000,
            &media_pal,
        )
        .expect("pre_plan");
        let sentinel_donor: Vec<i16> = (0..(10 * sr as usize))
            .map(|i| ((i % 97) as i16 - 48) * 320)
            .collect();
        let mut anchors = super::AnchorPcm {
            master_samples: vec![3277_i16; 10 * sr as usize],
            donor_samples: sentinel_donor.clone(),
            sample_rate: sr,
        };
        let mut dubs = super::PreparedDubs::CachedMka(vec![super::CachedMkaDub {
            donor_index: 2,
            mka_path: dir.path().join("donor_dub_2.mka"),
            sample_rate: 48_000,
            channels: 2,
        }]);
        let donor_streams = vec![crate::ffprobe::AudioStream {
            index: 1,
            codec_name: "eac3".into(),
            channels: 6,
            sample_rate: "48000".into(),
            channel_layout: Some("5.1(side)".into()),
            tags: Default::default(),
            disposition: Default::default(),
        }];
        let rec_normal = RecordingSummaries(Mutex::new(Vec::new()));
        let fps_info = super::fps_normalize_donor(
            &cfg,
            &mut anchors,
            &mut dubs,
            &ws,
            &donor_streams,
            &media_pal,
            Some(&pre_plan),
            &rec_normal,
        )
        .expect("fused [4/7] must succeed without touching disk");

        assert_eq!(anchors.donor_samples, sentinel_donor, "donor anchor PCM must be preserved");
        assert!((fps_info.master_fps - 24_000.0 / 1001.0).abs() < 1e-6);
        assert_eq!(fps_info.donor_fps, Some(25.0));
        assert!(
            (fps_info.stretch_ratio.expect("stretch_ratio") - pal_to_ntsc).abs() < 1e-9,
            "stretch_ratio must stay set so [5/7] disables drift and [6/7] stretches dubs"
        );
        assert!(fps_info.pal_pitch_applied);
        let summaries = rec_normal.0.lock().unwrap();
        assert_eq!(summaries.len(), 1);
        assert!(
            summaries[0].contains("fused in [2/7]"),
            "expected [4/7] summary to mention fused [2/7], got: {}",
            summaries[0]
        );

        // Path 2: Fallback when decoded duration contradicts container duration (pulldown).
        if !crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return;
        }
        let donor_mkv = dir.path().join("pulldown_donor.mkv");
        let mux = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=30000/1001:d=1.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.5",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
            ])
            .arg(&donor_mkv)
            .output()
            .expect("mux pulldown donor mkv");
        assert!(
            mux.status.success(),
            "mux pulldown donor mkv failed: {}",
            String::from_utf8_lossy(&mux.stderr)
        );

        let pulldown_ratio = (30_000.0 / 1001.0) / (24_000.0 / 1001.0); // 1.25
        cfg.donor_file = donor_mkv;
        let lied_media = super::PreProbeMediaInfo {
            master_fps: 24_000.0 / 1001.0,
            master_video_fps: Some(24_000.0 / 1001.0),
            donor_fps: Some(30_000.0 / 1001.0),
            master_est_dur_s: Some(1.5),
            // Simulated lied container duration (1.2s) that tricked pre-check into pre-stretching:
            donor_est_dur_s: Some(1.2),
        };
        let lied_plan = super::plan_donor_anchor_pre_stretch(
            cfg.fps_mode,
            cfg.keep_pitch,
            cfg.anchor_rate,
            48_000,
            &lied_media,
        )
        .expect("lied container duration passes pre-check");

        // Decoded audio was really 1.5s, so pre-stretched donor anchor has 1.5 * 1.25 = 1.875s.
        let mut fallback_anchors = super::AnchorPcm {
            master_samples: vec![0_i16; (1.5 * sr as f64) as usize],
            donor_samples: vec![8192_i16; (1.5 * pulldown_ratio * sr as f64) as usize],
            sample_rate: sr,
        };
        let fallback_streams = vec![crate::ffprobe::AudioStream {
            index: 1,
            codec_name: "aac".into(),
            channels: 1,
            sample_rate: "48000".into(),
            channel_layout: Some("mono".into()),
            tags: Default::default(),
            disposition: Default::default(),
        }];
        let rec_fallback = RecordingSummaries(Mutex::new(Vec::new()));
        let fb_fps = super::fps_normalize_donor(
            &cfg,
            &mut fallback_anchors,
            &mut dubs,
            &ws,
            &fallback_streams,
            &lied_media,
            Some(&lied_plan),
            &rec_fallback,
        )
        .expect("pulldown fallback re-extraction must succeed");

        assert_eq!(
            fb_fps.stretch_ratio, None,
            "pulldown fallback must clear stretch_ratio"
        );
        assert!(!fb_fps.pal_pitch_applied);
        let reextracted_dur_s = fallback_anchors.donor_duration_s();
        assert!(
            (reextracted_dur_s - 1.5).abs() < 0.10,
            "fallback must re-extract unfiltered ~1.5s donor anchor (not 1.875s stretched), got {reextracted_dur_s:.3}s"
        );
        let fb_summaries = rec_fallback.0.lock().unwrap();
        assert_eq!(fb_summaries.len(), 1);
        assert!(
            fb_summaries[0].contains("re-extracted unfiltered donor anchor"),
            "expected pulldown fallback summary, got: {}",
            fb_summaries[0]
        );
    }

    #[test]
    fn auto_keep_pitch_fallback_trigger_and_promotion_gates() {
        let ratio = (24_000.0 / 1001.0) / 25.0; // Film 23.976 -> PAL 25 (~0.959041)
        let make_fps = |stretch_ratio: Option<f64>, keep_pitch: bool, pal_pitch: bool| {
            super::FpsInfo {
                master_fps: 25.0,
                donor_fps: Some(24_000.0 / 1001.0),
                stretch_ratio,
                pal_pitch_applied: pal_pitch,
                keep_pitch,
                audio_fps_detected: false,
                video_fps_metadata_used: false,
                drift_refinement: None,
            pending_keep_pitch_candidate: None,
            }
        };
        let make_map = |kept: usize, rejected: usize, silent: usize| {
            let mut diagnostics = crate::correlation::offset_map::AnchorDiagnostics::default();
            diagnostics.rejected_breakdown.silent = silent;
            diagnostics.rejected_breakdown.outlier = rejected.saturating_sub(silent);
            crate::correlation::OffsetMap {
                segments: vec![crate::correlation::Segment {
                    master_start_s: 0.0,
                    master_end_s: 2634.0,
                    donor_offset_s: 0.0,
                }],
                master_duration_s: 2634.0,
                anchor_count: kept,
                rejected_count: rejected,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: 2634.0,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics,
            }
        };

        let fps_pure = make_fps(Some(ratio), false, true);

        // 1. Severe collapse (2/191 -> 176/183): MUST trigger retry and promote.
        let map_s02e04_pure = make_map(2, 189, 0);
        let map_s02e04_kp = make_map(176, 7, 0);
        assert!(
            super::should_retry_fps_with_keep_pitch(&fps_pure, false, &map_s02e04_pure),
            "2/191 under PureResample must trigger KeepPitch fallback"
        );
        assert!(
            super::should_accept_keep_pitch_retry(&map_s02e04_pure, &map_s02e04_kp),
            "2/191 -> 176/183 must be promoted to KeepPitch"
        );

        // 2. Partial survival like S02E06 (148/229 = 64.6% -> 215/229 = 93.9%):
        //    MUST trigger retry and promote.
        let map_s02e06_pure = make_map(148, 81, 0);
        let map_s02e06_kp = make_map(215, 14, 0);
        assert!(
            super::should_retry_fps_with_keep_pitch(&fps_pure, false, &map_s02e06_pure),
            "148/229 (64.6%) under PureResample must trigger KeepPitch fallback"
        );
        assert!(
            super::should_accept_keep_pitch_retry(&map_s02e06_pure, &map_s02e06_kp),
            "148/229 (64.6%) -> 215/229 (93.9%) must be promoted to KeepPitch"
        );

        // 3. Promotion updates FpsInfo cleanly: keep_pitch = true, pal_pitch_applied = false.
        let mut promoted = fps_pure;
        assert!(promoted.pal_pitch_applied);
        assert!(!promoted.keep_pitch);
        super::apply_keep_pitch_promotion(&mut promoted);
        assert!(promoted.keep_pitch);
        assert!(!promoted.pal_pitch_applied);
        assert_eq!(promoted.stretch_ratio, Some(ratio));

        // 4. Mostly silent movie (120 kept of 200 total, 60 silent => 120/140 = 85.7% active):
        //    must NOT falsely trigger retry.
        let map_silent_heavy = make_map(120, 80, 60);
        assert_eq!(super::active_anchors(&map_silent_heavy), 140);
        assert!((super::active_kept_ratio(&map_silent_heavy) - (120.0 / 140.0)).abs() < 1e-12);
        assert!(
            !super::should_retry_fps_with_keep_pitch(&fps_pure, false, &map_silent_heavy),
            "120/140 active (85.7%) with 60 silent windows must NOT trigger retry"
        );

        // 4b. Zero active anchors (all silent): active_kept_ratio == 0.0, must NOT trigger or promote.
        let map_all_silent = make_map(0, 12, 12);
        assert_eq!(super::active_anchors(&map_all_silent), 0);
        assert_eq!(super::active_kept_ratio(&map_all_silent), 0.0);
        assert!(!super::should_retry_fps_with_keep_pitch(
            &fps_pure,
            false,
            &map_all_silent
        ));
        assert!(!super::should_accept_keep_pitch_retry(
            &map_s02e04_pure,
            &map_all_silent
        ));

        // 5. Normal PAL speedup episode (200/229 = 87.3%): must NOT trigger retry.
        let map_healthy = make_map(200, 29, 0);
        assert!(
            !super::should_retry_fps_with_keep_pitch(&fps_pure, false, &map_healthy),
            "200/229 (87.3%) normal PAL speedup must NOT trigger retry"
        );

        // 6. Marginal gain (148/229 = 64.6% -> 160/229 = 69.9%, only +5.3 pp < +12 pp):
        //    MUST reject KeepPitch and keep original PureResample result.
        let map_marginal_kp = make_map(160, 69, 0);
        assert!(
            !super::should_accept_keep_pitch_retry(&map_s02e06_pure, &map_marginal_kp),
            "148/229 -> 160/229 (+5.3 pp) must be rejected by promotion gate"
        );

        // 6b. Short clip gain (< +5 absolute kept anchors despite >= +12 pp): MUST reject.
        let map_short_pure = make_map(4, 6, 0);
        let map_short_kp = make_map(8, 2, 0);
        assert!(
            !super::should_accept_keep_pitch_retry(&map_short_pure, &map_short_kp),
            "4/10 -> 8/10 (+4 abs < +5) must be rejected by absolute gain gate"
        );

        // 7. Wrong episode / mismatched files (2/191 -> 15/191 = 7.9% < 35%):
        //    promotion gate MUST reject so we never falsely switch methods.
        let map_wrong_ep_kp = make_map(15, 176, 0);
        assert!(
            !super::should_accept_keep_pitch_retry(&map_s02e04_pure, &map_wrong_ep_kp),
            "2/191 -> 15/191 (7.9% < 35%) must be rejected by promotion gate"
        );

        // 8. Explicit --keep-pitch OR FpsInfo already KeepPitch: must NEVER trigger retry.
        assert!(!super::should_retry_fps_with_keep_pitch(
            &fps_pure,
            true,
            &map_s02e04_pure
        ));
        assert!(!super::should_retry_fps_with_keep_pitch(
            &fps_pure,
            true,
            &map_s02e06_pure
        ));
        let fps_already_kp = make_fps(Some(ratio), true, false);
        assert!(!super::should_retry_fps_with_keep_pitch(
            &fps_already_kp,
            false,
            &map_s02e06_pure
        ));

        // 9. No stretch or ratio > 5% (already KeepPitch): must NOT retry.
        let fps_none = make_fps(None, false, false);
        assert!(!super::should_retry_fps_with_keep_pitch(
            &fps_none,
            false,
            &map_s02e04_pure
        ));
        let fps_large_ratio = make_fps(Some(1.25), false, false);
        assert!(!super::should_retry_fps_with_keep_pitch(
            &fps_large_ratio,
            false,
            &map_s02e04_pure
        ));

        // 10. Sub-1% pull-down ratios (23.976 <-> 24.000, ~0.10% = 1.7 cents):
        //     must NEVER trigger a wasted KeepPitch retry, while PAL 25 <-> 24 (4.17%)
        //     and 25 <-> 23.976 (4.27%) continue triggering normally.
        let fps_23976_to_24 = make_fps(Some(1000.0 / 1001.0), false, false);
        let fps_24_to_23976 = make_fps(Some(1001.0 / 1000.0), false, false);
        assert!(
            !super::should_retry_fps_with_keep_pitch(&fps_23976_to_24, false, &map_s02e06_pure),
            "23.976/24.000 (0.10%) must NOT trigger KeepPitch retry"
        );
        assert!(
            !super::should_retry_fps_with_keep_pitch(&fps_24_to_23976, false, &map_s02e06_pure),
            "24.000/23.976 (0.10%) must NOT trigger KeepPitch retry"
        );
        let fps_pal_25_24 = make_fps(Some(25.0 / 24.0), false, false);
        let fps_pal_24_25 = make_fps(Some(24.0 / 25.0), false, false);
        assert!(
            super::should_retry_fps_with_keep_pitch(&fps_pal_25_24, false, &map_s02e06_pure),
            "PAL 25/24 (4.17%) must still trigger KeepPitch retry"
        );
        assert!(
            super::should_retry_fps_with_keep_pitch(&fps_pal_24_25, false, &map_s02e06_pure),
            "PAL 24/25 (4.00%) must still trigger KeepPitch retry"
        );
    }

    #[test]
    fn auto_keep_pitch_promotion_propagates_to_scout_fps_seek_and_fused_splice() {
        let ratio = (24_000.0 / 1001.0) / 25.0; // Film 23.976 -> PAL 25 (~0.959041)
        let mut fps_info = super::FpsInfo {
            master_fps: 25.0,
            donor_fps: Some(24_000.0 / 1001.0),
            stretch_ratio: Some(ratio),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: false,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        super::apply_keep_pitch_promotion(&mut fps_info);
        assert!(fps_info.keep_pitch);
        assert!(!fps_info.pal_pitch_applied);

        // 1. Verify dub filter and ScoutFpsSeekSpec (LazyScoutPipe) use KeepPitch (atempo),
        //    never asetrate, when fed `fps_info.keep_pitch = true`.
        let dub_method = crate::ffmpeg::select_fps_adjust_method(ratio, fps_info.keep_pitch);
        assert_eq!(dub_method, crate::ffmpeg::FpsAdjustMethod::KeepPitch);
        let dub_af = crate::ffmpeg::build_fps_audio_filter(48_000, ratio, dub_method, None);
        assert!(
            dub_af.starts_with("atempo="),
            "promoted KeepPitch dub filter must use atempo, got: {dub_af}"
        );
        assert!(
            !dub_af.contains("asetrate"),
            "promoted KeepPitch dub filter must never contain asetrate: {dub_af}"
        );

        // At 44.1 kHz, PureResample rounds asetrate_hz (effective_ratio != ratio), whereas
        // KeepPitch keeps exact `effective_ratio == ratio`.
        let scout_pure = crate::ffmpeg::ScoutFpsSeekSpec::from_fps_ratio(44_100, ratio, false);
        let scout_kp =
            crate::ffmpeg::ScoutFpsSeekSpec::from_fps_ratio(44_100, ratio, fps_info.keep_pitch);
        assert_ne!(scout_pure.effective_ratio, ratio);
        assert!(
            (scout_kp.effective_ratio - ratio).abs() < 1e-12,
            "LazyScoutPipe ScoutFpsSeekSpec must preserve exact ratio under KeepPitch: {} vs {}",
            scout_kp.effective_ratio,
            ratio
        );

        // 2. End-to-end FFmpeg verification of fused [6-7/7] (`run_fused_splice_and_remux`)
        //    for BOTH single-segment (direct pipe) AND multi-segment (WindowedDonorPipe +
        //    LazyScoutPipe with ScoutFpsSeekSpec) when `cfg.keep_pitch == false` but
        //    `fps_info.keep_pitch == true` (promoted fallback): a 1000 Hz donor tone must
        //    remain ~1000 Hz (atempo), NOT pitch-shifted to ~1042.7 Hz (asetrate).
        if !crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), true).expect("ws");
        let master_mkv = dir.path().join("master_25fps.mkv");
        let donor_mka = dir.path().join("donor_dub_1.mka");

        // Master: 4.0 s @ 25 fps with silent 48 kHz mono AAC track.
        let mk_master = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=25:d=4.0",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=mono:d=4.0",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
            ])
            .arg(&master_mkv)
            .output()
            .expect("mux master mkv");
        assert!(
            mk_master.status.success(),
            "mux master failed: {}",
            String::from_utf8_lossy(&mk_master.stderr)
        );

        // Donor .mka: 5.0 s pure 1000 Hz sine @ 48 kHz mono (compressed FLAC in Matroska).
        let mk_donor = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1000:sample_rate=48000:duration=5.0",
                "-c:a",
                "flac",
                "-f",
                "matroska",
            ])
            .arg(&donor_mka)
            .output()
            .expect("mux donor mka");
        assert!(
            mk_donor.status.success(),
            "mux donor mka failed: {}",
            String::from_utf8_lossy(&mk_donor.stderr)
        );

        let measure_dominant_freq_hz = |mkv: &std::path::Path| -> f64 {
            let out = crate::binpath::ffmpeg_command()
                .args([
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                ])
                .arg(mkv)
                .args([
                    "-map",
                    "0:a:1",
                    "-ss",
                    "0.5",
                    "-t",
                    "1.0",
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    "-f",
                    "s16le",
                    "-acodec",
                    "pcm_s16le",
                    "pipe:1",
                ])
                .output()
                .expect("decode fused dub track");
            assert!(
                out.status.success(),
                "decode fused dub failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let samps: Vec<f64> = out
                .stdout
                .chunks_exact(2)
                .map(|c| f64::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect();
            assert!(samps.len() >= 16_000, "decoded too few samples: {}", samps.len());
            // Compare DFT power at 1000 Hz (KeepPitch) vs 1042.7 Hz (PureResample asetrate).
            let power_at = |freq: f64| -> f64 {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w = 2.0 * std::f64::consts::PI * freq / 48_000.0;
                for (i, &x) in samps.iter().take(24_000).enumerate() {
                    let ang = w * i as f64;
                    re += x * ang.cos();
                    im -= x * ang.sin();
                }
                re * re + im * im
            };
            let p1000 = power_at(1000.0);
            let p1043 = power_at(1000.0 / ratio);
            if p1000 >= p1043 {
                1000.0
            } else {
                1000.0 / ratio
            }
        };

        let reporter = crate::progress::NullReporter;
        for (label, segments) in [
            (
                "single_segment_direct_pipe",
                vec![crate::correlation::Segment {
                    master_start_s: 0.0,
                    master_end_s: 4.0,
                    donor_offset_s: 0.0,
                }],
            ),
            (
                "multi_segment_lazy_scout_pipe",
                vec![
                    crate::correlation::Segment {
                        master_start_s: 0.0,
                        master_end_s: 2.0,
                        donor_offset_s: 0.0,
                    },
                    crate::correlation::Segment {
                        master_start_s: 2.0,
                        master_end_s: 4.0,
                        donor_offset_s: 0.3,
                    },
                ],
            ),
        ] {
            let out_mkv = dir.path().join(format!("out_{label}.mkv"));
            let cfg = crate::cli::RunConfig {
                master_file: master_mkv.clone(),
                donor_file: donor_mka.clone(),
                master_anchor_track: 1,
                donor_anchor_track: 0,
                donor_dub_tracks: vec![0],
                output_file: out_mkv.clone(),
                keep_temp: true,
                keep_tail: true,
                include_donor_anchor: false,
                solo_dub: false,
                temp_dir: Some(dir.path().to_path_buf()),
                threads: Some(2),
                silence_db: -45.0,
                silence_min_ms: 200,
                snap_radius_s: 0.5,
                crossfade_ms: 15,
                correlation_window_s: 10.0,
                max_drift_s: 30.0,
                max_segment_jump_s: 10.0,
                anchor_rate: 16_000,
                anchor_rate_explicit: false,
                smooth_gaps: false,
                fill_recap_from_master: false,
                fill_extended_scenes: false,
                reordered_scenes: false,
                gap_fill_margin_s: 1.0,
                speech_db: -35.0,
                gap_fill_max_ratio: 1.2,
                gap_fill_silence_fade_ms: 100,
                pal_pitch_correction: false,
                // Crucially, CLI flag is FALSE — only promoted `fps_info.keep_pitch` is TRUE!
                keep_pitch: false,
                anchor_only_validation: false,
                report_path: None,
                dub_codec: crate::cli::DubCodec::Aac,
                dub_bitrate_kbps: Some(128),
                opus_complexity: 5,
                fps_mode: crate::cli::FpsMode::Auto,
                keep_master_subs: false,
                include_donor_forced_subs: false,
                donor_subs_explicit: Vec::new(),
                no_fused_mux: false,
            };
            let dubs = super::PreparedDubs::CachedMka(vec![super::CachedMkaDub {
                donor_index: 0,
                mka_path: donor_mka.clone(),
                sample_rate: 48_000,
                channels: 1,
            }]);
            let map = crate::correlation::OffsetMap {
                segments,
                master_duration_s: 4.0,
                anchor_count: 10,
                rejected_count: 0,
                suppressed_jumps: 0,
                valid_master_start_s: 0.0,
                valid_master_end_s: 4.0,
                boundary_guards: Vec::new(),
                donor_intro_end_master_s: None,
                diagnostics: Default::default(),
            };
            let splice_cfg = crate::sync::SpliceConfig {
                silence_db: -45.0,
                silence_min_ms: 200,
                snap_radius_s: 0.5,
                crossfade_ms: 15,
                smooth_gaps: false,
                fill_recap_from_master: false,
                fill_extended_scenes: false,
                reordered_scenes: false,
                master_recap_source: None,
                gap_fill_margin_s: 1.0,
                speech_db: -35.0,
                gap_fill_max_ratio: 1.2,
                gap_fill_silence_fade_ms: 100,
                keep_tail: true,
                master_anchor_wav: None,
                master_anchor_windows: Vec::new(),
                direct_encode: Some(crate::sync::DirectEncodeConfig {
                    codec: crate::cli::DubCodec::Aac,
                    bitrate_override_kbps: Some(128),
                    opus_complexity: 5,
                    audio_filter: None,
                }),
                dub_track_offsets: std::collections::BTreeMap::new(),
            };

            super::run_fused_splice_and_remux(
                &cfg,
                &dubs,
                &map,
                &[],
                &splice_cfg,
                &fps_info,
                &[],
                None,
                0,
                &ws,
                4.0,
                &reporter,
            )
            .unwrap_or_else(|e| panic!("[{label}] fused splice failed: {e:#}"));

            let dominant_hz = measure_dominant_freq_hz(&out_mkv);
            assert!(
                (dominant_hz - 1000.0).abs() < 1.0,
                "[{label}] promoted fps_info.keep_pitch=true must preserve 1000 Hz pitch via atempo (not asetrate ~1042.7 Hz), got {dominant_hz:.1} Hz"
            );
        }

        // 3. Also verify the rare `reextract_dub_wavs_with_keep_pitch` helper removes the
        //    old PureResample WAV and writes a KeepPitch-stretched WAV (~5.0 * ratio = 4.795s).
        let old_wav = dir.path().join("old_pure.wav");
        std::fs::write(&old_wav, b"stale").expect("write placeholder wav");
        let mut wavs = vec![crate::ffmpeg::ExtractedDub {
            donor_index: 0,
            wav: old_wav.clone(),
        }];
        let donor_streams = vec![crate::ffprobe::AudioStream {
            index: 0,
            codec_name: "flac".into(),
            channels: 1,
            sample_rate: "48000".into(),
            channel_layout: Some("mono".into()),
            tags: Default::default(),
            disposition: Default::default(),
        }];
        let mut re_cfg = crate::cli::RunConfig {
            master_file: master_mkv,
            donor_file: donor_mka,
            master_anchor_track: 1,
            donor_anchor_track: 0,
            donor_dub_tracks: vec![0],
            output_file: dir.path().join("unused.mkv"),
            keep_temp: false,
            keep_tail: true,
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: Some(dir.path().to_path_buf()),
            threads: Some(2),
            silence_db: -45.0,
            silence_min_ms: 200,
            snap_radius_s: 0.5,
            crossfade_ms: 15,
            correlation_window_s: 10.0,
            max_drift_s: 30.0,
            max_segment_jump_s: 10.0,
            anchor_rate: 16_000,
            anchor_rate_explicit: false,
            smooth_gaps: false,
            fill_recap_from_master: false,
            fill_extended_scenes: false,
            reordered_scenes: false,
            gap_fill_margin_s: 1.0,
            speech_db: -35.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            pal_pitch_correction: false,
            keep_pitch: false,
            anchor_only_validation: false,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 5,
            fps_mode: crate::cli::FpsMode::Auto,
            keep_master_subs: false,
            include_donor_forced_subs: false,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
        };
        re_cfg.keep_temp = false;
        super::reextract_dub_wavs_with_keep_pitch(&re_cfg, &mut wavs, &ws, &donor_streams, ratio)
            .expect("reextract_dub_wavs_with_keep_pitch must succeed");
        assert!(!old_wav.exists(), "stale PureResample WAV must be deleted");
        assert!(wavs[0].wav.exists(), "KeepPitch WAV must exist");
        let wav_info = crate::audio::wav::probe_frames(&wavs[0].wav).expect("probe KeepPitch WAV");
        let wav_dur_s = wav_info.frames as f64 / wav_info.sample_rate.max(1) as f64;
        let expected_dur_s = 5.0 * ratio;
        assert!(
            (wav_dur_s - expected_dur_s).abs() < 0.10,
            "KeepPitch WAV duration mismatch: got {wav_dur_s:.3}s, expected ~{expected_dur_s:.3}s"
        );
    }

    #[test]
    fn should_decouple_master_subs_gating_rules() {
        let mk_sub = |codec: &str| crate::ffprobe::SubtitleStream {
            index: 3,
            codec_name: codec.to_string(),
            tags: Default::default(),
            disposition: Default::default(),
        };
        let base_cfg = crate::cli::RunConfig {
            master_file: std::path::PathBuf::from("/tmp/master.mkv"),
            donor_file: std::path::PathBuf::from("/tmp/donor.ac3"),
            output_file: std::path::PathBuf::from("/tmp/out.mkv"),
            master_anchor_track: 2,
            donor_anchor_track: 0,
            donor_dub_tracks: vec![0],
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            keep_temp: false,
            threads: Some(2),
            silence_db: -35.0,
            silence_min_ms: 30,
            snap_radius_s: 10.0,
            crossfade_ms: 10,
            correlation_window_s: 45.0,
            max_drift_s: 60.0,
            max_segment_jump_s: 10.0,
            anchor_rate: 8_000,
            anchor_rate_explicit: false,
            smooth_gaps: true,
            fill_recap_from_master: false,
            fill_extended_scenes: false,
            reordered_scenes: false,
            gap_fill_margin_s: 1.0,
            speech_db: -35.0,
            gap_fill_max_ratio: 1.35,
            gap_fill_silence_fade_ms: 15,
            pal_pitch_correction: false,
            keep_pitch: false,
            anchor_only_validation: false,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 5,
            fps_mode: crate::cli::FpsMode::Auto,
            keep_master_subs: true,
            include_donor_forced_subs: false,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
            keep_tail: false,
        };

        let copyable = [mk_sub("ass"), mk_sub("subrip"), mk_sub("hdmv_pgs_subtitle")];
        assert!(super::should_decouple_master_subs(&base_cfg, &copyable));
        assert!(!super::should_decouple_master_subs(&base_cfg, &[]));

        let mixed_mov_text = [mk_sub("subrip"), mk_sub("mov_text")];
        assert!(!super::should_decouple_master_subs(&base_cfg, &mixed_mov_text));

        let mut no_subs_cfg = base_cfg.clone();
        no_subs_cfg.keep_master_subs = false;
        assert!(!super::should_decouple_master_subs(&no_subs_cfg, &copyable));

        let mut anchor_only_cfg = base_cfg.clone();
        anchor_only_cfg.anchor_only_validation = true;
        assert!(!super::should_decouple_master_subs(
            &anchor_only_cfg,
            &copyable
        ));

        let mut mp4_cfg = base_cfg;
        mp4_cfg.output_file = std::path::PathBuf::from("/tmp/out.mp4");
        assert!(!super::should_decouple_master_subs(&mp4_cfg, &copyable));
    }

    /// Deterministic modulated broadband track at `sr` Hz with distinct 0.35 s
    /// amplitude phrases so both 50 Hz log-RMS FPS detection and GCC-PHAT
    /// correlation lock sharply across the entire duration.
    fn synth_modulated_broadband_i16(sr: u32, dur_s: f64, seed: u64) -> Vec<i16> {
        let mut st = seed;
        let mut next_u = || -> f64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64) * 2.0 - 1.0
        };
        let n = (dur_s * f64::from(sr)).round() as usize;
        let block = (0.35 * f64::from(sr)).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(n);
        let mut amp = 0.25_f64;
        for i in 0..n {
            if i % block == 0 {
                let u = 0.5 * (next_u() + 1.0);
                amp = if u < 0.18 {
                    0.01
                } else if u < 0.70 {
                    0.08 + 0.20 * u
                } else {
                    0.35 + 0.45 * u
                };
            }
            let sample = (next_u() * amp * 26_000.0).clamp(-32_767.0, 32_767.0);
            out.push(sample as i16);
        }
        out
    }

    /// Apply a linear-phase 41-tap Kaiser brickwall low-pass filter at `cutoff_hz`
    /// (`beta = 6.5`) to simulate AC-3 96 kbps / DVD bandwidth cutoffs without
    /// introducing any phase shift.
    fn apply_brickwall_lowpass_i16(samples: &[i16], sr: u32, cutoff_hz: f64) -> Vec<i16> {
        const M: usize = 20;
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
        let fc = cutoff_hz / f64::from(sr);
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
        let inv_sum = 1.0 / sum;
        let h: Vec<f32> = half.iter().map(|&v| (v * inv_sum) as f32).collect();
        let n = samples.len();
        let mut out = vec![0i16; n];
        for (i, dst) in out.iter_mut().enumerate() {
            let mut acc = h[0] * samples[i] as f32;
            for k in 1..=M {
                let lo = samples[i.saturating_sub(k)] as f32;
                let hi = samples[(i + k).min(n - 1)] as f32;
                acc += h[k] * (lo + hi);
            }
            *dst = acc.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
        out
    }

    /// Build a synthetic donor track from `master` with an opening cut (`lead_in_cut_s`),
    /// optional mid-track cut (`mid_cut_at_s`), and true playback FPS speed ratio
    /// (`true_ratio = donor_fps / master_fps`, so unstretched donor has length
    /// `timeline.len() / true_ratio`).
    fn build_synthetic_donor_with_fps_and_cut(
        master: &[i16],
        sr: u32,
        true_ratio: f64,
        lead_in_cut_s: f64,
        mid_cut: Option<(f64, f64)>,
    ) -> Vec<i16> {
        let lead_samps = (lead_in_cut_s.max(0.0) * f64::from(sr)).round() as usize;
        let mut timeline = Vec::with_capacity(master.len());
        for (idx, &s) in master.iter().enumerate() {
            if idx < lead_samps {
                continue;
            }
            if let Some((cut_t, cut_dur)) = mid_cut {
                let c0 = (cut_t * f64::from(sr)).round() as usize;
                let c1 = ((cut_t + cut_dur) * f64::from(sr)).round() as usize;
                if idx >= c0 && idx < c1 {
                    continue;
                }
            }
            timeline.push(s);
        }
        if (true_ratio - 1.0).abs() > 1e-12 {
            // Unstretched donor plays at `donor_fps`, so its duration is `master_dur / true_ratio`.
            crate::audio::bandwidth::resample_pure_inplace(&mut timeline, 1.0 / true_ratio);
        }
        timeline
    }

    #[test]
    fn pre_fps_auto_band_limit_detects_23976_on_brickwall_audio_with_explicit_donor_fps_parity() {
        let sr = 16_000u32;
        // 1600 s (~26.7 min) ensures each half across the mid-clip cut spans >600 s,
        // giving ~150 ms MAD_const reduction for the 1000 ppm (23.976/24) drift gate.
        let dur_s = 1600.0;
        let ratio_23976_24 = 1000.0 / 1001.0; // 23.976 / 24.000
        let master_16k = synth_modulated_broadband_i16(sr, dur_s, 0x51a2_9f13_c0de_7701);
        let donor_raw_16k = build_synthetic_donor_with_fps_and_cut(
            &master_16k,
            sr,
            ratio_23976_24,
            3.0,
            Some((800.0, 6.5)),
        );
        // Simulate AC-3 96 kbps brickwall around ~6.0 kHz on the donor track.
        let donor_brickwall_16k = apply_brickwall_lowpass_i16(&donor_raw_16k, sr, 5_800.0);

        // --- Path A: explicit `--donor-fps 23.976` (pre-stretched at 16 kHz, then auto band-limit) ---
        let mut m_exp = master_16k.clone();
        let mut d_exp = donor_brickwall_16k.clone();
        crate::audio::bandwidth::resample_pure_inplace(&mut d_exp, ratio_23976_24);
        let mut sr_exp = sr;
        let bw_exp = crate::audio::bandwidth::evaluate_and_apply_auto_band_limit(
            &mut m_exp,
            &mut d_exp,
            &mut sr_exp,
            false,
        );
        assert!(
            bw_exp.auto_band_limit_applied,
            "explicit path should auto-decimate low-bandwidth donor: {bw_exp:?}"
        );
        assert_eq!(sr_exp, 8_000);

        // --- Path B: audio-detected FPS (auto band-limit BEFORE FPS probe, then in-place PureResample) ---
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let mut anchors_auto = super::AnchorPcm {
            master_samples: master_16k,
            donor_samples: donor_brickwall_16k,
            sample_rate: sr,
        };
        let bw_auto = crate::audio::bandwidth::evaluate_and_apply_auto_band_limit(
            &mut anchors_auto.master_samples,
            &mut anchors_auto.donor_samples,
            &mut anchors_auto.sample_rate,
            false,
        );
        assert!(
            bw_auto.auto_band_limit_applied,
            "auto-FPS path must auto-decimate BEFORE FPS probe: {bw_auto:?}"
        );
        assert_eq!(anchors_auto.sample_rate, 8_000);

        let cfg = crate::cli::RunConfig {
            master_file: dir.path().join("nonexistent_master.mkv"),
            donor_file: dir.path().join("nonexistent_donor.ac3"),
            output_file: dir.path().join("out.mkv"),
            master_anchor_track: 2,
            donor_anchor_track: 0,
            donor_dub_tracks: vec![0],
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            keep_temp: false,
            threads: Some(2),
            silence_db: -35.0,
            silence_min_ms: 30,
            snap_radius_s: 10.0,
            crossfade_ms: 10,
            correlation_window_s: 20.0,
            max_drift_s: 20.0,
            max_segment_jump_s: 10.0,
            anchor_rate: sr,
            anchor_rate_explicit: false,
            smooth_gaps: true,
            fill_recap_from_master: true,
            fill_extended_scenes: true,
            reordered_scenes: false,
            gap_fill_margin_s: 1.0,
            speech_db: -25.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            pal_pitch_correction: true,
            keep_pitch: false,
            anchor_only_validation: true,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Eac3,
            dub_bitrate_kbps: None,
            opus_complexity: 5,
            fps_mode: crate::cli::FpsMode::Auto,
            keep_master_subs: true,
            include_donor_forced_subs: false,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
            keep_tail: false,
        };
        let media_audio_only_donor = super::PreProbeMediaInfo {
            master_fps: 24.0,
            master_video_fps: Some(24.0),
            donor_fps: None, // video-less AC-3 donor
            master_est_dur_s: Some(dur_s),
            donor_est_dur_s: Some(dur_s / ratio_23976_24),
        };
        let donor_streams = vec![crate::ffprobe::AudioStream {
            index: 0,
            codec_name: "ac3".into(),
            channels: 2,
            sample_rate: "48000".into(),
            channel_layout: Some("stereo".into()),
            tags: Default::default(),
            disposition: Default::default(),
        }];
        let mut dubs = super::PreparedDubs::CachedMka(vec![super::CachedMkaDub {
            donor_index: 0,
            mka_path: dir.path().join("donor_dub_0.mka"),
            sample_rate: 48_000,
            channels: 2,
        }]);

        // NOTE: `donor_file` does not exist on disk — succeeding here proves
        // `PureResample` stretched the already-decimated 8 kHz buffer in-place
        // with zero FFmpeg re-extraction!
        let fps_auto = super::fps_normalize_donor(
            &cfg,
            &mut anchors_auto,
            &mut dubs,
            &ws,
            &donor_streams,
            &media_audio_only_donor,
            None,
            &crate::progress::NullReporter,
        )
        .expect("audio-detected FPS normalization must succeed in-place");

        assert!(fps_auto.audio_fps_detected);
        assert!(!fps_auto.keep_pitch);
        assert_eq!(anchors_auto.sample_rate, 8_000);
        let detected_ratio = fps_auto.stretch_ratio.expect("stretch_ratio");
        assert!(
            (detected_ratio - ratio_23976_24).abs() < 1e-9,
            "expected exact 23.976/24 ratio {ratio_23976_24:.9}, got {detected_ratio:.9}"
        );

        // Correlate BOTH paths with identical parameters and verify segment/offset/cut parity.
        let noop = |_: f32| {};
        let (raw_exp, sil_exp) = crate::correlation::correlate_sliding_with_options(
            &m_exp,
            &d_exp,
            sr_exp,
            30.0,
            15.0,
            20.0,
            true,
            &noop,
        );
        let (raw_auto, sil_auto) = crate::correlation::correlate_sliding_with_options(
            &anchors_auto.master_samples,
            &anchors_auto.donor_samples,
            anchors_auto.sample_rate,
            30.0,
            15.0,
            20.0,
            true,
            &noop,
        );

        let map_exp = crate::correlation::OffsetMap::build_with_options(
            &raw_exp,
            &sil_exp,
            24.0,
            dur_s as f32,
            30.0,
            6.0,
            10.0,
            true,
        )
        .expect("explicit offset map");
        let map_auto = crate::correlation::OffsetMap::build_with_options(
            &raw_auto,
            &sil_auto,
            24.0,
            dur_s as f32,
            30.0,
            6.0,
            10.0,
            true,
        )
        .expect("auto offset map");

        assert_eq!(map_exp.segments.len(), 2, "explicit path should find 2 segments");
        assert_eq!(
            map_auto.segments.len(),
            map_exp.segments.len(),
            "auto-FPS path must match explicit segment count"
        );
        for (sa, se) in map_auto.segments.iter().zip(map_exp.segments.iter()) {
            assert!(
                (sa.donor_offset_s - se.donor_offset_s).abs() < 0.015,
                "segment offset parity mismatch: auto={:.4}s vs explicit={:.4}s",
                sa.donor_offset_s,
                se.donor_offset_s
            );
        }
        let jump_exp = map_exp.segments[1].donor_offset_s - map_exp.segments[0].donor_offset_s;
        let jump_auto = map_auto.segments[1].donor_offset_s - map_auto.segments[0].donor_offset_s;
        assert!(
            (jump_auto - (-6.5)).abs() < 0.05 && (jump_auto - jump_exp).abs() < 0.015,
            "mid-cut jump parity mismatch: auto={jump_auto:.4}s vs explicit={jump_exp:.4}s"
        );
        assert!(
            (map_auto.segments[0].master_end_s - map_exp.segments[0].master_end_s).abs() <= 0.1,
            "cut boundary mismatch: auto={:.3}s vs explicit={:.3}s",
            map_auto.segments[0].master_end_s,
            map_exp.segments[0].master_end_s
        );
    }

    #[test]
    fn full_band_audio_keeps_16khz_and_cleanly_distinguishes_23976_24_and_25_fps() {
        let sr = 16_000u32;
        // 1000 s continuous span gives ~195 ms MAD_const reduction (>120 ms fine gate)
        // for 23.976/24 while keeping full-band 16 kHz intact.
        let dur_s = 1000.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x9988_7766_5544_3322);

        let ratio_23976_24 = 1000.0 / 1001.0;
        let ratio_25_24 = 25.0 / 24.0;

        let cases: [(&str, f64, Option<(&str, f64)>); 3] = [
            ("23.976 vs 24", ratio_23976_24, Some(("23.976/24", ratio_23976_24))),
            ("24 vs 24 (same)", 1.0, None),
            ("25 vs 24 (PAL)", ratio_25_24, Some(("25/24", ratio_25_24))),
        ];

        for (label, true_ratio, expected) in cases {
            let mut m = master.clone();
            let mut d = build_synthetic_donor_with_fps_and_cut(&master, sr, true_ratio, 2.0, None);
            let mut eff_sr = sr;
            let bw = crate::audio::bandwidth::evaluate_and_apply_auto_band_limit(
                &mut m,
                &mut d,
                &mut eff_sr,
                false,
            );
            assert!(
                !bw.auto_band_limit_applied,
                "{label}: full-band audio must never trigger auto band-limit: {bw:?}"
            );
            assert_eq!(eff_sr, 16_000, "{label}: 16 kHz must be preserved");

            let est = crate::correlation::detect_audio_fps_ratio(&m, &d, eff_sr);
            match expected {
                Some((exp_label, exp_ratio)) => {
                    let got = est.unwrap_or_else(|| {
                        panic!("{label}: expected audio FPS detection {exp_label}, got None")
                    });
                    assert_eq!(got.standard_label, exp_label, "{label}");
                    assert!((got.ratio - exp_ratio).abs() < 1e-9, "{label}");
                }
                None => {
                    assert!(
                        est.is_none(),
                        "{label}: matching 24/24 speed must return None, got {est:?}"
                    );
                }
            }
        }
    }

    fn make_drift_test_cfg(
        dir: &std::path::Path,
        sr: u32,
        fps_mode: crate::cli::FpsMode,
        correlation_window_s: f32,
        max_drift_s: f32,
    ) -> crate::cli::RunConfig {
        crate::cli::RunConfig {
            master_file: dir.join("master.mkv"),
            donor_file: dir.join("donor.mkv"),
            output_file: dir.join("out.mkv"),
            master_anchor_track: 1,
            donor_anchor_track: 1,
            donor_dub_tracks: vec![1],
            include_donor_anchor: false,
            solo_dub: false,
            temp_dir: None,
            keep_temp: false,
            threads: Some(2),
            silence_db: -35.0,
            silence_min_ms: 120,
            snap_radius_s: 10.0,
            crossfade_ms: 10,
            correlation_window_s,
            max_drift_s,
            max_segment_jump_s: 10.0,
            anchor_rate: sr,
            anchor_rate_explicit: false,
            smooth_gaps: true,
            fill_recap_from_master: true,
            fill_extended_scenes: true,
            reordered_scenes: false,
            gap_fill_margin_s: 1.0,
            speech_db: -25.0,
            gap_fill_max_ratio: 1.2,
            gap_fill_silence_fade_ms: 100,
            pal_pitch_correction: true,
            keep_pitch: false,
            anchor_only_validation: true,
            report_path: None,
            dub_codec: crate::cli::DubCodec::Opus,
            dub_bitrate_kbps: None,
            opus_complexity: 0,
            fps_mode,
            keep_master_subs: true,
            include_donor_forced_subs: false,
            donor_subs_explicit: Vec::new(),
            no_fused_mux: false,
            keep_tail: false,
        }
    }

    #[test]
    fn auto_drift_level_a_snaps_25000_24024_and_inverse_1001_1000() {
        let sr = 8_000u32;
        let dur_s = 900.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x1122_3344_5566_7788);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 20.0);

        let initial_25_24 = 25.0_f64 / 24.0;

        // Case A: +0.1% residual (1000/1001) on top of 25/24 -> exact 25000/24024 (1.04062604), 1 segment.
        let true_ratio_down = 25_000.0_f64 / 24_024.0;
        let mut donor_down =
            build_synthetic_donor_with_fps_and_cut(&master, sr, true_ratio_down, 1.5, None);
        // Simulate [2/7] container pre-stretch by initial_ratio = 25/24.
        crate::audio::bandwidth::resample_pure_inplace(&mut donor_down, initial_25_24);

        let mut fps_down = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(25.0),
            stretch_ratio: Some(initial_25_24),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let mut timings = (0.0, 0.0);
        let (map_down, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor_down,
            sr,
            48_000,
            &ws,
            &mut fps_down,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("Level A +0.1% drift map");

        let info_down = fps_down
            .drift_refinement
            .expect("Level A must refine +0.1% residual drift");
        assert_eq!(info_down.source, super::DriftRefinementSource::ResidualLinearDrift);
        assert_eq!(info_down.snap_label, Some("25000/24024 (24.975/24)"));
        assert!((info_down.final_ratio - true_ratio_down).abs() < 1e-12);
        assert!((fps_down.stretch_ratio.unwrap() - true_ratio_down).abs() < 1e-12);
        assert_eq!(map_down.segments.len(), 1, "should collapse to 1 clean segment");

        // Case B: inverse -0.1% residual (1001/1000) on top of 25/24 -> exact 25025/24000 (25/23.976).
        let true_ratio_up = 25_025.0_f64 / 24_000.0;
        let mut donor_up =
            build_synthetic_donor_with_fps_and_cut(&master, sr, true_ratio_up, 1.5, None);
        crate::audio::bandwidth::resample_pure_inplace(&mut donor_up, initial_25_24);

        let mut fps_up = super::FpsInfo {
            master_fps: 23.976023976023978,
            donor_fps: Some(25.0),
            stretch_ratio: Some(initial_25_24),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let (map_up, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor_up,
            sr,
            48_000,
            &ws,
            &mut fps_up,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("Level A -0.1% drift map");

        let info_up = fps_up
            .drift_refinement
            .expect("Level A must refine -0.1% residual drift");
        assert_eq!(info_up.source, super::DriftRefinementSource::ResidualLinearDrift);
        assert_eq!(info_up.snap_label, Some("25025/24000 (25/23.976)"));
        assert!((fps_up.stretch_ratio.unwrap() - true_ratio_up).abs() < 1e-12);
        assert_eq!(map_up.segments.len(), 1);
    }

    #[test]
    fn auto_fps_level_b_recovers_4pct_lying_container_header_and_resets_to_identity() {
        let sr = 8_000u32;
        let dur_s = 600.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x2233_4455_6677_8899);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 30.0);
        let mut timings = (0.0, 0.0);

        // Case 1: container claims 24 vs 24 (initial_ratio = 1.0), true audio is 25/24.
        let donor_pal =
            build_synthetic_donor_with_fps_and_cut(&master, sr, 25.0 / 24.0, 2.0, None);
        let mut fps_1 = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(24.0),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let (map_1, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor_pal,
            sr,
            48_000,
            &ws,
            &mut fps_1,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("Level B 1.0 -> 25/24");
        let info_1 = fps_1
            .drift_refinement
            .expect("Level B must rescue lying 24/24 header on 25/24 audio");
        assert_eq!(info_1.source, super::DriftRefinementSource::AudioFpsFallback);
        assert!((fps_1.stretch_ratio.unwrap() - 25.0 / 24.0).abs() < 1e-12);
        assert_eq!(map_1.segments.len(), 1);

        // Case 2: container claims 23.976 vs 23.976 (initial_ratio = 1.0), true audio is 25/23.976.
        let ratio_25_ntsc = 25_025.0_f64 / 24_000.0;
        let donor_pal_ntsc =
            build_synthetic_donor_with_fps_and_cut(&master, sr, ratio_25_ntsc, 2.0, None);
        let mut fps_2 = super::FpsInfo {
            master_fps: 24_000.0 / 1001.0,
            donor_fps: Some(24_000.0 / 1001.0),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let (map_2, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor_pal_ntsc,
            sr,
            48_000,
            &ws,
            &mut fps_2,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("Level B 1.0 -> 25/23.976");
        let info_2 = fps_2
            .drift_refinement
            .expect("Level B must rescue lying header on 25/23.976 audio");
        assert_eq!(info_2.source, super::DriftRefinementSource::AudioFpsFallback);
        assert!((fps_2.stretch_ratio.unwrap() - ratio_25_ntsc).abs() < 1e-12);
        assert_eq!(map_2.segments.len(), 1);

        // Case 3: Inverse — container lied 25 vs 24 (initial_ratio = 25/24 applied in [2/7]),
        // but audio was ALREADY 24 fps -> Level B resets final_ratio to 1.0 (stretch_ratio = None).
        let mut donor_already_24 =
            build_synthetic_donor_with_fps_and_cut(&master, sr, 1.0, 2.0, None);
        crate::audio::bandwidth::resample_pure_inplace(&mut donor_already_24, 25.0 / 24.0);
        let mut fps_3 = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(25.0),
            stretch_ratio: Some(25.0 / 24.0),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let (map_3, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor_already_24,
            sr,
            48_000,
            &ws,
            &mut fps_3,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("Level B 25/24 -> 1.0 reset");
        let info_3 = fps_3
            .drift_refinement
            .expect("Level B must reset lying 25/24 header back to 1.0");
        assert_eq!(info_3.source, super::DriftRefinementSource::AudioFpsFallback);
        assert_eq!(info_3.snap_label, Some("1:1"));
        assert_eq!(
            fps_3.stretch_ratio, None,
            "final ratio back at 1.0 must disable [6-7/7] stretch completely"
        );
        assert!(!fps_3.pal_pitch_applied);
        assert_eq!(map_3.segments.len(), 1);
    }

    #[test]
    fn auto_drift_level_a_corrects_nonstandard_clock_drift_continuously() {
        let sr = 8_000u32;
        let dur_s = 1200.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x3344_5566_7788_99aa);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 20.0);
        let mut timings = (0.0, 0.0);

        for (label, drift) in [("0.06%", 0.0006_f64), ("0.25%", 0.0025_f64)] {
            let true_ratio = 1.0 / (1.0 + drift);
            let donor =
                build_synthetic_donor_with_fps_and_cut(&master, sr, true_ratio, 2.0, None);
            let mut fps = super::FpsInfo {
                master_fps: 24.0,
                donor_fps: Some(24.0),
                stretch_ratio: None,
                pal_pitch_applied: false,
                keep_pitch: false,
                audio_fps_detected: false,
                video_fps_metadata_used: true,
                drift_refinement: None,
            pending_keep_pitch_candidate: None,
            };
            let (map, _, _) = super::build_offset_map_from_buffers(
                &cfg,
                &master,
                donor,
                sr,
                48_000,
                &ws,
                &mut fps,
                true,
                &mut timings,
                &crate::progress::NullReporter,
            )
            .expect("continuous clock drift map");
            let info = fps
                .drift_refinement
                .unwrap_or_else(|| panic!("{label}: expected continuous drift correction"));
            assert_eq!(
                info.snap_label, None,
                "{label}: non-standard clock drift must NOT snap to a cinema rational"
            );
            let tol = if drift >= 0.002 { 1.5e-4 } else { 5e-5 };
            assert!(
                (fps.stretch_ratio.unwrap() - true_ratio).abs() < tol,
                "{label}: expected continuous ratio {true_ratio:.6}, got {:.6}",
                fps.stretch_ratio.unwrap()
            );
            assert_eq!(
                map.segments.len(),
                1,
                "{label}: continuous drift correction must collapse staircase to 1 segment"
            );
        }
    }

    #[test]
    fn auto_drift_level_a_combined_with_real_cut_preserves_exact_cut() {
        let sr = 8_000u32;
        let dur_s = 900.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x4455_6677_8899_aabb);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 20.0);

        let initial_25_24 = 25.0_f64 / 24.0;
        let true_ratio = 25_000.0_f64 / 24_024.0;
        // Real -6.0 s cut at master t = 450.0 s combined with +0.1% residual drift.
        let mut donor = build_synthetic_donor_with_fps_and_cut(
            &master,
            sr,
            true_ratio,
            2.0,
            Some((450.0, 6.0)),
        );
        crate::audio::bandwidth::resample_pure_inplace(&mut donor, initial_25_24);

        let mut fps = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(25.0),
            stretch_ratio: Some(initial_25_24),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let mut timings = (0.0, 0.0);
        let (map, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor,
            sr,
            48_000,
            &ws,
            &mut fps,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("drift + cut map");

        let info = fps
            .drift_refinement
            .expect("must detect +0.1% residual drift even across -6.0 s cut");
        assert_eq!(info.snap_label, Some("25000/24024 (24.975/24)"));
        assert!((fps.stretch_ratio.unwrap() - true_ratio).abs() < 1e-12);
        assert_eq!(map.segments.len(), 2, "must preserve the exact 2-segment cut");
        let jump = map.segments[1].donor_offset_s - map.segments[0].donor_offset_s;
        assert!(
            (jump - (-6.0)).abs() < 0.05,
            "expected -6.000 s cut jump preserved, got {jump:+.3} s"
        );
        // Negative-delta cut removes [450.0, 456.0] from donor, so the refined splice
        // boundary lies inside [450.0, 456.0].
        assert!(
            map.segments[0].master_end_s >= 449.5 && map.segments[0].master_end_s <= 456.5,
            "expected cut boundary inside [450.0, 456.0] s, got {:.3} s",
            map.segments[0].master_end_s
        );
    }

    #[test]
    fn pure_step_cuts_and_fullband_stable_never_trigger_false_positive_level_a_or_b() {
        let sr = 16_000u32;
        let dur_s = 600.0;
        let mut master = synth_modulated_broadband_i16(sr, dur_s, 0x5566_7788_99aa_bbcc);
        // Build zero-drift donor with a -6.66 s cut at t=220s and a +2.5 s insertion at t=420s.
        let mut donor = Vec::with_capacity(master.len());
        let c1_0 = (220.0 * sr as f64) as usize;
        let c1_1 = (226.66 * sr as f64) as usize;
        let ins_at = (420.0 * sr as f64) as usize;
        let ins_len = (2.5 * sr as f64) as usize;
        donor.extend_from_slice(&master[..c1_0]);
        donor.extend_from_slice(&master[c1_1..ins_at]);
        donor.resize(donor.len() + ins_len, 0);
        donor.extend_from_slice(&master[ins_at..]);

        let mut eff_sr = sr;
        let bw = crate::audio::bandwidth::evaluate_and_apply_auto_band_limit(
            &mut master,
            &mut donor,
            &mut eff_sr,
            false,
        );
        assert!(!bw.auto_band_limit_applied);
        assert_eq!(eff_sr, 16_000);

        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), eff_sr, crate::cli::FpsMode::Auto, 30.0, 20.0);
        let mut fps = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(24.0),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let mut timings = (0.0, 0.0);
        let (map, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor,
            eff_sr,
            48_000,
            &ws,
            &mut fps,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("step-only full-band map");

        assert!(
            fps.drift_refinement.is_none(),
            "pure step cuts without drift must NOT trigger Level A or Level B: {:?}",
            fps.drift_refinement
        );
        assert_eq!(fps.stretch_ratio, None);
        assert_eq!(map.segments.len(), 3);
        let j1 = map.segments[1].donor_offset_s - map.segments[0].donor_offset_s;
        let j2 = map.segments[2].donor_offset_s - map.segments[1].donor_offset_s;
        assert!((j1 - (-6.66)).abs() < 0.08, "j1={j1:+.3}s");
        assert!((j2 - 2.50).abs() < 0.08, "j2={j2:+.3}s");
    }

    #[test]
    fn drift_refinement_resolves_low_retention_and_skips_keep_pitch_retry() {
        let sr = 8_000u32;
        let dur_s = 900.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x6677_8899_aabb_ccdd);
        let initial_25_24 = 25.0_f64 / 24.0;
        let true_ratio = 25_000.0_f64 / 24_024.0;

        // Model Pillars-like cross-language audio: alternating M&E-heavy sections
        // (high correlation even under 0.1% smear) and dialogue-heavy sections
        // (0.12 signal / 0.88 independent dialogue noise: locks cleanly at 0% drift,
        // loses lock under 0.1% intra-window smear so initial retention drops < 80%).
        let mut donor =
            build_synthetic_donor_with_fps_and_cut(&master, sr, true_ratio, 1.5, None);
        let noise = synth_modulated_broadband_i16(sr, donor.len() as f64 / sr as f64, 0xdead_beef);
        let block_samples = 45 * sr as usize;
        for (idx, (d, &n)) in donor.iter_mut().zip(noise.iter()).enumerate() {
            let dialogue_heavy = (idx / block_samples) % 2 == 1;
            let (sig_w, noise_w) = if dialogue_heavy {
                (0.12_f64, 0.88_f64)
            } else {
                (0.80_f64, 0.20_f64)
            };
            let mixed = f64::from(*d) * sig_w + f64::from(n) * noise_w;
            *d = mixed.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        }
        crate::audio::bandwidth::resample_pure_inplace(&mut donor, initial_25_24);

        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 20.0);

        // Baseline WITHOUT drift refinement: degraded retention triggers KeepPitch retry.
        let mut fps_before = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(25.0),
            stretch_ratio: Some(initial_25_24),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let mut timings = (0.0, 0.0);
        let (map_before, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor.clone(),
            sr,
            48_000,
            &ws,
            &mut fps_before,
            false,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("baseline map");
        assert!(
            super::should_retry_fps_with_keep_pitch(&fps_before, false, &map_before),
            "before drift fix, degraded retention ({}/{}) should trigger KeepPitch retry",
            map_before.anchor_count,
            super::active_anchors(&map_before)
        );

        // WITH Level A drift refinement before KeepPitch retry: snaps to 25000/24024,
        // boosts retention >= 80%, and SKIPS KeepPitch retry!
        let mut fps_after = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(25.0),
            stretch_ratio: Some(initial_25_24),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let (map_after, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor,
            sr,
            48_000,
            &ws,
            &mut fps_after,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("refined map");
        assert!(fps_after.drift_refinement.is_some());
        assert!((fps_after.stretch_ratio.unwrap() - true_ratio).abs() < 1e-12);
        assert!(
            !super::should_retry_fps_with_keep_pitch(&fps_after, false, &map_after),
            "after drift fix ({}/{} = {:.1}%), KeepPitch retry MUST be skipped",
            map_after.anchor_count,
            super::active_anchors(&map_after),
            super::active_kept_ratio(&map_after) * 100.0
        );
    }

    #[test]
    fn force_fps_ratio_never_overwritten_by_level_a_or_level_b() {
        let sr = 8_000u32;
        let dur_s = 600.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x7788_99aa_bbcc_ddee);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let mut timings = (0.0, 0.0);

        // Level A bait: +0.1% drift present, but user forced `--force-fps-ratio 1.041667`.
        let forced_ratio = 25.0_f64 / 24.0;
        let cfg_a = make_drift_test_cfg(
            dir.path(),
            sr,
            crate::cli::FpsMode::Forced(forced_ratio),
            30.0,
            20.0,
        );
        let mut donor_a = build_synthetic_donor_with_fps_and_cut(
            &master,
            sr,
            25_000.0 / 24_024.0,
            1.5,
            None,
        );
        crate::audio::bandwidth::resample_pure_inplace(&mut donor_a, forced_ratio);
        let mut fps_a = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(25.0),
            stretch_ratio: Some(forced_ratio),
            pal_pitch_applied: true,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: false,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let _ = super::build_offset_map_from_buffers(
            &cfg_a,
            &master,
            donor_a,
            sr,
            48_000,
            &ws,
            &mut fps_a,
            true, // even if caller passed true, FpsMode::Forced MUST block refinement
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("forced Level A bait");
        assert!(fps_a.drift_refinement.is_none());
        assert_eq!(fps_a.stretch_ratio, Some(forced_ratio));

        // Level B bait: 4.17% speed mismatch present, but user forced `--force-fps-ratio 1.0`.
        let cfg_b = make_drift_test_cfg(
            dir.path(),
            sr,
            crate::cli::FpsMode::Forced(1.0),
            30.0,
            30.0,
        );
        let donor_b =
            build_synthetic_donor_with_fps_and_cut(&master, sr, 25.0 / 24.0, 1.5, None);
        let mut fps_b = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(24.0),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true, // even with flag true, FpsMode::Forced MUST block Level B
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let _ = super::build_offset_map_from_buffers(
            &cfg_b,
            &master,
            donor_b,
            sr,
            48_000,
            &ws,
            &mut fps_b,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        );
        assert!(fps_b.drift_refinement.is_none());
        assert_eq!(fps_b.stretch_ratio, None);
    }

    #[test]
    fn auto_fps_recovers_white_queen_24000_25025_and_inverse_pal_matrix_with_lying_header() {
        let sr = 8_000u32;
        let dur_s = 600.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0x8899_aabb_ccdd_eeff);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 30.0);
        let mut timings = (0.0, 0.0);

        let cases: &[(&str, f64, f64)] = &[
            (
                "24000/25025 (White Queen 23.976/25)",
                24_000.0 / 1001.0,
                24_000.0 / 25_025.0,
            ),
            (
                "25025/24000 (25/23.976)",
                24_000.0 / 1001.0,
                25_025.0 / 24_000.0,
            ),
            ("24/25", 24.0, 24.0 / 25.0),
            ("25/24", 24.0, 25.0 / 24.0),
        ];

        for &(label, header_fps, true_ratio) in cases {
            let donor =
                build_synthetic_donor_with_fps_and_cut(&master, sr, true_ratio, 1.0, None);
            let mut fps = super::FpsInfo {
                master_fps: header_fps,
                donor_fps: Some(header_fps), // container lies 1:1
                stretch_ratio: None,
                pal_pitch_applied: false,
                keep_pitch: false,
                audio_fps_detected: false,
                video_fps_metadata_used: true,
                drift_refinement: None,
                pending_keep_pitch_candidate: None,
            };
            let (map, _, _) = super::build_offset_map_from_buffers(
                &cfg,
                &master,
                donor,
                sr,
                48_000,
                &ws,
                &mut fps,
                true,
                &mut timings,
                &crate::progress::NullReporter,
            )
            .unwrap_or_else(|e| panic!("{label}: correlation failed: {e:#}"));

            assert!(
                fps.drift_refinement.is_some(),
                "{label}: expected automatic FPS correction on lying 1:1 header"
            );
            assert!(
                (fps.stretch_ratio.unwrap_or(0.0) - true_ratio).abs() < 1e-12,
                "{label}: expected exact ratio {true_ratio:.10}, got {:?}",
                fps.stretch_ratio
            );
            assert!(
                !fps.keep_pitch,
                "{label}: PureResample source must stay PureResample"
            );
            assert_eq!(
                map.segments.len(),
                1,
                "{label}: corrected map must collapse to 1 segment"
            );
            assert!(
                super::active_kept_ratio(&map) >= 0.85,
                "{label}: expected >= 85% kept anchors, got {:.1}%",
                super::active_kept_ratio(&map) * 100.0
            );
        }
    }

    #[test]
    fn auto_fps_queues_and_promotes_keep_pitch_on_pitch_preserved_24000_25025() {
        // Synthesize a 360 s speech/music-like modulated harmonic signal so that:
        // - 50 Hz log-RMS amplitude envelope is rich and pitch-invariant (Level B detects 24000/25025),
        // - Pitch-preserving `atempo` slows donor to 23.976 fps while keeping harmonic pitch identical,
        // - In-memory `PureResample` shifts pitch by +4.27% and destroys GCC-PHAT -> queues
        //   `pending_keep_pitch_candidate` instead of discarding the detected ratio,
        // - Subsequent `KeepPitch` (`atempo`) retry passes promotion gate -> ratio 24000/25025 + keep_pitch=true!
        let sr = 8_000u32;
        let dur_s = 360.0_f64;
        let n = (dur_s * f64::from(sr)).round() as usize;
        let mut master = Vec::with_capacity(n);
        let mut st = 0x1357_9bdf_2468_ace0_u64;
        let mut next_unit = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st as f64) / (u64::MAX as f64)
        };
        let block = (0.35 * f64::from(sr)).round() as usize;
        let mut amp = 0.25_f64;
        let mut f0 = 180.0_f64;
        let mut phase1 = 0.0_f64;
        let mut phase2 = 0.0_f64;
        let mut phase3 = 0.0_f64;
        let dt = 1.0 / f64::from(sr);
        for i in 0..n {
            if i % block == 0 {
                let u = next_unit();
                amp = if u < 0.20 {
                    0.004
                } else if u < 0.70 {
                    0.08 + 0.22 * u
                } else {
                    0.35 + 0.45 * u
                };
                f0 = 130.0 + next_unit() * 240.0;
            }
            phase1 += std::f64::consts::TAU * f0 * dt;
            phase2 += std::f64::consts::TAU * (2.0 * f0) * dt;
            phase3 += std::f64::consts::TAU * (3.0 * f0) * dt;
            let harmonic =
                0.55 * phase1.sin() + 0.30 * phase2.sin() + 0.15 * phase3.sin();
            let noise = (next_unit() * 2.0 - 1.0) * 0.06;
            let sample = ((harmonic + noise) * amp * 26_000.0)
                .round()
                .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
            master.push(sample);
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let master_wav = dir.path().join("master_kp.wav");
        let donor_wav = dir.path().join("donor_kp.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut w = hound::WavWriter::create(&master_wav, spec).expect("create master wav");
            for &s in &master {
                w.write_sample(s).expect("write master sample");
            }
            w.finalize().expect("finalize master wav");
        }

        // True ratio is 24000/25025 (master is 25 fps, donor was slowed to 23.976 fps WITH pitch preserved).
        // `atempo=0.9590409590` stretches master (360 s) -> donor (~375.375 s) while preserving pitch!
        let true_ratio = 24_000.0_f64 / 25_025.0;
        let status = std::process::Command::new(crate::binpath::ffmpeg())
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
            ])
            .arg(&master_wav)
            .args(["-af", "atempo=0.9590409590409591", "-ar", "8000", "-ac", "1"])
            .arg(&donor_wav)
            .status()
            .expect("spawn ffmpeg atempo for pitch-preserved donor");
        assert!(status.success(), "ffmpeg atempo synthesis failed");

        let donor_samples: Vec<i16> = hound::WavReader::open(&donor_wav)
            .expect("open donor wav")
            .into_samples::<i16>()
            .map(|r| r.expect("read donor sample"))
            .collect();

        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 30.0);
        let mut fps = super::FpsInfo {
            master_fps: 24_000.0 / 1001.0,
            donor_fps: Some(24_000.0 / 1001.0), // lying 23.976 == 23.976 header
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let mut timings = (0.0, 0.0);
        let baseline_res = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor_samples,
            sr,
            sr,
            &ws,
            &mut fps,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        );

        // Either PureResample failed the fail-safe gate and queued `pending_keep_pitch_candidate`,
        // OR PureResample only partially locked (< 80% active) and triggers the automatic
        // `should_retry_fps_with_keep_pitch` fallback on the detected 24000/25025 ratio.
        let detected_ratio = if let Some(pending) = fps.pending_keep_pitch_candidate {
            assert!(
                (pending.final_ratio - true_ratio).abs() < 1e-12,
                "queued KeepPitch candidate must snap to 24000/25025 ({true_ratio:.10}), got {:.10}",
                pending.final_ratio
            );
            assert!(fps.stretch_ratio.is_none());
            pending.final_ratio
        } else {
            let (ref pure_map, _, _) = baseline_res
                .as_ref()
                .expect("when not queued, PureResample baseline map must exist");
            let r = fps
                .stretch_ratio
                .expect("Level B must detect 24000/25025 on pitch-preserved source");
            assert!(
                (r - true_ratio).abs() < 1e-12,
                "detected ratio must snap to 24000/25025 ({true_ratio:.10}), got {r:.10}"
            );
            assert!(
                super::should_retry_fps_with_keep_pitch(&fps, false, pure_map),
                "degraded PureResample lock ({}/{}) on pitch-preserved source must trigger KeepPitch retry",
                pure_map.anchor_count,
                super::active_anchors(pure_map)
            );
            r
        };

        // Run the exact KeepPitch (`atempo`) re-extraction + correlation path at `detected_ratio`.
        let kp_filter = crate::ffmpeg::build_fps_audio_filter(
            sr,
            detected_ratio,
            crate::ffmpeg::FpsAdjustMethod::KeepPitch,
            Some(sr),
        );
        let kp_donor_samples = crate::ffmpeg::extract_anchor_s16le_pipe_with_filter(
            &donor_wav,
            0,
            sr,
            Some(2),
            &kp_filter,
            Some(dur_s),
            Some("pcm_s16le"),
        )
        .expect("KeepPitch atempo extraction");

        let mut kp_fps = fps;
        kp_fps.stretch_ratio = Some(detected_ratio);
        kp_fps.keep_pitch = true;
        kp_fps.pal_pitch_applied = false;
        kp_fps.pending_keep_pitch_candidate = None;
        let (kp_map, _, _) = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            kp_donor_samples,
            sr,
            sr,
            &ws,
            &mut kp_fps,
            false,
            &mut timings,
            &crate::progress::NullReporter,
        )
        .expect("KeepPitch correlation must succeed");

        if let Some(pending) = fps.pending_keep_pitch_candidate {
            let baseline_map_ref = baseline_res.as_ref().ok().map(|(m, _, _)| m);
            assert!(
                super::should_accept_pending_keep_pitch_candidate(baseline_map_ref, &kp_map),
                "KeepPitch retry on queued candidate must pass promotion gate (kp_kept={}/{})",
                kp_map.anchor_count,
                super::active_anchors(&kp_map)
            );
            super::apply_pending_keep_pitch_candidate_promotion(&mut fps, pending, &kp_map);
        } else {
            let (ref pure_map, _, _) = baseline_res.as_ref().unwrap();
            assert!(
                super::should_accept_keep_pitch_retry(pure_map, &kp_map),
                "KeepPitch retry must pass promotion gate over degraded PureResample ({}/{} -> {}/{})",
                pure_map.anchor_count,
                super::active_anchors(pure_map),
                kp_map.anchor_count,
                super::active_anchors(&kp_map)
            );
            super::apply_keep_pitch_promotion(&mut fps);
        }
        assert!((fps.stretch_ratio.unwrap() - true_ratio).abs() < 1e-12);
        assert!(fps.keep_pitch);
        assert!(!fps.pal_pitch_applied);
        assert!(fps.drift_refinement.is_some());
        assert_eq!(kp_map.segments.len(), 1);

        // Also explicitly verify the queued-candidate promotion path when baseline yielded 0 usable anchors.
        let mut rescue_fps = super::FpsInfo {
            master_fps: 24_000.0 / 1001.0,
            donor_fps: Some(24_000.0 / 1001.0),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let queued = super::PendingKeepPitchCandidate {
            source: super::DriftRefinementSource::AudioFpsFallback,
            initial_ratio: 1.0,
            residual_factor: true_ratio,
            final_ratio: true_ratio,
            measured_slope: (1.0 / true_ratio) - 1.0,
            snap_label: Some("24000/25025 (23.976/25)"),
            anchors_before: 0,
            active_before: 40,
            segments_before: 0,
            mad_const_before_s: None,
        };
        assert!(super::should_accept_pending_keep_pitch_candidate(
            None, &kp_map
        ));
        super::apply_pending_keep_pitch_candidate_promotion(&mut rescue_fps, queued, &kp_map);
        assert!((rescue_fps.stretch_ratio.unwrap() - true_ratio).abs() < 1e-12);
        assert!(rescue_fps.keep_pitch);
        assert!(!rescue_fps.pal_pitch_applied);
        assert!(rescue_fps.audio_fps_detected);
        assert!(rescue_fps.drift_refinement.is_some());
    }

    #[test]
    fn auto_fps_uncorrelated_noise_never_triggers_false_positive_or_keep_pitch_queue() {
        let sr = 8_000u32;
        let dur_s = 300.0;
        let master = synth_modulated_broadband_i16(sr, dur_s, 0xaaaa_bbbb_cccc_dddd);
        let donor = synth_modulated_broadband_i16(sr, dur_s, 0x1111_2222_3333_4444);
        let dir = tempfile::tempdir().expect("tempdir");
        let ws = crate::tempdir::Workspace::new(Some(dir.path()), false).expect("ws");
        let cfg = make_drift_test_cfg(dir.path(), sr, crate::cli::FpsMode::Auto, 30.0, 30.0);
        let mut fps = super::FpsInfo {
            master_fps: 24.0,
            donor_fps: Some(24.0),
            stretch_ratio: None,
            pal_pitch_applied: false,
            keep_pitch: false,
            audio_fps_detected: false,
            video_fps_metadata_used: true,
            drift_refinement: None,
            pending_keep_pitch_candidate: None,
        };
        let mut timings = (0.0, 0.0);
        let _ = super::build_offset_map_from_buffers(
            &cfg,
            &master,
            donor,
            sr,
            48_000,
            &ws,
            &mut fps,
            true,
            &mut timings,
            &crate::progress::NullReporter,
        );
        assert!(fps.drift_refinement.is_none());
        assert!(fps.pending_keep_pitch_candidate.is_none());
        assert!(fps.stretch_ratio.is_none());
    }

    #[test]
    fn resolve_live_mka_dub_track_recovers_missing_mka_or_falls_back_to_donor_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let donor_mkv = dir.path().join("donor.mkv");
        let st = std::process::Command::new(crate::binpath::ffmpeg())
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.0",
                "-c:a",
                "flac",
                "-f",
                "matroska",
            ])
            .arg(&donor_mkv)
            .status();
        if !matches!(st, Ok(s) if s.success()) {
            return;
        }

        let mut cfg = make_drift_test_cfg(dir.path(), 16_000, crate::cli::FpsMode::Auto, 30.0, 30.0);
        cfg.donor_file = donor_mkv.clone();
        cfg.keep_temp = false;

        // 1. Missing `.mka` (even with its parent temp dir deleted) recovers via `-c:a copy`.
        let vanished_dir = dir.path().join("vanished_ws");
        let missing_mka = vanished_dir.join("donor_dub_0.mka");
        let cached = super::CachedMkaDub {
            donor_index: 0,
            mka_path: missing_mka.clone(),
            sample_rate: 48_000,
            channels: 1,
        };
        let recovered = super::resolve_live_mka_dub_track(&cfg, &cached);
        assert_eq!(recovered.source_path, missing_mka);
        assert_eq!(recovered.stream_index, 0);
        assert!(recovered.remove_source_after);
        assert!(
            std::fs::metadata(&missing_mka).map(|m| m.len() > 0).unwrap_or(false),
            "recovered .mka must exist and be non-empty"
        );

        // 2. When recovery cannot write `.mka` (e.g. unwritable path), falls back directly
        //    to `cfg.donor_file` with `remove_source_after = false`.
        let blocker = dir.path().join("file_not_dir");
        std::fs::write(&blocker, b"x").expect("write blocker");
        let uncreatable_mka = blocker.join("donor_dub_0.mka");
        let cached_uncreatable = super::CachedMkaDub {
            donor_index: 0,
            mka_path: uncreatable_mka,
            sample_rate: 48_000,
            channels: 1,
        };
        let fallback = super::resolve_live_mka_dub_track(&cfg, &cached_uncreatable);
        assert_eq!(fallback.source_path, donor_mkv);
        assert_eq!(fallback.stream_index, 0);
        assert!(
            !fallback.remove_source_after,
            "fallback to donor_file must NEVER set remove_source_after = true"
        );
    }
}
