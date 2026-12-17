use clap::Parser;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Output codec for synced dubs in the remuxed MKV.
///
/// E-AC3 is the default — it matches the typical donor (streaming / BD-rip
/// dubs are almost always AC3 or E-AC3), plays back natively on TVs / AVRs
/// over HDMI, and keeps file size in line with the donor (FLAC inflates 2–3×).
/// The pipeline always decodes dubs to PCM for splicing, so a lossless output
/// codec preserves the spliced PCM — not the donor's original bits — making
/// FLAC's lossless guarantee mostly cosmetic. Choose FLAC for 7.1 sources
/// (AC3 / E-AC3 cap at 6 channels) or when an extra lossy generation is
/// unacceptable; AC3 for maximum S/PDIF-bitstream compatibility on older AVRs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[clap(rename_all = "lowercase")]
pub enum DubCodec {
    #[default]
    Eac3,
    Ac3,
    Flac,
    Aac,
    #[value(alias = "libopus")]
    Opus,
}

/// Default Opus encoder complexity (`0` = maximum encoding speed on ARM64).
pub const DEFAULT_OPUS_COMPLEXITY: u8 = 0;

/// Default mono anchor extraction sample rate (Hz). When `--anchor-rate` is not
/// explicitly passed on the CLI, low-bandwidth / brickwall tracks are
/// automatically decimated 2× in memory (`16 kHz -> 8 kHz`) before `[5/7]`.
pub const DEFAULT_ANCHOR_RATE: u32 = 16_000;

impl DubCodec {
    /// ffmpeg encoder name (used as the `-c:a` argument value).
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            DubCodec::Flac => "flac",
            DubCodec::Ac3 => "ac3",
            DubCodec::Eac3 => "eac3",
            DubCodec::Aac => "aac",
            DubCodec::Opus => "libopus",
        }
    }

    /// FFmpeg muxer format (`-f <fmt>`) used for pre-mux encoded audio files in `$TMPDIR`.
    pub fn temp_container_format(self) -> &'static str {
        match self {
            DubCodec::Flac => "flac",
            DubCodec::Ac3 => "ac3",
            DubCodec::Eac3 => "eac3",
            DubCodec::Aac => "mp4",
            DubCodec::Opus => "matroska",
        }
    }

    /// File extension for pre-mux encoded audio files written into `$TMPDIR`.
    pub fn temp_extension(self) -> &'static str {
        match self {
            DubCodec::Flac => "flac",
            DubCodec::Ac3 => "ac3",
            DubCodec::Eac3 => "eac3",
            DubCodec::Aac => "m4a",
            DubCodec::Opus => "mka",
        }
    }

    /// Maximum supported channel count for this codec. Used by the pre-pipeline
    /// validation to fail fast when the donor has more channels than the codec
    /// can carry (so the user fixes their config before a 30-minute pipeline run).
    /// Limits are ffmpeg's encoder caps, not codec-spec caps.
    pub fn max_channels(self) -> u32 {
        match self {
            DubCodec::Flac | DubCodec::Aac | DubCodec::Opus => 8,
            DubCodec::Ac3 | DubCodec::Eac3 => 6,
        }
    }

    /// True for codecs that don't take a `-b:a` bitrate flag.
    pub fn is_lossless(self) -> bool {
        matches!(self, DubCodec::Flac)
    }

    /// Human-friendly label for GUI comboboxes / CLI help.
    pub fn display_label(self) -> &'static str {
        match self {
            DubCodec::Flac => "FLAC (lossless)",
            DubCodec::Ac3 => "AC3 (Dolby Digital)",
            DubCodec::Eac3 => "E-AC3 (Dolby Digital Plus)",
            DubCodec::Aac => "AAC",
            DubCodec::Opus => "Opus (libopus)",
        }
    }

    /// Channel-aware default bitrate in kbps. `None` for lossless codecs.
    /// Tunes per the common practice for each codec at consumer-quality:
    /// - AC3: 448k stereo, 640k 5.1 (standard Dolby Digital BD/DVD rates)
    /// - E-AC3: 256k stereo, 640k 5.1 (lower stereo overhead, same surround cap)
    /// - AAC: 192k stereo, 384k 5.1
    /// - Opus: 128k stereo, 256k 5.1, 320k 7.1
    pub fn default_bitrate_kbps(self, channels: u32) -> Option<u32> {
        match self {
            DubCodec::Flac => None,
            DubCodec::Ac3 => Some(if channels <= 2 { 448 } else { 640 }),
            DubCodec::Eac3 => Some(if channels <= 2 { 256 } else { 640 }),
            DubCodec::Aac => Some(if channels <= 2 { 192 } else { 384 }),
            DubCodec::Opus => Some(if channels <= 2 {
                128
            } else if channels <= 6 {
                256
            } else {
                320
            }),
        }
    }

    /// Lowercase token used both as the CLI value (`--dub-codec ac3`) and the
    /// persisted GUI string. Stable across renames in the enum.
    pub fn as_token(self) -> &'static str {
        match self {
            DubCodec::Opus => "opus",
            other => other.ffmpeg_name(),
        }
    }

    /// Inverse of `as_token` for parsing persisted GUI state. Falls back to
    /// `Flac` on unknown input so a hand-edited state.json with garbage
    /// can't lock the user out of the GUI.
    pub fn from_token(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "ac3" => DubCodec::Ac3,
            "eac3" => DubCodec::Eac3,
            "aac" => DubCodec::Aac,
            "opus" | "libopus" => DubCodec::Opus,
            _ => DubCodec::Flac,
        }
    }
}

/// Parse a CLI frame-rate value supporting both rational fractions (`24000/1001`,
/// `30000/1001`, `60000/1001`) and decimal numbers (`23.976`, `29.97`, `24`,
/// `25`, `59.94`). Common NTSC decimal shorthands are automatically normalized
/// to exact rationals (`24000/1001`, `30000/1001`, `60000/1001`) so multi-hour
/// movies avoid ~1 ppm residual drift.
pub fn parse_fps_arg(raw: &str) -> std::result::Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("FPS value cannot be empty".to_string());
    }
    if let Some((num_s, den_s)) = s.split_once('/') {
        if den_s.contains('/') {
            return Err(format!("invalid FPS fraction '{raw}': too many '/'"));
        }
        let num: f64 = num_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid FPS numerator in '{raw}'"))?;
        let den: f64 = den_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid FPS denominator in '{raw}'"))?;
        if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
            return Err(format!("FPS fraction '{raw}' must have positive finite values"));
        }
        let val = num / den;
        if !val.is_finite() || val <= 0.0 {
            return Err(format!("FPS fraction '{raw}' evaluated to invalid value"));
        }
        return Ok(val);
    }

    let val: f64 = s
        .parse()
        .map_err(|_| format!("invalid FPS value '{raw}' (expected decimal like 23.976 or fraction like 24000/1001)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("FPS value '{raw}' must be positive and finite"));
    }

    // Normalize common NTSC decimal shorthands to exact rational frame rates.
    const NTSC_23976: f64 = 24_000.0 / 1001.0;
    const NTSC_2997: f64 = 30_000.0 / 1001.0;
    const NTSC_5994: f64 = 60_000.0 / 1001.0;
    if (val - NTSC_23976).abs() <= 0.005 {
        Ok(NTSC_23976)
    } else if (val - NTSC_2997).abs() <= 0.005 {
        Ok(NTSC_2997)
    } else if (val - NTSC_5994).abs() <= 0.01 {
        Ok(NTSC_5994)
    } else {
        Ok(val)
    }
}

/// User-resolved policy for the FPS-normalize phase. Constructed from the
/// mutually-exclusive `--disable-fps-normalize` / `--force-fps-ratio` /
/// `--donor-fps` CLI flags (or the equivalent GUI combobox) and consumed by
/// [`crate::run_pipeline`]'s fps phase.
///
/// - `Auto`: probe both files, stretch when `|donor/master − 1| > 0.00005` (0.005%)
///   and the video ratio is consistent with the actual audio durations; if the
///   donor (or master) lacks a video stream, fall back to audio-only FPS detection.
/// - `Disabled`: skip the donor probe entirely; never stretch. Use when the
///   container's reported r_frame_rate is wrong but the audio is already at
///   master speed (VFR mess, broken WEBRips, mis-muxed files).
/// - `Forced(ratio)`: bypass the probe and pretend `donor_fps/master_fps == ratio`.
///   `1.0` is functionally equivalent to `Disabled` but more explicit.
/// - `DonorFps(fps)`: bypass the donor video probe and compute `donor_fps / master_fps`
///   directly from the user-supplied donor frame rate (useful for raw `.AC3`/`.MKA`
///   donors without a video stream).
#[derive(Debug, Clone, Copy)]
pub enum FpsMode {
    Auto,
    Disabled,
    Forced(f64),
    DonorFps(f64),
}

impl FpsMode {
    pub fn is_disabled(self) -> bool {
        matches!(self, FpsMode::Disabled)
    }

    /// Returns the user-supplied ratio when in `Forced` mode, else `None`.
    pub fn forced_ratio(self) -> Option<f64> {
        match self {
            FpsMode::Forced(r) => Some(r),
            _ => None,
        }
    }

    /// Returns the user-supplied donor FPS when in `DonorFps` mode, else `None`.
    pub fn forced_donor_fps(self) -> Option<f64> {
        match self {
            FpsMode::DonorFps(fps) => Some(fps),
            _ => None,
        }
    }
}

/// Resolve the mutually-exclusive `--disable-fps-normalize` / `--force-fps-ratio`
/// / `--donor-fps` flags into a single [`FpsMode`]. Extracted so unit tests can
/// exercise the resolution rules without going through `clap`.
pub fn resolve_fps_mode(
    disable: bool,
    force_ratio: Option<f64>,
    donor_fps: Option<f64>,
) -> FpsMode {
    if disable {
        FpsMode::Disabled
    } else if let Some(r) = force_ratio {
        FpsMode::Forced(r)
    } else if let Some(fps) = donor_fps {
        FpsMode::DonorFps(fps)
    } else {
        FpsMode::Auto
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "dubsync",
    version,
    about = "Sync localized dubs from a donor release onto a master video.",
    long_about = None,
)]
pub struct Cli {
    #[arg(long, value_name = "PATH")]
    pub master_file: Option<PathBuf>,

    #[arg(long, value_name = "PATH")]
    pub donor_file: Option<PathBuf>,

    #[arg(long, value_name = "INDEX")]
    pub master_anchor_track: Option<u32>,

    #[arg(long, value_name = "INDEX")]
    pub donor_anchor_track: Option<u32>,

    #[arg(long, value_name = "IDX[,IDX...]", value_delimiter = ',', num_args = 1..)]
    pub donor_dub_tracks: Option<Vec<u32>>,

    #[arg(long, value_name = "PATH")]
    pub output_file: Option<PathBuf>,

    #[arg(long)]
    pub keep_temp: bool,

    /// Keep the tail-out region (`[valid_end_s..master_duration_s]`) instead of
    /// silencing it when the end of the file has no correlation evidence.
    /// Continues copying donor audio using the last valid segment's offset until
    /// the end of the master (silencing only if the donor WAV ends earlier).
    #[arg(long)]
    pub keep_tail: bool,

    /// Diagnostic: replace the master anchor in the output with the donor anchor run
    /// through the sync pipeline. The output MKV will have the synced donor English in
    /// place of the master English so you can verify the offset map directly — if this
    /// track drifts against the master video, the boundaries are wrong (not the dubs).
    #[arg(long)]
    pub include_donor_anchor: bool,

    /// Output an MKV with exactly one audio track: the (first) synced dub. Drops the
    /// master anchor and any additional selected dubs from the output. Useful for
    /// "Cast to device" so the TV plays the only available track instead of defaulting
    /// to English. Composes with --include-donor-anchor (= ship just the synced donor
    /// anchor as the lone audio track).
    #[arg(long)]
    pub solo_dub: bool,

    #[arg(long, value_name = "PATH")]
    pub temp_dir: Option<PathBuf>,

    #[arg(long, value_name = "N")]
    pub threads: Option<usize>,

    #[arg(short, long)]
    pub verbose: bool,

    #[arg(long, default_value_t = -45.0, value_name = "DBFS")]
    pub silence_db: f32,

    #[arg(long, default_value_t = 200, value_name = "MS")]
    pub silence_min_ms: u32,

    /// Mono anchor sample rate in Hz (default: 16000; when omitted, automatically
    /// decimates 16 kHz → 8 kHz in memory if low-bandwidth/cutoff audio is detected;
    /// passing `--anchor-rate` explicitly disables auto band-limiting).
    #[arg(long, value_name = "HZ")]
    pub anchor_rate: Option<u32>,

    #[arg(long, default_value_t = 30.0, value_name = "S")]
    pub correlation_window_s: f32,

    #[arg(long, default_value_t = 60.0, value_name = "S")]
    pub max_drift_s: f32,

    /// Maximum offset jump (in seconds) accepted between consecutive segments.
    /// Larger proposed jumps are suppressed as likely false positives — typically
    /// GCC-PHAT confused by repetitive end-credits music. Default 10.0 catches
    /// obvious failures while still allowing real intro/outro shifts; raise this
    /// for content with genuinely large mid-show edits (e.g. ad-block differences).
    #[arg(long, default_value_t = 10.0, value_name = "S")]
    pub max_segment_jump_s: f32,

    /// Maximum master-time radius around each refined boundary that the splicer is
    /// allowed to search for a master-anchor silence interval. The splice snaps into
    /// the nearest qualifying silence within this radius; the wider the radius, the
    /// more visible the visual cut moves but the higher the chance of finding a
    /// silence wide enough to absorb |Δ| inaudibly.
    #[arg(long, default_value_t = 30.0, value_name = "S")]
    pub snap_radius_s: f32,

    /// Equal-power crossfade applied at every splice (segment ↔ segment, segment ↔
    /// silence, segment ↔ stretched gap-fill). Default 10 ms. Range [1, 50] —
    /// values below ~5 ms can click; values above ~15 ms start eating segment audio.
    #[arg(long, default_value_t = 10, value_name = "MS")]
    pub crossfade_ms: u32,

    /// Automatically fill an exclusive initial Master recap (lead-in >= 2.0 s at t = 0
    /// or proven incompatible donor opening intro) using the Master's original anchor
    /// audio track instead of digital silence.
    /// Default mode (no extra flags): opening recap ON, strictly monotonic sync,
    /// mid-episode extra scenes OFF, post-EOF Master tail OFF.
    /// Opt out per episode with `--no-fill-recap` or `--fill-recap-from-master false`.
    #[arg(long, action = clap::ArgAction::Set, default_value_t = true, value_name = "BOOL")]
    pub fill_recap_from_master: bool,

    /// Opt-out shortcut disabling opening Master recap fill for a single episode
    /// (equivalent to `--fill-recap-from-master false`).
    #[arg(long)]
    pub no_fill_recap: bool,

    /// Extended edition mode: fill missing mid-episode extended scenes (`extra`/`ambience`)
    /// and post-EOF / extended tails using the Master's original anchor audio track
    /// (in addition to opening recap, unless disabled via `--no-fill-recap`).
    /// Keeps alignment strictly monotonic (does NOT activate global reordered-scene search).
    #[arg(long)]
    pub fill_extended_scenes: bool,

    /// Out-of-order / reordered scenes mode: enable global non-monotonic scene mapping
    /// and rescue of moved or reordered scenes (including backward donor re-seeks and
    /// offsets beyond `--max-drift-s`). Works standalone (filling unmapped gaps with dub
    /// silence / smooth gap-fill) or combined with `--fill-extended-scenes`.
    /// When omitted, global non-monotonic search is skipped completely.
    #[arg(long = "reordered-scenes", alias = "allow-reordered-scenes")]
    pub reordered_scenes: bool,

    /// Replace literal silence at segment splices with time-stretched ambient copied
    /// from the neighbouring dub audio (via the bundled `rubberband` CLI). On by
    /// default. Speech is never stretched — the splicer falls back to silence if
    /// the neighbour buffer is dominated by dialog.
    #[arg(long, action = clap::ArgAction::Set, default_value_t = true, value_name = "BOOL")]
    pub smooth_gaps: bool,

    /// Length of dub audio sampled before AND after each gap to use as the stretch
    /// source. Wider = more material to stretch (less artefact), narrower = less
    /// chance of the neighbour catching speech.
    #[arg(long, default_value_t = 1.0, value_name = "S")]
    pub gap_fill_margin_s: f32,

    /// Above this dBFS level a neighbour buffer is treated as speech and the
    /// gap-fill path falls back to literal silence (preserving lip-sync).
    #[arg(long, default_value_t = -25.0, value_name = "DBFS")]
    pub speech_db: f32,

    /// Hard cap on the per-side stretch ratio (`target / source`) in the gap-fill
    /// pass. Each side independently stretches its margin to extend up to `gap/2`
    /// into the gap, but never above this ratio. Above 1.5× artefacts become
    /// audible on melodic content; default 1.2× is inaudible on ambient/music.
    #[arg(long, default_value_t = 1.2, value_name = "RATIO")]
    pub gap_fill_max_ratio: f32,

    /// Length of the soft fade-in/out applied at the edges of any residual silence
    /// left in the middle of a gap when the ratio cap prevents full coverage.
    /// Default 100 ms; range [0, 500]. Wider = gentler transition into silence,
    /// less "hard cut" feel; 0 reproduces the old abrupt drop to zero.
    #[arg(long, default_value_t = 100, value_name = "MS")]
    pub gap_fill_silence_fade_ms: u32,

    /// Preserve original audio pitch during FPS speed adjustment (uses pitch-preserving
    /// time-stretch instead of pure resampling for ratios within ±5%). Default false:
    /// pure resampling (`asetrate`/`aresample`) avoids metallic artifacts and preserves
    /// multi-channel phase integrity.
    #[arg(long)]
    pub keep_pitch: bool,

    /// When fps mismatch is auto-corrected, additionally lower the donor's pitch by
    /// `12 * log2(master_fps/donor_fps)` semitones (≈ -0.71 for 25→24) to undo the
    /// PAL speed-up pitch shift. Off by default — just time-stretch, preserve pitch.
    #[arg(long, action = clap::ArgAction::Set, default_value_t = false, value_name = "BOOL")]
    pub pal_pitch_correction: bool,

    /// Skip the auto fps-stretch entirely. Use when the donor's r_frame_rate
    /// metadata lies (VFR sources, mis-encoded WEBRips, broken muxers) and the
    /// audio is already at master speed despite an apparent fps mismatch.
    /// Mutually exclusive with `--force-fps-ratio` and `--donor-fps`.
    #[arg(long, conflicts_with_all = ["force_fps_ratio", "donor_fps"])]
    pub disable_fps_normalize: bool,

    /// Force a specific donor/master fps ratio for the stretch, bypassing the
    /// probe. 1.0 is functionally identical to `--disable-fps-normalize` but
    /// more explicit. 25/24 ≈ 1.0417 corrects PAL→film when ffprobe lies.
    /// Mutually exclusive with `--disable-fps-normalize` and `--donor-fps`.
    #[arg(
        long,
        value_name = "RATIO",
        conflicts_with_all = ["disable_fps_normalize", "donor_fps"]
    )]
    pub force_fps_ratio: Option<f64>,

    /// Explicitly specify the donor frame rate (e.g. `23.976`, `24000/1001`,
    /// `25`, `24`, `29.97`, `30000/1001`, `59.94`), bypassing the donor video
    /// probe. Useful for audio-only donor files (`.AC3`/`.DTS`/`.MKA`) or wrong
    /// container metadata. Common NTSC decimals (`23.976`, `29.97`, `59.94`)
    /// are normalized to exact rationals (`24000/1001`, etc.).
    /// Mutually exclusive with `--force-fps-ratio` and `--disable-fps-normalize`.
    #[arg(
        long,
        value_name = "FPS",
        value_parser = parse_fps_arg,
        conflicts_with_all = ["disable_fps_normalize", "force_fps_ratio"]
    )]
    pub donor_fps: Option<f64>,

    /// Drop the master's subtitle tracks from the output. By default every
    /// master subtitle stream is copied through unchanged (lossless, fast).
    #[arg(long)]
    pub no_master_subs: bool,

    /// Extract donor subtitle tracks marked as "forced" (localised signs /
    /// on-screen text), shift their timecodes through the offset map, and mux
    /// them alongside the master's subs in the output. Off by default.
    /// Image-based codecs (PGS / DVD-SUB / DVB-SUB) are skipped with a
    /// warning — they need OCR to time-shift.
    #[arg(long)]
    pub include_donor_forced_subs: bool,

    /// Explicit donor subtitle track indices to extract + sync, in addition to
    /// (or instead of) `--include-donor-forced-subs`. Comma-separated list of
    /// stream indices as reported by `ffprobe`. Invalid indices and image-based
    /// codecs (PGS / DVD-SUB / DVB-SUB) are caught at validation time. Use
    /// this to grab a non-forced track (e.g. full localised dialogue subs) or
    /// a specific subset of forced tracks.
    #[arg(long, value_name = "IDX[,IDX...]", value_delimiter = ',', num_args = 1..)]
    pub include_donor_subs: Option<Vec<u32>>,

    /// Anchor-only validation mode: build the offset map, sync ONLY the donor anchor
    /// (no other dubs), and emit an MKV with just that synced track. Useful for A/B
    /// verifying the offset map against the master video before committing to a full
    /// dub run. When set, `--donor-dub-tracks` is ignored — the donor anchor is the
    /// only track processed.
    #[arg(long)]
    pub anchor_only_validation: bool,

    /// Optional path to write a detailed offset-map report. Format determined by
    /// extension: `.html`/`.htm` → styled HTML page, `.csv` → spreadsheet rows,
    /// `.json` → pretty JSON, anything else → CSV. Independent of `--keep-temp`;
    /// the report only needs the offset map, not the workspace artifacts.
    #[arg(long, value_name = "PATH")]
    pub report: Option<PathBuf>,

    /// Audio codec for synced dubs in the output MKV. eac3 is the default
    /// (matches the typical donor and plays back natively on TVs / AVRs).
    /// flac is lossless but inflates output 2–3×; use it for 7.1 sources or
    /// to skip the lossy re-encode. ac3 / eac3 cap at 6 channels.
    #[arg(long, value_enum, default_value_t = DubCodec::Eac3, value_name = "CODEC")]
    pub dub_codec: DubCodec,

    /// Bitrate (kbps) for the synced dubs when the codec is lossy. Ignored for
    /// FLAC. When unset, dubsync picks a sensible per-codec / per-channel default
    /// (e.g. ac3 5.1 → 640k, ac3 stereo → 448k, aac stereo → 192k, opus stereo → 128k).
    #[arg(long, value_name = "KBPS")]
    pub dub_bitrate: Option<u32>,

    /// Opus encoder complexity (`0..=10`, passed as `-compression_level` to `libopus`).
    /// Default `0` maximizes encoding speed on ARM64. Ignored for non-Opus codecs.
    #[arg(
        long,
        default_value_t = DEFAULT_OPUS_COMPLEXITY,
        value_parser = clap::value_parser!(u8).range(0..=10),
        value_name = "0..=10"
    )]
    pub opus_complexity: u8,

    /// Disable single-pass fused `[6-7/7]` splice + encode + remux and fall back
    /// to the classic two-stage `[6/7]` + `[7/7]` pipeline (intermediate encoded
    /// audio file followed by separate MKV remux). Automatically used when more
    /// than one donor dub track is requested.
    #[arg(long)]
    pub no_fused_mux: bool,
}

impl Cli {
    /// Returns true if the user supplied no track-selection / file arguments,
    /// signalling that we should drop into the interactive picker.
    pub fn needs_interactive(&self) -> bool {
        self.master_file.is_none()
            && self.donor_file.is_none()
            && self.master_anchor_track.is_none()
            && self.donor_anchor_track.is_none()
            && self.donor_dub_tracks.is_none()
            && self.output_file.is_none()
    }

    /// Effective opening-recap fill policy after combining
    /// `--fill-recap-from-master <BOOL>` (default `true`) and `--no-fill-recap`.
    pub fn effective_fill_recap(&self) -> bool {
        self.fill_recap_from_master && !self.no_fill_recap
    }

    /// Effective initial anchor extraction rate (Hz), defaulting to [`DEFAULT_ANCHOR_RATE`].
    pub fn effective_anchor_rate(&self) -> u32 {
        self.anchor_rate.unwrap_or(DEFAULT_ANCHOR_RATE)
    }

    /// True when the user explicitly supplied `--anchor-rate` on the CLI
    /// (disables automatic low-bandwidth decimation).
    pub fn anchor_rate_explicit(&self) -> bool {
        self.anchor_rate.is_some()
    }
}

/// Resolved configuration produced after either CLI parsing or the interactive flow.
/// Both paths converge here so downstream code only sees one shape.
#[derive(Debug, Clone)]
pub struct RunConfig {
    pub master_file: PathBuf,
    pub donor_file: PathBuf,
    pub master_anchor_track: u32,
    pub donor_anchor_track: u32,
    pub donor_dub_tracks: Vec<u32>,
    pub output_file: PathBuf,
    pub keep_temp: bool,
    pub keep_tail: bool,
    pub include_donor_anchor: bool,
    pub solo_dub: bool,
    pub temp_dir: Option<PathBuf>,
    pub threads: Option<usize>,
    pub silence_db: f32,
    pub silence_min_ms: u32,
    pub anchor_rate: u32,
    /// True when the user explicitly set `--anchor-rate`, disabling automatic
    /// low-bandwidth 16 kHz → 8 kHz anchor decimation.
    pub anchor_rate_explicit: bool,
    pub correlation_window_s: f32,
    pub max_drift_s: f32,
    pub max_segment_jump_s: f32,
    pub snap_radius_s: f32,
    pub crossfade_ms: u32,
    pub smooth_gaps: bool,
    pub fill_recap_from_master: bool,
    pub fill_extended_scenes: bool,
    pub reordered_scenes: bool,
    pub gap_fill_margin_s: f32,
    pub speech_db: f32,
    pub gap_fill_max_ratio: f32,
    pub gap_fill_silence_fade_ms: u32,
    pub pal_pitch_correction: bool,
    pub keep_pitch: bool,
    pub anchor_only_validation: bool,
    pub report_path: Option<PathBuf>,
    pub dub_codec: DubCodec,
    pub dub_bitrate_kbps: Option<u32>,
    pub opus_complexity: u8,
    pub fps_mode: FpsMode,
    pub keep_master_subs: bool,
    pub include_donor_forced_subs: bool,
    pub donor_subs_explicit: Vec<u32>,
    pub no_fused_mux: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dub_codec_ffmpeg_names() {
        assert_eq!(DubCodec::Flac.ffmpeg_name(), "flac");
        assert_eq!(DubCodec::Ac3.ffmpeg_name(), "ac3");
        assert_eq!(DubCodec::Eac3.ffmpeg_name(), "eac3");
        assert_eq!(DubCodec::Aac.ffmpeg_name(), "aac");
        assert_eq!(DubCodec::Opus.ffmpeg_name(), "libopus");
        assert_eq!(DubCodec::Opus.temp_container_format(), "matroska");
        assert_eq!(DubCodec::Opus.temp_extension(), "mka");
    }

    #[test]
    fn dub_codec_max_channels() {
        // ac3/eac3 are encoder-capped at 6 in ffmpeg; flac/aac/opus at 8.
        assert_eq!(DubCodec::Flac.max_channels(), 8);
        assert_eq!(DubCodec::Aac.max_channels(), 8);
        assert_eq!(DubCodec::Opus.max_channels(), 8);
        assert_eq!(DubCodec::Ac3.max_channels(), 6);
        assert_eq!(DubCodec::Eac3.max_channels(), 6);
    }

    #[test]
    fn dub_codec_lossless_flag() {
        assert!(DubCodec::Flac.is_lossless());
        assert!(!DubCodec::Ac3.is_lossless());
        assert!(!DubCodec::Eac3.is_lossless());
        assert!(!DubCodec::Aac.is_lossless());
        assert!(!DubCodec::Opus.is_lossless());
    }

    #[test]
    fn dub_codec_default_bitrate_per_channels() {
        // Flac is lossless — no bitrate.
        assert_eq!(DubCodec::Flac.default_bitrate_kbps(1), None);
        assert_eq!(DubCodec::Flac.default_bitrate_kbps(2), None);
        assert_eq!(DubCodec::Flac.default_bitrate_kbps(6), None);
        assert_eq!(DubCodec::Flac.default_bitrate_kbps(8), None);

        // ac3: stereo = 448, surround = 640.
        assert_eq!(DubCodec::Ac3.default_bitrate_kbps(1), Some(448));
        assert_eq!(DubCodec::Ac3.default_bitrate_kbps(2), Some(448));
        assert_eq!(DubCodec::Ac3.default_bitrate_kbps(6), Some(640));

        // eac3: lower stereo overhead, same surround cap.
        assert_eq!(DubCodec::Eac3.default_bitrate_kbps(2), Some(256));
        assert_eq!(DubCodec::Eac3.default_bitrate_kbps(6), Some(640));

        // aac: 192 stereo, 384 surround.
        assert_eq!(DubCodec::Aac.default_bitrate_kbps(2), Some(192));
        assert_eq!(DubCodec::Aac.default_bitrate_kbps(6), Some(384));
        assert_eq!(DubCodec::Aac.default_bitrate_kbps(8), Some(384));

        // opus: 128 stereo, 256 5.1, 320 7.1.
        assert_eq!(DubCodec::Opus.default_bitrate_kbps(1), Some(128));
        assert_eq!(DubCodec::Opus.default_bitrate_kbps(2), Some(128));
        assert_eq!(DubCodec::Opus.default_bitrate_kbps(6), Some(256));
        assert_eq!(DubCodec::Opus.default_bitrate_kbps(8), Some(320));
    }

    #[test]
    fn dub_codec_token_round_trip() {
        for codec in [
            DubCodec::Flac,
            DubCodec::Ac3,
            DubCodec::Eac3,
            DubCodec::Aac,
            DubCodec::Opus,
        ] {
            assert_eq!(DubCodec::from_token(codec.as_token()), codec);
        }
        assert_eq!(DubCodec::from_token("opus"), DubCodec::Opus);
        assert_eq!(DubCodec::from_token("libopus"), DubCodec::Opus);
        // Unknown / garbage falls back to Flac.
        assert_eq!(DubCodec::from_token("vorbis"), DubCodec::Flac);
        assert_eq!(DubCodec::from_token(""), DubCodec::Flac);
        assert_eq!(DubCodec::from_token("AC3"), DubCodec::Ac3); // case-insensitive
    }

    #[test]
    fn fps_mode_resolution() {
        // Defaults: no flags set → Auto.
        assert!(matches!(resolve_fps_mode(false, None, None), FpsMode::Auto));

        // Disabled trumps everything (CLI's `conflicts_with_all` rejects the combo
        // before it reaches us, but the resolver is still defensive).
        assert!(matches!(
            resolve_fps_mode(true, None, None),
            FpsMode::Disabled
        ));

        // Forced ratio passes through verbatim.
        let m = resolve_fps_mode(false, Some(1.0417), None);
        assert!(matches!(m, FpsMode::Forced(_)));
        assert!((m.forced_ratio().unwrap() - 1.0417).abs() < 1e-9);

        // DonorFps passes through verbatim.
        let d = resolve_fps_mode(false, None, Some(24_000.0 / 1001.0));
        assert!(matches!(d, FpsMode::DonorFps(_)));
        assert!((d.forced_donor_fps().unwrap() - 24_000.0 / 1001.0).abs() < 1e-12);

        // 1.0 is forced-but-no-op (equivalence checked downstream by
        // `fps_normalize_donor`'s threshold guard, not here).
        assert!(matches!(
            resolve_fps_mode(false, Some(1.0), None),
            FpsMode::Forced(_)
        ));
    }

    #[test]
    fn fps_mode_helpers() {
        assert!(FpsMode::Disabled.is_disabled());
        assert!(!FpsMode::Auto.is_disabled());
        assert!(!FpsMode::Forced(1.5).is_disabled());
        assert!(!FpsMode::DonorFps(25.0).is_disabled());

        assert_eq!(FpsMode::Auto.forced_ratio(), None);
        assert_eq!(FpsMode::Disabled.forced_ratio(), None);
        assert_eq!(FpsMode::Forced(1.25).forced_ratio(), Some(1.25));
        assert_eq!(FpsMode::DonorFps(25.0).forced_ratio(), None);

        assert_eq!(FpsMode::Auto.forced_donor_fps(), None);
        assert_eq!(FpsMode::Forced(1.25).forced_donor_fps(), None);
        assert_eq!(FpsMode::DonorFps(25.0).forced_donor_fps(), Some(25.0));
    }

    #[test]
    fn donor_fps_parsing_normalization_and_conflicts() {
        let exact_23976 = 24_000.0 / 1001.0;
        let exact_2997 = 30_000.0 / 1001.0;
        let exact_5994 = 60_000.0 / 1001.0;

        // Fractions
        assert!((parse_fps_arg("24000/1001").unwrap() - exact_23976).abs() < 1e-12);
        assert!((parse_fps_arg("30000/1001").unwrap() - exact_2997).abs() < 1e-12);
        assert!((parse_fps_arg("60000/1001").unwrap() - exact_5994).abs() < 1e-12);

        // NTSC decimal normalization (avoids ~1 ppm residual drift)
        assert!((parse_fps_arg("23.976").unwrap() - exact_23976).abs() < 1e-12);
        assert!((parse_fps_arg("29.97").unwrap() - exact_2997).abs() < 1e-12);
        assert!((parse_fps_arg("59.94").unwrap() - exact_5994).abs() < 1e-12);

        // Exact integer / PAL values untouched
        assert!((parse_fps_arg("24").unwrap() - 24.0).abs() < 1e-12);
        assert!((parse_fps_arg("25").unwrap() - 25.0).abs() < 1e-12);

        // Reject invalid inputs
        for bad in ["", "0", "-24", "24/0", "0/1001", "24/1/2", "abc", "NaN"] {
            assert!(
                parse_fps_arg(bad).is_err(),
                "expected parse_fps_arg({bad:?}) to fail"
            );
        }

        // CLI parses --donor-fps and enforces mutual exclusion
        let cli_dec = Cli::parse_from(["dubsync", "--donor-fps", "23.976"]);
        assert!((cli_dec.donor_fps.unwrap() - exact_23976).abs() < 1e-12);

        let cli_frac = Cli::parse_from(["dubsync", "--donor-fps", "24000/1001"]);
        assert!((cli_frac.donor_fps.unwrap() - exact_23976).abs() < 1e-12);

        assert!(
            Cli::try_parse_from(["dubsync", "--donor-fps", "23.976", "--force-fps-ratio", "1.0"])
                .is_err(),
            "--donor-fps must conflict with --force-fps-ratio"
        );
        assert!(
            Cli::try_parse_from(["dubsync", "--donor-fps", "23.976", "--disable-fps-normalize"])
                .is_err(),
            "--donor-fps must conflict with --disable-fps-normalize"
        );
    }

    #[test]
    fn pitch_formula_equivalence() {
        // The `Forced` branch uses `-12 * log2(ratio)` to avoid needing the
        // donor_fps split. Verify it agrees with the original
        // `12 * log2(master_fps / donor_fps)` for the typical conversion ratios.
        for ratio in [0.96_f64, 1.0, 1.0_f64 / 0.96, 25.0 / 24.0] {
            let new = -12.0 * ratio.log2();
            // Equivalent shape: with master_fps = 1.0, donor_fps = ratio,
            // master_fps / donor_fps = 1/ratio.
            let old = 12.0 * (1.0_f64 / ratio).log2();
            assert!(
                (new - old).abs() < 1e-12,
                "pitch formulas disagree at ratio {ratio}: new={new}, old={old}"
            );
        }
    }

    #[test]
    fn keep_tail_flag_defaults_false_and_parses_true() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert!(!default_cli.keep_tail);

        let keep_tail_cli = Cli::parse_from(["dubsync", "--keep-tail"]);
        assert!(keep_tail_cli.keep_tail);
    }

    #[test]
    fn keep_pitch_flag_defaults_false_and_parses_true() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert!(!default_cli.keep_pitch);

        let keep_pitch_cli = Cli::parse_from(["dubsync", "--keep-pitch"]);
        assert!(keep_pitch_cli.keep_pitch);
    }

    #[test]
    fn opus_cli_flags_and_complexity_defaults() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert_eq!(default_cli.opus_complexity, 0);

        let opus_cli = Cli::parse_from(["dubsync", "--dub-codec", "opus"]);
        assert_eq!(opus_cli.dub_codec, DubCodec::Opus);
        assert_eq!(opus_cli.opus_complexity, 0);

        let libopus_cli = Cli::parse_from(["dubsync", "--dub-codec", "libopus"]);
        assert_eq!(libopus_cli.dub_codec, DubCodec::Opus);
        assert_eq!(libopus_cli.opus_complexity, 0);

        let custom_cli =
            Cli::parse_from(["dubsync", "--dub-codec", "opus", "--opus-complexity", "5"]);
        assert_eq!(custom_cli.dub_codec, DubCodec::Opus);
        assert_eq!(custom_cli.opus_complexity, 5);

        let max_cli = Cli::parse_from(["dubsync", "--opus-complexity", "10"]);
        assert_eq!(max_cli.opus_complexity, 10);

        assert!(
            Cli::try_parse_from(["dubsync", "--opus-complexity", "11"]).is_err(),
            "opus complexity > 10 must be rejected"
        );
    }

    #[test]
    fn fill_recap_from_master_flag_defaults_true_and_supports_opt_out() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert!(default_cli.fill_recap_from_master);
        assert!(!default_cli.no_fill_recap);
        assert!(default_cli.effective_fill_recap());

        let disabled_cli = Cli::parse_from(["dubsync", "--fill-recap-from-master", "false"]);
        assert!(!disabled_cli.fill_recap_from_master);
        assert!(!disabled_cli.effective_fill_recap());

        let no_recap_cli = Cli::parse_from(["dubsync", "--no-fill-recap"]);
        assert!(no_recap_cli.no_fill_recap);
        assert!(!no_recap_cli.effective_fill_recap());

        let enabled_cli = Cli::parse_from(["dubsync", "--fill-recap-from-master", "true"]);
        assert!(enabled_cli.fill_recap_from_master);
        assert!(enabled_cli.effective_fill_recap());
    }

    #[test]
    fn fill_extended_scenes_flag_defaults_false_and_parses_true() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert!(!default_cli.fill_extended_scenes);

        let enabled_cli = Cli::parse_from(["dubsync", "--fill-extended-scenes"]);
        assert!(enabled_cli.fill_extended_scenes);
        assert!(
            !enabled_cli.reordered_scenes,
            "--fill-extended-scenes alone must NOT enable --reordered-scenes"
        );
    }

    #[test]
    fn reordered_scenes_flag_defaults_false_and_parses_standalone_or_combined() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert!(!default_cli.reordered_scenes);

        let standalone = Cli::parse_from(["dubsync", "--reordered-scenes"]);
        assert!(standalone.reordered_scenes);
        assert!(!standalone.fill_extended_scenes);

        let alias_cli = Cli::parse_from(["dubsync", "--allow-reordered-scenes"]);
        assert!(alias_cli.reordered_scenes);
        assert!(!alias_cli.fill_extended_scenes);

        let combined = Cli::parse_from(["dubsync", "--fill-extended-scenes", "--reordered-scenes"]);
        assert!(combined.fill_extended_scenes);
        assert!(combined.reordered_scenes);
    }

    #[test]
    fn no_fused_mux_flag_defaults_false_and_parses_true() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert!(!default_cli.no_fused_mux);

        let disabled_cli = Cli::parse_from(["dubsync", "--no-fused-mux"]);
        assert!(disabled_cli.no_fused_mux);
    }

    #[test]
    fn anchor_rate_explicit_override_distinguishes_default_from_manual() {
        let default_cli = Cli::parse_from(["dubsync"]);
        assert_eq!(default_cli.anchor_rate, None);
        assert_eq!(default_cli.effective_anchor_rate(), DEFAULT_ANCHOR_RATE);
        assert!(!default_cli.anchor_rate_explicit());

        let manual_16k = Cli::parse_from(["dubsync", "--anchor-rate", "16000"]);
        assert_eq!(manual_16k.anchor_rate, Some(16_000));
        assert_eq!(manual_16k.effective_anchor_rate(), 16_000);
        assert!(manual_16k.anchor_rate_explicit());

        let manual_8k = Cli::parse_from(["dubsync", "--anchor-rate", "8000"]);
        assert_eq!(manual_8k.anchor_rate, Some(8_000));
        assert_eq!(manual_8k.effective_anchor_rate(), 8_000);
        assert!(manual_8k.anchor_rate_explicit());
    }
}
