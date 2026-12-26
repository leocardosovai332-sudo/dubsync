pub mod audio_fps;
pub mod gcc_phat;
pub mod global_map;
pub mod offset_map;
pub mod sliding;

pub use audio_fps::{detect_audio_fps_ratio, AudioFpsEstimate};

pub use global_map::{
    build_hybrid_non_linear_map, deduplicate_and_prune_reordered_segments, detect_reordered_scenes,
    heal_same_offset_bridges, prune_spurious_reordered_micro_islands,
    resolve_donor_interval_collisions, sliding_non_silent_match_rate, DonorCollisionStats,
    GlobalMapConfig, GlobalMapOutcome, ReorderedCleanupStats, SegmentEvidence,
    HYBRID_FAST_PATH_MATCH_RATE, REORDERED_MICRO_ISLAND_MAX_DUR_S,
};
pub use offset_map::{
    AcceptedExtendedJumpDiag, AnchorDiagnostics, BoundaryAnchorGuard, OffsetMap,
    RejectedAnchorDiag, RejectedBreakdown, RejectedReason, ReorderedGapCloseStats,
    ReorderedSceneDiag, Segment, SuppressedJumpDiag, SuppressedJumpSource,
    REORDERED_GAP_BRIDGE_MAX_DELTA_S, REORDERED_GAP_MERGE_MAX_DELTA_S,
};
pub use sliding::{
    correlate_sliding, correlate_sliding_with_options, correlate_sliding_with_silent_flags,
};
