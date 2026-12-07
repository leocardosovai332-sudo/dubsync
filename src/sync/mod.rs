pub mod applier;

pub use applier::{
    apply_to_dubs, apply_to_dubs_direct_pipe, extract_master_boundary_windows, DirectEncodeConfig,
    DirectPipeDubTrack, MasterAnchorWindow, SpliceConfig, SyncedDub,
};
