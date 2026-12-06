pub mod applier;

pub use applier::{
    apply_to_dubs, extract_master_boundary_windows, DirectEncodeConfig, MasterAnchorWindow,
    SpliceConfig, SyncedDub,
};
