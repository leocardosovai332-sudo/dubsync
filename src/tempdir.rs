use crate::error::Result;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Workspace for intermediate WAV files. When `keep_temp` is true, the dir is
/// leaked into the filesystem on drop so the user can inspect it.
pub struct Workspace {
    inner: WorkspaceInner,
    keep: bool,
}

enum WorkspaceInner {
    Owned(TempDir),
    Persistent(PathBuf),
}

/// Returns true if `path` resides on Android's slow FUSE/sdcardfs shared storage
/// (`/storage/emulated/...` or `/sdcard/...`), where intermediate audio extraction
/// and pre-mux files must never be written.
fn is_android_fuse_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    s.starts_with("/storage/emulated/")
        || s == "/storage/emulated"
        || s.starts_with("/sdcard/")
        || s == "/sdcard"
}

impl Workspace {
    pub fn new(custom_root: Option<&Path>, keep_temp: bool) -> Result<Self> {
        let native_tmp = std::env::temp_dir();
        let effective_root = match custom_root {
            Some(root) if is_android_fuse_path(root) => {
                tracing::warn!(
                    requested = %root.display(),
                    fallback = %native_tmp.display(),
                    "ignoring Android FUSE temp_dir — isolating intermediates in native $TMPDIR"
                );
                native_tmp.as_path()
            }
            Some(root) => root,
            None => native_tmp.as_path(),
        };
        std::fs::create_dir_all(effective_root)?;
        let td = tempfile::Builder::new()
            .prefix("dubsync-")
            .tempdir_in(effective_root)?;
        Ok(Self {
            inner: WorkspaceInner::Owned(td),
            keep: keep_temp,
        })
    }

    pub fn path(&self) -> &Path {
        match &self.inner {
            WorkspaceInner::Owned(td) => td.path(),
            WorkspaceInner::Persistent(p) => p,
        }
    }

    pub fn child(&self, name: &str) -> PathBuf {
        self.path().join(name)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if !self.keep {
            return;
        }
        // Replace the Owned variant so its destructor doesn't delete the dir.
        let placeholder = WorkspaceInner::Persistent(PathBuf::new());
        let owned = std::mem::replace(&mut self.inner, placeholder);
        if let WorkspaceInner::Owned(td) = owned {
            let path = td.keep();
            tracing::info!(workspace = %path.display(), "kept temp workspace (--keep-temp)");
            self.inner = WorkspaceInner::Persistent(path);
        }
    }
}
