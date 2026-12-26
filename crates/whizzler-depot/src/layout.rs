//! Pure path functions for every area and file (D3.1), and the [`Depot`] handle that
//! owns them: a cheap, clonable instance rooted at one directory.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use crate::cow::CloneMemo;
use crate::edition::{inspect_root, RootState, EDITION_AREA};
use crate::fault::{DepotError, DepotResult};
use crate::fsguard::{anchor_walk, dock_leaf, lexical_normalise, verify_on_read_requested};
use crate::hexkey::HexKey;
use crate::relay::{upstream_from_env, Upstream};
use crate::whereabouts::handed_root;

pub(crate) const AREA_BARE: &str = "bare";
pub(crate) const AREA_SQUEEZED: &str = "squeezed";
pub(crate) const AREA_LEDGER: &str = "ledger";
pub(crate) const AREA_DOCK: &str = "dock";
pub(crate) const AREA_SICKBAY: &str = "sickbay";
pub(crate) const AREA_LATCHES: &str = "latches";
pub(crate) const AREA_CASTS: &str = "casts";
pub(crate) const AREA_CAST_COMPANIONS: &str = "cast-companions";
pub(crate) const AREA_YIELDS: &str = "yields";
pub(crate) const AREA_FUSION: &str = "fusion";
pub(crate) const AREA_MONO: &str = "mono";
pub(crate) const AREA_WZ: &str = "wz";
pub(crate) const AREA_VETO: &str = "veto";
pub(crate) const AREA_WHOLELIBS: &str = "wholelibs";
pub(crate) const AREA_NATIVES: &str = "natives";
/// The optional static-host listing leaf inside a ledger `<pk>/` directory (D3.13).
pub(crate) const ROSTER_LEAF: &str = "roster";

/// `<base>/<area>/<sss>/<hex>`.
pub(crate) fn sharded_path(base: &Path, area: &str, key: &HexKey) -> PathBuf {
    base.join(area).join(key.shard()).join(key.as_str())
}

/// `<base>/ledger/<sss>/<pk>`.
pub(crate) fn ledger_key_dir(base: &Path, primary: &HexKey) -> PathBuf {
    sharded_path(base, AREA_LEDGER, primary)
}

/// `<base>/ledger/<sss>/<pk>/<vk>`.
pub(crate) fn ledger_file(base: &Path, primary: &HexKey, variant: &HexKey) -> PathBuf {
    ledger_key_dir(base, primary).join(variant.as_str())
}

/// Two-hex-char per-process shard under `dock/` (`00`..`ff`) to avoid
/// single-directory APFS vnode write-lock contention across concurrent jobs.
pub(crate) fn dock_shard() -> &'static str {
    const HEX: [u8; 16] = *b"0123456789abcdef";
    static SHARD: OnceLock<[u8; 2]> = OnceLock::new();
    let bytes = SHARD.get_or_init(|| {
        let byte = (std::process::id().wrapping_mul(0x9e37_79b1) >> 24) as u8;
        [HEX[(byte >> 4) as usize], HEX[(byte & 0x0f) as usize]]
    });
    std::str::from_utf8(bytes).expect("ascii hex")
}

/// The exact plugin relation (D3.8): object path from the __WHIZZLER_LTO_CACHE value and a hash.
pub fn plugin_object_path(fusion_dir: &Path, key: &HexKey) -> PathBuf {
    let parent = fusion_dir.parent().unwrap_or_else(|| Path::new(""));
    parent.join(AREA_BARE).join(key.shard()).join(key.as_str())
}

/// Main instance handle. Cheap to create and clone; touches no disk until used.
#[derive(Clone)]
pub struct Depot {
    pub(crate) inner: Arc<DepotInner>,
}

pub(crate) struct DepotInner {
    pub(crate) root: PathBuf,
    pub(crate) nested: bool,
    pub(crate) opts: DepotOptions,
    pub(crate) real_root: OnceLock<PathBuf>,
    pub(crate) claimed: OnceLock<()>,
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) depot_dev: OnceLock<u64>,
    pub(crate) clone_memo: CloneMemo,
    pub(crate) exdev_noted: AtomicBool,
    pub(crate) upstream: OnceLock<Option<Upstream>>,
}

/// Per-instance switches.
#[derive(Clone, Debug)]
pub struct DepotOptions {
    pub verify_reads: Option<bool>, // None = follow WHIZZLER_STORE_VERIFY
    pub session_note: bool,         // write the `exdev` session record (default true)
    pub upstream: bool,             // consult WHIZZLER_UPSTREAM_STORE (default true; natives: false)
}

impl Default for DepotOptions {
    fn default() -> Self {
        DepotOptions { verify_reads: None, session_note: true, upstream: true }
    }
}

impl std::fmt::Debug for Depot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Depot").field("root", &self.inner.root).field("natives", &self.inner.nested).finish()
    }
}

impl Depot {
    fn build(root: PathBuf, nested: bool, opts: DepotOptions) -> Depot {
        Depot {
            inner: Arc::new(DepotInner {
                root,
                nested,
                opts,
                real_root: OnceLock::new(),
                claimed: OnceLock::new(),
                depot_dev: OnceLock::new(),
                clone_memo: CloneMemo::default(),
                exdev_noted: AtomicBool::new(false),
                upstream: OnceLock::new(),
            }),
        }
    }

    /// Main instance at a root. Cheap; touches no disk.
    pub fn at(root: impl Into<PathBuf>) -> Depot {
        Depot::build(root.into(), false, DepotOptions::default())
    }

    pub fn with_options(self, opts: DepotOptions) -> Depot {
        Depot::build(self.inner.root.clone(), self.inner.nested, opts)
    }

    /// The nested C/C++ object cache instance of this depot (`ed1/natives`), session note off, no upstream.
    pub fn natives(&self) -> Depot {
        let opts = DepotOptions { verify_reads: self.inner.opts.verify_reads, session_note: false, upstream: false };
        Depot::build(self.inner.root.clone(), true, opts)
    }

    /// The natives instance of the main root given explicitly (value of `__WHIZZLER_CC_OBJDIR`).
    /// Same as `Depot::at(main_root).natives()`; no lookup, no claim.
    pub fn natives_at(main_root: impl Into<PathBuf>) -> Depot {
        Depot::at(main_root).natives()
    }

    /// `handed_root().map(Depot::at)`, kept only when `state()` is `Ready`; None = run uncached.
    pub fn from_handoff() -> Option<Depot> {
        handed_root().map(Depot::at).filter(|depot| depot.state() == RootState::Ready)
    }

    pub fn root(&self) -> &Path {
        &self.inner.root
    }

    /// `<real root>/ed1` or `<real root>/ed1/natives`.
    pub fn base(&self) -> PathBuf {
        self.real_root().join(self.rel_base())
    }

    /// State of the owning root.
    pub fn state(&self) -> RootState {
        inspect_root(&self.inner.root)
    }

    /// Value for __WHIZZLER_LTO_CACHE (absolute, real root).
    pub fn fusion_dir(&self) -> PathBuf {
        self.real_root().join(EDITION_AREA).join(AREA_FUSION)
    }

    /// Generic-instance cache (never written or audited; trim may evict, D3.14).
    pub fn mono_dir(&self) -> PathBuf {
        self.real_root().join(EDITION_AREA).join(AREA_MONO)
    }

    /// Binary: LLVM-only markers.
    pub fn veto_dir(&self) -> PathBuf {
        self.real_root().join(EDITION_AREA).join(AREA_WZ).join(AREA_VETO)
    }

    /// Binary: eager notes.
    pub fn wholelib_dir(&self) -> PathBuf {
        self.real_root().join(EDITION_AREA).join(AREA_WZ).join(AREA_WHOLELIBS)
    }

    // ----- crate-internal plumbing ------------------------------------------------

    /// The root canonicalised once (§12.25). Before the root exists, the lexically
    /// absolutised root is returned and canonicalisation is retried next time.
    pub(crate) fn real_root(&self) -> PathBuf {
        if let Some(real) = self.inner.real_root.get() {
            return real.clone();
        }
        match std::fs::canonicalize(&self.inner.root) {
            Ok(real) => self.inner.real_root.get_or_init(|| real).clone(),
            Err(_) => {
                let root = &self.inner.root;
                if root.is_absolute() {
                    lexical_normalise(root)
                } else {
                    let cwd = std::env::current_dir().unwrap_or_default();
                    lexical_normalise(&cwd.join(root))
                }
            }
        }
    }

    /// `ed1` or `ed1/natives`, relative to the real root.
    pub(crate) fn rel_base(&self) -> PathBuf {
        if self.inner.nested { Path::new(EDITION_AREA).join(AREA_NATIVES) } else { PathBuf::from(EDITION_AREA) }
    }

    pub(crate) fn is_natives(&self) -> bool {
        self.inner.nested
    }

    pub(crate) fn options(&self) -> &DepotOptions {
        &self.inner.opts
    }

    /// Effective read verification for this instance.
    pub(crate) fn verify_reads(&self) -> bool {
        self.inner.opts.verify_reads.unwrap_or_else(verify_on_read_requested)
    }

    /// Writes are allowed only into a root with a valid edition marker (§12.27).
    pub(crate) fn ensure_claimed(&self) -> DepotResult<()> {
        if self.inner.claimed.get().is_some() {
            return Ok(());
        }
        match inspect_root(&self.inner.root) {
            RootState::Ready => {
                let _ = self.inner.claimed.set(());
                Ok(())
            }
            RootState::Foreign { why } => Err(DepotError::NotADepot { root: self.inner.root.clone(), why }),
            RootState::Missing | RootState::Empty => Err(DepotError::NotADepot {
                root: self.inner.root.clone(),
                why: "it has no edition marker yet".to_string(),
            }),
        }
    }

    /// Makes (0700) and validates `<base>/<rel…>`, never following a symlink.
    pub(crate) fn ready_dir(&self, rel: &[&str]) -> DepotResult<PathBuf> {
        self.ensure_claimed()?;
        let mut sub = self.rel_base();
        sub.extend(rel);
        anchor_walk(&self.real_root(), &sub, true)?;
        Ok(self.real_root().join(sub))
    }

    /// Validates `<base>/<rel…>` without creating anything. `Ok(None)` when missing.
    pub(crate) fn seek_dir(&self, rel: &[&str]) -> DepotResult<Option<PathBuf>> {
        let mut sub = self.rel_base();
        sub.extend(rel);
        let real = self.real_root();
        Ok(anchor_walk(&real, &sub, false)?.then(|| real.join(sub)))
    }

    /// A fresh staging path in a per-process sharded `dock/<xx>/` directory (created as needed).
    pub(crate) fn dock_path(&self, kind: &str) -> DepotResult<PathBuf> {
        Ok(self.ready_dir(&[AREA_DOCK, dock_shard()])?.join(dock_leaf(kind)))
    }

    /// A fresh staging path directly in `dock/` (used by detached cast recorder jobs
    /// whose path is vetted by `vet_job` against `ed1/dock/<job>`).
    pub(crate) fn dock_flat_path(&self, kind: &str) -> DepotResult<PathBuf> {
        Ok(self.ready_dir(&[AREA_DOCK])?.join(dock_leaf(kind)))
    }

    /// The upstream of this instance, resolved once from the environment.
    pub(crate) fn upstream(&self) -> Option<&Upstream> {
        if !self.inner.opts.upstream {
            return None;
        }
        self.inner.upstream.get_or_init(|| upstream_from_env(&self.real_root())).as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    fn key(c: char) -> HexKey {
        HexKey::parse(&c.to_string().repeat(64)).unwrap()
    }

    #[test]
    fn layout_paths_are_pure_functions_of_root_and_name() {
        let base = Path::new("/r/ed1");
        let k = HexKey::parse(&format!("abc{}", "0".repeat(61))).unwrap();
        assert_eq!(sharded_path(base, AREA_BARE, &k), PathBuf::from(format!("/r/ed1/bare/abc/{k}")));
        assert_eq!(
            ledger_file(base, &k, &key('1')),
            PathBuf::from(format!("/r/ed1/ledger/abc/{k}/{}", key('1')))
        );
    }

    #[test]
    fn layout_plugin_object_path_is_sibling_bare_area() {
        let root = scratch_dir("layout-plugin");
        let depot = Depot::at(&root);
        let k = key('e');
        let expected = root.join("ed1").join("bare").join("eee").join(k.as_str());
        assert_eq!(plugin_object_path(&depot.fusion_dir(), &k), expected);
        assert_eq!(depot.bare_path(&k), expected);
        assert_eq!(depot.fusion_dir(), root.join("ed1/fusion"));
        assert_eq!(depot.mono_dir(), root.join("ed1/mono"));
        assert_eq!(depot.veto_dir(), root.join("ed1/wz/veto"));
        assert_eq!(depot.wholelib_dir(), root.join("ed1/wz/wholelibs"));
        assert_eq!(depot.natives().base(), root.join("ed1/natives"));
        assert_eq!(Depot::natives_at(&root).base(), root.join("ed1/natives"));
    }

    #[test]
    fn layout_handle_touches_no_disk_until_used() {
        let root = scratch_dir("layout-lazy").join("never");
        let depot = Depot::at(&root);
        let _ = depot.base();
        let _ = depot.natives().fusion_dir();
        assert!(!root.exists());
        assert!(matches!(depot.ready_dir(&[AREA_DOCK]), Err(DepotError::NotADepot { .. })));
        assert!(!root.exists());
    }

    #[test]
    fn layout_dock_path_shards_by_two_hex_chars_and_flat_stays_in_dock() {
        let (_root, depot) = crate::testkit::scratch_depot("layout-dock-shard");
        let shard = dock_shard();
        assert_eq!(shard.len(), 2);
        assert!(shard.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "bad shard: {shard}");
        let sharded = depot.dock_path("ingest").unwrap();
        assert_eq!(sharded.parent(), Some(depot.base().join(AREA_DOCK).join(shard).as_path()));
        let flat = depot.dock_flat_path("castjob").unwrap();
        assert_eq!(flat.parent(), Some(depot.base().join(AREA_DOCK).as_path()));
    }
}
