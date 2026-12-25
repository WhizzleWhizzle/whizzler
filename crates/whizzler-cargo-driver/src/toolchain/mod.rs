//! Toolchain resolution and plugin choice (part B; §2.6, §3.4, §4.2).
//!
//! `pick` chooses the toolchain, `banner` reads (and remembers) its `rustc -vV`,
//! `engine` finds, judges and fingerprints the plugin, `view` is what `checkup` shows.

mod banner;
mod engine;
mod pick;
mod view;

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::seams::{Ctx, ToolchainView};
use crate::voice::lines::Said;

/// The toolchain a build runs with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolchainPick {
    /// Value for `RUSTUP_TOOLCHAIN`; `None` when pinned paths or a plain `rustc` on PATH are used.
    pub name: Option<String>,
    /// Where the choice came from: `+<name>`, `RUSTUP_TOOLCHAIN`, `rust-toolchain file`,
    /// `plugin marker`, `default`, `WHIZZLER_PIN_RUSTC`.
    pub source: String,
    pub toolchain_file: Option<PathBuf>,
    pub cargo: PathBuf,
    pub rustc: PathBuf,
    pub rustdoc: PathBuf,
    pub sysroot: PathBuf,
    /// Verbatim `rustc -vV`.
    pub compiler_banner: String,
    pub release: String,
    /// `commit-hash:`; `None` when absent or `unknown`.
    pub commit: Option<String>,
    pub host: String,
    /// The release is a nightly or dev build (nightly-only flags allowed without bootstrap).
    pub nightly: bool,
}

impl ToolchainPick {
    /// `<sysroot>/bin`.
    pub fn tools_dir(&self) -> PathBuf {
        self.sysroot.join("bin")
    }

    /// `<sysroot>/lib`.
    pub fn lib_dir(&self) -> PathBuf {
        self.sysroot.join("lib")
    }

    /// The rustc identity: SHA-256 hex over the `-vV` banner and the rustc path.
    pub fn tc_print(&self) -> String {
        let mut sha = wz_runtime::conductor::sha256::Sha256::new();
        sha.field(b"whizzler-rustc-identity/k1");
        sha.field(self.compiler_banner.as_bytes());
        sha.field(self.rustc.as_os_str().as_encoded_bytes());
        sha.hex()
    }

    /// The toolchain name, or the release when unnamed.
    pub fn display_name(&self) -> String {
        self.name.clone().unwrap_or_else(|| self.release.clone())
    }
}

pub(crate) const V2_PREFIX: &str = "whizzler-v2:";

/// Whether the plugin can be used for this build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineVerdict {
    /// `engine_id` is `whizzler-v2:<digest>`, `blake3_hex` is the 64-char lowercase hex
    /// BLAKE3 digest of the plugin file already read/computed with the memo; `untrusted`
    /// carries the trust failure when `WHIZZLER_PLUGIN_ALLOW_UNTRUSTED` let it through
    /// (the caller warns).
    Ready { plugin: PathBuf, engine_id: String, blake3_hex: String, untrusted: Option<String> },
    /// The whole-build LLVM note: reason and optional hint (texts from `voice::lines`).
    Unavailable { reason: String, hint: Option<String> },
}

/// Plugin discovery (§3.4 order) with the process knobs: the plugin found, and every place searched.
pub fn seek_engine(ctx: &Ctx, v2: bool) -> (Option<PathBuf>, Vec<PathBuf>) {
    engine::seek(ctx, v2)
}

/// Resolves the toolchain (§2.6, §4.2). `plugin` is the discovered plugin, whose
/// marker decides floating selectors and the unnamed default.
pub fn pick_toolchain(ctx: &Ctx, env: &ConductorEnv, plugin: Option<&Path>) -> Result<ToolchainPick, Said> {
    pick::resolve(ctx, env, plugin, pick::Remember::Yes)
}

/// Decides whether the plugin may be used with this toolchain (§3.4, §4.1, §4.4).
pub fn judge_engine(ctx: &Ctx, v2: bool, env: &ConductorEnv, pick: &ToolchainPick, found: Option<&Path>, searched: &[PathBuf]) -> EngineVerdict {
    engine::judge(ctx, v2, env, pick, found, searched)
}

/// `whizzler-v2:<digest>` through the digest memo under `<home>/cache/`.
pub fn engine_id_of(plugin: &Path, home: &Path) -> Option<String> {
    engine::recall(plugin, home, pick::Remember::Yes).map(|known| known.engine_id())
}

/// What `checkup` reports about the active toolchain.
pub fn checkup_view(ctx: &Ctx) -> Option<ToolchainView> {
    view::survey(ctx)
}
