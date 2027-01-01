//! The plugin: discovery, the use-or-not judgement, and its backend ID through the
//! digest memo `$WHIZZLER_HOME/cache/engine-memo/<key>.memo` (§3.4, D5).

use std::cell::OnceCell;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use wz_runtime::conductor::sha256::Sha256;

use super::banner::FileMark;
use super::pick::Remember;
use super::{EngineVerdict, ToolchainPick};
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::Ctx;
use crate::toolfacts::plugin_file::{
    DriverTagScanner, VersionMarker, adapter_manifest_beside, core_lib_for_plugin,
    core_manifest_path, elf_driver_tag_from_open_file, read_adapter_manifest, read_core_manifest,
    read_vv_marker, scan_for_driver_tag, search_paths, seek_plugin_for_sysroot,
    sysroot_driver_tags,
};
use crate::toolfacts::{host_loads_plugin, host_triple, trust_verdict, Trust};
use crate::voice::lines;

const CACHE_AREA: &str = "cache";
const MEMO_AREA: &str = "engine-memo";
const MEMO_SUFFIX: &str = "memo";
const MEMO_HEAD: &str = "wz-engine-memo 4";
const MEMO_KEY_HEX_LEN: usize = 32;
const BOOTSTRAP_REFUSED: &str = "-1";
const READ_CHUNK_BYTES: usize = 64 * 1024;
const TORN_READ_TRIES: usize = 2;

#[cfg(target_arch = "x86_64")]
const DIGEST_ALGO: &str = "blake3";
#[cfg(not(target_arch = "x86_64"))]
const DIGEST_ALGO: &str = "sha256";

pub(super) fn seek(ctx: &Ctx, v2: bool) -> (Option<PathBuf>, Vec<PathBuf>) {
    let explicit = if v2 {
        ctx.knobs.v2_plugin.as_ref()
    } else {
        ctx.knobs.plugin.as_ref().or(ctx.knobs.v2_plugin.as_ref())
    };
    let absolute = explicit.map(|p| ctx.cwd.join(p));
    let search = search_paths(absolute.as_deref(), &ctx.self_exe, &ctx.home, v2);
    (search.found.map(|(path, _)| path), search.searched)
}

/// Cached `rustc_driver-*` tags for one toolchain sysroot, keyed by the stat marks
/// of `<sysroot>/lib` and `<sysroot>/bin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SysrootMemo {
    pub sysroot_esc: String,
    pub lib_mark: Option<FileMark>,
    pub bin_mark: Option<FileMark>,
    pub tags: Vec<String>,
}

impl SysrootMemo {
    fn matches(&self, sysroot: &Path, lib_mark: Option<FileMark>, bin_mark: Option<FileMark>) -> bool {
        self.sysroot_esc == memo_escape(sysroot) && self.lib_mark == lib_mark && self.bin_mark == bin_mark
    }
}

/// Loaded or freshly computed state for one plugin's memo entry.
struct MemoState {
    canonical: PathBuf,
    slot: PathBuf,
    mark: FileMark,
    core_esc: String,
    core_mark: Option<FileMark>,
    settled: bool,
    recall: Recall,
    sysroot: Option<SysrootMemo>,
}

/// What the memo knows about one plugin file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Recall {
    /// `blake3-<hex>` on x86-64 hosts, SHA-256 hex elsewhere.
    pub digest: String,
    /// 64-character lowercase hex BLAKE3 digest of the plugin file.
    pub blake3: String,
    /// The `rustc_driver-<hash>` the plugin links against.
    pub driver: Option<String>,
    /// 64-character lowercase hex BLAKE3 digest of the paired `libwhizzler_core`, if present.
    pub core_blake3: Option<String>,
}

impl Recall {
    pub fn engine_id(&self) -> String {
        match self.core_blake3.as_deref() {
            Some(core) => format!("{}{}+core:{core}", super::V2_PREFIX, self.digest),
            None => format!("{}{}", super::V2_PREFIX, self.digest),
        }
    }
}

/// Fails closed when an adapter's recorded `core_abi_version` mismatches the installed
/// `<home>/backend/core.manifest.json`, when `adapter.manifest.json` exists but is corrupt,
/// or when `adapter.manifest.json` declares a shared core ABI while `core.manifest.json` is absent.
pub(crate) fn check_core_abi(plugin: &Path, home: &Path) -> Result<(), String> {
    let adapter_path = adapter_manifest_beside(plugin);
    let adapter = match read_adapter_manifest(plugin) {
        Some(am) => am,
        None if adapter_path.exists() => {
            return Err(format!(
                "adapter manifest `{}` is unreadable or malformed",
                adapter_path.display()
            ));
        }
        None => return Ok(()),
    };
    let manifest_path = core_manifest_path(home);
    match read_core_manifest(home) {
        Some(core) => {
            if adapter.core_abi_version != core.core_abi_version {
                Err(format!(
                    "adapter core ABI v{} mismatches installed libwhizzler_core ABI v{}",
                    adapter.core_abi_version, core.core_abi_version
                ))
            } else {
                Ok(())
            }
        }
        None if manifest_path.exists() => Err(format!(
            "installed core manifest `{}` is unreadable",
            manifest_path.display()
        )),
        None => Err(format!(
            "missing `{}` required by adapter core ABI v{}",
            manifest_path.display(),
            adapter.core_abi_version
        )),
    }
}

/// The facts the judgement reads, behind a seam so the rule order can be tested.
pub(super) trait EngineFacts {
    fn trust(&self, plugin: &Path) -> Trust;
    fn core_abi_check(&self, _plugin: &Path) -> Result<(), String> {
        Ok(())
    }
    fn linked_driver(&self, plugin: &Path) -> Option<String>;
    fn sysroot_drivers(&self, sysroot: &Path) -> Vec<String>;
    fn marker(&self, plugin: &Path) -> Option<VersionMarker>;
    /// Returns `(engine_id, blake3_hex)` for the plugin.
    fn engine_identity(&self, plugin: &Path) -> Option<(String, String)>;
    /// The installed toolchain that provides a `rustc_driver-<hash>` tag (for the mismatch hint).
    fn name_of_driver(&self, _tag: &str) -> Option<String> {
        None
    }
}

struct DiskFacts<'a> {
    home: &'a Path,
    plugin: Option<&'a Path>,
    memo: OnceCell<Option<MemoState>>,
}

impl DiskFacts<'_> {
    fn memo_state(&self, plugin: &Path) -> Option<&MemoState> {
        self.memo.get_or_init(|| load_or_compute_memo(plugin, self.home, Remember::Yes, SystemTime::now())).as_ref()
    }

    fn known(&self, plugin: &Path) -> Option<&Recall> {
        self.memo_state(plugin).map(|m| &m.recall)
    }
}

impl EngineFacts for DiskFacts<'_> {
    fn trust(&self, plugin: &Path) -> Trust {
        trust_verdict(plugin)
    }
    fn core_abi_check(&self, plugin: &Path) -> Result<(), String> {
        check_core_abi(plugin, self.home)
    }
    fn linked_driver(&self, plugin: &Path) -> Option<String> {
        self.known(plugin).and_then(|r| r.driver.clone())
    }
    fn sysroot_drivers(&self, sysroot: &Path) -> Vec<String> {
        match self.plugin.and_then(|p| self.memo_state(p)) {
            Some(memo) => sysroot_tags_for(sysroot, memo, Remember::Yes, SystemTime::now()),
            None => sysroot_driver_tags(sysroot),
        }
    }
    fn marker(&self, plugin: &Path) -> Option<VersionMarker> {
        read_vv_marker(plugin)
    }
    fn engine_identity(&self, plugin: &Path) -> Option<(String, String)> {
        self.known(plugin).map(|r| (r.engine_id(), r.blake3.clone()))
    }
    fn name_of_driver(&self, tag: &str) -> Option<String> {
        crate::toolfacts::rustup::toolchain_for_driver(tag, std::time::Duration::from_secs(10))
    }
}

/// The process-level inputs of the judgement.
pub(super) struct Stance<'a> {
    /// The triple of the rustc that would load the plugin.
    pub host: &'a str,
    pub bootstrap_refused: bool,
    pub allow_untrusted: bool,
}

pub(super) fn judge(ctx: &Ctx, v2: bool, env: &ConductorEnv, pick: &ToolchainPick, found: Option<&Path>, searched: &[PathBuf]) -> EngineVerdict {
    let host = if pick.host.is_empty() { host_triple() } else { pick.host.as_str() };
    let stance = Stance {
        host,
        bootstrap_refused: env.text(names::RUSTC_BOOTSTRAP).map(str::trim) == Some(BOOTSTRAP_REFUSED),
        allow_untrusted: ctx.knobs.plugin_allow_untrusted,
    };
    let explicit = if v2 {
        ctx.knobs.v2_plugin.as_ref()
    } else {
        ctx.knobs.plugin.as_ref().or(ctx.knobs.v2_plugin.as_ref())
    };
    let mut resolved_buf: Option<PathBuf> = None;
    let mut resolved_searched: Vec<PathBuf> = Vec::new();
    let mut preloaded_memo: Option<MemoState> = None;
    if explicit.is_none() && host_loads_plugin(stance.host) && !stance.bootstrap_refused {
        // Fast path: when the highest-priority discovered plugin already has a valid
        // engine-memo matching this sysroot's cached driver tags and core ABI, skip the
        // uncached `sysroot_driver_tags` dir walk and `seek_plugin_for_sysroot` scan.
        let mut fast_matched = false;
        if let Some(candidate) = found
            && let Some(memo) = load_or_compute_memo_for_sysroot(candidate, &ctx.home, Some(&pick.sysroot), Remember::Yes, SystemTime::now())
        {
            let sysroot_drivers = sysroot_tags_for(&pick.sysroot, &memo, Remember::Yes, SystemTime::now());
            let driver_ok = memo
                .recall
                .driver
                .as_deref()
                .is_some_and(|d| sysroot_drivers.iter().any(|tag| tag == d));
            if driver_ok && check_core_abi(candidate, &ctx.home).is_ok() {
                preloaded_memo = Some(memo);
                fast_matched = true;
            }
        }
        if !fast_matched {
            let sysroot_drivers = sysroot_driver_tags(&pick.sysroot);
            let multi = seek_plugin_for_sysroot(None, &ctx.self_exe, &ctx.home, &sysroot_drivers, Some(pick));
            resolved_searched = multi.searched;
            if let Some((matched, _)) = multi.found {
                if check_core_abi(&matched, &ctx.home).is_ok() {
                    resolved_buf = Some(matched);
                } else if let Some(fetched) = super::adapter_fetch::maybe_fetch_adapter_for_pick(ctx, env, pick, &sysroot_drivers) {
                    resolved_buf = Some(fetched);
                } else {
                    resolved_buf = Some(matched);
                }
            } else if let Some(fetched) = super::adapter_fetch::maybe_fetch_adapter_for_pick(ctx, env, pick, &sysroot_drivers) {
                resolved_buf = Some(fetched);
            }
        }
    }
    let effective_found = resolved_buf.as_deref().or(found);
    let effective_searched = if resolved_searched.is_empty() { searched } else { &resolved_searched };
    let memo_cell = OnceCell::new();
    if let Some(memo) = preloaded_memo {
        let _ = memo_cell.set(Some(memo));
    }
    let facts = DiskFacts { home: &ctx.home, plugin: effective_found, memo: memo_cell };
    rule_engine(&facts, &stance, pick, effective_found, effective_searched)
}

/// Host, `RUSTC_BOOTSTRAP=-1`, presence, trust, core ABI, toolchain match, then the backend ID.
pub(super) fn rule_engine(
    facts: &dyn EngineFacts,
    stance: &Stance<'_>,
    pick: &ToolchainPick,
    found: Option<&Path>,
    searched: &[PathBuf],
) -> EngineVerdict {
    let refuse = |reason: String, hint: Option<String>| EngineVerdict::Unavailable { reason, hint };
    if !host_loads_plugin(stance.host) {
        return refuse(lines::reason_host_cannot(stance.host), None);
    }
    if stance.bootstrap_refused {
        return refuse(lines::REASON_BOOTSTRAP_OFF.to_string(), None);
    }
    let Some(plugin) = found else {
        return refuse(lines::reason_no_plugin(searched), None);
    };
    let untrusted = match facts.trust(plugin) {
        Trust::Trusted => None,
        Trust::Untrusted(why) if stance.allow_untrusted => Some(why),
        Trust::Untrusted(why) => return refuse(lines::reason_untrusted(plugin, &why), Some(lines::HINT_UNTRUSTED.to_string())),
    };
    if let Err(why) = facts.core_abi_check(plugin) {
        return refuse(why, Some("run `whizzler kit upgrade` or redeploy matching core and adapter".to_string()));
    }
    let linked_driver = facts.linked_driver(plugin);
    let sysroot_drivers = facts.sysroot_drivers(&pick.sysroot);
    // Only read the `.rustc-version` marker when driver-tag matching cannot decide
    // (missing driver/sysroot tags or mismatch needing the marker's toolchain name).
    let need_marker = match linked_driver.as_deref() {
        Some(driver) if !sysroot_drivers.is_empty() => !sysroot_drivers.iter().any(|tag| tag == driver),
        _ => true,
    };
    let marker = need_marker.then(|| facts.marker(plugin)).flatten();
    if let Err(plugin_tc) = driver_fit(linked_driver.as_deref(), &sysroot_drivers, marker.as_ref(), pick) {
        let plugin_tc = if plugin_tc.starts_with("rustc_driver-") { facts.name_of_driver(&plugin_tc).unwrap_or(plugin_tc) } else { plugin_tc };
        return refuse(lines::reason_mismatch(&plugin_tc, &pick.display_name()), Some(lines::hint_mismatch(&plugin_tc)));
    }
    match facts.engine_identity(plugin) {
        Some((engine_id, blake3_hex)) => {
            EngineVerdict::Ready { plugin: plugin.to_path_buf(), engine_id, blake3_hex, untrusted }
        }
        None => refuse(lines::reason_no_plugin(&[plugin.to_path_buf()]), None),
    }
}

/// Whether the plugin was built for this toolchain: by `rustc_driver` hash when both
/// sides are known, else by the marker's commit (or release). `Err` carries what the
/// plugin was built for (the marker's toolchain, else its driver hash).
pub(super) fn driver_fit(
    linked_driver: Option<&str>,
    sysroot_drivers: &[String],
    marker: Option<&VersionMarker>,
    pick: &ToolchainPick,
) -> Result<(), String> {
    let built_for = || {
        marker
            .map(|m| m.toolchain.clone())
            .or_else(|| linked_driver.map(str::to_string))
            .unwrap_or_else(|| "another toolchain".to_string())
    };
    if let Some(driver) = linked_driver
        && !sysroot_drivers.is_empty()
    {
        return if sysroot_drivers.iter().any(|tag| tag == driver) { Ok(()) } else { Err(built_for()) };
    }
    let Some(marker) = marker else {
        return Ok(());
    };
    let agrees = match (&marker.commit_hash, &pick.commit) {
        (Some(theirs), Some(ours)) => theirs == ours,
        _ => marker.release.as_deref().is_none_or(|release| release == pick.release),
    };
    if agrees { Ok(()) } else { Err(built_for()) }
}

/// The memo entry for `plugin`, reusing a stored one only when the stat identity is
/// unchanged, otherwise hashing the file (and remembering it when settled).
pub(super) fn recall(plugin: &Path, home: &Path, remember: Remember) -> Option<Recall> {
    recall_against(plugin, home, remember, SystemTime::now())
}

/// `recall` with the instant the file must have settled before.
fn recall_against(plugin: &Path, home: &Path, remember: Remember, reference: SystemTime) -> Option<Recall> {
    load_or_compute_memo(plugin, home, remember, reference).map(|m| m.recall)
}

fn core_file_state(plugin: &Path, home: &Path) -> (Option<PathBuf>, String, Option<FileMark>) {
    let Some(core_path) = core_lib_for_plugin(plugin, home) else {
        return (None, "-".to_string(), None);
    };
    let canonical = std::fs::canonicalize(&core_path).unwrap_or(core_path);
    let mark = std::fs::metadata(&canonical).ok().map(|m| FileMark::of_path(&canonical, &m));
    let esc = memo_escape(&canonical);
    (Some(canonical), esc, mark)
}

fn load_or_compute_memo(plugin: &Path, home: &Path, remember: Remember, reference: SystemTime) -> Option<MemoState> {
    load_or_compute_memo_for_sysroot(plugin, home, None, remember, reference)
}

fn load_or_compute_memo_for_sysroot(
    plugin: &Path,
    home: &Path,
    sysroot_hint: Option<&Path>,
    remember: Remember,
    reference: SystemTime,
) -> Option<MemoState> {
    let canonical = std::fs::canonicalize(plugin).ok()?;
    let slot = memo_slot(home, &canonical);
    let mark = FileMark::of_path(&canonical, &std::fs::metadata(&canonical).ok()?);
    let (core_path, core_esc, core_mark) = core_file_state(&canonical, home);
    if let Some((known, sysroot)) = std::fs::read_to_string(&slot)
        .ok()
        .and_then(|text| memo_lookup_full_with_core(&text, &canonical, &mark, &core_esc, core_mark))
    {
        return Some(MemoState { canonical, slot, mark, core_esc, core_mark, settled: true, recall: known, sysroot });
    }
    let (known, mark, final_core_mark, settled) = fresh_recall(&canonical, core_path.as_deref(), reference)?;
    let sysroot_memo = sysroot_hint.and_then(|sr| compute_sysroot_memo(sr, reference));
    if remember == Remember::Yes && settled {
        let _ = whizzler_depot::swap_in_owner_note(
            &slot,
            memo_text_with_core(&canonical, &mark, &core_esc, final_core_mark, &known, sysroot_memo.as_ref()).as_bytes(),
        );
    }
    Some(MemoState {
        canonical,
        slot,
        mark,
        core_esc,
        core_mark: final_core_mark,
        settled,
        recall: known,
        sysroot: sysroot_memo,
    })
}

fn compute_sysroot_memo(sysroot: &Path, reference: SystemTime) -> Option<SysrootMemo> {
    let lib_before = sysroot_dir_mark(&sysroot.join("lib"));
    let bin_before = sysroot_dir_mark(&sysroot.join("bin"));
    let lib_mark_before = lib_before.as_ref().map(|(f, _)| *f);
    let bin_mark_before = bin_before.as_ref().map(|(f, _)| *f);
    let tags = sysroot_driver_tags(sysroot);
    let lib_after = sysroot_dir_mark(&sysroot.join("lib"));
    let bin_after = sysroot_dir_mark(&sysroot.join("bin"));
    let same_marks = lib_after.as_ref().map(|(f, _)| *f) == lib_mark_before
        && bin_after.as_ref().map(|(f, _)| *f) == bin_mark_before;
    let settled = same_marks
        && lib_after.as_ref().is_none_or(|(_, m)| whizzler_depot::has_quiesced(m, reference))
        && bin_after.as_ref().is_none_or(|(_, m)| whizzler_depot::has_quiesced(m, reference));
    settled.then(|| SysrootMemo {
        sysroot_esc: memo_escape(sysroot),
        lib_mark: lib_mark_before,
        bin_mark: bin_mark_before,
        tags,
    })
}

fn sysroot_dir_mark(path: &Path) -> Option<(FileMark, std::fs::Metadata)> {
    let meta = std::fs::metadata(path).ok()?;
    meta.is_dir().then(|| (FileMark::of_path(path, &meta), meta))
}

fn sysroot_tags_for(sysroot: &Path, memo: &MemoState, remember: Remember, reference: SystemTime) -> Vec<String> {
    let lib_before = sysroot_dir_mark(&sysroot.join("lib"));
    let bin_before = sysroot_dir_mark(&sysroot.join("bin"));
    let lib_mark_before = lib_before.as_ref().map(|(f, _)| *f);
    let bin_mark_before = bin_before.as_ref().map(|(f, _)| *f);
    if let Some(cached) = &memo.sysroot
        && cached.matches(sysroot, lib_mark_before, bin_mark_before)
    {
        return cached.tags.clone();
    }
    let tags = sysroot_driver_tags(sysroot);
    if remember == Remember::Yes && memo.settled {
        let lib_after = sysroot_dir_mark(&sysroot.join("lib"));
        let bin_after = sysroot_dir_mark(&sysroot.join("bin"));
        let same_marks = lib_after.as_ref().map(|(f, _)| *f) == lib_mark_before
            && bin_after.as_ref().map(|(f, _)| *f) == bin_mark_before;
        let settled = same_marks
            && lib_after.as_ref().is_none_or(|(_, m)| whizzler_depot::has_quiesced(m, reference))
            && bin_after.as_ref().is_none_or(|(_, m)| whizzler_depot::has_quiesced(m, reference));
        if settled {
            let sm = SysrootMemo {
                sysroot_esc: memo_escape(sysroot),
                lib_mark: lib_mark_before,
                bin_mark: bin_mark_before,
                tags: tags.clone(),
            };
            let _ = whizzler_depot::swap_in_owner_note(
                &memo.slot,
                memo_text_with_core(&memo.canonical, &memo.mark, &memo.core_esc, memo.core_mark, &memo.recall, Some(&sm)).as_bytes(),
            );
        }
    }
    tags
}

fn hash_core_blake3_settled(core: &Path, reference: SystemTime) -> Option<(String, FileMark, bool)> {
    for _ in 0..TORN_READ_TRIES {
        let before_meta = std::fs::metadata(core).ok()?;
        let before = FileMark::of_path(core, &before_meta);
        let mut file = std::fs::File::open(core).ok()?;
        let mut hasher = wz_runtime::hash::Blake3Hasher::new();
        let mut chunk = [0u8; READ_CHUNK_BYTES];
        loop {
            let n = file.read(&mut chunk).ok()?;
            if n == 0 {
                break;
            }
            hasher.update(&chunk[..n]);
        }
        let hex = hasher.finalize_hex();
        let after_meta = std::fs::metadata(core).ok()?;
        if FileMark::of_path(core, &after_meta) == before {
            let settled = whizzler_depot::has_quiesced(&after_meta, reference);
            return Some((hex, before, settled));
        }
    }
    None
}

/// Hashes the file (and optional paired `libwhizzler_core`) and extracts its linked
/// `rustc_driver-*` tag in a single streaming pass between two stats; a change in between
/// is retried once, then given up.
fn fresh_recall(
    canonical: &Path,
    core_path: Option<&Path>,
    reference: SystemTime,
) -> Option<(Recall, FileMark, Option<FileMark>, bool)> {
    let hash_plugin_settled = || -> Option<(String, String, Option<String>, FileMark, bool)> {
        for _ in 0..TORN_READ_TRIES {
            let before_meta = std::fs::metadata(canonical).ok()?;
            let before = FileMark::of_path(canonical, &before_meta);
            let (digest, blake3, driver) = file_digest_and_driver(canonical)?;
            let after_meta = std::fs::metadata(canonical).ok()?;
            if FileMark::of_path(canonical, &after_meta) == before {
                let settled = whizzler_depot::has_quiesced(&after_meta, reference);
                return Some((digest, blake3, driver, before, settled));
            }
        }
        None
    };

    match core_path {
        Some(core) => std::thread::scope(|scope| {
            let core_job = std::thread::Builder::new()
                .name("engine-core-hash".into())
                .spawn_scoped(scope, move || hash_core_blake3_settled(core, reference))
                .ok();
            let plugin_res = hash_plugin_settled();
            let core_res = match core_job {
                Some(job) => job.join().ok()?,
                None => hash_core_blake3_settled(core, reference),
            };
            let (digest, blake3, driver, before, plugin_settled) = plugin_res?;
            let (hex, cm, core_settled) = core_res?;
            Some((
                Recall { digest, blake3, driver, core_blake3: Some(hex) },
                before,
                Some(cm),
                plugin_settled && core_settled,
            ))
        }),
        None => {
            let (digest, blake3, driver, before, settled) = hash_plugin_settled()?;
            Some((Recall { digest, blake3, driver, core_blake3: None }, before, None, settled))
        }
    }
}

/// Computes the plugin file digest, BLAKE3 hex digest, and linked `rustc_driver-<hash>`
/// in one streaming pass. Non-ELF binaries (Mach-O, PE) scan chunks on the fly—hitting
/// Mach-O `LC_LOAD_DYLIB` in the opening header of chunk 0 and skipping scanning the
/// rest of the file. ELF binaries resolve `DT_NEEDED` directly from the already-open
/// file handle.
fn file_digest_and_driver(path: &Path) -> Option<(String, String, Option<String>)> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut chunk = [0u8; READ_CHUNK_BYTES];
    let mut scanner = DriverTagScanner::new();
    let mut header = [0u8; 4];
    let mut header_len = 0usize;
    let mut is_elf: Option<bool> = None;
    let mut b3 = wz_runtime::hash::Blake3Hasher::new();
    #[cfg(not(target_arch = "x86_64"))]
    let mut sha = Sha256::new();

    loop {
        let n = file.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        let bytes = &chunk[..n];
        b3.update(bytes);
        #[cfg(not(target_arch = "x86_64"))]
        sha.update(bytes);

        if is_elf.is_none() {
            let take = (4 - header_len).min(n);
            header[header_len..header_len + take].copy_from_slice(&bytes[..take]);
            header_len += take;
            if header_len == 4 {
                is_elf = Some(header == *b"\x7fELF");
            }
        }
        if is_elf != Some(true) {
            scanner.feed(bytes);
        }
    }

    let blake3 = b3.finalize_hex();
    #[cfg(target_arch = "x86_64")]
    let digest = format!("blake3-{blake3}");
    #[cfg(not(target_arch = "x86_64"))]
    let digest = sha.hex();

    let driver = if is_elf == Some(true) {
        match elf_driver_tag_from_open_file(&mut file) {
            Some(tag) => tag,
            None => {
                file.seek(SeekFrom::Start(0)).ok()?;
                scan_for_driver_tag(&mut file)
            }
        }
    } else {
        scanner.finish()
    };
    Some((digest, blake3, driver))
}

#[cfg(test)]
fn file_digest(path: &Path) -> Option<String> {
    file_digest_and_driver(path).map(|(digest, _, _)| digest)
}

/// `<home>/cache/engine-memo/<first 32 hex of sha256(canonical path)>.memo`.
pub(super) fn memo_slot(home: &Path, canonical: &Path) -> PathBuf {
    let mut sha = Sha256::new();
    sha.update(canonical.as_os_str().as_encoded_bytes());
    let hex = sha.hex();
    home.join(CACHE_AREA).join(MEMO_AREA).join(format!("{}.{MEMO_SUFFIX}", &hex[..MEMO_KEY_HEX_LEN]))
}

/// Path bytes with `%`, control bytes and non-ASCII bytes as `%XX`.
pub(super) fn memo_escape(path: &Path) -> String {
    let mut out = String::new();
    for &byte in path.as_os_str().as_encoded_bytes() {
        if byte == b'%' || !(0x20..0x7f).contains(&byte) {
            out.push_str(&format!("%{byte:02X}"));
        } else {
            out.push(byte as char);
        }
    }
    out
}

fn format_opt_mark(mark: Option<FileMark>) -> String {
    match mark {
        None => "-".to_string(),
        Some(m) => format!("{},{},{},{},{}", m.dev, m.ino, m.len, m.mod_ns, m.chg_ns),
    }
}

fn parse_opt_mark(raw: &str) -> Option<Option<FileMark>> {
    if raw == "-" {
        return Some(None);
    }
    let mut parts = raw.split(',');
    let dev = parts.next()?.parse::<u64>().ok()?;
    let ino = parts.next()?.parse::<u64>().ok()?;
    let len = parts.next()?.parse::<u64>().ok()?;
    let mod_ns = parts.next()?.parse::<i128>().ok()?;
    let chg_ns = parts.next()?.parse::<i128>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(Some(FileMark { dev, ino, len, mod_ns, chg_ns }))
}

fn valid_driver_tag(tag: &str) -> bool {
    tag.strip_prefix("rustc_driver-")
        .is_some_and(|hex| !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

#[cfg(test)]
pub(super) fn memo_text(canonical: &Path, mark: &FileMark, known: &Recall) -> String {
    memo_text_with_core(canonical, mark, "-", None, known, None)
}

#[cfg(test)]
pub(super) fn memo_text_full(canonical: &Path, mark: &FileMark, known: &Recall, sysroot: Option<&SysrootMemo>) -> String {
    memo_text_with_core(canonical, mark, "-", None, known, sysroot)
}

pub(super) fn memo_text_with_core(
    canonical: &Path,
    mark: &FileMark,
    core_esc: &str,
    core_mark: Option<FileMark>,
    known: &Recall,
    sysroot: Option<&SysrootMemo>,
) -> String {
    let mut out = format!(
        "{MEMO_HEAD}\nalgo {DIGEST_ALGO}\npath {}\ndev {}\nino {}\nlen {}\nmod_ns {}\nchg_ns {}\ndigest {}\nblake3 {}\ndriver {}\ncore_path {core_esc}\ncore_mark {}\ncore_blake3 {}\n",
        memo_escape(canonical),
        mark.dev,
        mark.ino,
        mark.len,
        mark.mod_ns,
        mark.chg_ns,
        known.digest,
        known.blake3,
        known.driver.as_deref().unwrap_or("-"),
        format_opt_mark(core_mark),
        known.core_blake3.as_deref().unwrap_or("-"),
    );
    if let Some(sm) = sysroot {
        let tags = if sm.tags.is_empty() { "-".to_string() } else { sm.tags.join(",") };
        out.push_str(&format!(
            "sysroot {}\nsysroot_lib {}\nsysroot_bin {}\nsysroot_tags {}\n",
            sm.sysroot_esc,
            format_opt_mark(sm.lib_mark),
            format_opt_mark(sm.bin_mark),
            tags,
        ));
    }
    out
}

/// The stored entry, only when its algorithm, path and every stat field match.
#[cfg(test)]
pub(super) fn memo_lookup(text: &str, canonical: &Path, mark: &FileMark) -> Option<Recall> {
    memo_lookup_full_with_core(text, canonical, mark, "-", None).map(|(recall, _)| recall)
}

/// Like [`memo_lookup`], also returning the optional cached sysroot driver tags when present and valid.
#[cfg(test)]
pub(super) fn memo_lookup_full(text: &str, canonical: &Path, mark: &FileMark) -> Option<(Recall, Option<SysrootMemo>)> {
    memo_lookup_full_with_core(text, canonical, mark, "-", None)
}

pub(super) fn memo_lookup_full_with_core(
    text: &str,
    canonical: &Path,
    mark: &FileMark,
    core_esc: &str,
    core_mark: Option<FileMark>,
) -> Option<(Recall, Option<SysrootMemo>)> {
    let mut lines = text.lines();
    if lines.next()? != MEMO_HEAD {
        return None;
    }
    let mut value = |key: &str| lines.next()?.strip_prefix(key)?.strip_prefix(' ').map(str::to_string);
    let fields = [
        value("algo")?,
        value("path")?,
        value("dev")?,
        value("ino")?,
        value("len")?,
        value("mod_ns")?,
        value("chg_ns")?,
    ];
    let expected = [
        DIGEST_ALGO.to_string(),
        memo_escape(canonical),
        mark.dev.to_string(),
        mark.ino.to_string(),
        mark.len.to_string(),
        mark.mod_ns.to_string(),
        mark.chg_ns.to_string(),
    ];
    if fields != expected {
        return None;
    }
    let digest = value("digest")?.trim().to_string();
    let blake3 = value("blake3")?.trim().to_string();
    let driver = value("driver")?.trim().to_string();
    let stored_core_path = value("core_path")?.trim().to_string();
    let stored_core_mark = parse_opt_mark(value("core_mark")?.trim())?;
    let stored_core_blake3 = value("core_blake3")?.trim().to_string();
    if stored_core_path != core_esc || stored_core_mark != core_mark {
        return None;
    }
    let digest_shape = digest.strip_prefix("blake3-").unwrap_or(&digest);
    if digest_shape.len() != 64 || !digest_shape.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    if blake3.len() != 64 || !blake3.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let core_blake3 = if stored_core_blake3 == "-" {
        if core_mark.is_some() {
            return None;
        }
        None
    } else {
        if stored_core_blake3.len() != 64 || !stored_core_blake3.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        Some(stored_core_blake3)
    };
    let recall = Recall {
        digest,
        blake3,
        driver: (driver != "-" && !driver.is_empty()).then_some(driver),
        core_blake3,
    };
    let sysroot = match lines.next() {
        None => None,
        Some(sysroot_line) => {
            let mut parse_opt = || -> Option<SysrootMemo> {
                let sysroot_esc = sysroot_line.strip_prefix("sysroot ")?.to_string();
                let lib_mark = parse_opt_mark(lines.next()?.strip_prefix("sysroot_lib ")?.trim())?;
                let bin_mark = parse_opt_mark(lines.next()?.strip_prefix("sysroot_bin ")?.trim())?;
                let tags_raw = lines.next()?.strip_prefix("sysroot_tags ")?.trim();
                let tags = if tags_raw == "-" {
                    Vec::new()
                } else {
                    let mut parsed = Vec::new();
                    for tag in tags_raw.split(',') {
                        if !valid_driver_tag(tag) {
                            return None;
                        }
                        parsed.push(tag.to_string());
                    }
                    parsed
                };
                Some(SysrootMemo { sysroot_esc, lib_mark, bin_mark, tags })
            };
            parse_opt()
        }
    };
    Some((recall, sysroot))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let base = if cfg!(unix) { PathBuf::from("/tmp/partB-tc/scratch") } else { std::env::temp_dir().join("partB-tc").join("scratch") };
        crate::chores::burrow::scratch_den_in(&base, tag)
    }

    fn pick_with(sysroot: &str, commit: Option<&str>) -> ToolchainPick {
        ToolchainPick {
            name: Some("nightly-2026-11-13".into()),
            source: "+nightly-2026-11-13".into(),
            toolchain_file: None,
            cargo: PathBuf::from("/tc/bin/cargo"),
            rustc: PathBuf::from("/tc/bin/rustc"),
            rustdoc: PathBuf::from("/tc/bin/rustdoc"),
            sysroot: PathBuf::from(sysroot),
            compiler_banner: "rustc 1.94.0-nightly\nrelease: 1.94.0-nightly\n".into(),
            release: "1.94.0-nightly".into(),
            commit: commit.map(str::to_string),
            host: "aarch64-apple-darwin".into(),
            nightly: true,
        }
    }

    fn marker_for(toolchain: &str, commit: Option<&str>) -> VersionMarker {
        VersionMarker {
            banner: String::new(),
            release: Some("1.94.0-nightly".into()),
            commit_hash: commit.map(str::to_string),
            host: None,
            toolchain: toolchain.into(),
        }
    }

    struct FakeFacts {
        trust: Trust,
        driver: Option<String>,
        sysroot_tags: Vec<String>,
        marker: Option<VersionMarker>,
        id: Option<String>,
        blake3: String,
        asked_for_id: Cell<bool>,
    }

    impl FakeFacts {
        fn agreeable() -> FakeFacts {
            FakeFacts {
                trust: Trust::Trusted,
                driver: Some("rustc_driver-0011223344".into()),
                sysroot_tags: vec!["rustc_driver-0011223344".into()],
                marker: Some(marker_for("nightly-2026-11-13", Some("abc"))),
                id: Some("whizzler-v2:blake3-00".into()),
                blake3: "a".repeat(64),
                asked_for_id: Cell::new(false),
            }
        }
    }

    impl EngineFacts for FakeFacts {
        fn trust(&self, _: &Path) -> Trust {
            self.trust.clone()
        }
        fn linked_driver(&self, _: &Path) -> Option<String> {
            self.driver.clone()
        }
        fn sysroot_drivers(&self, _: &Path) -> Vec<String> {
            self.sysroot_tags.clone()
        }
        fn marker(&self, _: &Path) -> Option<VersionMarker> {
            self.marker.clone()
        }
        fn engine_identity(&self, _: &Path) -> Option<(String, String)> {
            self.asked_for_id.set(true);
            self.id.clone().map(|id| (id, self.blake3.clone()))
        }
    }

    fn stance(host: &str) -> Stance<'_> {
        Stance { host, bootstrap_refused: false, allow_untrusted: false }
    }

    const PLUGIN: &str = "/home/u/.whizzler/backend/librustc_codegen_whizzler_v2.dylib";

    #[test]
    fn rule_engine_accepts_a_matching_trusted_plugin() {
        let facts = FakeFacts::agreeable();
        let verdict = rule_engine(&facts, &stance("aarch64-apple-darwin"), &pick_with("/tc", Some("abc")), Some(Path::new(PLUGIN)), &[]);
        assert_eq!(
            verdict,
            EngineVerdict::Ready {
                plugin: PathBuf::from(PLUGIN),
                engine_id: "whizzler-v2:blake3-00".into(),
                blake3_hex: "a".repeat(64),
                untrusted: None,
            }
        );
    }

    #[test]
    fn rule_engine_checks_the_host_before_anything_else() {
        let facts = FakeFacts::agreeable();
        let mut st = stance("riscv64gc-unknown-linux-gnu");
        st.bootstrap_refused = true;
        let verdict = rule_engine(&facts, &st, &pick_with("/tc", None), None, &[]);
        assert_eq!(verdict, EngineVerdict::Unavailable { reason: lines::reason_host_cannot("riscv64gc-unknown-linux-gnu"), hint: None });
    }

    #[test]
    fn rule_engine_honours_bootstrap_refusal_before_discovery() {
        let facts = FakeFacts::agreeable();
        let mut st = stance("aarch64-apple-darwin");
        st.bootstrap_refused = true;
        let verdict = rule_engine(&facts, &st, &pick_with("/tc", None), None, &[]);
        assert_eq!(verdict, EngineVerdict::Unavailable { reason: lines::REASON_BOOTSTRAP_OFF.into(), hint: None });
    }

    #[test]
    fn rule_engine_names_every_searched_place_when_missing() {
        let facts = FakeFacts::agreeable();
        let searched = vec![PathBuf::from("/a"), PathBuf::from("/b")];
        let verdict = rule_engine(&facts, &stance("aarch64-apple-darwin"), &pick_with("/tc", None), None, &searched);
        assert_eq!(verdict, EngineVerdict::Unavailable { reason: lines::reason_no_plugin(&searched), hint: None });
    }

    #[test]
    fn rule_engine_refuses_untrusted_unless_allowed() {
        let mut facts = FakeFacts::agreeable();
        facts.trust = Trust::Untrusted("its directory is world-writable".into());
        let pick = pick_with("/tc", Some("abc"));
        let refused = rule_engine(&facts, &stance("aarch64-apple-darwin"), &pick, Some(Path::new(PLUGIN)), &[]);
        assert_eq!(
            refused,
            EngineVerdict::Unavailable {
                reason: lines::reason_untrusted(Path::new(PLUGIN), "its directory is world-writable"),
                hint: Some(lines::HINT_UNTRUSTED.into()),
            }
        );
        assert!(!facts.asked_for_id.get());
        let mut st = stance("aarch64-apple-darwin");
        st.allow_untrusted = true;
        let allowed = rule_engine(&facts, &st, &pick, Some(Path::new(PLUGIN)), &[]);
        assert!(matches!(allowed, EngineVerdict::Ready { untrusted: Some(ref why), .. } if why == "its directory is world-writable"));
    }

    #[test]
    fn rule_engine_refuses_a_driver_mismatch_before_hashing() {
        let mut facts = FakeFacts::agreeable();
        facts.sysroot_tags = vec!["rustc_driver-ffffffffff".into()];
        let pick = pick_with("/tc", Some("abc"));
        let verdict = rule_engine(&facts, &stance("aarch64-apple-darwin"), &pick, Some(Path::new(PLUGIN)), &[]);
        assert_eq!(
            verdict,
            EngineVerdict::Unavailable {
                reason: lines::reason_mismatch("nightly-2026-11-13", "nightly-2026-11-13"),
                hint: Some(lines::hint_mismatch("nightly-2026-11-13")),
            }
        );
        assert!(!facts.asked_for_id.get());
    }

    #[test]
    fn driver_fit_falls_back_to_the_marker_commit() {
        let marker = marker_for("nightly-2026-11-13", Some("abc"));
        assert_eq!(driver_fit(None, &[], Some(&marker), &pick_with("/tc", Some("abc"))), Ok(()));
        assert_eq!(driver_fit(None, &[], Some(&marker), &pick_with("/tc", Some("def"))), Err("nightly-2026-11-13".into()));
        assert_eq!(driver_fit(None, &[], None, &pick_with("/tc", Some("def"))), Ok(()));
    }

    #[test]
    fn memo_lookup_reuses_only_an_identical_stat_identity() {
        let mark = FileMark { dev: 1, ino: 2, len: 3, mod_ns: 4, chg_ns: 5 };
        let path = Path::new("/p/lib%x\nplugin.so");
        let known = Recall {
            digest: format!("{}{}", if DIGEST_ALGO == "blake3" { "blake3-" } else { "" }, "a".repeat(64)),
            blake3: "c".repeat(64),
            driver: Some("rustc_driver-0011223344".into()),
            core_blake3: None,
        };
        let text = memo_text(path, &mark, &known);
        assert!(text.contains("path /p/lib%25x%0Aplugin.so\n"));
        assert_eq!(memo_lookup(&text, path, &mark), Some(known));
        for changed in [
            FileMark { dev: 9, ..mark },
            FileMark { ino: 9, ..mark },
            FileMark { len: 9, ..mark },
            FileMark { mod_ns: 9, ..mark },
            FileMark { chg_ns: 9, ..mark },
        ] {
            assert_eq!(memo_lookup(&text, path, &changed), None);
        }
        assert_eq!(memo_lookup(&text, Path::new("/p/other.so"), &mark), None);
        assert_eq!(memo_lookup(&text.replacen(DIGEST_ALGO, "md5", 1), path, &mark), None);
    }

    #[test]
    fn recall_writes_no_memo_for_an_unsettled_file_and_reuses_a_settled_one() {
        let dir = scratch("memo");
        let home = dir.join("home");
        let plugin = dir.join("plugin.so");
        std::fs::write(&plugin, b"plugin bytes").unwrap();
        let canonical = std::fs::canonicalize(&plugin).unwrap();
        let slot = memo_slot(&home, &canonical);
        let first = recall_against(&plugin, &home, Remember::Yes, SystemTime::UNIX_EPOCH).unwrap();
        assert!(!slot.exists(), "a plugin changed after the reference instant is not settled");
        assert_eq!(first.engine_id(), format!("whizzler-v2:{}", first.digest));
        let far_later = SystemTime::now() + std::time::Duration::from_secs(3600);
        assert_eq!(recall_against(&plugin, &home, Remember::No, far_later), Some(first.clone()));
        assert!(!slot.exists(), "Remember::No never writes");
        assert_eq!(recall_against(&plugin, &home, Remember::Yes, far_later), Some(first.clone()));
        assert!(slot.exists(), "a settled plugin is remembered");
        // Even a custom-named plugin file produces the canonical v2 engine ID prefix.
        assert_eq!(super::super::engine_id_of(&plugin, &home), Some(format!("whizzler-v2:{}", first.digest)));

        let mark = FileMark::of_path(&canonical, &std::fs::metadata(&canonical).unwrap());
        let planted = Recall {
            digest: format!("{}{}", if DIGEST_ALGO == "blake3" { "blake3-" } else { "" }, "b".repeat(64)),
            blake3: "d".repeat(64),
            driver: None,
            core_blake3: None,
        };
        whizzler_depot::swap_in_owner_note(&slot, memo_text(&canonical, &mark, &planted).as_bytes()).unwrap();
        assert_eq!(recall(&plugin, &home, Remember::No), Some(planted));

        std::fs::write(&plugin, b"other plugin bytes").unwrap();
        let rehashed = recall(&plugin, &home, Remember::No).unwrap();
        assert_ne!(rehashed, first);
        assert_ne!(rehashed.digest, "b".repeat(64));
        assert_eq!(rehashed.blake3, wz_runtime::hash::blake3_hex(b"other plugin bytes"));
    }

    #[test]
    fn file_digest_uses_the_host_algorithm() {
        let dir = scratch("digest");
        let file = dir.join("f");
        std::fs::write(&file, b"abc").unwrap();
        let (digest, blake3, _) = file_digest_and_driver(&file).unwrap();
        assert_eq!(blake3, wz_runtime::hash::blake3_hex(b"abc"));
        assert_eq!(file_digest(&file).as_deref(), Some(digest.as_str()));
        if DIGEST_ALGO == "blake3" {
            assert!(digest.starts_with("blake3-"));
        } else {
            assert_eq!(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        }
    }

    #[test]
    fn single_pass_digest_and_driver_matches_macho_header_and_chunk_boundary() {
        let dir = scratch("single-pass");
        // Mach-O header match near byte 1930 followed by >1 MB body.
        let mut macho = vec![0u8; READ_CHUNK_BYTES + 4096];
        macho[..4].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe]);
        macho[1930..1930 + 35].copy_from_slice(b"rustc_driver-9eec348edaee32e8.dylib");
        let p_hdr = dir.join("header.dylib");
        std::fs::write(&p_hdr, &macho).unwrap();
        let (digest, blake3, driver) = file_digest_and_driver(&p_hdr).unwrap();
        assert_eq!(driver.as_deref(), Some("rustc_driver-9eec348edaee32e8"));
        assert_eq!(driver, crate::toolfacts::plugin_file::driver_tag_of(&p_hdr));
        assert!(!digest.is_empty());
        assert_eq!(blake3, wz_runtime::hash::blake3_hex(&macho));

        // Match spanning the 1 MB READ_CHUNK_BYTES boundary.
        let mut edge = vec![0u8; READ_CHUNK_BYTES - 15];
        edge[..4].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe]);
        edge.extend_from_slice(b"@rpath/librustc_driver-deadbeef0001.dylib\0");
        let p_edge = dir.join("edge.dylib");
        std::fs::write(&p_edge, &edge).unwrap();
        let (_, _, driver_edge) = file_digest_and_driver(&p_edge).unwrap();
        assert_eq!(driver_edge.as_deref(), Some("rustc_driver-deadbeef0001"));
        assert_eq!(driver_edge, crate::toolfacts::plugin_file::driver_tag_of(&p_edge));

        // No driver tag at all.
        let p_none = dir.join("none.dylib");
        std::fs::write(&p_none, b"\xcf\xfa\xed\xfe no driver here").unwrap();
        let (_, _, driver_none) = file_digest_and_driver(&p_none).unwrap();
        assert_eq!(driver_none, None);
    }

    #[test]
    fn sysroot_memo_roundtrips_and_invalidates_on_dir_mark_change() {
        let mark = FileMark { dev: 1, ino: 2, len: 3, mod_ns: 4, chg_ns: 5 };
        let lib_mark = FileMark { dev: 1, ino: 10, len: 64, mod_ns: 100, chg_ns: 101 };
        let bin_mark = FileMark { dev: 1, ino: 20, len: 32, mod_ns: 200, chg_ns: 201 };
        let plugin = Path::new("/p/plugin.so");
        let sysroot = Path::new("/tc/sysroot");
        let known = Recall {
            digest: format!("{}{}", if DIGEST_ALGO == "blake3" { "blake3-" } else { "" }, "a".repeat(64)),
            blake3: "e".repeat(64),
            driver: Some("rustc_driver-0011223344".into()),
            core_blake3: None,
        };
        let sm = SysrootMemo {
            sysroot_esc: memo_escape(sysroot),
            lib_mark: Some(lib_mark),
            bin_mark: Some(bin_mark),
            tags: vec!["rustc_driver-0011223344".into(), "rustc_driver-aabbccddeeff".into()],
        };
        let text = memo_text_full(plugin, &mark, &known, Some(&sm));
        assert!(text.starts_with("wz-engine-memo 4\n"));
        let (got_recall, got_sm) = memo_lookup_full(&text, plugin, &mark).unwrap();
        assert_eq!(got_recall, known);
        assert_eq!(got_sm.as_ref(), Some(&sm));
        let got_sm = got_sm.unwrap();
        assert!(got_sm.matches(sysroot, Some(lib_mark), Some(bin_mark)));
        assert!(!got_sm.matches(Path::new("/tc/other"), Some(lib_mark), Some(bin_mark)));
        assert!(!got_sm.matches(sysroot, Some(FileMark { chg_ns: 999, ..lib_mark }), Some(bin_mark)));
        assert!(!got_sm.matches(sysroot, Some(lib_mark), Some(FileMark { mod_ns: 999, ..bin_mark })));
        assert!(!got_sm.matches(sysroot, Some(lib_mark), None));
        // Older v3, v2, and v1 headers are rejected cleanly.
        assert_eq!(memo_lookup_full(&text.replacen("wz-engine-memo 4", "wz-engine-memo 3", 1), plugin, &mark), None);
        assert_eq!(memo_lookup_full(&text.replacen("wz-engine-memo 4", "wz-engine-memo 2", 1), plugin, &mark), None);
        assert_eq!(memo_lookup_full(&text.replacen("wz-engine-memo 4", "wz-engine-memo 1", 1), plugin, &mark), None);
        // Invalid tag drops only the sysroot memo while preserving the plugin recall.
        let bad_tag_text = text.replace("sysroot_tags rustc_driver-0011223344", "sysroot_tags not_a_driver");
        let (got_r2, got_sm2) = memo_lookup_full(&bad_tag_text, plugin, &mark).unwrap();
        assert_eq!(got_r2, known);
        assert_eq!(got_sm2, None);
    }

    #[test]
    fn sysroot_tags_for_caches_when_settled_and_invalidates_on_dir_change() {
        let dir = scratch("sysroot-memo");
        let home = dir.join("home");
        let plugin = dir.join("plugin.so");
        let sysroot = dir.join("sysroot");
        let lib_dir = sysroot.join("lib");
        let bin_dir = sysroot.join("bin");
        std::fs::create_dir_all(&lib_dir).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(&plugin, b"plugin bytes").unwrap();
        std::fs::write(lib_dir.join("librustc_driver-0123456789abcdef.so"), b"drv").unwrap();
        let far_later = SystemTime::now() + std::time::Duration::from_secs(3600);

        // Unsettled directory is not written to memo.
        let memo = load_or_compute_memo(&plugin, &home, Remember::Yes, far_later).unwrap();
        let tags_unsettled = sysroot_tags_for(&sysroot, &memo, Remember::Yes, SystemTime::UNIX_EPOCH);
        assert_eq!(tags_unsettled, vec!["rustc_driver-0123456789abcdef".to_string()]);
        let raw = std::fs::read_to_string(&memo.slot).unwrap();
        assert!(!raw.contains("sysroot "));

        // Settled directory persists sysroot tags into engine-memo.
        let tags_settled = sysroot_tags_for(&sysroot, &memo, Remember::Yes, far_later);
        assert_eq!(tags_settled, vec!["rustc_driver-0123456789abcdef".to_string()]);
        let loaded = load_or_compute_memo(&plugin, &home, Remember::No, far_later).unwrap();
        assert_eq!(loaded.sysroot.as_ref().unwrap().tags, tags_settled);

        // Plant a distinct tag in the memo to prove repeat lookup hits memo without re-reading dir.
        let mut planted = loaded.sysroot.clone().unwrap();
        planted.tags = vec!["rustc_driver-fedcba9876543210".to_string()];
        whizzler_depot::swap_in_owner_note(
            &memo.slot,
            memo_text_full(&memo.canonical, &memo.mark, &memo.recall, Some(&planted)).as_bytes(),
        )
        .unwrap();
        let loaded2 = load_or_compute_memo(&plugin, &home, Remember::No, far_later).unwrap();
        assert_eq!(
            sysroot_tags_for(&sysroot, &loaded2, Remember::No, far_later),
            vec!["rustc_driver-fedcba9876543210".to_string()]
        );

        // Adding a file inside `<sysroot>/lib` changes the directory mark and forces fresh scan.
        // Sleep past one OS timestamp tick (Linux ext4 ~4ms, Windows NTFS ~15.6ms) so directory mtime advances.
        std::thread::sleep(std::time::Duration::from_millis(25));
        std::fs::write(lib_dir.join("extra.tmp"), b"x").unwrap();
        assert_eq!(
            sysroot_tags_for(&sysroot, &loaded2, Remember::No, far_later),
            vec!["rustc_driver-0123456789abcdef".to_string()]
        );
    }

    #[test]
    fn disk_facts_carries_blake3_hex_directly_from_single_memo_load() {
        let dir = scratch("disk-facts-b3");
        let home = dir.join("home");
        let sysroot = dir.join("sysroot");
        std::fs::create_dir_all(sysroot.join("lib")).unwrap();
        std::fs::write(sysroot.join("lib").join("librustc_driver-0011223344.so"), b"drv").unwrap();
        let plugin = dir.join("libplugin.dylib");
        let mut bytes = vec![0xcf, 0xfa, 0xed, 0xfe];
        bytes.extend_from_slice(b"rustc_driver-0011223344.dylib");
        std::fs::write(&plugin, &bytes).unwrap();
        let expected_b3 = wz_runtime::hash::blake3_hex(&bytes);

        // Fresh unsettled plugin returns exact blake3_hex directly on EngineVerdict::Ready.
        let pick = pick_with(sysroot.to_str().unwrap(), Some("abc"));
        let facts = DiskFacts { home: &home, plugin: Some(&plugin), memo: OnceCell::new() };
        let mut st = stance("aarch64-apple-darwin");
        st.allow_untrusted = true;
        let verdict = rule_engine(&facts, &st, &pick, Some(&plugin), &[]);
        match verdict {
            EngineVerdict::Ready { blake3_hex, engine_id, .. } => {
                assert_eq!(blake3_hex, expected_b3);
                assert!(engine_id.starts_with(super::super::V2_PREFIX));
            }
            other => panic!("expected Ready, got {other:?}"),
        }

        // Planted memo v3 returns memoized blake3 without re-hashing the file.
        let canonical = std::fs::canonicalize(&plugin).unwrap();
        let mark = FileMark::of_path(&canonical, &std::fs::metadata(&canonical).unwrap());
        let slot = memo_slot(&home, &canonical);
        let sentinel = "f".repeat(64);
        let planted = Recall {
            digest: format!("{}{}", if DIGEST_ALGO == "blake3" { "blake3-" } else { "" }, "e".repeat(64)),
            blake3: sentinel.clone(),
            driver: Some("rustc_driver-0011223344".into()),
            core_blake3: None,
        };
        whizzler_depot::swap_in_owner_note(&slot, memo_text(&canonical, &mark, &planted).as_bytes()).unwrap();
        let facts2 = DiskFacts { home: &home, plugin: Some(&plugin), memo: OnceCell::new() };
        let verdict2 = rule_engine(&facts2, &st, &pick, Some(&plugin), &[]);
        match verdict2 {
            EngineVerdict::Ready { blake3_hex, .. } => assert_eq!(blake3_hex, sentinel),
            other => panic!("expected Ready from memo, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rule_engine_hands_back_disk_memo_blake3_directly() {
        let dir = scratch("disk-blake3");
        let home = dir.join("home");
        let sysroot = dir.join("tc");
        let plugin = dir.join("plugin.dylib");
        std::fs::create_dir_all(sysroot.join("lib")).unwrap();
        std::fs::create_dir_all(sysroot.join("bin")).unwrap();
        std::fs::write(&plugin, b"plugin payload for blake3 handoff").unwrap();
        let canonical = std::fs::canonicalize(&plugin).unwrap();
        let mark = FileMark::of_path(&canonical, &std::fs::metadata(&canonical).unwrap());
        let slot = memo_slot(&home, &canonical);
        let sentinel = "e".repeat(64);
        let planted = Recall {
            digest: format!("{}{}", if DIGEST_ALGO == "blake3" { "blake3-" } else { "" }, "a".repeat(64)),
            blake3: sentinel.clone(),
            driver: None,
            core_blake3: None,
        };
        whizzler_depot::swap_in_owner_note(&slot, memo_text(&canonical, &mark, &planted).as_bytes()).unwrap();

        let facts = DiskFacts { home: &home, plugin: Some(&plugin), memo: OnceCell::new() };
        let mut st = stance("aarch64-apple-darwin");
        st.allow_untrusted = true;
        let verdict = rule_engine(&facts, &st, &pick_with(sysroot.to_str().unwrap(), Some("abc")), Some(&plugin), &[]);
        match verdict {
            EngineVerdict::Ready { plugin: got_plugin, engine_id, blake3_hex, .. } => {
                assert_eq!(got_plugin, plugin);
                assert_eq!(engine_id, planted.engine_id());
                assert_eq!(blake3_hex, sentinel);
            }
            other => panic!("expected Ready with memoized blake3, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rule_engine_accepts_linux_musl_and_windows_arm64_hosts() {
        let facts = FakeFacts::agreeable();
        for host in [
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
            "aarch64-pc-windows-msvc",
        ] {
            let verdict = rule_engine(&facts, &stance(host), &pick_with("/tc", Some("abc")), Some(Path::new(PLUGIN)), &[]);
            assert!(
                matches!(verdict, EngineVerdict::Ready { .. }),
                "expected Ready for host {host}, got {verdict:?}"
            );
        }
    }
}
