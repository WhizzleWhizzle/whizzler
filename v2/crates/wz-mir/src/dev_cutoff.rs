//! Strictly dev/test-only (`-O0`) Cargo `.rmeta` early-cutoff `crate_hash` provider.
//!
//! Installed inside [`crate::driver::WzCodegenBackend::provide`] so BOTH pooled
//! `whizzlerd-v2` workers and direct `rustc -Zcodegen-backend=...` invocations emit
//! the exact same interface-only SVH (zero `E0460`/`E0463`), and write an atomic
//! `<rmeta>.wz-iface` sidecar consumed by `whizzler-cargo-driver`'s `wzid`/depot layer.
//!
//! # Fail-Closed Release & Soundness Guarantees
//!
//! Delegates unconditionally to stock `rustc`'s saved `crate_hash` provider whenever:
//! - `WHIZZLER_DEV_EARLY_CUTOFF` is disabled (`0`/`false`/`no`/`off`),
//! - `opt-level != 0`, LTO or linker-plugin-LTO is active, or `--test` is set,
//! - `-Zcross-crate-inline-threshold=never` is NOT active (guarantees rustc never
//!   serializes unhashed non-`#[inline]` MIR bodies into `.rmeta`),
//! - crate types are not pure `rlib` (excludes `proc-macro`, `bin`, `dylib`, `cdylib`,
//!   `staticlib`, and `-C prefer-dynamic`),
//! - crate is a build script (`build_script_*`),
//! - MIR inlining is enabled (`-Zinline-mir=yes`, `+Inline`, or `mir_opt_level >= 3`),
//! - the crate contains a TAIT/ATPIT or other non-fn-scoped `DefKind::OpaqueTy`,
//! - diagnostics already reported an error or delayed bug, or any unexpected HIR shape
//!   is encountered.
//!
//! Never emits backend errors, ICEs, or LLVM fallbacks (`WHIZZLER_STRICT=1` safe).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

use rustc_attr_ir::InlineAttr;
use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::stable_hash::{StableHash, StableHashCtxt, StableHasher};
use rustc_data_structures::svh::Svh;
use rustc_data_structures::sync::par_for_each_in;
use rustc_hash::FxHashSet;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{CRATE_DEF_ID, LOCAL_CRATE, LocalDefId};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::query::LocalCrate;
use rustc_middle::ty::TyCtxt;
use rustc_middle::util::Providers;
use rustc_session::config::{
    InliningThreshold, Lto, OptLevel as RustcOptLevel, OutFileName, OutputType,
};
use rustc_session::output::out_filename;

use crate::rustc_compat::{CrateType, non_rlib_crate_types};

/// Environment variable controlling dev/test-only `.rmeta` early cutoff (default ON).
pub const DEV_EARLY_CUTOFF_ENV: &str = "WHIZZLER_DEV_EARLY_CUTOFF";

/// Sidecar filename suffix written beside `<lib>.rmeta`: `<lib>.rmeta.wz-iface`.
pub const IFACE_SIDECAR_SUFFIX: &str = ".wz-iface";

const IFACE_SIDECAR_HEAD: &str = "wz-iface 1";
const IFACE_DOMAIN_TAG: &[u8] = b"wz-dev-cutoff-svh-v1";

/// Function-pointer type of `rustc_middle::query::Providers::crate_hash`.
pub type CrateHashProvider = for<'tcx> fn(TyCtxt<'tcx>, LocalCrate) -> Svh;

/// Saved stock rustc `crate_hash` provider for fail-closed delegation.
static STOCK_CRATE_HASH: RwLock<Option<CrateHashProvider>> = RwLock::new(None);
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Result of [`install_dev_cutoff_providers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevCutoffStatus {
    /// `WHIZZLER_DEV_EARLY_CUTOFF` explicitly disabled; stock provider untouched.
    OptedOut,
    /// Guarded `crate_hash` wrapper installed; ineligible crates fail closed to stock.
    Installed,
}

/// Parses `WHIZZLER_DEV_EARLY_CUTOFF` (`None` = unset, default ON).
pub fn parse_dev_early_cutoff_env(value: Option<&str>) -> Result<bool, String> {
    let Some(raw) = value else {
        return Ok(true);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!(
            "invalid {DEV_EARLY_CUTOFF_ENV} value `{other}` (expected `0`, `1`, `true`, `false`, `yes`, `no`, `on`, or `off`)"
        )),
    }
}

/// Installs the guarded dev-only `crate_hash` provider in `WzCodegenBackend::provide`.
///
/// Always captures stock rustc's `crate_hash` provider before overriding so ineligible
/// compiles (release, LTO, proc-macro, build script, TAIT, etc.) delegate unconditionally.
pub fn install_dev_cutoff_providers(
    providers: &mut Providers,
    enabled: bool,
) -> DevCutoffStatus {
    let current = providers.queries.crate_hash;
    if !std::ptr::fn_addr_eq(current, dev_cutoff_crate_hash as CrateHashProvider)
        && let Ok(mut slot) = STOCK_CRATE_HASH.write()
    {
        *slot = Some(current);
    }
    if !enabled {
        return DevCutoffStatus::OptedOut;
    }
    providers.queries.crate_hash = dev_cutoff_crate_hash;
    DevCutoffStatus::Installed
}

fn call_stock_crate_hash<'tcx>(tcx: TyCtxt<'tcx>, local: LocalCrate) -> Svh {
    let stock = STOCK_CRATE_HASH
        .read()
        .ok()
        .and_then(|guard| *guard)
        .expect("wz-mir dev_cutoff: stock crate_hash provider must be captured before override");
    stock(tcx, local)
}

/// Guarded `providers.queries.crate_hash` hook.
fn dev_cutoff_crate_hash<'tcx>(tcx: TyCtxt<'tcx>, local: LocalCrate) -> Svh {
    if !session_eligible_for_dev_cutoff(tcx) {
        if matches!(
            tcx.sess.opts.unstable_opts.cross_crate_inline_threshold,
            InliningThreshold::Never
        ) {
            remove_stale_iface_sidecar(tcx);
        }
        return call_stock_crate_hash(tcx, local);
    }

    let Some((iface_hex, svh, svh_hex)) =
        rustc_middle::ty::print::with_no_trimmed_paths!(compute_interface_svh(tcx))
    else {
        remove_stale_iface_sidecar(tcx);
        return call_stock_crate_hash(tcx, local);
    };

    if let Some(rmeta_path) = resolve_rmeta_output_path(tcx) {
        let _ = write_iface_sidecar(&rmeta_path, &iface_hex, &svh_hex);
    }
    svh
}

fn mir_inliner_enabled(tcx: TyCtxt<'_>) -> bool {
    let mir_inline_explicit_on = tcx
        .sess
        .opts
        .unstable_opts
        .mir_enable_passes
        .iter()
        .any(|(name, enabled)| *enabled && name == "Inline");
    mir_inline_explicit_on
        || tcx.sess.opts.unstable_opts.inline_mir == Some(true)
        || (tcx.sess.opts.unstable_opts.inline_mir != Some(false)
            && (tcx.sess.mir_opt_level() >= 3
                || (tcx.sess.mir_opt_level() >= 2
                    && tcx.sess.opts.optimize != RustcOptLevel::No)))
}

/// Layer-4 compiler release/soundness isolation gate.
fn session_eligible_for_dev_cutoff(tcx: TyCtxt<'_>) -> bool {
    let sess = tcx.sess;
    if sess.opts.optimize != RustcOptLevel::No
        || sess.lto() != Lto::No
        || sess.opts.cg.linker_plugin_lto.enabled()
        || sess.opts.cg.prefer_dynamic
        || sess.opts.cg.profile_generate.enabled()
        || sess.opts.cg.profile_use.is_some()
        || sess.opts.cg.profile_sample_use.is_some()
        || sess.opts.unstable_opts.metadata_crate_hash
        || sess.opts.unstable_opts.always_encode_mir
        || sess.opts.unstable_opts.hint_mostly_unused
        || sess.opts.test
        || sess.dcx().has_errors_or_delayed_bugs().is_some()
    {
        return false;
    }
    if std::env::var("WHIZZLER_LTO")
        .ok()
        .is_some_and(|v| !v.trim().is_empty() && !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no" | "none"))
    {
        return false;
    }
    if std::env::var("WHIZZLER_PGO")
        .ok()
        .and_then(|v| wz_runtime::WzPgoMode::parse(&v))
        .is_some_and(|m| m != wz_runtime::WzPgoMode::Off)
    {
        return false;
    }
    // Soundness requirement: rustc must not cross-crate-inline unhashed concrete bodies.
    if !matches!(
        sess.opts.unstable_opts.cross_crate_inline_threshold,
        InliningThreshold::Never
    ) {
        return false;
    }
    if mir_inliner_enabled(tcx) {
        return false;
    }
    let crate_types = tcx.crate_types();
    if crate_types.is_empty() || !non_rlib_crate_types(crate_types).is_empty() {
        return false;
    }
    let crate_name = tcx.crate_name(LOCAL_CRATE);
    if crate_name.as_str().starts_with("build_script_") {
        return false;
    }
    true
}

fn resolve_rmeta_output_path(tcx: TyCtxt<'_>) -> Option<PathBuf> {
    let outputs = tcx.output_filenames(());
    let emit_spec = outputs
        .outputs
        .iter()
        .find(|(k, _)| *k == &OutputType::Metadata)
        .map(|(_, v)| v)?;
    if let Some(OutFileName::Real(explicit)) = emit_spec {
        return Some(explicit.clone());
    }
    if matches!(emit_spec, Some(OutFileName::Stdout)) {
        return None;
    }
    let crate_name = tcx.crate_name(LOCAL_CRATE);
    match out_filename(tcx.sess, CrateType::Rlib, outputs, crate_name) {
        OutFileName::Real(mut rlib_path) => {
            rlib_path.set_extension("rmeta");
            Some(rlib_path)
        }
        OutFileName::Stdout => None,
    }
}

pub fn iface_sidecar_path(rmeta_path: &Path) -> PathBuf {
    let mut raw = rmeta_path.as_os_str().to_os_string();
    raw.push(IFACE_SIDECAR_SUFFIX);
    PathBuf::from(raw)
}

fn remove_stale_iface_sidecar(tcx: TyCtxt<'_>) {
    if let Some(rmeta) = resolve_rmeta_output_path(tcx) {
        let _ = fs::remove_file(iface_sidecar_path(&rmeta));
    }
}

fn format_iface_sidecar(iface_hex: &str, svh_hex: &str) -> String {
    format!("{IFACE_SIDECAR_HEAD}\niface {iface_hex}\nsvh {svh_hex}\n")
}

pub fn parse_iface_sidecar(text: &str) -> Option<(String, String)> {
    let mut lines = text.lines();
    if lines.next()? != IFACE_SIDECAR_HEAD {
        return None;
    }
    let iface = lines.next()?.strip_prefix("iface ")?;
    let svh = lines.next()?.strip_prefix("svh ")?;
    if lines.next().is_some()
        || iface.len() != 64
        || !iface.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        || svh.len() != 32
        || !svh.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    Some((iface.to_owned(), svh.to_owned()))
}

pub fn write_iface_sidecar(rmeta_path: &Path, iface_hex: &str, svh_hex: &str) -> std::io::Result<()> {
    let dest = iface_sidecar_path(rmeta_path);
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = dest.file_name().and_then(|n| n.to_str()).unwrap_or("rmeta.wz-iface");
    let tmp = dest.with_file_name(format!(".wz~{}-{seq}-{leaf}.tmp", std::process::id()));
    let body = format_iface_sidecar(iface_hex, svh_hex);
    if let Err(err) = fs::write(&tmp, body.as_bytes()) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, &dest) {
        #[cfg(windows)]
        {
            let _ = fs::remove_file(&dest);
            if fs::rename(&tmp, &dest).is_ok() {
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

fn svh_from_blake3(digest: &[u8; 32]) -> (Svh, String) {
    let mut lo = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    let hi = u64::from_le_bytes(digest[8..16].try_into().unwrap());
    if lo == 0 && hi == 0 {
        lo = 1;
    }
    let svh = Svh::new(Fingerprint::new(lo, hi));
    (svh, format!("{lo:016x}{hi:016x}"))
}

trait ByteSink {
    fn put(&mut self, bytes: &[u8]);
}

impl ByteSink for blake3::Hasher {
    #[inline]
    fn put(&mut self, bytes: &[u8]) {
        self.update(bytes);
    }
}

impl ByteSink for Vec<u8> {
    #[inline]
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

#[inline]
fn update_tagged_str<S: ByteSink>(sink: &mut S, tag: &[u8], val: &str) {
    sink.put(tag);
    sink.put(&(val.len() as u64).to_le_bytes());
    sink.put(val.as_bytes());
}

#[inline]
fn hash_fp_tagged<S: ByteSink>(sink: &mut S, tag: &[u8], fp: Fingerprint) {
    let (lo, hi) = fp.split();
    sink.put(tag);
    sink.put(&lo.as_u64().to_le_bytes());
    sink.put(&hi.as_u64().to_le_bytes());
}

#[inline]
fn hash_stable_with_hcx<S: ByteSink, Hcx: StableHashCtxt, T: StableHash>(
    sink: &mut S,
    tag: &[u8],
    hcx: &mut Hcx,
    value: &T,
) {
    let mut sh = StableHasher::new();
    value.stable_hash(hcx, &mut sh);
    hash_fp_tagged(sink, tag, sh.finish());
}

#[inline]
fn hash_hir_body_with_hcx<S: ByteSink, Hcx: StableHashCtxt>(
    sink: &mut S,
    tag: &[u8],
    hcx: &mut Hcx,
    body: &rustc_hir::Body<'_>,
) {
    let mut sh = StableHasher::new();
    body.stable_hash(hcx, &mut sh);
    hash_fp_tagged(sink, tag, sh.finish());
}

#[inline]
fn hash_hir_attrs_with_hcx<S: ByteSink, Hcx: StableHashCtxt>(
    sink: &mut S,
    tag: &[u8],
    hcx: &mut Hcx,
    empty_attrs_fp: Fingerprint,
    attrs: &[rustc_attr_ir::Attribute],
) {
    if attrs.is_empty() {
        hash_fp_tagged(sink, tag, empty_attrs_fp);
        return;
    }
    let mut sh = StableHasher::new();
    attrs.stable_hash(hcx, &mut sh);
    hash_fp_tagged(sink, tag, sh.finish());
}

fn is_inline_exposed(inline: InlineAttr) -> bool {
    matches!(
        inline,
        InlineAttr::Hint | InlineAttr::Always | InlineAttr::Force { .. }
    )
}

fn hash_generics_and_clauses<'tcx, S: ByteSink, Hcx: StableHashCtxt>(
    sink: &mut S,
    tcx: TyCtxt<'tcx>,
    hcx: &mut Hcx,
    local_def_id: LocalDefId,
    fmt_buf: &mut String,
) {
    let generics = tcx.generics_of(local_def_id);
    fmt_buf.clear();
    let _ = write!(
        fmt_buf,
        "parent={:?};parent_count={};own=[",
        generics.parent.map(|p| tcx.def_path_str(p)),
        generics.parent_count,
    );
    for (idx, p) in generics.own_params.iter().enumerate() {
        if idx > 0 {
            fmt_buf.push_str(", ");
        }
        let _ = write!(fmt_buf, "({:?}, {:?})", p.name.as_str(), format_args!("{:?}", p.kind));
    }
    let _ = write!(fmt_buf, "];req_mono={}", generics.requires_monomorphization(tcx));
    update_tagged_str(sink, b"GEN:", fmt_buf);
    for p in &generics.own_params {
        match p.kind {
            rustc_middle::ty::GenericParamDefKind::Type { has_default: true, .. } => {
                let def_ty = tcx.type_of(p.def_id).skip_binder();
                hash_stable_with_hcx(sink, b"TYDEF:", hcx, &def_ty);
            }
            rustc_middle::ty::GenericParamDefKind::Const { has_default, .. } => {
                let cty = tcx.type_of(p.def_id).skip_binder();
                hash_stable_with_hcx(sink, b"CPTY:", hcx, &cty);
                if has_default {
                    let cdef = tcx.const_param_default(p.def_id).skip_binder();
                    hash_stable_with_hcx(sink, b"CPDEF:", hcx, &cdef);
                }
            }
            _ => {}
        }
    }
    let clauses = tcx.clauses_of(local_def_id);
    sink.put(&(clauses.clauses.len() as u64).to_le_bytes());
    for (clause, _span) in clauses.clauses {
        hash_stable_with_hcx(sink, b"CL:", hcx, clause);
    }
}

fn has_direct_hir_attrs(def_kind: DefKind) -> bool {
    matches!(
        def_kind,
        DefKind::Mod
            | DefKind::Struct
            | DefKind::Enum
            | DefKind::Union
            | DefKind::Variant
            | DefKind::Field
            | DefKind::TyAlias
            | DefKind::AssocTy
            | DefKind::Trait
            | DefKind::TraitAlias
            | DefKind::Impl { .. }
            | DefKind::Fn
            | DefKind::AssocFn
            | DefKind::Static { .. }
            | DefKind::Const { .. }
            | DefKind::AssocConst { .. }
            | DefKind::ForeignTy
            | DefKind::ForeignMod
            | DefKind::Use
            | DefKind::ExternCrate
            | DefKind::Macro(_)
            | DefKind::GlobalAsm
    )
}

fn enclosing_fn_owner(tcx: TyCtxt<'_>, mut cur: LocalDefId) -> Option<LocalDefId> {
    while let Some(parent) = tcx.opt_local_parent(cur) {
        match tcx.def_kind(parent) {
            DefKind::Fn | DefKind::AssocFn => return Some(parent),
            DefKind::OpaqueTy | DefKind::Closure | DefKind::SyntheticCoroutineBody => {
                cur = parent;
            }
            _ => return None,
        }
    }
    None
}

fn has_exposed_ancestor(
    tcx: TyCtxt<'_>,
    mut cur: LocalDefId,
    exposed_fns: &FxHashSet<LocalDefId>,
) -> bool {
    while let Some(parent) = tcx.opt_local_parent(cur) {
        if exposed_fns.contains(&parent) {
            return true;
        }
        cur = parent;
    }
    false
}

fn is_inside_any_fn(tcx: TyCtxt<'_>, mut cur: LocalDefId) -> bool {
    while let Some(parent) = tcx.opt_local_parent(cur) {
        match tcx.def_kind(parent) {
            DefKind::Fn | DefKind::AssocFn => return true,
            DefKind::Closure | DefKind::SyntheticCoroutineBody | DefKind::OpaqueTy => {
                cur = parent;
            }
            // Stop at item boundaries (`impl`, `const`, `static`, `trait`, `mod`, ADTs)
            // so globally visible items nested inside a function body are never skipped.
            _ => return false,
        }
    }
    false
}

fn collect_sorted_local_defs(tcx: TyCtxt<'_>) -> Vec<LocalDefId> {
    let mut defs = Vec::new();
    let mut seen = FxHashSet::default();
    let items = tcx.hir_crate_items(());
    for id in items.definitions() {
        if seen.insert(id) {
            defs.push(id);
        }
    }
    for id in items.opaques() {
        if seen.insert(id) {
            defs.push(id);
        }
    }
    for id in tcx.hir_body_owners() {
        if seen.insert(id) {
            defs.push(id);
        }
    }
    defs.sort_unstable_by_key(|d| d.to_def_id().index.as_u32());
    defs
}

/// Computes the deterministic interface-only BLAKE3 digest and SVH for `LOCAL_CRATE`.
/// Returns `None` to fail closed to stock `crate_hash` on TAITs or unexpected HIR shapes.
fn compute_interface_svh<'tcx>(tcx: TyCtxt<'tcx>) -> Option<(String, Svh, String)> {
    let mut h = blake3::Hasher::new();
    let mut fmt_buf = String::with_capacity(256);

    // 1. Crate identity & compilation environment (span-free and path-free).
    h.update(IFACE_DOMAIN_TAG);
    update_tagged_str(&mut h, b"VER:", tcx.sess.cfg_version);
    update_tagged_str(&mut h, b"CRATE:", tcx.crate_name(LOCAL_CRATE).as_str());
    fmt_buf.clear();
    let _ = write!(fmt_buf, "{:016x}", tcx.stable_crate_id(LOCAL_CRATE));
    update_tagged_str(&mut h, b"SCID:", &fmt_buf);
    update_tagged_str(&mut h, b"TRIPLE:", tcx.sess.opts.target_triple.tuple());
    h.update(&u64::from(tcx.sess.target.pointer_width).to_le_bytes());
    fmt_buf.clear();
    let _ = write!(
        fmt_buf,
        "ed={:?};panic={:?};reloc={};cm={:?};dbg={:?};ub={};ovf={};cc={};cpu={:?};feat={}",
        tcx.sess.edition(),
        tcx.sess.panic_strategy(),
        tcx.sess.relocation_model().desc(),
        tcx.sess.code_model(),
        tcx.sess.opts.debuginfo,
        tcx.sess.ub_checks(),
        tcx.sess.overflow_checks(),
        tcx.sess.contract_checks(),
        tcx.sess.opts.cg.target_cpu,
        tcx.sess.opts.cg.target_feature,
    );
    update_tagged_str(&mut h, b"SESS:", &fmt_buf);
    fmt_buf.clear();
    let _ = write!(fmt_buf, "{:?}", tcx.crate_types());
    update_tagged_str(&mut h, b"CTYPES:", &fmt_buf);
    let empty_attrs_fp: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
        let mut sh = StableHasher::new();
        hcx.while_hashing_spans(false, |hcx| {
            let empty: &[rustc_attr_ir::Attribute] = &[];
            empty.stable_hash(hcx, &mut sh);
        });
        sh.finish()
    });
    tcx.with_stable_hashing_context(|mut hcx| {
        hcx.while_hashing_spans(false, |hcx| {
            hash_hir_attrs_with_hcx(
                &mut h,
                b"CRATEATTRS:",
                hcx,
                empty_attrs_fp,
                tcx.hir_attrs(tcx.local_def_id_to_hir_id(CRATE_DEF_ID)),
            );
        });
    });

    // 2. Every upstream dependency `(StableCrateId, crate_hash)` in canonical sorted order.
    let mut upstreams: Vec<String> = tcx
        .crates(())
        .iter()
        .map(|&c| format!("{:016x}:{}", tcx.stable_crate_id(c), tcx.crate_hash(c)))
        .collect();
    upstreams.sort_unstable();
    h.update(&(upstreams.len() as u64).to_le_bytes());
    for entry in &upstreams {
        update_tagged_str(&mut h, b"UP:", entry);
    }

    // 3. Pre-pass: identify RPIT/RPITIT/async opaque owners, fail closed on TAITs/ATPITs,
    //    and collect all cross-crate-body-exposed functions.
    let all_defs = collect_sorted_local_defs(tcx);
    let mut opaque_owner_fns: FxHashSet<LocalDefId> = FxHashSet::default();
    for &local_def_id in &all_defs {
        if tcx.def_kind(local_def_id) == DefKind::OpaqueTy {
            // Only function-owned opaques (RPIT / RPITIT / async fn) are handled by
            // hashing their owning function's full HIR body; TAITs / ATPITs fail closed.
            let owner = enclosing_fn_owner(tcx, local_def_id)?;
            opaque_owner_fns.insert(owner);
        }
    }

    let mut exposed_fns: FxHashSet<LocalDefId> = FxHashSet::default();
    for &local_def_id in &all_defs {
        let def_kind = tcx.def_kind(local_def_id);
        if !matches!(def_kind, DefKind::Fn | DefKind::AssocFn) {
            continue;
        }
        let def_id = local_def_id.to_def_id();
        let generics = tcx.generics_of(local_def_id);
        let attrs = tcx.codegen_fn_attrs(def_id);
        let parent_is_trait = matches!(
            tcx.opt_local_parent(local_def_id).map(|p| tcx.def_kind(p)),
            Some(DefKind::Trait)
        );
        if generics.requires_monomorphization(tcx)
            || is_inline_exposed(attrs.inline)
            || tcx.is_const_fn(def_id)
            || attrs.flags.contains(CodegenFnAttrFlags::NAKED)
            || tcx.asyncness(def_id).is_async()
            || tcx.coroutine_kind(def_id).is_some()
            || opaque_owner_fns.contains(&local_def_id)
            || parent_is_trait
        {
            exposed_fns.insert(local_def_id);
        }
    }

    // 4. Deterministic pass in `DefIndex` order over all interface-relevant items.
    //    Folding `DefIndex` + `DefPathHash` ensures adding a closure/`const {}` in a
    //    private concrete body that shifts any exported `DefIndex` invalidates the SVH.
    //    For large crates (>= 128 defs), hash chunks in parallel across Rayon threads
    //    while reusing one `StableHashingContext` per chunk, then feed chunk bytes in
    //    strict `DefIndex` order into BLAKE3 for bit-identical SVH output.
    let eff_vis = tcx.effective_visibilities(());
    if all_defs.len() >= 128 {
        const CHUNK_SIZE: usize = 64;
        let chunks: Vec<&[LocalDefId]> = all_defs.chunks(CHUNK_SIZE).collect();
        let slots: Vec<OnceLock<Option<Vec<u8>>>> =
            (0..chunks.len()).map(|_| OnceLock::new()).collect();
        let indices: Vec<usize> = (0..chunks.len()).collect();
        par_for_each_in(indices.as_slice(), |&ci| {
            let res = rustc_middle::ty::print::with_no_trimmed_paths!({
                let mut buf = Vec::with_capacity(chunks[ci].len() * 192);
                let mut local_fmt = String::with_capacity(256);
                let ok = hash_defs_slice(
                    &mut buf,
                    tcx,
                    eff_vis,
                    &exposed_fns,
                    empty_attrs_fp,
                    chunks[ci],
                    &mut local_fmt,
                );
                ok.then_some(buf)
            });
            let _ = slots[ci].set(res);
        });
        for slot in slots {
            let bytes = slot.into_inner().flatten()?;
            h.update(&bytes);
        }
    } else if !hash_defs_slice(
        &mut h,
        tcx,
        eff_vis,
        &exposed_fns,
        empty_attrs_fp,
        &all_defs,
        &mut fmt_buf,
    ) {
        return None;
    }

    let digest = h.finalize();
    let iface_hex = digest.to_hex().to_string();
    let (svh, svh_hex) = svh_from_blake3(digest.as_bytes());
    Some((iface_hex, svh, svh_hex))
}

fn hash_defs_slice<'tcx, S: ByteSink>(
    h: &mut S,
    tcx: TyCtxt<'tcx>,
    eff_vis: &rustc_middle::middle::privacy::EffectiveVisibilities<LocalDefId>,
    exposed_fns: &FxHashSet<LocalDefId>,
    empty_attrs_fp: Fingerprint,
    defs: &[LocalDefId],
    fmt_buf: &mut String,
) -> bool {
    let mut ok = true;
    tcx.with_stable_hashing_context(|mut hcx| {
        hcx.while_hashing_spans(false, |hcx| {
            for &local_def_id in defs {
                let def_id = local_def_id.to_def_id();
                let def_kind = tcx.def_kind(local_def_id);

                // Skip body-local closures / inline consts inside non-exposed concrete functions;
                // any `DefIndex` shift they cause on later items is caught by those items' own
                // `DefIndex` hashes.
                if matches!(
                    def_kind,
                    DefKind::Closure | DefKind::SyntheticCoroutineBody
                ) && is_inside_any_fn(tcx, local_def_id)
                    && !has_exposed_ancestor(tcx, local_def_id, exposed_fns)
                {
                    continue;
                }

                let (dph_lo, dph_hi) = tcx.def_path_hash(def_id).0.split();
                h.put(b"DEF:");
                h.put(&def_id.index.as_u32().to_le_bytes());
                h.put(&dph_lo.as_u64().to_le_bytes());
                h.put(&dph_hi.as_u64().to_le_bytes());
                fmt_buf.clear();
                let _ = write!(fmt_buf, "{def_kind:?}");
                update_tagged_str(h, b"K:", fmt_buf);
                h.put(&[
                    u8::from(tcx.is_foreign_item(def_id)),
                    u8::from(eff_vis.is_exported(local_def_id)),
                ]);
                if has_direct_hir_attrs(def_kind) {
                    hash_stable_with_hcx(h, b"VIS:", hcx, &tcx.visibility(def_id));
                    hash_hir_attrs_with_hcx(
                        h,
                        b"ATTRS:",
                        hcx,
                        empty_attrs_fp,
                        tcx.hir_attrs(tcx.local_def_id_to_hir_id(local_def_id)),
                    );
                }

                match def_kind {
                    DefKind::Struct | DefKind::Enum | DefKind::Union => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        let adt = tcx.adt_def(def_id);
                        fmt_buf.clear();
                        let _ = write!(fmt_buf, "{:?}", adt.repr());
                        update_tagged_str(h, b"REPR:", fmt_buf);
                        for (vidx, variant) in adt.variants().iter_enumerated() {
                            fmt_buf.clear();
                            let _ = write!(
                                fmt_buf,
                                "{}:{}:{:?}:ne={}",
                                vidx.as_u32(),
                                variant.name,
                                variant.ctor_kind(),
                                variant.is_field_list_non_exhaustive()
                            );
                            update_tagged_str(h, b"VAR:", fmt_buf);
                            if let Some(v_local) = variant.def_id.as_local() {
                                hash_hir_attrs_with_hcx(
                                    h,
                                    b"VATTRS:",
                                    hcx,
                                    empty_attrs_fp,
                                    tcx.hir_attrs(tcx.local_def_id_to_hir_id(v_local)),
                                );
                            }
                            hash_stable_with_hcx(h, b"DISCR:", hcx, &variant.discr);
                            for field in &variant.fields {
                                update_tagged_str(h, b"FLDN:", field.name.as_str());
                                hash_stable_with_hcx(h, b"FLDV:", hcx, &tcx.visibility(field.did));
                                if let Some(f_local) = field.did.as_local() {
                                    hash_hir_attrs_with_hcx(
                                        h,
                                        b"FATTRS:",
                                        hcx,
                                        empty_attrs_fp,
                                        tcx.hir_attrs(tcx.local_def_id_to_hir_id(f_local)),
                                    );
                                }
                                let fty = tcx.type_of(field.did).skip_binder();
                                hash_stable_with_hcx(h, b"FLDT:", hcx, &fty);
                            }
                        }
                    }
                    DefKind::TyAlias => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        let ty = tcx.type_of(def_id).skip_binder();
                        hash_stable_with_hcx(h, b"TY:", hcx, &ty);
                    }
                    DefKind::AssocTy => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        let assoc_item = tcx.associated_item(def_id);
                        fmt_buf.clear();
                        let _ = write!(fmt_buf, "{:?}", assoc_item.container);
                        update_tagged_str(h, b"ACTR:", fmt_buf);
                        if matches!(
                            assoc_item.container,
                            rustc_middle::ty::AssocContainer::Trait
                                | rustc_middle::ty::AssocContainer::TraitImpl(_)
                        ) {
                            fmt_buf.clear();
                            let _ = write!(fmt_buf, "{:?}", assoc_item.defaultness(tcx));
                            update_tagged_str(h, b"ADEF:", fmt_buf);
                        }
                        let is_rpitit = matches!(
                            assoc_item.kind,
                            rustc_middle::ty::AssocKind::Type {
                                data: rustc_middle::ty::AssocTypeData::Rpitit(_)
                            }
                        );
                        if matches!(assoc_item.container, rustc_middle::ty::AssocContainer::Trait) {
                            let ibounds = tcx.explicit_item_bounds(def_id).skip_binder();
                            h.put(&(ibounds.len() as u64).to_le_bytes());
                            for (clause, _span) in ibounds {
                                hash_stable_with_hcx(h, b"ATIB:", hcx, clause);
                            }
                            let self_bounds = tcx.explicit_item_self_bounds(def_id).skip_binder();
                            h.put(&(self_bounds.len() as u64).to_le_bytes());
                            for (clause, _span) in self_bounds {
                                hash_stable_with_hcx(h, b"ATSB:", hcx, clause);
                            }
                        }
                        let has_val = match assoc_item.container {
                            rustc_middle::ty::AssocContainer::InherentImpl
                            | rustc_middle::ty::AssocContainer::TraitImpl(_) => !is_rpitit,
                            rustc_middle::ty::AssocContainer::Trait => {
                                !is_rpitit && assoc_item.defaultness(tcx).has_value()
                            }
                        };
                        if has_val {
                            let ty = tcx.type_of(def_id).skip_binder();
                            hash_stable_with_hcx(h, b"ATY:", hcx, &ty);
                        }
                    }
                    DefKind::OpaqueTy => {
                        // Fn-owned RPIT/RPITIT/async opaque: avoid `type_of` (can cycle with
                        // borrowck), but always hash explicit item bounds (`impl Trait + ...`).
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        let ibounds = tcx.explicit_item_bounds(def_id).skip_binder();
                        h.put(&(ibounds.len() as u64).to_le_bytes());
                        for (clause, _span) in ibounds {
                            hash_stable_with_hcx(h, b"OTIB:", hcx, clause);
                        }
                    }
                    DefKind::ForeignTy | DefKind::ForeignMod => {
                        update_tagged_str(h, b"FTY:", &tcx.def_path_str(local_def_id));
                    }
                    DefKind::Trait | DefKind::TraitAlias => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        if def_kind == DefKind::Trait {
                            let tdef = tcx.trait_def(def_id);
                            fmt_buf.clear();
                            let _ = write!(fmt_buf, "{:?}:{:?}", tdef.safety, tdef.has_auto_impl);
                            update_tagged_str(h, b"TR:", fmt_buf);
                            for &assoc_did in tcx.associated_item_def_ids(def_id) {
                                update_tagged_str(h, b"TA:", &tcx.def_path_str(assoc_did));
                            }
                        }
                    }
                    DefKind::Impl { of_trait } => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        h.put(&[u8::from(of_trait)]);
                        let self_ty = tcx.type_of(def_id).skip_binder();
                        hash_stable_with_hcx(h, b"IMP:", hcx, &self_ty);
                        if of_trait {
                            fmt_buf.clear();
                            let _ = write!(fmt_buf, "{:?}", tcx.defaultness(def_id));
                            update_tagged_str(h, b"IDEF:", fmt_buf);
                            fmt_buf.clear();
                            let _ = write!(fmt_buf, "{:?}", tcx.impl_polarity(def_id));
                            update_tagged_str(h, b"IPOL:", fmt_buf);
                            let tref = tcx.impl_trait_ref(def_id).skip_binder();
                            hash_stable_with_hcx(h, b"ITR:", hcx, &tref);
                        }
                        for &assoc_did in tcx.associated_item_def_ids(def_id) {
                            update_tagged_str(h, b"IA:", &tcx.def_path_str(assoc_did));
                        }
                    }
                    DefKind::Fn | DefKind::AssocFn => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        let sig = tcx.anonymize_bound_vars(tcx.fn_sig(def_id).skip_binder());
                        hash_stable_with_hcx(h, b"SIG:", hcx, &sig);
                        hash_stable_with_hcx(h, b"CFA:", hcx, tcx.codegen_fn_attrs(local_def_id));
                        h.put(&[
                            u8::from(tcx.is_const_fn(def_id)),
                            u8::from(tcx.asyncness(def_id).is_async()),
                            u8::from(tcx.coroutine_kind(def_id).is_some()),
                        ]);
                        if !tcx.is_foreign_item(def_id)
                            && (exposed_fns.contains(&local_def_id)
                                || has_exposed_ancestor(tcx, local_def_id, exposed_fns))
                            && let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id)
                        {
                            hash_hir_body_with_hcx(h, b"BODY:", hcx, hir_body);
                        }
                    }
                    DefKind::Static { .. } => {
                        let ty = tcx.type_of(def_id).skip_binder();
                        hash_stable_with_hcx(h, b"STY:", hcx, &ty);
                        hash_stable_with_hcx(h, b"SCFA:", hcx, tcx.codegen_fn_attrs(local_def_id));
                        h.put(&[u8::from(tcx.is_mutable_static(def_id))]);
                        if !tcx.is_foreign_item(def_id)
                            && let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id)
                        {
                            hash_hir_body_with_hcx(h, b"SBODY:", hcx, hir_body);
                        }
                    }
                    DefKind::Const { .. } | DefKind::AssocConst { .. } => {
                        hash_generics_and_clauses(h, tcx, hcx, local_def_id, fmt_buf);
                        let ty = tcx.type_of(def_id).skip_binder();
                        hash_stable_with_hcx(h, b"CTY:", hcx, &ty);
                        if !tcx.is_foreign_item(def_id)
                            && let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id)
                        {
                            hash_hir_body_with_hcx(h, b"CBODY:", hcx, hir_body);
                        }
                    }
                    DefKind::AnonConst => {
                        if let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id) {
                            hash_hir_body_with_hcx(h, b"ACBODY:", hcx, hir_body);
                        }
                    }
                    DefKind::Closure | DefKind::SyntheticCoroutineBody => {
                        if let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id) {
                            hash_hir_body_with_hcx(h, b"CLBODY:", hcx, hir_body);
                        }
                    }
                    DefKind::GlobalAsm => {
                        if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id) {
                            hash_stable_with_hcx(h, b"GASM:", hcx, item);
                        } else {
                            ok = false;
                            return;
                        }
                    }
                    DefKind::Macro(_) => {
                        if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id) {
                            hash_stable_with_hcx(h, b"MAC:", hcx, item);
                        } else {
                            ok = false;
                            return;
                        }
                    }
                    DefKind::Use => {
                        #[cfg(wz_rustc_1_100_plus)]
                        if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
                            && let rustc_hir::ItemKind::Use(tree) = item.kind
                        {
                            let mut sh = StableHasher::new();
                            tree.stable_hash(hcx, &mut sh);
                            hash_fp_tagged(h, b"UTREE:", sh.finish());
                        }
                        #[cfg(not(wz_rustc_1_100_plus))]
                        if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
                            && let rustc_hir::ItemKind::Use(path, kind) = item.kind
                        {
                            let mut sh = StableHasher::new();
                            path.stable_hash(hcx, &mut sh);
                            kind.stable_hash(hcx, &mut sh);
                            hash_fp_tagged(h, b"UTREE:", sh.finish());
                        }
                    }
                    DefKind::ExternCrate => {
                        if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
                            && let rustc_hir::ItemKind::ExternCrate(orig, ident) = item.kind
                        {
                            let orig_s = orig.map(|s| s.to_ident_string()).unwrap_or_default();
                            update_tagged_str(h, b"EC:", &format!("{orig_s}:{}", ident.as_str()));
                        }
                    }
                    _ => {}
                }
            }
        })
    });
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_early_cutoff_env_parsing_defaults_on_and_rejects_invalid() {
        for raw in [None, Some(""), Some("1"), Some("true"), Some("YES"), Some(" on ")] {
            assert_eq!(parse_dev_early_cutoff_env(raw), Ok(true), "{raw:?}");
        }
        for raw in [Some("0"), Some("false"), Some("FALSE"), Some("no"), Some(" off ")] {
            assert_eq!(parse_dev_early_cutoff_env(raw), Ok(false), "{raw:?}");
        }
        assert!(parse_dev_early_cutoff_env(Some("maybe")).is_err());
    }

    #[test]
    fn iface_sidecar_round_trips_and_rejects_corrupt_text() {
        let dir = std::env::temp_dir().join(format!("wz-dev-cutoff-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let rmeta = dir.join("libdemo-abc.rmeta");
        let iface = "a".repeat(64);
        let svh = "b".repeat(32);
        write_iface_sidecar(&rmeta, &iface, &svh).unwrap();
        let text = fs::read_to_string(iface_sidecar_path(&rmeta)).unwrap();
        assert_eq!(parse_iface_sidecar(&text), Some((iface, svh)));
        assert_eq!(parse_iface_sidecar("wz-iface 2\niface aa\nsvh bb\n"), None);
        assert_eq!(parse_iface_sidecar("wz-iface 1\niface short\nsvh short\n"), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn svh_from_blake3_guards_against_all_zero_fingerprint() {
        let (svh, hex) = svh_from_blake3(&[0u8; 32]);
        assert_ne!(svh, Svh::new(Fingerprint::ZERO));
        assert_eq!(hex, "00000000000000010000000000000000");
    }

    #[test]
    fn install_dev_cutoff_providers_respects_enabled_flag() {
        let mut p_on = Providers::default();
        assert_eq!(
            install_dev_cutoff_providers(&mut p_on, true),
            DevCutoffStatus::Installed
        );
        assert!(std::ptr::fn_addr_eq(
            p_on.queries.crate_hash,
            dev_cutoff_crate_hash as CrateHashProvider
        ));

        let mut p_off = Providers::default();
        assert_eq!(
            install_dev_cutoff_providers(&mut p_off, false),
            DevCutoffStatus::OptedOut
        );
        assert!(!std::ptr::fn_addr_eq(
            p_off.queries.crate_hash,
            dev_cutoff_crate_hash as CrateHashProvider
        ));
    }
}
