//! Clean-room body-only delta compilation (`try_compile_delta`) and direct
//! hot-patch lowering (`compile_hotpatch_direct`) with fail-closed ABI/layout
//! sidecar fingerprinting (`.wz-delta-abi.json`) and `wz_patcher::BaseBinarySymbols`
//! verification.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rustc_attr_ir::{InlineAttr, Linkage as RustcLinkage};
use rustc_codegen_ssa::back::write::TargetMachineFactoryConfig;
use rustc_codegen_ssa::mir::codegen_mir;
use rustc_codegen_ssa::traits::PreDefineCodegenMethods;
use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{LOCAL_CRATE, LocalDefId};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::Body;
use rustc_middle::mono::Visibility as RustcVisibility;
use rustc_middle::ty::layout::FnAbiOf;
use rustc_middle::ty::{self, Instance, TyCtxt, TypingEnv};
use rustc_span::{BytePos, FileName};

use wz_ir::{
    DataId, FuncEntry, Function, FunctionMeta, Linkage, Module, TypeId, ValueFlags, Visibility,
    encode_module, verify_module,
};
use wz_runtime::driver_contract::delta_dir_for;
use wz_runtime::hash::hex_of;
use wz_target::CallingConv;

use crate::abi::{compute_noalias_blocked_params, compute_param_deref, lower_fn_abi};
use crate::builder::WzBuilder;
use crate::core_ffi::{core_lib, encode_wz_module_parts_wire};
use crate::cx::{WzCodegenCx, WzModule};
use crate::driver::{EmitOptions, ObjectOptions, WzCodegenBackend, WzTargetMachine};
use crate::repr::ParamAbi;
use crate::rustc_compat::{effective_fn_features, effective_fn_opt_level, opt_level_from_rustc};

/// Raw base binary container passed to `libwhizzler_core` (`wz_patcher`) for delta verification.
#[derive(Clone, Debug)]
pub struct BaseBinarySymbols {
    bytes: Vec<u8>,
}

impl BaseBinarySymbols {
    /// Reads a base binary from disk.
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read base binary `{}`: {e}", path.display()))?;
        Ok(Self { bytes })
    }

    /// Wraps raw base binary bytes in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Ok(Self { bytes })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Verification report mirroring `wz_patcher::SymbolVerifyReport`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolVerifyReport {
    pub has_slack_segment: bool,
    pub slack_capacity: usize,
    pub present: Vec<String>,
    pub missing: Vec<String>,
    pub unpatchable: Vec<(String, String)>,
    pub unresolved_externs: Vec<String>,
}

impl SymbolVerifyReport {
    pub fn is_patchable(&self) -> bool {
        self.has_slack_segment
            && self.missing.is_empty()
            && self.unpatchable.is_empty()
            && self.unresolved_externs.is_empty()
    }
}

/// Filename of the persisted baseline ABI/signature/layout sidecar inside a delta directory.
pub const DELTA_ABI_SIDECAR_FILENAME: &str = ".wz-delta-abi.json";

/// Filename of the resident-mode delta object inside a delta directory.
pub const DELTA_OBJECT_FILENAME: &str = "delta.o";

/// Sidecar suffixes exchanged with `whizzler-cargo-driver`'s `hotedit`/`splice` fast-edit pipeline.
pub const DRIVER_ABI_SUFFIX: &str = "whizzler-abi";
pub const DRIVER_INPUTS_SUFFIX: &str = "whizzler-inputs";
pub const DRIVER_DELTA_OBJ_SUFFIX: &str = "whizzler-delta.o";
pub const DRIVER_DELTA_ROOTS_SUFFIX: &str = "whizzler-delta.roots";

/// Computes `<delta_dir>/<artifact_leaf>.<suffix>` matching `whizzler-cargo-driver::splice::image::sidecar`.
pub fn driver_sidecar_path(artifact: &Path, suffix: &str) -> PathBuf {
    let leaf = artifact
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    delta_dir_for(artifact).join(format!("{leaf}.{suffix}"))
}

/// Schema version for `.wz-delta-abi.json`.
///
/// Version 2 tags every `items` digest with its structural class
/// (`layout:` / `sig:` / `mono:`) and records `inline_dependents`. Version 3 binds the
/// baseline to the identity (path, size, BLAKE3) of the artifacts it describes. Version 4
/// adds BLAKE3-digested `source_files` and `inline_callee_files` (integrity-checked by
/// `source_files_hash`) so warm changed-file delta diffs skip untouched MIR/ABI/layout
/// queries and speculative body pruning can spare inline callees fail-closed.
pub const DELTA_ABI_SCHEMA_VERSION: u32 = 4;

/// Maximum number of clean inline-dependent callers that may be pulled into the
/// dirty set before `delta_compile` fails closed (`04-wz-mir.md` §7.4 rule 3).
pub const MAX_INLINE_FANOUT: usize = 32;

/// Item digest class prefix: type/data layout bearing items (ADTs, aliases, statics, consts).
const ITEM_CLASS_LAYOUT: &str = "layout";
/// Item digest class prefix: signature/ABI/attribute/structure bearing items.
const ITEM_CLASS_SIG: &str = "sig";
/// Item digest class prefix: items that are themselves mono items (closures, coroutine bodies).
const ITEM_CLASS_MONO: &str = "mono";

static SIDECAR_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Reason why delta compilation declined to produce a hot-patch object and
/// instructed the caller to fall back cleanly to full incremental compilation.
///
/// The first six variants are the normative `04-wz-mir.md` §7.4 reasons. The
/// remaining variants cover fail-closed exits the spec does not name (no dirty
/// work, missing/unreadable baseline or base binary, lowering/emission faults);
/// every one of them still means "fall back to full incremental compile + link".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaFallbackReason {
    /// A function signature/ABI/attribute, generic parameter list, trait/impl header,
    /// inline-exposed/const/generic body, or other non-layout structural item changed
    /// (or an item was removed) since the baseline.
    SignatureChanged(String),
    /// A `struct`/`enum`/`union`/type alias definition, `static`, or `const` changed.
    LayoutChanged(String),
    /// The edit introduces a new item (and therefore potentially new mono items or
    /// symbols) absent from the baseline.
    NewMonoItem(String),
    /// A dirty function was inlined into clean callers that cannot all be recompiled
    /// (more than [`MAX_INLINE_FANOUT`], or a caller is not delta-eligible).
    InlineFanoutExceeded(String),
    /// `wz_patcher::verify_patchable_symbols` (or the slack/arch checks layered on it)
    /// rejected the delta.
    SymbolNotPatchable(SymbolVerifyReport),
    /// Unwind table updates do not fit within the target runtime patch constraints.
    /// (Reserved: no machine backend emits unwind records for deltas yet.)
    UnwindTableOverflow(String),
    /// No dirty eligible function bodies were found in `changed_files`.
    NoDirtyFunctions,
    /// The `.wz-delta-abi.json` baseline sidecar is missing, corrupt, or from another schema.
    BaselineUnavailable(String),
    /// No baseline binary was supplied, so §7.4 step 3 verification cannot run.
    BaseBinaryMissing,
    /// Base binary could not be opened or parsed by `wz-patcher`.
    BaseBinaryUnreadable(String),
    /// Lowered delta IR failed `wz_ir::verify_module`.
    IrVerificationFailed(String),
    /// Optimization, object emission (including "no machine-code backend"), or disk write failed.
    EmitFailed(String),
}

impl DeltaFallbackReason {
    /// Stable variant name (e.g. `"BaselineUnavailable"`), reported by `whizzlerd-v2`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::SignatureChanged(_) => "SignatureChanged",
            Self::LayoutChanged(_) => "LayoutChanged",
            Self::NewMonoItem(_) => "NewMonoItem",
            Self::InlineFanoutExceeded(_) => "InlineFanoutExceeded",
            Self::SymbolNotPatchable(_) => "SymbolNotPatchable",
            Self::UnwindTableOverflow(_) => "UnwindTableOverflow",
            Self::NoDirtyFunctions => "NoDirtyFunctions",
            Self::BaselineUnavailable(_) => "BaselineUnavailable",
            Self::BaseBinaryMissing => "BaseBinaryMissing",
            Self::BaseBinaryUnreadable(_) => "BaseBinaryUnreadable",
            Self::IrVerificationFailed(_) => "IrVerificationFailed",
            Self::EmitFailed(_) => "EmitFailed",
        }
    }
}

/// Summary report returned on a successful delta compilation or verification.
#[derive(Debug, Clone)]
pub struct DeltaCompileReport {
    /// Dirty function symbol names compiled into the delta object.
    pub dirty_symbols: Vec<String>,
    /// External function and data symbol references required by the delta object.
    pub required_externs: Vec<String>,
    /// Path where the delta object file was written (when emitted).
    pub object_path: Option<PathBuf>,
    /// Optional `wz-patcher` symbol verification report if a base binary was checked.
    pub verify_report: Option<SymbolVerifyReport>,
}

/// Identity of one artifact a baseline describes (a full compile's output, or the
/// hot-patch base binary), recorded when the baseline is saved and re-verified before
/// every delta. Any rebuild that rewrites the artifact, from any request shape and
/// whatever delta directory it uses, changes the identity and retires the baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaselineArtifact {
    /// Canonical absolute path of the artifact.
    pub path: PathBuf,
    /// Size in bytes.
    pub size: u64,
    /// BLAKE3 hex digest of the full contents.
    pub blake3: String,
}

impl BaselineArtifact {
    /// Hashes the artifact at `path` (canonicalized).
    pub fn of(path: &Path) -> Result<Self, String> {
        let canon = fs::canonicalize(path)
            .map_err(|e| format!("baseline artifact `{}` unavailable: {e}", path.display()))?;
        let (size, blake3) = hash_file(&canon)?;
        Ok(Self {
            path: canon,
            size,
            blake3,
        })
    }

    /// Fails unless the file at `self.path` still has exactly the recorded size and digest.
    pub fn verify(&self) -> Result<(), String> {
        let meta = fs::metadata(&self.path).map_err(|e| {
            format!(
                "baseline artifact `{}` unavailable: {e}",
                self.path.display()
            )
        })?;
        if meta.len() != self.size {
            return Err(format!(
                "baseline artifact `{}` changed since the baseline was recorded (size {} != {})",
                self.path.display(),
                meta.len(),
                self.size
            ));
        }
        let (_, digest) = hash_file(&self.path)?;
        if digest != self.blake3 {
            return Err(format!(
                "baseline artifact `{}` changed since the baseline was recorded (BLAKE3 mismatch)",
                self.path.display()
            ));
        }
        Ok(())
    }
}

pub(crate) fn hash_file(path: &Path) -> Result<(u64, String), String> {
    let mut f = fs::File::open(path)
        .map_err(|e| format!("failed to open baseline artifact `{}`: {e}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut size: u64 = 0;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("failed to hash baseline artifact `{}`: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        size += n as u64;
    }
    Ok((size, hex_of(hasher.finalize().as_bytes())))
}

/// Computes `(size, blake3_hex, fnv1a_64)` for `path` in a single streaming read.
fn hash_file_blake3_and_fnv1a(path: &Path) -> Result<(u64, String, u64), String> {
    let mut f = fs::File::open(path)
        .map_err(|e| format!("failed to open baseline artifact `{}`: {e}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    let mut size: u64 = 0;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("failed to hash baseline artifact `{}`: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        hasher.update(chunk);
        for &byte in chunk {
            fnv ^= u64::from(byte);
            fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
        }
        size += n as u64;
    }
    Ok((size, hex_of(hasher.finalize().as_bytes()), fnv))
}

/// Deterministic BLAKE3 ABI/signature/layout/inline-body snapshot persisted as
/// `.wz-delta-abi.json` after a clean full compile and verified fail-closed
/// before every delta compile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaAbiFingerprint {
    /// Sidecar format version (must match [`DELTA_ABI_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Crate name recorded for the baseline.
    pub crate_name: String,
    /// Target triple recorded for the baseline.
    pub target_triple: String,
    /// Whole-crate BLAKE3 hex digest over `(schema_version, crate_name, target_triple, items)`.
    pub crate_abi_hash: String,
    /// Sorted map of canonical item key -> BLAKE3 hex digest of its structural/ABI/layout/inline-body metadata.
    pub items: BTreeMap<String, String>,
    /// Sorted map of canonical eligible-function key -> BLAKE3 hex digest of its span-independent MIR body.
    pub body_hashes: BTreeMap<String, String>,
    /// `baseline_inline_dependents`: canonical callee key -> sorted canonical keys of
    /// local bodies into which the MIR inliner inlined that callee.
    pub inline_dependents: BTreeMap<String, Vec<String>>,
    /// Canonical local `.rs` source file path -> `"<size>:<blake3>"` recorded at baseline.
    pub source_files: BTreeMap<String, String>,
    /// Canonical paths of local source files defining any callee recorded in `inline_dependents`.
    /// Speculative body pruning leaves these files verbatim so inlined callees stay intact.
    pub inline_callee_files: BTreeSet<String>,
    /// BLAKE3 integrity digest covering `(source_files, inline_callee_files)`.
    pub source_files_hash: String,
    /// Identities of the artifacts this baseline describes (sorted by path, deduped).
    /// Empty for a freshly computed fingerprint; [`DeltaAbiFingerprint::bind_artifacts`]
    /// must fill it before the sidecar can be saved, and a delta only trusts the sidecar
    /// while every recorded artifact is byte-identical.
    pub artifacts: Vec<BaselineArtifact>,
}

impl DeltaAbiFingerprint {
    /// Computes the canonical whole-crate BLAKE3 digest over header metadata and sorted `items`.
    pub fn compute_crate_abi_hash(
        schema_version: u32,
        crate_name: &str,
        target_triple: &str,
        items: &BTreeMap<String, String>,
    ) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"wz-delta-abi-v1\0");
        hasher.update(&schema_version.to_le_bytes());
        hasher.update(&(crate_name.len() as u64).to_le_bytes());
        hasher.update(crate_name.as_bytes());
        hasher.update(&(target_triple.len() as u64).to_le_bytes());
        hasher.update(target_triple.as_bytes());
        hasher.update(&(items.len() as u64).to_le_bytes());
        for (k, v) in items {
            hasher.update(&(k.len() as u64).to_le_bytes());
            hasher.update(k.as_bytes());
            hasher.update(&(v.len() as u64).to_le_bytes());
            hasher.update(v.as_bytes());
        }
        hex_of(hasher.finalize().as_bytes())
    }

    /// Computes the BLAKE3 integrity digest covering `source_files` and `inline_callee_files`.
    pub fn compute_source_files_hash(
        source_files: &BTreeMap<String, String>,
        inline_callee_files: &BTreeSet<String>,
    ) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"wz-delta-sources-v3\0");
        hasher.update(&(source_files.len() as u64).to_le_bytes());
        for (k, v) in source_files {
            hasher.update(&(k.len() as u64).to_le_bytes());
            hasher.update(k.as_bytes());
            hasher.update(&(v.len() as u64).to_le_bytes());
            hasher.update(v.as_bytes());
        }
        hasher.update(&(inline_callee_files.len() as u64).to_le_bytes());
        for p in inline_callee_files {
            hasher.update(&(p.len() as u64).to_le_bytes());
            hasher.update(p.as_bytes());
        }
        hex_of(hasher.finalize().as_bytes())
    }

    /// Binds this baseline to the artifacts at `paths` (canonicalized, deduplicated).
    /// Fails if `paths` is empty or any artifact cannot be hashed.
    pub fn bind_artifacts(&mut self, paths: &[PathBuf]) -> Result<(), String> {
        if paths.is_empty() {
            return Err("no artifact to bind the delta ABI baseline to".to_string());
        }
        let mut artifacts = paths
            .iter()
            .map(|p| BaselineArtifact::of(p))
            .collect::<Result<Vec<_>, _>>()?;
        artifacts.sort_by(|a, b| a.path.cmp(&b.path));
        artifacts.dedup_by(|a, b| a.path == b.path);
        self.artifacts = artifacts;
        Ok(())
    }

    /// Verifies every bound artifact is unchanged; a baseline with no bound artifact is
    /// never trusted.
    pub fn verify_artifacts(&self) -> Result<(), String> {
        if self.artifacts.is_empty() {
            return Err("delta ABI baseline records no artifact identity".to_string());
        }
        self.artifacts.iter().try_for_each(BaselineArtifact::verify)
    }

    /// [`Self::verify_artifacts`], plus: the base binary a delta will be verified against
    /// and patched into must itself be one of the bound artifacts (canonical path match;
    /// its current size + BLAKE3 are checked with the rest), i.e. an output of the very
    /// compile that recorded this baseline. A baseline may only vouch for a base it
    /// actually described.
    pub fn verify_artifacts_for_base(&self, base_binary: &Path) -> Result<(), String> {
        let canon = fs::canonicalize(base_binary)
            .map_err(|e| format!("base binary `{}` unavailable: {e}", base_binary.display()))?;
        if !self.artifacts.iter().any(|a| a.path == canon) {
            return Err(format!(
                "base binary `{}` was not produced by the compile that recorded this \
                 baseline (bound outputs: {}); a base linked by a separate step is not \
                 vouched for until link provenance is available",
                canon.display(),
                self.artifacts
                    .iter()
                    .map(|a| format!("`{}`", a.path.display()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        self.verify_artifacts()
    }

    #[inline]
    fn push_json_str(out: &mut Vec<u8>, s: &str) {
        if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
            out.push(b'"');
            out.extend_from_slice(s.as_bytes());
            out.push(b'"');
        } else {
            // `serde_json::to_writer` into `Vec<u8>` is infallible for `&str` and
            // guarantees byte-identical RFC 8259 escaping.
            let _ = serde_json::to_writer(out, s);
        }
    }

    fn push_json_str_map(out: &mut Vec<u8>, map: &BTreeMap<String, String>) {
        out.push(b'{');
        for (idx, (k, v)) in map.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            Self::push_json_str(out, k);
            out.push(b':');
            Self::push_json_str(out, v);
        }
        out.push(b'}');
    }

    fn push_json_artifacts_prefix(&self, out: &mut Vec<u8>) -> Result<(), String> {
        let mut artifact_paths = Vec::with_capacity(self.artifacts.len());
        for a in &self.artifacts {
            let path = a.path.to_str().ok_or_else(|| {
                format!("baseline artifact path `{}` is not UTF-8", a.path.display())
            })?;
            artifact_paths.push(path);
        }
        // Keys are emitted in exact alphabetical order matching `serde_json::Map` (`BTreeMap`).
        out.extend_from_slice(b"{\"artifacts\":[");
        for (idx, (a, path)) in self.artifacts.iter().zip(artifact_paths).enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"blake3\":");
            Self::push_json_str(out, &a.blake3);
            out.extend_from_slice(b",\"path\":");
            Self::push_json_str(out, path);
            out.extend_from_slice(b",\"size\":");
            let _ = write!(out, "{}", a.size);
            out.push(b'}');
        }
        out.push(b']');
        Ok(())
    }

    fn append_json_suffix(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b",\"body_hashes\":");
        Self::push_json_str_map(out, &self.body_hashes);
        out.extend_from_slice(b",\"crate_abi_hash\":");
        Self::push_json_str(out, &self.crate_abi_hash);
        out.extend_from_slice(b",\"crate_name\":");
        Self::push_json_str(out, &self.crate_name);
        out.extend_from_slice(b",\"inline_callee_files\":[");
        for (idx, p) in self.inline_callee_files.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            Self::push_json_str(out, p);
        }
        out.extend_from_slice(b"],\"inline_dependents\":{");
        for (idx, (k, callers)) in self.inline_dependents.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            Self::push_json_str(out, k);
            out.extend_from_slice(b":[");
            for (cidx, caller) in callers.iter().enumerate() {
                if cidx > 0 {
                    out.push(b',');
                }
                Self::push_json_str(out, caller);
            }
            out.push(b']');
        }
        out.extend_from_slice(b"},\"items\":");
        Self::push_json_str_map(out, &self.items);
        out.extend_from_slice(b",\"schema_version\":");
        let _ = write!(out, "{}", self.schema_version);
        out.extend_from_slice(b",\"source_files\":");
        Self::push_json_str_map(out, &self.source_files);
        out.extend_from_slice(b",\"source_files_hash\":");
        Self::push_json_str(out, &self.source_files_hash);
        out.extend_from_slice(b",\"target_triple\":");
        Self::push_json_str(out, &self.target_triple);
        out.push(b'}');
    }

    /// Pre-serializes the artifact-independent JSON suffix (`,"body_hashes":...}`) so
    /// callers can build it while CGU codegen runs in parallel and write the final sidecar
    /// immediately after [`Self::bind_artifacts`] without re-formatting large item maps.
    pub fn to_json_suffix_bytes(&self) -> Vec<u8> {
        let est_cap = 256
            + self.items.len() * 140
            + self.body_hashes.len() * 140
            + self.source_files.len() * 140
            + self.inline_dependents.len() * 128
            + self.inline_callee_files.len() * 80;
        let mut out = Vec::with_capacity(est_cap);
        self.append_json_suffix(&mut out);
        out
    }

    /// Serializes this fingerprint into deterministic JSON, streaming directly
    /// without constructing an intermediate `serde_json::Value` DOM.
    pub fn to_json_string(&self) -> Result<String, String> {
        let est_cap = 256
            + self.items.len() * 140
            + self.body_hashes.len() * 140
            + self.source_files.len() * 140
            + self.inline_dependents.len() * 128
            + self.inline_callee_files.len() * 80
            + self.artifacts.len() * 160;
        let mut out = Vec::with_capacity(est_cap);
        self.push_json_artifacts_prefix(&mut out)?;
        self.append_json_suffix(&mut out);
        String::from_utf8(out)
            .map_err(|e| format!("failed to serialize delta ABI fingerprint: {e}"))
    }

    /// Parses and integrity-checks a `.wz-delta-abi.json` string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let val: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid delta ABI JSON: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| "delta ABI sidecar must be a JSON object".to_string())?;

        let schema_version_u64 = obj
            .get("schema_version")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "delta ABI sidecar missing numeric `schema_version`".to_string())?;
        let schema_version = u32::try_from(schema_version_u64)
            .map_err(|_| "delta ABI sidecar `schema_version` overflow".to_string())?;
        if schema_version != DELTA_ABI_SCHEMA_VERSION {
            return Err(format!(
                "unsupported delta ABI sidecar schema_version {schema_version} (expected {DELTA_ABI_SCHEMA_VERSION})"
            ));
        }

        let crate_name = obj
            .get("crate_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "delta ABI sidecar missing `crate_name`".to_string())?
            .to_string();
        let target_triple = obj
            .get("target_triple")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "delta ABI sidecar missing `target_triple`".to_string())?
            .to_string();
        let crate_abi_hash = obj
            .get("crate_abi_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "delta ABI sidecar missing `crate_abi_hash`".to_string())?
            .to_string();

        let items_obj = obj
            .get("items")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "delta ABI sidecar missing `items` object".to_string())?;
        let mut items = BTreeMap::new();
        for (k, v) in items_obj {
            let s = v
                .as_str()
                .ok_or_else(|| format!("delta ABI sidecar item `{k}` hash must be a string"))?;
            items.insert(k.clone(), s.to_string());
        }

        let mut body_hashes = BTreeMap::new();
        if let Some(body_obj) = obj.get("body_hashes").and_then(|v| v.as_object()) {
            for (k, v) in body_obj {
                let s = v
                    .as_str()
                    .ok_or_else(|| format!("delta ABI sidecar body hash `{k}` must be a string"))?;
                body_hashes.insert(k.clone(), s.to_string());
            }
        }

        // Required: a sidecar without inline-dependent tracking cannot prove that a dirty
        // body was not inlined into clean callers, so it must not enable the delta path.
        let inline_obj = obj
            .get("inline_dependents")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "delta ABI sidecar missing `inline_dependents` object".to_string())?;
        let mut inline_dependents = BTreeMap::new();
        for (k, v) in inline_obj {
            let arr = v.as_array().ok_or_else(|| {
                format!("delta ABI sidecar inline dependents of `{k}` must be an array")
            })?;
            let mut callers = Vec::with_capacity(arr.len());
            for c in arr {
                callers.push(
                    c.as_str()
                        .ok_or_else(|| {
                            format!("delta ABI sidecar inline dependent of `{k}` must be a string")
                        })?
                        .to_string(),
                );
            }
            inline_dependents.insert(k.clone(), callers);
        }

        let src_obj = obj
            .get("source_files")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "delta ABI sidecar missing `source_files` object".to_string())?;
        let mut source_files = BTreeMap::new();
        for (k, v) in src_obj {
            let s = v.as_str().ok_or_else(|| {
                format!("delta ABI sidecar source file `{k}` digest must be a string")
            })?;
            source_files.insert(k.clone(), s.to_string());
        }
        let callee_files_arr = obj
            .get("inline_callee_files")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "delta ABI sidecar missing `inline_callee_files` array".to_string())?;
        let mut inline_callee_files = BTreeSet::new();
        for entry in callee_files_arr {
            inline_callee_files.insert(
                entry
                    .as_str()
                    .ok_or_else(|| {
                        "delta ABI sidecar `inline_callee_files` entry must be a string"
                            .to_string()
                    })?
                    .to_string(),
            );
        }
        let source_files_hash = obj
            .get("source_files_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "delta ABI sidecar missing `source_files_hash`".to_string())?
            .to_string();

        // Required: without artifact identity the baseline cannot prove it still
        // describes the artifacts a delta would be patched against.
        let artifacts_arr = obj
            .get("artifacts")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "delta ABI sidecar missing `artifacts` array".to_string())?;
        let mut artifacts = Vec::with_capacity(artifacts_arr.len());
        for a in artifacts_arr {
            let bad = || "delta ABI sidecar has a malformed `artifacts` entry".to_string();
            artifacts.push(BaselineArtifact {
                path: PathBuf::from(a.get("path").and_then(|v| v.as_str()).ok_or_else(bad)?),
                size: a.get("size").and_then(|v| v.as_u64()).ok_or_else(bad)?,
                blake3: a
                    .get("blake3")
                    .and_then(|v| v.as_str())
                    .ok_or_else(bad)?
                    .to_string(),
            });
        }

        let expected =
            Self::compute_crate_abi_hash(schema_version, &crate_name, &target_triple, &items);
        if crate_abi_hash != expected {
            return Err(format!(
                "delta ABI sidecar integrity mismatch (recorded `{crate_abi_hash}`, computed `{expected}`)"
            ));
        }
        let expected_src_hash =
            Self::compute_source_files_hash(&source_files, &inline_callee_files);
        if source_files_hash != expected_src_hash {
            return Err(format!(
                "delta ABI sidecar source integrity mismatch (recorded `{source_files_hash}`, computed `{expected_src_hash}`)"
            ));
        }

        Ok(Self {
            schema_version,
            crate_name,
            target_triple,
            crate_abi_hash,
            items,
            body_hashes,
            inline_dependents,
            source_files,
            inline_callee_files,
            source_files_hash,
            artifacts,
        })
    }

    /// Atomically persists this sidecar to `path` via temp-sibling write + rename.
    ///
    /// Fail-closed on every error: the (possibly partial) temporary file is removed and
    /// any previous sidecar at `path` is removed too, so a failed save never leaves an
    /// older baseline behind to vouch for artifacts it does not describe.
    /// A baseline with no bound artifact identity is never written (see
    /// [`DeltaAbiFingerprint::bind_artifacts`]); any previous sidecar is removed instead.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let unbound = || -> Result<String, String> {
            if self.artifacts.is_empty() {
                return Err(
                    "refusing to save a delta ABI baseline with no bound artifact identity"
                        .to_string(),
                );
            }
            self.to_json_string()
        };
        let json = match unbound() {
            Ok(j) => j,
            Err(msg) => {
                return Err(match invalidate_delta_abi_sidecar(path) {
                    Ok(()) => msg,
                    Err(stale) => format!("{msg}; additionally {stale}"),
                });
            }
        };
        save_sidecar_bytes_with(path, json.as_bytes(), |f, bytes| f.write_all(bytes))
    }

    /// Atomically persists this sidecar using a pre-serialized [`Self::to_json_suffix_bytes`]
    /// payload, writing only the freshly-bound `artifacts` prefix + precomputed suffix.
    pub fn save_to_path_with_suffix(&self, path: &Path, json_suffix: &[u8]) -> Result<(), String> {
        let prefix = (|| -> Result<Vec<u8>, String> {
            if self.artifacts.is_empty() {
                return Err(
                    "refusing to save a delta ABI baseline with no bound artifact identity"
                        .to_string(),
                );
            }
            let mut buf = Vec::with_capacity(64 + self.artifacts.len() * 160);
            self.push_json_artifacts_prefix(&mut buf)?;
            Ok(buf)
        })();
        let prefix = match prefix {
            Ok(p) => p,
            Err(msg) => {
                return Err(match invalidate_delta_abi_sidecar(path) {
                    Ok(()) => msg,
                    Err(stale) => format!("{msg}; additionally {stale}"),
                });
            }
        };
        save_sidecar_bytes_with(path, &prefix, |f, pre| {
            f.write_all(pre)?;
            f.write_all(json_suffix)
        })
    }

    /// Persists this sidecar into `<dir>/.wz-delta-abi.json`.
    pub fn save_to_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        let path = delta_abi_sidecar_path(dir);
        self.save_to_path(&path)?;
        Ok(path)
    }

    /// Persists this sidecar into `<dir>/.wz-delta-abi.json` using a pre-serialized suffix.
    pub fn save_to_dir_with_suffix(&self, dir: &Path, json_suffix: &[u8]) -> Result<PathBuf, String> {
        let path = delta_abi_sidecar_path(dir);
        self.save_to_path_with_suffix(&path, json_suffix)?;
        Ok(path)
    }

    /// Loads and integrity-verifies a sidecar from `path`.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read delta ABI sidecar `{}`: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    /// Loads and integrity-verifies `<dir>/.wz-delta-abi.json`.
    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        Self::load_from_path(&delta_abi_sidecar_path(dir))
    }
}

/// Returns `<dir>/.wz-delta-abi.json`.
pub fn delta_abi_sidecar_path(dir: &Path) -> PathBuf {
    dir.join(DELTA_ABI_SIDECAR_FILENAME)
}

/// Removes the baseline sidecar at `path` so no later delta can verify against it.
///
/// Must run BEFORE a full compile that supersedes the baseline starts producing
/// artifacts: from then on the old sidecar may describe a layout the on-disk artifacts
/// no longer have, and a later save of the new baseline can still fail (or the process
/// can die first). `Ok` means no loadable sidecar remains (missing, under a non-directory,
/// or itself a directory, so never loadable); `Err` means a stale baseline is still
/// present and the caller must not produce artifacts that contradict it.
pub fn invalidate_delta_abi_sidecar(path: &Path) -> Result<(), String> {
    use std::io::ErrorKind::{NotADirectory, NotFound};
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if matches!(e.kind(), NotFound | NotADirectory) => Ok(()),
        Err(e) => match fs::symlink_metadata(path) {
            Err(m) if matches!(m.kind(), NotFound | NotADirectory) => Ok(()),
            Ok(m) if m.is_dir() => Ok(()),
            _ => Err(format!(
                "failed to invalidate stale delta ABI sidecar `{}`: {e}",
                path.display()
            )),
        },
    }
}

/// Removes `<dir>/.wz-delta-abi.json`; see [`invalidate_delta_abi_sidecar`].
pub fn invalidate_delta_abi_baseline(dir: &Path) -> Result<(), String> {
    invalidate_delta_abi_sidecar(&delta_abi_sidecar_path(dir))
}

/// Temp-sibling write + rename of sidecar `bytes` to `path` through `write` (a seam so
/// tests can inject a write that fails partway). On any failure both the temporary
/// file and the previous sidecar at `path` are removed (best effort, reported).
pub(crate) fn save_sidecar_bytes_with(
    path: &Path,
    bytes: &[u8],
    write: impl FnOnce(&mut fs::File, &[u8]) -> std::io::Result<()>,
) -> Result<(), String> {
    /// Removes the temporary sibling on drop unless the rename committed it.
    struct TmpGuard(Option<PathBuf>);
    impl Drop for TmpGuard {
        fn drop(&mut self) {
            if let Some(p) = self.0.take() {
                let _ = fs::remove_file(p);
            }
        }
    }

    let attempt = || -> Result<(), String> {
        let counter = SIDECAR_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            "{}.tmp.{}.{counter}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(DELTA_ABI_SIDECAR_FILENAME),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let write_err = |e: std::io::Error| {
            format!(
                "failed to write temporary delta ABI sidecar `{}`: {e}",
                tmp_path.display()
            )
        };
        let mut f = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(|dir_err| {
                        format!(
                            "failed to create delta ABI sidecar dir `{}`: {dir_err}",
                            parent.display()
                        )
                    })?;
                }
                fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)
                    .map_err(write_err)?
            }
            Err(e) => return Err(write_err(e)),
        };
        let mut guard = TmpGuard(Some(tmp_path.clone()));
        write(&mut f, bytes).map_err(write_err)?;
        drop(f);
        fs::rename(&tmp_path, path).map_err(|e| {
            format!(
                "failed to commit delta ABI sidecar `{}`: {e}",
                path.display()
            )
        })?;
        guard.0 = None;
        Ok(())
    };

    attempt().map_err(|msg| match invalidate_delta_abi_sidecar(path) {
        Ok(()) => msg,
        Err(stale) => format!("{msg}; additionally {stale}"),
    })
}

/// Verifies that `current` matches the persisted `baseline` ABI/signature/layout
/// fingerprint. Fails closed on ANY mismatch (added/removed item, changed struct/enum/union
/// layout, changed function signature/ABI/attributes, changed const/static/closure,
/// or changed `#[inline]`/generic/`const fn` body).
pub fn verify_abi_fingerprint(
    baseline: &DeltaAbiFingerprint,
    current: &DeltaAbiFingerprint,
) -> Result<(), DeltaFallbackReason> {
    if baseline.schema_version != current.schema_version {
        return Err(DeltaFallbackReason::BaselineUnavailable(format!(
            "ABI sidecar schema_version mismatch: baseline={}, current={}",
            baseline.schema_version, current.schema_version
        )));
    }
    if baseline.crate_name != current.crate_name {
        return Err(DeltaFallbackReason::SignatureChanged(format!(
            "crate name changed: baseline=`{}`, current=`{}`",
            baseline.crate_name, current.crate_name
        )));
    }
    if baseline.target_triple != current.target_triple {
        return Err(DeltaFallbackReason::SignatureChanged(format!(
            "target triple changed: baseline=`{}`, current=`{}`",
            baseline.target_triple, current.target_triple
        )));
    }

    for (key, cur_hash) in &current.items {
        match baseline.items.get(key) {
            None => {
                return Err(DeltaFallbackReason::NewMonoItem(format!(
                    "new item `{key}` added since baseline"
                )));
            }
            Some(base_hash) if base_hash != cur_hash => {
                return Err(item_mismatch_reason(key, base_hash, cur_hash));
            }
            Some(_) => {}
        }
    }
    for key in baseline.items.keys() {
        if !current.items.contains_key(key) {
            return Err(DeltaFallbackReason::SignatureChanged(format!(
                "item `{key}` removed since baseline"
            )));
        }
    }

    if baseline.crate_abi_hash != current.crate_abi_hash {
        return Err(DeltaFallbackReason::SignatureChanged(format!(
            "crate ABI hash mismatch: baseline=`{}`, current=`{}`",
            baseline.crate_abi_hash, current.crate_abi_hash
        )));
    }

    Ok(())
}

fn item_class_of(digest: &str) -> &str {
    digest.split_once(':').map_or("", |(class, _)| class)
}

/// Maps a changed item digest onto the closest §7.4 fallback reason using the
/// class tag recorded in the digest.
fn item_mismatch_reason(key: &str, base_hash: &str, cur_hash: &str) -> DeltaFallbackReason {
    let base_class = item_class_of(base_hash);
    let cur_class = item_class_of(cur_hash);
    if base_class == ITEM_CLASS_LAYOUT || cur_class == ITEM_CLASS_LAYOUT {
        DeltaFallbackReason::LayoutChanged(format!("type/data layout changed for item `{key}`"))
    } else if base_class == ITEM_CLASS_MONO || cur_class == ITEM_CLASS_MONO {
        DeltaFallbackReason::NewMonoItem(format!("mono item `{key}` changed since baseline"))
    } else {
        DeltaFallbackReason::SignatureChanged(format!(
            "signature/ABI/attribute/inline-body changed for item `{key}`"
        ))
    }
}

fn is_fn_scoped_use(tcx: TyCtxt<'_>, local_def_id: LocalDefId) -> bool {
    let mut cur = local_def_id;
    while let Some(parent) = tcx.opt_local_parent(cur) {
        match tcx.def_kind(parent) {
            DefKind::Fn
            | DefKind::AssocFn
            | DefKind::Closure
            | DefKind::SyntheticCoroutineBody => return true,
            DefKind::Mod => return false,
            _ => cur = parent,
        }
    }
    false
}

fn item_class_for_def(tcx: TyCtxt<'_>, local_def_id: LocalDefId, def_kind: DefKind) -> &'static str {
    match def_kind {
        DefKind::Struct
        | DefKind::Enum
        | DefKind::Union
        | DefKind::TyAlias
        | DefKind::AssocTy
        | DefKind::OpaqueTy
        | DefKind::ForeignTy
        | DefKind::Static { .. }
        | DefKind::Const { .. }
        | DefKind::AssocConst { .. }
        | DefKind::AnonConst => ITEM_CLASS_LAYOUT,
        DefKind::Closure | DefKind::SyntheticCoroutineBody => ITEM_CLASS_MONO,
        DefKind::Use
            if !tcx.visibility(local_def_id).is_public()
                && is_fn_scoped_use(tcx, local_def_id) =>
        {
            ITEM_CLASS_MONO
        }
        _ => ITEM_CLASS_SIG,
    }
}

fn canonical_item_key(tcx: TyCtxt<'_>, local_def_id: LocalDefId) -> String {
    let def_id = local_def_id.to_def_id();
    let dph = tcx.def_path_hash(def_id);
    let (lo, hi) = dph.0.split();
    format!(
        "{}#{:016x}{:016x}",
        tcx.def_path_str(local_def_id),
        lo.as_u64(),
        hi.as_u64()
    )
}

fn update_tagged_str(hasher: &mut blake3::Hasher, tag: &[u8], val: &str) {
    hasher.update(tag);
    hasher.update(&(val.len() as u64).to_le_bytes());
    hasher.update(val.as_bytes());
}

/// Hashes `value` using rustc's span-free `StableHash` so every `DefId` is hashed via
/// its stable `DefPathHash` (never unstable `DefIndex` numbers) and all `Span`s are skipped.
fn hash_stable_tagged<T: StableHash>(
    hasher: &mut blake3::Hasher,
    tag: &[u8],
    tcx: TyCtxt<'_>,
    value: &T,
) {
    let fp: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
        let mut sh = StableHasher::new();
        hcx.while_hashing_spans(false, |hcx| {
            value.stable_hash(hcx, &mut sh);
        });
        sh.finish()
    });
    let (lo, hi) = fp.split();
    hasher.update(tag);
    hasher.update(&lo.as_u64().to_le_bytes());
    hasher.update(&hi.as_u64().to_le_bytes());
}

fn hash_generics_and_clauses<'tcx>(
    hasher: &mut blake3::Hasher,
    tcx: TyCtxt<'tcx>,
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
    let _ = write!(
        fmt_buf,
        "];req_mono={}",
        generics.requires_monomorphization(tcx),
    );
    update_tagged_str(hasher, b"GEN:", fmt_buf);
    let clauses = tcx.clauses_of(local_def_id);
    hasher.update(&(clauses.clauses.len() as u64).to_le_bytes());
    for (clause, _span) in clauses.clauses {
        hash_stable_tagged(hasher, b"CL:", tcx, clause);
    }
}

fn hash_codegen_fn_attrs<'tcx>(
    hasher: &mut blake3::Hasher,
    tcx: TyCtxt<'tcx>,
    local_def_id: LocalDefId,
) {
    let attrs = tcx.codegen_fn_attrs(local_def_id);
    hash_stable_tagged(hasher, b"CFA:", tcx, attrs);
}

fn is_inline_exposed(inline: InlineAttr) -> bool {
    matches!(
        inline,
        InlineAttr::Hint | InlineAttr::Always | InlineAttr::Force { .. }
    )
}

/// Computes a fast, span-independent BLAKE3 hex hash of a function/closure HIR body
/// using rustc's `StableHash` with `hash_spans = false`. Avoids forcing `optimized_mir`
/// during warm delta diffing.
fn hash_hir_body(tcx: TyCtxt<'_>, body: &rustc_hir::Body<'_>) -> String {
    let fp: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
        let mut sh = StableHasher::new();
        hcx.while_hashing_spans(false, |hcx| {
            body.stable_hash(hcx, &mut sh);
        });
        sh.finish()
    });
    let (lo, hi) = fp.split();
    format!("{:016x}{:016x}", lo.as_u64(), hi.as_u64())
}

fn hash_hir_attrs(tcx: TyCtxt<'_>, attrs: &[rustc_attr_ir::Attribute]) -> String {
    let fp: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
        let mut sh = StableHasher::new();
        hcx.while_hashing_spans(false, |hcx| {
            attrs.stable_hash(hcx, &mut sh);
        });
        sh.finish()
    });
    let (lo, hi) = fp.split();
    format!("{:016x}{:016x}", lo.as_u64(), hi.as_u64())
}

/// Returns `true` when `check` is one of the synthetic inner `#![allow(...)]` lint
/// entries prepended to a speculatively pruned leaf module file. Outer attributes
/// written in the parent file have `attr_span` outside `inner_sf_start` and are never
/// stripped.
#[cfg(wz_rustc_1_101_plus)]
fn is_synthetic_prune_lint(
    tcx: TyCtxt<'_>,
    inner_sf_start: BytePos,
    check: &rustc_attr_ir::lint::LintCheck,
) -> bool {
    if !matches!(check.kind, rustc_attr_ir::lint::LintCheckKind::Allow) || check.reason.is_some() {
        return false;
    }
    let sm = tcx.sess.source_map();
    let sf = sm.lookup_source_file(check.attr_span.lo());
    if sf.start_pos != inner_sf_start {
        return false;
    }
    let expected = crate::pruning_loader::PRUNED_FILE_ALLOW_ATTR.trim_end();
    sm.span_to_snippet(check.attr_span)
        .is_ok_and(|snip| snip == expected)
}

#[cfg(wz_rustc_1_101_plus)]
fn hash_hir_attrs_for_pruned_mod(
    tcx: TyCtxt<'_>,
    attrs: &[rustc_attr_ir::Attribute],
    inner_sf_start: BytePos,
) -> String {
    let mut filtered = Vec::with_capacity(attrs.len());
    for attr in attrs {
        if let rustc_attr_ir::Attribute::Parsed(rustc_attr_ir::AttributeKind::LintCheck(checks)) =
            attr
        {
            let kept: rustc_data_structures::thin_vec::ThinVec<_> = checks
                .iter()
                .filter(|c| !is_synthetic_prune_lint(tcx, inner_sf_start, c))
                .cloned()
                .collect();
            if !kept.is_empty() {
                filtered.push(rustc_attr_ir::Attribute::Parsed(
                    rustc_attr_ir::AttributeKind::LintCheck(kept),
                ));
            }
        } else {
            filtered.push(attr.clone());
        }
    }
    hash_hir_attrs(tcx, &filtered)
}

#[cfg(not(wz_rustc_1_101_plus))]
fn hash_hir_attrs_for_pruned_mod(
    tcx: TyCtxt<'_>,
    attrs: &[rustc_attr_ir::Attribute],
    _inner_sf_start: BytePos,
) -> String {
    hash_hir_attrs(tcx, attrs)
}

fn out_of_line_mod_info(tcx: TyCtxt<'_>, local_def_id: LocalDefId) -> Option<(PathBuf, BytePos)> {
    if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
        && let rustc_hir::ItemKind::Mod(_, module) = item.kind
    {
        let sm = tcx.sess.source_map();
        let def_sf = sm.lookup_source_file(tcx.def_span(local_def_id).lo());
        let inner_sf = sm.lookup_source_file(module.spans.inner_span.lo());
        if def_sf.start_pos != inner_sf.start_pos {
            return match &inner_sf.name {
                FileName::Real(real) => real
                    .local_path()
                    .map(|p| (p.to_path_buf(), inner_sf.start_pos)),
                _ => None,
            };
        }
    }
    None
}

/// Computes the structural/ABI/layout/inline-body digest for a single local definition.
/// Uses span-free HIR body hashing so warm changed-file diffs never force `optimized_mir`;
/// baseline full compiles only query `optimized_mir` when MIR inlining is enabled
/// (at `-O0`, `#[inline]`/generic/const/naked/closure bodies are already folded directly
/// into `items`, so skipping `optimized_mir` is 100% sound).
fn compute_item_digest<'tcx>(
    tcx: TyCtxt<'tcx>,
    local_def_id: LocalDefId,
    key: &str,
    cwd: Option<&Path>,
    body_hashes: &mut BTreeMap<String, String>,
    mut inline_sets: Option<&mut BTreeMap<String, BTreeSet<String>>>,
    pruned_files: Option<&HashSet<PathBuf>>,
    fmt_buf: &mut String,
) -> String {
    let def_id = local_def_id.to_def_id();
    let def_kind = tcx.def_kind(local_def_id);
    let is_foreign = tcx.is_foreign_item(def_id);

    let mut h = blake3::Hasher::new();
    fmt_buf.clear();
    let _ = write!(fmt_buf, "{def_kind:?}");
    update_tagged_str(&mut h, b"K:", fmt_buf);
    let def_path = key.rsplit_once('#').map_or(key, |(p, _)| p);
    update_tagged_str(&mut h, b"P:", def_path);
    h.update(&[u8::from(is_foreign)]);

    match def_kind {
        DefKind::Struct | DefKind::Enum | DefKind::Union => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            let adt = tcx.adt_def(def_id);
            fmt_buf.clear();
            let _ = write!(fmt_buf, "{:?}", adt.repr());
            update_tagged_str(&mut h, b"REPR:", fmt_buf);
            for (vidx, variant) in adt.variants().iter_enumerated() {
                fmt_buf.clear();
                let _ = write!(
                    fmt_buf,
                    "{}:{}:{:?}",
                    vidx.as_u32(),
                    variant.name,
                    variant.ctor_kind()
                );
                update_tagged_str(&mut h, b"VAR:", fmt_buf);
                hash_stable_tagged(&mut h, b"DISCR:", tcx, &variant.discr);
                for field in &variant.fields {
                    let fty = tcx.type_of(field.did).skip_binder();
                    update_tagged_str(&mut h, b"FLDN:", field.name.as_str());
                    hash_stable_tagged(&mut h, b"FLDT:", tcx, &fty);
                }
            }
            let generics = tcx.generics_of(local_def_id);
            if !generics.requires_monomorphization(tcx) {
                let norm_ty = tcx.normalize_erasing_regions(
                    TypingEnv::fully_monomorphized(),
                    tcx.type_of(def_id).instantiate_identity(),
                );
                if let Ok(layout) =
                    tcx.layout_of(TypingEnv::fully_monomorphized().as_query_input(norm_ty))
                {
                    fmt_buf.clear();
                    let _ = write!(
                        fmt_buf,
                        "sz={};align={};repr={:?};fields={:?};variants={:?}",
                        layout.size.bytes(),
                        layout.align.bytes(),
                        layout.backend_repr,
                        layout.fields,
                        layout.variants,
                    );
                    update_tagged_str(&mut h, b"LAY:", fmt_buf);
                }
            }
        }
        DefKind::TyAlias => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            let ty = tcx.type_of(def_id).skip_binder();
            hash_stable_tagged(&mut h, b"TY:", tcx, &ty);
        }
        DefKind::AssocTy => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            if tcx.defaultness(def_id).has_value() {
                let ty = tcx.type_of(def_id).skip_binder();
                hash_stable_tagged(&mut h, b"ATY:", tcx, &ty);
            }
        }
        DefKind::OpaqueTy => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            let ty = tcx.type_of(def_id).skip_binder();
            hash_stable_tagged(&mut h, b"OPQ:", tcx, &ty);
        }
        DefKind::ForeignTy => {
            update_tagged_str(&mut h, b"FTY:", def_path);
        }
        DefKind::Trait | DefKind::TraitAlias => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            if def_kind == DefKind::Trait {
                let tdef = tcx.trait_def(def_id);
                fmt_buf.clear();
                let _ = write!(fmt_buf, "{:?}:{:?}", tdef.safety, tdef.has_auto_impl);
                update_tagged_str(&mut h, b"TR:", fmt_buf);
                for &assoc_did in tcx.associated_item_def_ids(def_id) {
                    update_tagged_str(&mut h, b"TA:", &tcx.def_path_str(assoc_did));
                }
            }
        }
        DefKind::Impl { of_trait } => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            h.update(&[u8::from(of_trait)]);
            let self_ty = tcx.type_of(def_id).skip_binder();
            hash_stable_tagged(&mut h, b"IMP:", tcx, &self_ty);
            if of_trait {
                let tref = tcx.impl_trait_ref(def_id).skip_binder();
                hash_stable_tagged(&mut h, b"ITR:", tcx, &tref);
            }
            for &assoc_did in tcx.associated_item_def_ids(def_id) {
                update_tagged_str(&mut h, b"IA:", &tcx.def_path_str(assoc_did));
            }
        }
        DefKind::Fn | DefKind::AssocFn => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            let sig = tcx.anonymize_bound_vars(tcx.fn_sig(def_id).skip_binder());
            hash_stable_tagged(&mut h, b"SIG:", tcx, &sig);
            hash_codegen_fn_attrs(&mut h, tcx, local_def_id);
            let is_const = tcx.is_const_fn(def_id);
            h.update(&[u8::from(is_const)]);

            let generics = tcx.generics_of(local_def_id);
            let is_generic = generics.requires_monomorphization(tcx);
            let attrs = tcx.codegen_fn_attrs(def_id);
            let inline_exposed = is_inline_exposed(attrs.inline);
            let is_naked = attrs.flags.contains(CodegenFnAttrFlags::NAKED);

            if !is_foreign && !is_generic {
                let inst = Instance::mono(tcx, def_id);
                update_tagged_str(&mut h, b"SYM:", tcx.symbol_name(inst).name);
                if let Ok(fn_abi) = tcx.fn_abi_of_instance(
                    TypingEnv::fully_monomorphized().as_query_input((inst, ty::List::empty())),
                ) {
                    fmt_buf.clear();
                    let _ = write!(
                        fmt_buf,
                        "conv={:?};var={};unwind={};ret={:?};args=[",
                        fn_abi.conv,
                        fn_abi.c_variadic,
                        fn_abi.can_unwind,
                        (&fn_abi.ret.mode, fn_abi.ret.layout.size.bytes()),
                    );
                    for (idx, a) in fn_abi.args.iter().enumerate() {
                        if idx > 0 {
                            fmt_buf.push_str(", ");
                        }
                        let _ = write!(fmt_buf, "{:?}", (&a.mode, a.layout.size.bytes()));
                    }
                    fmt_buf.push(']');
                    update_tagged_str(&mut h, b"ABI:", fmt_buf);
                }
            }

            if !is_foreign && let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id) {
                let body_digest = hash_hir_body(tcx, hir_body);
                if inline_exposed || is_generic || is_const || is_naked {
                    // Structural / inline-exposed / generic / const / naked body:
                    // fold directly into the ABI hash so ANY edit forces a full compile.
                    update_tagged_str(&mut h, b"SBODY:", &body_digest);
                } else {
                    // Plain monomorphic non-inline body: record separately so body-only edits
                    // preserve `crate_abi_hash` while letting us identify modified functions.
                    body_hashes.insert(key.to_string(), body_digest);
                }
            }
        }
        DefKind::Static { .. } => {
            let ty = tcx.type_of(def_id).skip_binder();
            hash_stable_tagged(&mut h, b"STY:", tcx, &ty);
            hash_codegen_fn_attrs(&mut h, tcx, local_def_id);
            h.update(&[u8::from(tcx.is_mutable_static(def_id))]);
            if !is_foreign {
                if let Ok(alloc) = tcx.eval_static_initializer(def_id) {
                    let inner = alloc.inner();
                    h.update(b"SALLOC:");
                    h.update(&(inner.len() as u64).to_le_bytes());
                    h.update(
                        inner.inspect_with_uninit_and_ptr_outside_interpreter(0..inner.len()),
                    );
                }
                if tcx.is_mir_available(def_id) {
                    hash_stable_tagged(&mut h, b"SMIR:", tcx, tcx.mir_for_ctfe(def_id));
                }
            }
        }
        DefKind::Const { .. } | DefKind::AssocConst { .. } => {
            hash_generics_and_clauses(&mut h, tcx, local_def_id, fmt_buf);
            let ty = tcx.type_of(def_id).skip_binder();
            hash_stable_tagged(&mut h, b"CTY:", tcx, &ty);
            if !is_foreign
                && tcx.hir_maybe_body_owned_by(local_def_id).is_some()
                && tcx.is_mir_available(def_id)
            {
                hash_stable_tagged(&mut h, b"CMIR:", tcx, tcx.mir_for_ctfe(def_id));
            }
        }
        DefKind::AnonConst => {
            if tcx.hir_maybe_body_owned_by(local_def_id).is_some()
                && tcx.is_mir_available(def_id)
            {
                hash_stable_tagged(&mut h, b"ACMIR:", tcx, tcx.mir_for_ctfe(def_id));
            }
        }
        DefKind::Closure | DefKind::SyntheticCoroutineBody => {
            let ty = tcx.type_of(def_id).skip_binder();
            hash_stable_tagged(&mut h, b"CLTY:", tcx, &ty);
            if let Some(hir_body) = tcx.hir_maybe_body_owned_by(local_def_id) {
                let body_digest = hash_hir_body(tcx, hir_body);
                update_tagged_str(&mut h, b"CLMIR:", &body_digest);
            }
        }
        DefKind::GlobalAsm => {
            if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id) {
                hash_stable_tagged(&mut h, b"GASM:", tcx, item);
            }
        }
        DefKind::Use => {
            hash_stable_tagged(&mut h, b"UVIS:", tcx, &tcx.visibility(def_id));
            #[cfg(wz_rustc_1_100_plus)]
            if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
                && let rustc_hir::ItemKind::Use(tree) = item.kind
            {
                let fp: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
                    let mut sh = StableHasher::new();
                    hcx.while_hashing_spans(false, |hcx| {
                        tree.stable_hash(hcx, &mut sh);
                    });
                    sh.finish()
                });
                let (lo, hi) = fp.split();
                h.update(b"UTREE:");
                h.update(&lo.as_u64().to_le_bytes());
                h.update(&hi.as_u64().to_le_bytes());
            }
            #[cfg(not(wz_rustc_1_100_plus))]
            if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
                && let rustc_hir::ItemKind::Use(path, kind) = item.kind
            {
                let fp: Fingerprint = tcx.with_stable_hashing_context(|mut hcx| {
                    let mut sh = StableHasher::new();
                    hcx.while_hashing_spans(false, |hcx| {
                        path.stable_hash(hcx, &mut sh);
                        kind.stable_hash(hcx, &mut sh);
                    });
                    sh.finish()
                });
                let (lo, hi) = fp.split();
                h.update(b"UTREE:");
                h.update(&lo.as_u64().to_le_bytes());
                h.update(&hi.as_u64().to_le_bytes());
            }
        }
        DefKind::ExternCrate => {
            hash_stable_tagged(&mut h, b"ECVIS:", tcx, &tcx.visibility(def_id));
            if let rustc_hir::Node::Item(item) = tcx.hir_node_by_def_id(local_def_id)
                && let rustc_hir::ItemKind::ExternCrate(orig, ident) = item.kind
            {
                let orig_s = orig.map(|s| s.to_ident_string()).unwrap_or_default();
                update_tagged_str(&mut h, b"EC:", &format!("{orig_s}:{}", ident.as_str()));
            }
        }
        DefKind::Mod => {
            hash_stable_tagged(&mut h, b"MVIS:", tcx, &tcx.visibility(def_id));
            let hir_id = tcx.local_def_id_to_hir_id(local_def_id);
            let attrs = tcx.hir_attrs(hir_id);
            let attrs_hash = if let Some((mod_path, inner_sf_start)) =
                out_of_line_mod_info(tcx, local_def_id)
            {
                let canon = resolve_session_path(cwd, &mod_path);
                let rel_mod = cwd
                    .and_then(|root| {
                        let root_canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
                        canon
                            .strip_prefix(&root_canon)
                            .or_else(|_| canon.strip_prefix(root))
                            .ok()
                    })
                    .unwrap_or(canon.as_path());
                update_tagged_str(&mut h, b"MFILE:", &rel_mod.to_string_lossy().replace('\\', "/"));
                if pruned_files.is_some_and(|pf| pf.contains(&canon)) {
                    // Strip only the exact synthetic `#![allow(...)]` span prepended to the
                    // pruned leaf file; every outer attribute in the parent file (including
                    // `#[macro_use]`, `#[deprecated]`, `#[doc(hidden)]`, `#[no_implicit_prelude]`,
                    // and `#[allow/warn/deny/forbid(...)]`) stays in the hash.
                    hash_hir_attrs_for_pruned_mod(tcx, attrs, inner_sf_start)
                } else {
                    hash_hir_attrs(tcx, attrs)
                }
            } else {
                hash_hir_attrs(tcx, attrs)
            };
            update_tagged_str(&mut h, b"MATTRS:", &attrs_hash);
        }
        _ => {}
    }

    if let Some(sets) = inline_sets.as_deref_mut()
        && matches!(def_kind, DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
        && !is_foreign
        && tcx.hir_maybe_body_owned_by(local_def_id).is_some()
        && tcx.is_mir_available(def_id)
    {
        record_inline_dependents(tcx, key, tcx.optimized_mir(def_id), sets);
    }

    let class = item_class_for_def(tcx, local_def_id, def_kind);
    format!("{class}:{}", hex_of(h.finalize().as_bytes()))
}

fn collect_all_local_defs(tcx: TyCtxt<'_>) -> Vec<LocalDefId> {
    let mut all_defs: Vec<LocalDefId> = Vec::new();
    let mut seen: FxHashSet<LocalDefId> = FxHashSet::default();
    for def_id in tcx.hir_crate_items(()).definitions() {
        if seen.insert(def_id) {
            all_defs.push(def_id);
        }
    }
    for def_id in tcx.hir_body_owners() {
        if seen.insert(def_id) {
            all_defs.push(def_id);
        }
    }
    all_defs
}

fn collect_local_source_files(
    tcx: TyCtxt<'_>,
    cwd: Option<&Path>,
    hashed_files: &FxHashMap<PathBuf, Option<(u64, String)>>,
    mut out_modules: Option<&mut BTreeSet<PathBuf>>,
) -> BTreeMap<String, String> {
    let mut source_files: BTreeMap<String, String> = BTreeMap::new();
    for sf in tcx.sess.source_map().files().iter() {
        if sf.cnum != LOCAL_CRATE {
            continue;
        }
        if let FileName::Real(real) = &sf.name
            && let Some(local_path) = real.local_path()
        {
            let canon = resolve_session_path(cwd, local_path);
            if let Some(mods) = out_modules.as_deref_mut() {
                mods.insert(canon.clone());
            }
            let key = canon.to_string_lossy().into_owned();
            if source_files.contains_key(&key) {
                continue;
            }
            let digest = if let Some(cached) = hashed_files.get(&canon) {
                match cached {
                    Some((sz, h)) => format!("{sz}:{h}"),
                    None => "absent".to_string(),
                }
            } else if let Some(src) = sf.src.as_deref()
                && fs::metadata(&canon).is_ok_and(|m| m.len() == src.len() as u64)
            {
                let h = blake3::hash(src.as_bytes()).to_hex().to_string();
                format!("{}:{h}", src.len())
            } else {
                match hash_file(&canon) {
                    Ok((sz, h)) => format!("{sz}:{h}"),
                    Err(_) => "absent".to_string(),
                }
            };
            source_files.insert(key, digest);
        }
    }
    source_files
}

/// Computes the deterministic BLAKE3 ABI/signature/layout/inline-body fingerprint
/// for the entire local crate.
pub fn compute_crate_abi_fingerprint<'tcx>(tcx: TyCtxt<'tcx>) -> DeltaAbiFingerprint {
    rustc_middle::ty::print::with_no_trimmed_paths!(compute_crate_abi_fingerprint_inner(
        tcx, None, None
    ))
}

/// Computes both the crate ABI fingerprint and the `whizzler-inputs-v2` record in a
/// single pass over `tcx.sess.file_depinfo` and `source_map()`, reading/canonicalizing
/// each local source and tracked non-module file at most once.
pub fn compute_driver_baseline<'tcx>(tcx: TyCtxt<'tcx>) -> (DeltaAbiFingerprint, String) {
    rustc_middle::ty::print::with_no_trimmed_paths!({
        let mut dep_stamps: BTreeMap<PathBuf, String> = BTreeMap::new();
        let mut local_modules: BTreeSet<PathBuf> = BTreeSet::new();
        let fingerprint = compute_crate_abi_fingerprint_inner(
            tcx,
            Some(&mut dep_stamps),
            Some(&mut local_modules),
        );
        let inputs_record = render_driver_inputs_record_with_precomputed(
            tcx,
            Some(&local_modules),
            Some(&dep_stamps),
        );
        (fingerprint, inputs_record)
    })
}

fn compute_crate_abi_fingerprint_inner<'tcx>(
    tcx: TyCtxt<'tcx>,
    mut driver_dep_reads: Option<&mut BTreeMap<PathBuf, String>>,
    out_modules: Option<&mut BTreeSet<PathBuf>>,
) -> DeltaAbiFingerprint {
    let crate_name = tcx.crate_name(LOCAL_CRATE).as_str().to_string();
    let target_triple = tcx.sess.opts.target_triple.tuple().to_string();
    let cwd = std::env::current_dir().ok();

    let all_defs = collect_all_local_defs(tcx);
    let mut items = BTreeMap::new();
    let mut body_hashes = BTreeMap::new();
    let mut inline_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut key_to_def: FxHashMap<String, LocalDefId> =
        FxHashMap::with_capacity_and_hasher(all_defs.len(), Default::default());
    let mut fmt_buf = String::with_capacity(256);

    // Rustc's MIR `Inline` pass is enabled if:
    // - `-Zmir-enable-passes=+Inline` is present (fail-closed if any `("Inline", true)` appears),
    // - `-Zinline-mir=yes` is set, or
    // - `-Zinline-mir=no` is NOT set AND (`mir_opt_level >= 3`, or `mir_opt_level >= 2` with
    //   `opt-level != 0`).
    // When MIR `Inline` is disabled, all `#[inline]`/`#[inline(always)]`/generic/const/naked/
    // closure bodies are already folded directly into `items` (`SBODY:`/`CLMIR:`), so skipping
    // `tcx.optimized_mir` on every local def is 100% sound.
    let mir_inline_explicit_on = tcx
        .sess
        .opts
        .unstable_opts
        .mir_enable_passes
        .iter()
        .any(|(name, enabled)| *enabled && name == "Inline");
    let mir_inliner_enabled = mir_inline_explicit_on
        || tcx.sess.opts.unstable_opts.inline_mir == Some(true)
        || (tcx.sess.opts.unstable_opts.inline_mir != Some(false)
            && (tcx.sess.mir_opt_level() >= 3
                || (tcx.sess.mir_opt_level() >= 2
                    && tcx.sess.opts.optimize != rustc_session::config::OptLevel::No)));

    for local_def_id in all_defs {
        let key = canonical_item_key(tcx, local_def_id);
        key_to_def.insert(key.clone(), local_def_id);
        let digest = compute_item_digest(
            tcx,
            local_def_id,
            &key,
            cwd.as_deref(),
            &mut body_hashes,
            mir_inliner_enabled.then_some(&mut inline_sets),
            None,
            &mut fmt_buf,
        );
        items.insert(key, digest);
    }

    // Fold every tracked non-module file read (`include_str!`, `include_bytes!`, `include!`,
    // proc-macro tracked reads) into `items` so any change to an included file invalidates
    // `crate_abi_hash` and forces a full compile even when the driver skips preflight.
    // Cache `(size, blake3)` by canonical path so `collect_local_source_files` never reads
    // or hashes a file a second time.
    let mut dep_paths: BTreeSet<String> = BTreeSet::new();
    for sym in tcx.sess.file_depinfo.borrow().iter() {
        dep_paths.insert(sym.as_str().to_owned());
    }
    let mut hashed_files: FxHashMap<PathBuf, Option<(u64, String)>> =
        FxHashMap::with_capacity_and_hasher(dep_paths.len(), Default::default());
    for raw in dep_paths {
        let path = PathBuf::from(&raw);
        let key = format!("dep:{raw}");
        let resolved = resolve_session_path(cwd.as_deref(), &path);
        if let Some(reads) = driver_dep_reads.as_deref_mut() {
            let (digest, stamp, cached) = match hash_file_blake3_and_fnv1a(&resolved) {
                Ok((sz, h, fnv)) => {
                    let fnv_stamp = format!("{fnv:016x}-{sz}");
                    (
                        format!("{ITEM_CLASS_LAYOUT}:{sz}:{h}"),
                        fnv_stamp,
                        Some((sz, h)),
                    )
                }
                Err(_) => (
                    format!("{ITEM_CLASS_LAYOUT}:absent"),
                    "absent".to_string(),
                    None,
                ),
            };
            items.insert(key, digest);
            reads.insert(resolved.clone(), stamp);
            hashed_files.insert(resolved, cached);
        } else {
            let (digest, cached) = match hash_file(&resolved) {
                Ok((sz, h)) => (format!("{ITEM_CLASS_LAYOUT}:{sz}:{h}"), Some((sz, h))),
                Err(_) => (format!("{ITEM_CLASS_LAYOUT}:absent"), None),
            };
            items.insert(key, digest);
            hashed_files.insert(resolved, cached);
        }
    }

    let mut inline_callee_files: BTreeSet<String> = BTreeSet::new();
    let inline_dependents: BTreeMap<String, Vec<String>> = if inline_sets.is_empty() {
        BTreeMap::new()
    } else {
        let mut sf_cache = SourceFileCache::new(tcx, cwd.as_deref());
        inline_sets
            .into_iter()
            .map(|(callee, callers)| {
                if let Some(&callee_def) = key_to_def.get(&callee)
                    && let Some(path) = sf_cache.canon_path_of_def(callee_def)
                {
                    inline_callee_files.insert(path.to_string_lossy().into_owned());
                }
                (callee, callers.into_iter().collect())
            })
            .collect()
    };

    let source_files =
        collect_local_source_files(tcx, cwd.as_deref(), &hashed_files, out_modules);
    let source_files_hash =
        DeltaAbiFingerprint::compute_source_files_hash(&source_files, &inline_callee_files);

    let crate_abi_hash = DeltaAbiFingerprint::compute_crate_abi_hash(
        DELTA_ABI_SCHEMA_VERSION,
        &crate_name,
        &target_triple,
        &items,
    );

    DeltaAbiFingerprint {
        schema_version: DELTA_ABI_SCHEMA_VERSION,
        crate_name,
        target_triple,
        crate_abi_hash,
        items,
        body_hashes,
        inline_dependents,
        source_files,
        inline_callee_files,
        source_files_hash,
        artifacts: Vec::new(),
    }
}

/// Records `caller_key` as an inline dependent of every crate-local callee whose
/// body the MIR inliner inlined into `body` (inlined scopes are recorded
/// transitively, so nested inlining is captured without a fixpoint).
fn record_inline_dependents<'tcx>(
    tcx: TyCtxt<'tcx>,
    caller_key: &str,
    body: &Body<'tcx>,
    inline_sets: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for scope in body.source_scopes.iter() {
        let Some((callee, _call_site)) = scope.inlined else {
            continue;
        };
        let Some(callee_local) = callee.def_id().as_local() else {
            continue;
        };
        let callee_key = canonical_item_key(tcx, callee_local);
        if callee_key == caller_key {
            continue;
        }
        inline_sets
            .entry(callee_key)
            .or_default()
            .insert(caller_key.to_string());
    }
}

/// Computes `<dir>/.wz-delta-abi.json` for the current crate, binds it to `artifacts`
/// (the outputs it describes) and persists it atomically.
pub fn record_delta_abi_baseline<'tcx>(
    tcx: TyCtxt<'tcx>,
    dir: &Path,
    artifacts: &[PathBuf],
) -> Result<DeltaAbiFingerprint, String> {
    let mut fp = compute_crate_abi_fingerprint(tcx);
    fp.bind_artifacts(artifacts)?;
    fp.save_to_dir(dir)?;
    Ok(fp)
}

fn is_implicit_extern_data(d: &wz_ir::DataObject) -> bool {
    d.bytes.is_empty()
        && d.relocs.is_empty()
        && d.linkage == Linkage::External
        && !d.name.is_empty()
}

pub(crate) fn collect_module_externs<'a>(
    module: &'a Module,
    explicit_extern_data: Option<&rustc_hash::FxHashSet<DataId>>,
) -> Vec<&'a str> {
    let mut externs: Vec<&'a str> = Vec::with_capacity(module.extern_funcs.len());
    let mut seen: HashSet<&'a str> = HashSet::new();
    for entry in &module.func_index {
        if let FuncEntry::Extern(ei) = *entry {
            let name = module.extern_funcs[ei as usize].name.as_str();
            if !name.is_empty() && seen.insert(name) {
                externs.push(name);
            }
        }
    }
    for d in &module.data_objects {
        let is_ext = match explicit_extern_data {
            Some(set) => set.contains(&d.id),
            None => is_implicit_extern_data(d),
        };
        if is_ext && !d.name.is_empty() && seen.insert(d.name.as_str()) {
            externs.push(d.name.as_str());
        }
    }
    externs
}

fn parse_verify_report_json(v: &serde_json::Value) -> SymbolVerifyReport {
    let vec_str = |k: &str| -> Vec<String> {
        v[k].as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(str::to_owned))
            .collect()
    };
    let unpatchable = v["unpatchable"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|pair| {
            let arr = pair.as_array()?;
            Some((arr.first()?.as_str()?.to_owned(), arr.get(1)?.as_str()?.to_owned()))
        })
        .collect();
    SymbolVerifyReport {
        has_slack_segment: v["has_slack_segment"].as_bool().unwrap_or(false),
        slack_capacity: v["slack_capacity"].as_u64().unwrap_or(0) as usize,
        present: vec_str("present"),
        missing: vec_str("missing"),
        unpatchable,
        unresolved_externs: vec_str("unresolved_externs"),
    }
}

/// Verifies that an emitted delta object's allocatable code/data footprint fits
/// within `base.slack_capacity()`. Fails closed on overflow.
fn emitted_object_alloc_footprint(obj_bytes: &[u8]) -> Option<usize> {
    let ru16 = |o: usize| -> Option<u16> { Some(u16::from_le_bytes(obj_bytes.get(o..o.checked_add(2)?)?.try_into().ok()?)) };
    let ru32 = |o: usize| -> Option<u32> { Some(u32::from_le_bytes(obj_bytes.get(o..o.checked_add(4)?)?.try_into().ok()?)) };
    let ru64 = |o: usize| -> Option<u64> { Some(u64::from_le_bytes(obj_bytes.get(o..o.checked_add(8)?)?.try_into().ok()?)) };
    let align_up = |v: usize, a: usize| -> usize { let m = a.saturating_sub(1); v.saturating_add(m) & !m };
    if obj_bytes.len() >= 64 && obj_bytes.get(0..4) == Some(b"\x7fELF".as_slice()) && obj_bytes[4] == 2 && obj_bytes[5] == 1 {
        let (e_shoff, e_shentsize, e_shnum) = (usize::try_from(ru64(40)?).ok()?, usize::from(ru16(58)?), usize::from(ru16(60)?));
        if e_shentsize < 64 || e_shnum.checked_mul(e_shentsize).and_then(|n| e_shoff.checked_add(n))? > obj_bytes.len() { return None; }
        let mut total = 0usize;
        for i in 0..e_shnum {
            let h = i.checked_mul(e_shentsize)?.checked_add(e_shoff)?;
            if (ru64(h.checked_add(8)?)? & 0x2) != 0 {
                let sz = usize::try_from(ru64(h.checked_add(32)?)?).ok()?;
                let al = usize::try_from(ru64(h.checked_add(48)?)?).ok().unwrap_or(1).clamp(1, 4096);
                total = align_up(total, al).saturating_add(sz);
            }
        }
        return Some(total);
    }
    if obj_bytes.len() >= 32 && obj_bytes.get(0..4) == Some(0xFEED_FACFu32.to_le_bytes().as_slice()) {
        let ncmds = usize::try_from(ru32(16)?).ok()?;
        if ncmds > obj_bytes.len().saturating_sub(32) / 8 { return None; }
        let (mut off, mut total) = (32usize, 0usize);
        for _ in 0..ncmds {
            let (cmd, cmdsize) = (ru32(off)?, usize::try_from(ru32(off.checked_add(4)?)?).ok()?);
            if cmdsize < 8 || off.checked_add(cmdsize)? > obj_bytes.len() { return None; }
            if cmd == 0x19 && cmdsize >= 72 {
                let nsects = usize::try_from(ru32(off.checked_add(64)?)?).ok()?;
                let mut so = off.checked_add(72)?;
                for _ in 0..nsects {
                    if so.checked_add(80)? > off.checked_add(cmdsize)? { return None; }
                    let sz = usize::try_from(ru64(so.checked_add(40)?)?).ok()?;
                    let al = 1usize.checked_shl(ru32(so.checked_add(52)?)?.min(12)).unwrap_or(1);
                    if (ru32(so.checked_add(64)?)? & 0x0200_0000) == 0 { total = align_up(total, al).saturating_add(sz); }
                    so = so.checked_add(80)?;
                }
            }
            off = off.checked_add(cmdsize)?;
        }
        return Some(total);
    }
    if obj_bytes.len() >= 20 && matches!(ru16(0)?, 0x8664 | 0xAA64) {
        let (nsects, mut off, mut total) = (usize::from(ru16(2)?), 20usize.checked_add(usize::from(ru16(16)?))?, 0usize);
        for _ in 0..nsects {
            let end = off.checked_add(40)?;
            if end > obj_bytes.len() { return None; }
            if (ru32(off.checked_add(36)?)? & 0x0200_0200) == 0 {
                let sz = usize::try_from(ru32(off.checked_add(8)?)?.max(ru32(off.checked_add(16)?)?)).ok()?;
                total = align_up(total, 16).saturating_add(sz);
            }
            off = end;
        }
        return Some(total);
    }
    None
}

pub fn verify_emitted_delta_fits_slack(
    obj_bytes: &[u8],
    _base: &BaseBinarySymbols,
    report: &mut SymbolVerifyReport,
) -> Result<(), DeltaFallbackReason> {
    let footprint = emitted_object_alloc_footprint(obj_bytes).unwrap_or(obj_bytes.len());
    if report.has_slack_segment && footprint > report.slack_capacity {
        report.unpatchable.push((
            "<delta-object>".to_string(),
            format!(
                "emitted code/data footprint ({footprint}B) exceeds slack capacity ({}B)",
                report.slack_capacity
            ),
        ));
    }
    if !report.is_patchable() {
        return Err(DeltaFallbackReason::SymbolNotPatchable(report.clone()));
    }
    Ok(())
}

fn verify_delta_ir_impl(
    module: &Module,
    explicit_extern_data: Option<&rustc_hash::FxHashSet<DataId>>,
    base: &BaseBinarySymbols,
) -> Result<SymbolVerifyReport, DeltaFallbackReason> {
    let lib = core_lib().map_err(DeltaFallbackReason::BaseBinaryUnreadable)?;
    let (is_wzcm, mod_bytes) = if let Some(ext_data) = explicit_extern_data {
        let b = encode_wz_module_parts_wire(
            "delta",
            module,
            ext_data,
            &Default::default(),
            &Default::default(),
            &Default::default(),
            &[],
            &[],
            None,
            false,
            false,
        )
        .map_err(DeltaFallbackReason::BaseBinaryUnreadable)?;
        (true, b)
    } else {
        (false, encode_module(module))
    };
    let v = lib
        .verify_delta(is_wzcm, &mod_bytes, base.as_bytes(), &[])
        .map_err(DeltaFallbackReason::BaseBinaryUnreadable)?;
    match v["status"].as_str().unwrap_or("") {
        "patchable" => Ok(parse_verify_report_json(&v["report"])),
        "no_dirty_functions" => Err(DeltaFallbackReason::NoDirtyFunctions),
        "base_binary_unreadable" => Err(DeltaFallbackReason::BaseBinaryUnreadable(
            v["error"].as_str().unwrap_or("unreadable base binary").to_owned(),
        )),
        "symbol_not_patchable" => Err(DeltaFallbackReason::SymbolNotPatchable(
            parse_verify_report_json(&v["report"]),
        )),
        other => Err(DeltaFallbackReason::BaseBinaryUnreadable(format!(
            "unexpected wz_core_verify_delta status `{other}`"
        ))),
    }
}

/// Verifies a lowered `wz_ir::Module` against an existing prepared base binary
/// using `wz_patcher::verify_patchable_symbols` and slack-capacity checks.
pub fn verify_delta_module_against_base(
    module: &Module,
    base_binary: &Path,
) -> Result<SymbolVerifyReport, DeltaFallbackReason> {
    let base = BaseBinarySymbols::open(base_binary)
        .map_err(|e| DeltaFallbackReason::BaseBinaryUnreadable(e.to_string()))?;
    verify_delta_module_against_symbols(module, &base)
}

/// Pure in-memory verification helper against a loaded `BaseBinarySymbols`.
/// Checks defined dirty functions, external functions, implicit external data
/// declarations, and slack-segment capacity.
pub fn verify_delta_module_against_symbols(
    module: &Module,
    base: &BaseBinarySymbols,
) -> Result<SymbolVerifyReport, DeltaFallbackReason> {
    verify_delta_ir_impl(module, None, base)
}

/// Pure in-memory verification helper for a full [`WzModule`] (explicitly including
/// both `module.extern_funcs` AND `wz_mod.extern_data`) against `BaseBinarySymbols`.
pub fn verify_delta_wz_module_against_symbols(
    wz_mod: &WzModule,
    base: &BaseBinarySymbols,
) -> Result<SymbolVerifyReport, DeltaFallbackReason> {
    verify_delta_ir_impl(&wz_mod.ir, Some(&wz_mod.extern_data), base)
}

/// Opens `base_binary` and verifies a full [`WzModule`] (including `extern_data`
/// and slack-capacity bounds) fail-closed.
pub fn verify_delta_wz_module_against_base(
    wz_mod: &WzModule,
    base_binary: &Path,
) -> Result<SymbolVerifyReport, DeltaFallbackReason> {
    let base = BaseBinarySymbols::open(base_binary)
        .map_err(|e| DeltaFallbackReason::BaseBinaryUnreadable(e.to_string()))?;
    verify_delta_wz_module_against_symbols(wz_mod, &base)
}

pub(crate) fn canonicalize_changed_set(changed_files: &[PathBuf]) -> HashSet<PathBuf> {
    let mut set = HashSet::new();
    for p in changed_files {
        set.insert(p.clone());
        if let Ok(canon) = fs::canonicalize(p) {
            set.insert(canon);
        }
    }
    set
}

/// Optional fast-path state passed by `whizzlerd-v2` so the baseline sidecar is loaded
/// only once per request, speculative body-pruned files fail closed if referenced, and
/// untouched `.rs` files already read by `PruningFileLoader` reuse their fingerprint-verified
/// raw-byte BLAKE3 digests without re-canonicalizing or re-reading from disk.
#[derive(Clone, Copy, Default)]
pub struct DeltaFastContext<'a> {
    pub preloaded_baseline: Option<&'a DeltaAbiFingerprint>,
    pub pruned_files: Option<&'a HashSet<PathBuf>>,
    pub read_digests: Option<&'a HashMap<PathBuf, (crate::pruning_loader::FileFingerprint, [u8; 32])>>,
}

/// Memoizes `SourceFile::start_pos -> canonical PathBuf` so `fs::canonicalize` runs at
/// most once per source file instead of once per `LocalDefId`.
struct SourceFileCache<'tcx> {
    tcx: TyCtxt<'tcx>,
    cwd: Option<PathBuf>,
    by_start_pos: FxHashMap<BytePos, Option<PathBuf>>,
    in_changed: FxHashMap<BytePos, bool>,
}

impl<'tcx> SourceFileCache<'tcx> {
    fn new(tcx: TyCtxt<'tcx>, cwd: Option<&Path>) -> Self {
        Self {
            tcx,
            cwd: cwd.map(Path::to_path_buf),
            by_start_pos: FxHashMap::default(),
            in_changed: FxHashMap::default(),
        }
    }

    fn canon_path_of_def(&mut self, def_id: LocalDefId) -> Option<PathBuf> {
        let span = self.tcx.def_span(def_id).source_callsite();
        let sf = self.tcx.sess.source_map().lookup_source_file(span.lo());
        let start = sf.start_pos;
        if let Some(cached) = self.by_start_pos.get(&start) {
            return cached.clone();
        }
        let resolved = match &sf.name {
            FileName::Real(real) => real
                .local_path()
                .map(|p| resolve_session_path(self.cwd.as_deref(), p)),
            _ => None,
        };
        self.by_start_pos.insert(start, resolved.clone());
        resolved
    }

    fn def_is_in_set(&mut self, def_id: LocalDefId, set: &HashSet<PathBuf>) -> bool {
        let span = self.tcx.def_span(def_id).source_callsite();
        let sf = self.tcx.sess.source_map().lookup_source_file(span.lo());
        let start = sf.start_pos;
        if let Some(cached) = self.by_start_pos.get(&start) {
            return cached.as_ref().is_some_and(|p| set.contains(p));
        }
        let resolved = match &sf.name {
            FileName::Real(real) => real
                .local_path()
                .map(|p| resolve_session_path(self.cwd.as_deref(), p)),
            _ => None,
        };
        let hit = resolved.as_ref().is_some_and(|p| set.contains(p));
        self.by_start_pos.insert(start, resolved);
        hit
    }

    fn def_is_in_changed(&mut self, def_id: LocalDefId, changed: &HashSet<PathBuf>) -> bool {
        let span = self.tcx.def_span(def_id).source_callsite();
        let sf = self.tcx.sess.source_map().lookup_source_file(span.lo());
        let start = sf.start_pos;
        if let Some(&hit) = self.in_changed.get(&start) {
            return hit;
        }
        let hit = match &sf.name {
            FileName::Real(real) => match real.local_path() {
                Some(local_path) => {
                    if changed.contains(local_path) {
                        true
                    } else {
                        let resolved = resolve_session_path(self.cwd.as_deref(), local_path);
                        let matched = changed.contains(&resolved);
                        self.by_start_pos.insert(start, Some(resolved));
                        matched
                    }
                }
                None => false,
            },
            _ => false,
        };
        self.in_changed.insert(start, hit);
        hit
    }
}

fn def_is_in_pruned_files<'tcx>(
    sf_cache: &mut SourceFileCache<'tcx>,
    def_id: rustc_hir::def_id::DefId,
    pruned_files: Option<&HashSet<PathBuf>>,
) -> bool {
    let Some(pruned) = pruned_files else {
        return false;
    };
    if pruned.is_empty() {
        return false;
    }
    let Some(local) = def_id.as_local() else {
        return false;
    };
    sf_cache.def_is_in_set(local, pruned)
}

fn verify_untouched_sources_and_deps<'tcx>(
    tcx: TyCtxt<'tcx>,
    baseline: &DeltaAbiFingerprint,
    changed: &HashSet<PathBuf>,
    cwd: Option<&Path>,
    read_digests: Option<&HashMap<PathBuf, (crate::pruning_loader::FileFingerprint, [u8; 32])>>,
) -> Result<usize, DeltaFallbackReason> {
    // 1. Verify every local source file known to the current session existed in baseline,
    //    and every baseline source file outside `changed` is still byte-identical on disk.
    for sf in tcx.sess.source_map().files().iter() {
        if sf.cnum != LOCAL_CRATE {
            continue;
        }
        if let FileName::Real(real) = &sf.name
            && let Some(local_path) = real.local_path()
        {
            let canon = resolve_session_path(cwd, local_path);
            let key = canon.to_string_lossy();
            if !baseline.source_files.contains_key(key.as_ref()) {
                return Err(DeltaFallbackReason::NewMonoItem(format!(
                    "new local source file `{}` added since baseline",
                    canon.display()
                )));
            }
        }
    }
    for (canon_str, recorded) in &baseline.source_files {
        let p = Path::new(canon_str);
        if changed.contains(p) {
            continue;
        }
        let current_digest = match crate::pruning_loader::verify_or_hash_file_blake3(p, read_digests) {
            Ok((sz, h)) => format!("{sz}:{h}"),
            Err(_) => "absent".to_string(),
        };
        if current_digest != *recorded {
            return Err(DeltaFallbackReason::SignatureChanged(format!(
                "untouched source file `{canon_str}` changed since baseline"
            )));
        }
    }

    // 2. Verify every tracked non-module read (`include!`, `include_str!`, `include_bytes!`,
    //    proc-macro tracked reads). Any change, addition, or removal fails closed.
    let mut current_deps: FxHashSet<String> = FxHashSet::default();
    for sym in tcx.sess.file_depinfo.borrow().iter() {
        let raw = sym.as_str().to_owned();
        let dep_key = format!("dep:{raw}");
        let Some(recorded) = baseline.items.get(&dep_key) else {
            return Err(DeltaFallbackReason::NewMonoItem(format!(
                "new tracked dep file `{raw}` added since baseline"
            )));
        };
        let current_digest = match hash_file(Path::new(&raw)) {
            Ok((sz, h)) => format!("{ITEM_CLASS_LAYOUT}:{sz}:{h}"),
            Err(_) => format!("{ITEM_CLASS_LAYOUT}:absent"),
        };
        if current_digest != *recorded {
            return Err(DeltaFallbackReason::LayoutChanged(format!(
                "tracked dep file `{raw}` changed since baseline"
            )));
        }
        current_deps.insert(raw);
    }
    let mut dep_count = 0usize;
    for k in baseline.items.keys() {
        if let Some(raw) = k.strip_prefix("dep:") {
            dep_count += 1;
            if !current_deps.contains(raw) {
                return Err(DeltaFallbackReason::LayoutChanged(format!(
                    "tracked dep file `{raw}` removed since baseline"
                )));
            }
        }
    }
    Ok(dep_count)
}

/// Fast fail-closed changed-file diffing shared by `collect_dirty_instances` and
/// `compile_driver_rlib_delta_with_context`.
///
/// Never calls `optimized_mir`, `fn_abi_of_instance`, `layout_of`, or `format!("{:?}")`
/// on untouched definitions in unchanged files.
pub(crate) fn collect_changed_file_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    baseline: &DeltaAbiFingerprint,
    changed: &HashSet<PathBuf>,
    allow_new_private_helpers: bool,
    pruned_files: Option<&HashSet<PathBuf>>,
    read_digests: Option<&HashMap<PathBuf, (crate::pruning_loader::FileFingerprint, [u8; 32])>>,
) -> Result<(Vec<Instance<'tcx>>, Vec<String>, HashSet<LocalDefId>), DeltaFallbackReason> {
    let cwd = std::env::current_dir().ok();
    let crate_sym = tcx.crate_name(LOCAL_CRATE);
    let crate_name = crate_sym.as_str();
    let target_triple = tcx.sess.opts.target_triple.tuple();
    if baseline.schema_version != DELTA_ABI_SCHEMA_VERSION {
        return Err(DeltaFallbackReason::BaselineUnavailable(format!(
            "ABI schema version changed ({} -> {DELTA_ABI_SCHEMA_VERSION})",
            baseline.schema_version
        )));
    }
    if baseline.crate_name != crate_name || baseline.target_triple != target_triple {
        return Err(DeltaFallbackReason::BaselineUnavailable(format!(
            "baseline crate/target mismatch ({}/{} vs {crate_name}/{target_triple})",
            baseline.crate_name, baseline.target_triple
        )));
    }

    let dep_count =
        verify_untouched_sources_and_deps(tcx, baseline, changed, cwd.as_deref(), read_digests)?;

    let all_defs = collect_all_local_defs(tcx);
    let mut sf_cache = SourceFileCache::new(tcx, cwd.as_deref());
    let mut changed_defs: Vec<(LocalDefId, String)> = Vec::new();
    let mut untouched_count = 0usize;

    for &local_def_id in &all_defs {
        let key = canonical_item_key(tcx, local_def_id);
        if sf_cache.def_is_in_changed(local_def_id, changed) {
            changed_defs.push((local_def_id, key));
            continue;
        }
        // Cheap structural verification on untouched items: NO MIR/layout/ABI queries!
        let Some(base_h) = baseline.items.get(&key) else {
            return Err(DeltaFallbackReason::NewMonoItem(format!(
                "new item `{key}` outside changed files"
            )));
        };
        let def_kind = tcx.def_kind(local_def_id);
        let expected_class = item_class_for_def(tcx, local_def_id, def_kind);
        if item_class_of(base_h) != expected_class {
            return Err(DeltaFallbackReason::SignatureChanged(format!(
                "item kind class changed for `{key}`"
            )));
        }
        // If an untouched `mod foo;` points to a file `foo.rs` that IS in `changed`,
        // verify `foo`'s full module digest (including inner `#![...]` attributes in `foo.rs`)
        // matches baseline. Keyed by `canonical_item_key` so duplicate `#[path = ...]` mods
        // never collide.
        if def_kind == DefKind::Mod
            && let Some((mod_path, _)) = out_of_line_mod_info(tcx, local_def_id)
        {
            let canon = resolve_session_path(cwd.as_deref(), &mod_path);
            if changed.contains(&canon) {
                let mut dummy_bodies = BTreeMap::new();
                let mut fmt_buf = String::with_capacity(256);
                let cur_h = compute_item_digest(
                    tcx,
                    local_def_id,
                    &key,
                    cwd.as_deref(),
                    &mut dummy_bodies,
                    None,
                    pruned_files,
                    &mut fmt_buf,
                );
                if &cur_h != base_h {
                    return Err(item_mismatch_reason(&key, base_h, &cur_h));
                }
            }
        }
        untouched_count += 1;
    }

    let mut changed_body_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut new_local_defs: HashSet<LocalDefId> = HashSet::new();
    let mut changed_in_baseline = 0usize;
    let mut eff_vis = None;
    let mut fmt_buf = String::with_capacity(256);

    for &(local_def_id, ref key) in &changed_defs {
        let def_kind = tcx.def_kind(local_def_id);
        if matches!(def_kind, DefKind::Macro(_)) {
            return Err(DeltaFallbackReason::SignatureChanged(format!(
                "macro definition `{}` in changed file",
                tcx.def_path_str(local_def_id)
            )));
        }
        let cur_h = compute_item_digest(
            tcx,
            local_def_id,
            key,
            cwd.as_deref(),
            &mut changed_body_hashes,
            None,
            pruned_files,
            &mut fmt_buf,
        );
        match baseline.items.get(key) {
            Some(base_h) => {
                changed_in_baseline += 1;
                if &cur_h != base_h {
                    return Err(item_mismatch_reason(key, base_h, &cur_h));
                }
            }
            None => {
                if !allow_new_private_helpers {
                    return Err(DeltaFallbackReason::NewMonoItem(format!(
                        "new item `{key}` added since baseline"
                    )));
                }
                let ev = *eff_vis.get_or_insert_with(|| tcx.effective_visibilities(()));
                let cfa = tcx.codegen_fn_attrs(local_def_id);
                let has_default_linkage_and_section = cfa.link_section.is_none()
                    && cfa.symbol_name.is_none()
                    && cfa.linkage.is_none()
                    && !cfa.flags.contains(CodegenFnAttrFlags::USED_LINKER)
                    && !cfa.flags.contains(CodegenFnAttrFlags::USED_COMPILER);
                let allowed_private_helper = matches!(def_kind, DefKind::Fn | DefKind::AssocFn)
                    && !tcx.visibility(local_def_id).is_public()
                    && !ev.is_exported(local_def_id)
                    && has_default_linkage_and_section
                    && is_delta_eligible_fn(tcx, local_def_id);
                let allowed_plain_closure = def_kind == DefKind::Closure
                    && tcx.coroutine_kind(local_def_id).is_none()
                    && tcx
                        .generics_of(local_def_id)
                        .parent
                        .is_none_or(|p| !tcx.generics_of(p).requires_monomorphization(tcx));
                if allowed_private_helper || allowed_plain_closure {
                    new_local_defs.insert(local_def_id);
                } else {
                    return Err(DeltaFallbackReason::NewMonoItem(format!(
                        "new item `{key}` added since baseline"
                    )));
                }
            }
        }
    }

    if untouched_count + changed_in_baseline + dep_count != baseline.items.len() {
        // Under speculative body pruning (`pruned_files.is_some()`), replacing function
        // bodies in untouched files with `loop {}` omits nested `ITEM_CLASS_MONO` closures /
        // coroutines inside those pruned bodies. Allow missing baseline keys ONLY when every
        // absent key is `ITEM_CLASS_MONO`; any missing `sig:` or `layout:` item fails closed.
        let mut only_pruned_mono_missing = false;
        let mut missing_sample: Vec<String> = Vec::new();
        if pruned_files.is_some()
            && untouched_count + changed_in_baseline + dep_count < baseline.items.len()
        {
            let mut present: FxHashSet<String> =
                FxHashSet::with_capacity_and_hasher(all_defs.len(), Default::default());
            for &def_id in &all_defs {
                present.insert(canonical_item_key(tcx, def_id));
            }
            only_pruned_mono_missing = true;
            for (k, v) in &baseline.items {
                if k.starts_with("dep:")
                    || present.contains(k)
                    || item_class_of(v) == ITEM_CLASS_MONO
                {
                    continue;
                }
                only_pruned_mono_missing = false;
                if missing_sample.len() < 4 {
                    missing_sample.push(format!("{k} ({})", item_class_of(v)));
                }
            }
        }
        if !only_pruned_mono_missing {
            let detail = if missing_sample.is_empty() {
                "one or more baseline items were removed since baseline".to_string()
            } else {
                format!(
                    "one or more baseline items were removed since baseline: {}",
                    missing_sample.join(", ")
                )
            };
            return Err(DeltaFallbackReason::SignatureChanged(detail));
        }
    }

    let mut dirty_keys: Vec<String> = Vec::new();
    for &(local_def_id, ref key) in &changed_defs {
        if new_local_defs.contains(&local_def_id) {
            continue;
        }
        if !is_delta_eligible_fn(tcx, local_def_id) {
            continue;
        }
        let body_changed = match (baseline.body_hashes.get(key), changed_body_hashes.get(key)) {
            (Some(old_h), Some(new_h)) => old_h != new_h,
            (None, None) => false,
            _ => {
                return Err(DeltaFallbackReason::SignatureChanged(format!(
                    "body tracking mismatch for `{}`",
                    tcx.def_path_str(local_def_id)
                )));
            }
        };
        if body_changed {
            dirty_keys.push(key.clone());
        }
    }

    if dirty_keys.is_empty() {
        return Ok((Vec::new(), Vec::new(), new_local_defs));
    }

    let dirty_set: BTreeSet<String> = dirty_keys.iter().cloned().collect();
    let mut added: BTreeSet<String> = BTreeSet::new();
    let has_any_inline_dep = dirty_keys
        .iter()
        .any(|k| baseline.inline_dependents.contains_key(k));
    let key_to_def: FxHashMap<String, LocalDefId> = if has_any_inline_dep {
        let mut map = FxHashMap::with_capacity_and_hasher(all_defs.len(), Default::default());
        for &def_id in &all_defs {
            map.insert(canonical_item_key(tcx, def_id), def_id);
        }
        map
    } else {
        let mut map = FxHashMap::with_capacity_and_hasher(changed_defs.len(), Default::default());
        for &(def_id, ref key) in &changed_defs {
            map.insert(key.clone(), def_id);
        }
        map
    };
    for key in &dirty_keys {
        let Some(dependents) = baseline.inline_dependents.get(key) else {
            continue;
        };
        for dep in dependents {
            if dirty_set.contains(dep) || added.contains(dep) {
                continue;
            }
            let Some(&dep_def) = key_to_def.get(dep) else {
                return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                    "inline dependent `{dep}` of `{key}` is not a local item"
                )));
            };
            if !is_delta_eligible_fn(tcx, dep_def) {
                return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                    "inline dependent `{}` of `{key}` is not a delta-eligible function body",
                    tcx.def_path_str(dep_def)
                )));
            }
            if def_is_in_pruned_files(&mut sf_cache, dep_def.to_def_id(), pruned_files) {
                return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                    "inline dependent `{}` lives in a speculatively pruned file",
                    tcx.def_path_str(dep_def)
                )));
            }
            added.insert(dep.clone());
            if added.len() > MAX_INLINE_FANOUT {
                return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                    "more than {MAX_INLINE_FANOUT} clean callers inline dirty bodies"
                )));
            }
        }
    }

    let mut instances = Vec::with_capacity(dirty_keys.len() + added.len());
    let mut root_syms = Vec::with_capacity(dirty_keys.len() + added.len());
    for key in dirty_keys.iter().chain(added.iter()) {
        let def = key_to_def[key];
        let inst = Instance::mono(tcx, def.to_def_id());
        root_syms.push(tcx.symbol_name(inst).name.to_string());
        instances.push(inst);
    }
    Ok((instances, root_syms, new_local_defs))
}

/// Returns `true` if `local_def_id` is a plain monomorphic, non-`const`, non-inline-exposed,
/// non-naked local function body that the delta path can recompile in isolation.
fn is_delta_eligible_fn(tcx: TyCtxt<'_>, local_def_id: LocalDefId) -> bool {
    let def_id = local_def_id.to_def_id();
    if !matches!(tcx.def_kind(local_def_id), DefKind::Fn | DefKind::AssocFn) {
        return false;
    }
    if tcx.is_foreign_item(def_id) || tcx.hir_maybe_body_owned_by(local_def_id).is_none() {
        return false;
    }
    if tcx.generics_of(local_def_id).requires_monomorphization(tcx) || tcx.is_const_fn(def_id) {
        return false;
    }
    let attrs = tcx.codegen_fn_attrs(def_id);
    !is_inline_exposed(attrs.inline) && !attrs.flags.contains(CodegenFnAttrFlags::NAKED)
}

/// Strict fail-closed body-only collector (`04-wz-mir.md` §7.4 preconditions).
///
/// Inspects ALL HIR definitions and body owners in `changed_files` against a verified
/// baseline `.wz-delta-abi.json` fingerprint without running MIR/layout/ABI queries on
/// untouched files. Clean callers into which a dirty body was inlined at baseline are
/// added to the dirty set (bounded by [`MAX_INLINE_FANOUT`]), otherwise the collector
/// fails closed with [`DeltaFallbackReason::InlineFanoutExceeded`].
fn collect_dirty_instances<'tcx>(
    tcx: TyCtxt<'tcx>,
    changed_files: &[PathBuf],
    sidecar_path: &Path,
    base_binary: Option<&Path>,
    fast_ctx: DeltaFastContext<'_>,
) -> Result<Vec<Instance<'tcx>>, DeltaFallbackReason> {
    let changed = canonicalize_changed_set(changed_files);
    if changed.is_empty() {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }

    let loaded_baseline;
    let baseline = match fast_ctx.preloaded_baseline {
        Some(b) => b,
        None => {
            loaded_baseline = DeltaAbiFingerprint::load_from_path(sidecar_path).map_err(|e| {
                DeltaFallbackReason::BaselineUnavailable(format!(
                    "baseline ABI sidecar unavailable ({e})"
                ))
            })?;
            &loaded_baseline
        }
    };
    match base_binary {
        Some(base) => baseline.verify_artifacts_for_base(base),
        None => baseline.verify_artifacts(),
    }
    .map_err(|e| {
        DeltaFallbackReason::BaselineUnavailable(format!(
            "baseline ABI sidecar `{}` is stale ({e})",
            sidecar_path.display()
        ))
    })?;

    let (instances, _syms, _new_defs) = collect_changed_file_delta(
        tcx,
        baseline,
        &changed,
        false,
        fast_ctx.pruned_files,
        fast_ctx.read_digests,
    )?;
    if instances.is_empty() {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }
    Ok(instances)
}

/// Resolves the active process-wide pipeline (`optimizer` + `emitter`) registered
/// via `crate::driver::register_pipeline`.
pub(crate) fn active_target_machine(tcx: TyCtxt<'_>, output_obj_file: Option<PathBuf>) -> WzTargetMachine {
    let backend = WzCodegenBackend::new();
    let factory = crate::rustc_compat::invoke_target_machine_factory(&backend, tcx.sess);
    factory(
        tcx.sess.dcx(),
        TargetMachineFactoryConfig {
            split_dwarf_file: None,
            output_obj_file,
        },
    )
}

/// Lowers `instances` directly from MIR into a verified [`WzModule`] (preserving
/// `extern_data` alongside `ir`).
fn lower_instances_to_delta_module<'tcx>(
    tcx: TyCtxt<'tcx>,
    module_name: &str,
    instances: &[Instance<'tcx>],
) -> Result<WzModule, DeltaFallbackReason> {
    let mut cx = WzCodegenCx::new(tcx, module_name.to_string());
    for &inst in instances {
        cx.predefine_fn(
            inst,
            RustcLinkage::External,
            RustcVisibility::Default,
            tcx.symbol_name(inst).name,
        );
    }
    for &inst in instances {
        codegen_mir::<WzBuilder<'_, 'tcx>>(&cx, inst);
    }
    let wz_mod = cx.finalize();
    if (cfg!(debug_assertions) || std::env::var_os("WHIZZLER_VERIFY_IR").is_some())
        && let Err(errs) = verify_module(&wz_mod.ir)
    {
        let msg = errs
            .iter()
            .take(5)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(DeltaFallbackReason::IrVerificationFailed(msg));
    }
    Ok(wz_mod)
}

/// Resolves the sidecar path `compile_hotpatch_direct` verifies against.
pub fn resolve_hotpatch_sidecar_path(base_binary: &Path, out_obj_path: &Path) -> PathBuf {
    if let Some(out_dir) = out_obj_path.parent() {
        let cand = delta_abi_sidecar_path(out_dir);
        if cand.is_file() {
            return cand;
        }
    }
    if let Some(base_dir) = base_binary.parent() {
        return delta_abi_sidecar_path(base_dir);
    }
    delta_abi_sidecar_path(Path::new("."))
}

/// Shared §7.4 delta execution: lower dirty bodies, optimize, verify against `base`
/// with `wz_patcher::verify_patchable_symbols`, emit through the active pipeline's
/// [`crate::driver::CodegenEmitter::emit_wz_object`] (so `extern_data` statics stay
/// undefined imports), re-check the emitted footprint, then write `out_obj_path`.
///
/// Every failure, including an emitter that reports no machine-code backend or whose
/// objects contain no executable code (`produces_executable_code() == false`), is a
/// fail-closed [`DeltaFallbackReason`]; nothing is written unless every check passed.
fn compile_verified_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    module_name: &str,
    instances: &[Instance<'tcx>],
    base: &BaseBinarySymbols,
    out_obj_path: &Path,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    let mut wz_mod = lower_instances_to_delta_module(tcx, module_name, instances)?;

    let tm = active_target_machine(tcx, Some(out_obj_path.to_path_buf()));
    tm.optimize_module(&mut wz_mod, tm.opt_level)
        .map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!("delta IR optimization failed: {e}"))
        })?;

    // Verify the module that will actually be emitted (post-optimization).
    let mut verify_report = verify_delta_wz_module_against_symbols(&wz_mod, base)?;

    // A delta object is patched straight into a running binary: an emitter whose
    // objects hold no real machine code (e.g. the IR-only trap-stub emitter) must
    // never produce a "successful" delta.
    if !tm.emitter.produces_executable_code() {
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "active emitter `{}` does not produce executable machine code; \
             refusing to emit a delta object",
            tm.emitter.identity()
        )));
    }

    let opts = EmitOptions {
        opt_level: tm.opt_level,
        pic: tm.pic,
        emit_debug: false,
        object_options: ObjectOptions {
            emit_per_symbol_comdats: false,
            ..ObjectOptions::default()
        },
    };
    let obj_bytes = tm
        .emitter
        .emit_wz_object(&wz_mod, &wz_mod.ir.target, &opts)
        .map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!("delta object emission failed: {e}"))
        })?;

    verify_emitted_delta_fits_slack(&obj_bytes, base, &mut verify_report)?;

    if let Some(parent) = out_obj_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!(
                "failed to create delta dir `{}`: {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(out_obj_path, &obj_bytes).map_err(|e| {
        // Never leave a partially written patch object behind.
        let _ = fs::remove_file(out_obj_path);
        DeltaFallbackReason::EmitFailed(format!(
            "failed to write delta object `{}`: {e}",
            out_obj_path.display()
        ))
    })?;

    let required_externs = collect_module_externs(&wz_mod.ir, Some(&wz_mod.extern_data))
        .into_iter()
        .map(str::to_string)
        .collect();

    Ok(DeltaCompileReport {
        dirty_symbols: wz_mod.ir.functions.iter().map(|f| f.name.clone()).collect(),
        required_externs,
        object_path: Some(out_obj_path.to_path_buf()),
        verify_report: Some(verify_report),
    })
}

/// Body-only delta compilation returning the structured fail-closed reason.
///
/// Verifies `.wz-delta-abi.json` inside `delta_dir` fail-closed, collects dirty eligible
/// bodies inside `changed_files` (plus bounded inline dependents), then REQUIRES
/// `base_binary` for `wz_patcher` verification (§7.4 step 3): `None` fails closed with
/// [`DeltaFallbackReason::BaseBinaryMissing`]. On success writes `<delta_dir>/delta.o`;
/// any `delta.o` left by an earlier attempt is removed first, so a fallback never
/// leaves a stale patch object behind.
pub fn try_compile_delta_with_reason<'tcx>(
    tcx: TyCtxt<'tcx>,
    delta_dir: &Path,
    changed_files: &[PathBuf],
    base_binary: Option<&Path>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    try_compile_delta_with_context(
        tcx,
        delta_dir,
        changed_files,
        base_binary,
        DeltaFastContext::default(),
    )
}

/// Same as [`try_compile_delta_with_reason`], accepting an optional preloaded baseline and
/// speculative pruned-file set from `whizzlerd-v2`.
pub fn try_compile_delta_with_context<'tcx>(
    tcx: TyCtxt<'tcx>,
    delta_dir: &Path,
    changed_files: &[PathBuf],
    base_binary: Option<&Path>,
    fast_ctx: DeltaFastContext<'_>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    clear_previous_delta_output(&delta_dir.join(DELTA_OBJECT_FILENAME))?;
    let sidecar_path = delta_abi_sidecar_path(delta_dir);
    let instances =
        collect_dirty_instances(tcx, changed_files, &sidecar_path, base_binary, fast_ctx)?;
    let base_path = base_binary.ok_or(DeltaFallbackReason::BaseBinaryMissing)?;
    let base = BaseBinarySymbols::open(base_path)
        .map_err(|e| DeltaFallbackReason::BaseBinaryUnreadable(e.to_string()))?;
    compile_verified_delta(
        tcx,
        "wz_delta",
        &instances,
        &base,
        &delta_dir.join(DELTA_OBJECT_FILENAME),
    )
}

/// Removes a patch object left at `out_obj_path` by an earlier delta attempt. Runs
/// before any fail-closed check so every fallback leaves no stale object behind; if
/// the stale object cannot be removed the attempt itself fails closed.
pub(crate) fn clear_previous_delta_output(out_obj_path: &Path) -> Result<(), DeltaFallbackReason> {
    match fs::remove_file(out_obj_path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(DeltaFallbackReason::EmitFailed(format!(
            "failed to remove stale delta object `{}`: {e}",
            out_obj_path.display()
        ))),
    }
}

/// Clean-room body-only delta compilation entry point exported for `whizzlerd-v2`.
///
/// Returns `Ok(Some(report))` only on a delta that was verified against `base_binary`
/// with `wz_patcher` and emitted successfully, and `Ok(None)` for every fail-closed
/// exit (including `base_binary == None` and emitter errors); the caller then
/// transparently falls back to full compilation. See [`try_compile_delta_with_reason`]
/// for the structured reason. `Err` is reserved for daemon-level faults and is not
/// currently produced.
pub fn try_compile_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    delta_dir: &Path,
    changed_files: &[PathBuf],
    base_binary: Option<&Path>,
) -> Result<Option<DeltaCompileReport>, String> {
    Ok(try_compile_delta_with_reason(tcx, delta_dir, changed_files, base_binary).ok())
}

/// Direct hot-patch compilation entry point exported for `whizzlerd-v2`.
///
/// Verifies the baseline `.wz-delta-abi.json` sidecar fail-closed, compiles dirty
/// function bodies inside `changed_files`, strictly verifies all dirty symbols,
/// external function & data references, and emitted slack capacity against
/// `base_binary`, and writes the verified patch object to `out_obj_path` via the
/// active registered pipeline.
pub fn compile_hotpatch_direct<'tcx>(
    tcx: TyCtxt<'tcx>,
    base_binary: &Path,
    changed_files: &[PathBuf],
    out_obj_path: &Path,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    compile_hotpatch_direct_with_context(
        tcx,
        base_binary,
        changed_files,
        out_obj_path,
        DeltaFastContext::default(),
    )
}

/// Same as [`compile_hotpatch_direct`], accepting an optional preloaded baseline and
/// speculative pruned-file set from `whizzlerd-v2`.
pub fn compile_hotpatch_direct_with_context<'tcx>(
    tcx: TyCtxt<'tcx>,
    base_binary: &Path,
    changed_files: &[PathBuf],
    out_obj_path: &Path,
    fast_ctx: DeltaFastContext<'_>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    clear_previous_delta_output(out_obj_path)?;
    let sidecar_path = resolve_hotpatch_sidecar_path(base_binary, out_obj_path);
    let instances = collect_dirty_instances(
        tcx,
        changed_files,
        &sidecar_path,
        Some(base_binary),
        fast_ctx,
    )?;
    let base = BaseBinarySymbols::open(base_binary)
        .map_err(|e| DeltaFallbackReason::BaseBinaryUnreadable(e.to_string()))?;
    compile_verified_delta(tcx, "wz_hotpatch", &instances, &base, out_obj_path)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut state: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0000_0100_0000_01b3);
    }
    state
}

fn resolve_session_path(cwd: Option<&Path>, raw: &Path) -> PathBuf {
    let joined = if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(base) = cwd {
        base.join(raw)
    } else {
        raw.to_path_buf()
    };
    fs::canonicalize(&joined).unwrap_or(joined)
}

/// Builds the sealed `whizzler-inputs-v2` record consumed by `whizzler-cargo-driver::hotedit::modweb`
/// listing local module source files (`m`) and tracked included file reads (`r`).
pub fn render_driver_inputs_record(tcx: TyCtxt<'_>) -> String {
    render_driver_inputs_record_with_precomputed(tcx, None, None)
}

fn render_driver_inputs_record_with_precomputed(
    tcx: TyCtxt<'_>,
    precomputed_modules: Option<&BTreeSet<PathBuf>>,
    precomputed_reads: Option<&BTreeMap<PathBuf, String>>,
) -> String {
    let cwd = if precomputed_modules.is_none() || precomputed_reads.is_none() {
        std::env::current_dir().ok()
    } else {
        None
    };
    let owned_modules;
    let modules: &BTreeSet<PathBuf> = match precomputed_modules {
        Some(pre) => pre,
        None => {
            let mut set: BTreeSet<PathBuf> = BTreeSet::new();
            for sf in tcx.sess.source_map().files().iter() {
                if sf.cnum != LOCAL_CRATE {
                    continue;
                }
                if let FileName::Real(real) = &sf.name
                    && let Some(local) = real.local_path()
                {
                    set.insert(resolve_session_path(cwd.as_deref(), local));
                }
            }
            owned_modules = set;
            &owned_modules
        }
    };

    let owned_reads;
    let reads: &BTreeMap<PathBuf, String> = match precomputed_reads {
        Some(pre) => pre,
        None => {
            let mut map: BTreeMap<PathBuf, String> = BTreeMap::new();
            for sym in tcx.sess.file_depinfo.borrow().iter() {
                let path = resolve_session_path(cwd.as_deref(), Path::new(sym.as_str()));
                let stamp = match fs::read(&path) {
                    Ok(bytes) => format!("{:016x}-{}", fnv1a_64(&bytes), bytes.len()),
                    Err(_) => "absent".to_string(),
                };
                map.insert(path, stamp);
            }
            owned_reads = map;
            &owned_reads
        }
    };

    let mut body = String::from("whizzler-inputs-v2\n");
    for m in modules {
        body.push_str("m\t");
        body.push_str(&m.to_string_lossy());
        body.push('\n');
    }
    for (r, stamp) in reads {
        body.push_str("r\t");
        body.push_str(stamp);
        body.push('\t');
        body.push_str(&r.to_string_lossy());
        body.push('\n');
    }
    let checksum = fnv1a_64(body.as_bytes());
    body.push_str(&format!(
        "end\t{}\t{}\t{checksum:016x}\n",
        modules.len(),
        reads.len()
    ));
    body
}

/// Atomically saves a `whizzler-inputs-v2` record to `path`.
pub fn save_driver_inputs_record(path: &Path, content: &str) -> Result<(), String> {
    save_sidecar_bytes_with(path, content.as_bytes(), |f, bytes| f.write_all(bytes))
}

/// Staged driver delta baseline computed while `TyCtxt` is live and persisted after
/// linking writes `artifact` to disk. Shared by `whizzlerd-v2` and direct `rustc`
/// (`WHIZZLER_DELTA_BASELINE`) invocations.
pub struct PendingDriverBaseline {
    pub artifact: PathBuf,
    pub fingerprint: DeltaAbiFingerprint,
    pub json_suffix: Vec<u8>,
    pub inputs_record: String,
}

impl PendingDriverBaseline {
    /// Captures the crate ABI fingerprint and inputs record while `tcx` is live.
    pub fn capture<'tcx>(tcx: TyCtxt<'tcx>, artifact: PathBuf) -> Self {
        let (fingerprint, inputs_record) = compute_driver_baseline(tcx);
        let json_suffix = fingerprint.to_json_suffix_bytes();
        Self {
            artifact,
            fingerprint,
            json_suffix,
            inputs_record,
        }
    }

    /// Removes any pre-existing baseline/delta sidecars for `self.artifact` before
    /// linking rewrites the artifact on disk.
    pub fn invalidate_existing(&self) {
        for suffix in [
            DRIVER_ABI_SUFFIX,
            DRIVER_INPUTS_SUFFIX,
            DRIVER_DELTA_OBJ_SUFFIX,
            DRIVER_DELTA_ROOTS_SUFFIX,
        ] {
            let _ = invalidate_delta_abi_sidecar(&driver_sidecar_path(&self.artifact, suffix));
        }
    }

    /// Binds the staged baseline to `self.artifact` and writes `<leaf>.whizzler-abi`
    /// and `<leaf>.whizzler-inputs` atomically. On any error, removes both sidecars so
    /// no stale baseline can remain.
    pub fn persist(mut self) -> Result<(), String> {
        let abi_path = driver_sidecar_path(&self.artifact, DRIVER_ABI_SUFFIX);
        let inputs_path = driver_sidecar_path(&self.artifact, DRIVER_INPUTS_SUFFIX);
        self.fingerprint
            .bind_artifacts(std::slice::from_ref(&self.artifact))
            .and_then(|()| {
                self.fingerprint
                    .save_to_path_with_suffix(&abi_path, &self.json_suffix)
            })
            .and_then(|()| save_driver_inputs_record(&inputs_path, &self.inputs_record))
            .map_err(|e| {
                let _ = invalidate_delta_abi_sidecar(&abi_path);
                let _ = invalidate_delta_abi_sidecar(&inputs_path);
                e
            })
    }
}

/// Driver-orchestrated delta compilation for `whizzler-cargo-driver`'s `hotedit`/`splice`
/// fast-edit path (`delta_rlib` mode).
///
/// Validates `<leaf>.whizzler-abi` fail-closed (including rlib artifact identity and full
/// ABI/layout/signature/inline-body/dep-file verification), compiles only changed
/// monomorphic bodies (plus bounded inline dependents) into `<leaf>.whizzler-delta.o`
/// and `<leaf>.whizzler-delta.roots`. Downstream `splice::image::graft` verifies symbols,
/// relocations, and slack capacity against the executable snapshot with `wz-patcher`.
pub fn compile_driver_rlib_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    delta_rlib: &Path,
    changed_files: &[PathBuf],
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    compile_driver_rlib_delta_with_context(
        tcx,
        delta_rlib,
        changed_files,
        DeltaFastContext::default(),
    )
}

/// Same as [`compile_driver_rlib_delta`], accepting an optional preloaded baseline and
/// speculative pruned-file set from `whizzlerd-v2`.
pub fn compile_driver_rlib_delta_with_context<'tcx>(
    tcx: TyCtxt<'tcx>,
    delta_rlib: &Path,
    changed_files: &[PathBuf],
    fast_ctx: DeltaFastContext<'_>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    let t_diff = std::time::Instant::now();
    let abi_path = driver_sidecar_path(delta_rlib, DRIVER_ABI_SUFFIX);
    let obj_path = driver_sidecar_path(delta_rlib, DRIVER_DELTA_OBJ_SUFFIX);
    let roots_path = driver_sidecar_path(delta_rlib, DRIVER_DELTA_ROOTS_SUFFIX);

    /// Removes stale previous delta outputs on any early return (fallback or revert),
    /// avoiding extra NTFS delete syscalls on the happy path where atomic `rename` replaces
    /// both files in place.
    struct ClearOnExit<'a> {
        obj: &'a Path,
        roots: &'a Path,
        armed: bool,
    }
    impl Drop for ClearOnExit<'_> {
        fn drop(&mut self) {
            if self.armed {
                let _ = clear_previous_delta_output(self.obj);
                let _ = clear_previous_delta_output(self.roots);
            }
        }
    }
    let mut clear_guard = ClearOnExit {
        obj: &obj_path,
        roots: &roots_path,
        armed: true,
    };

    let loaded_baseline;
    let baseline = match fast_ctx.preloaded_baseline {
        Some(b) => b,
        None => {
            loaded_baseline = DeltaAbiFingerprint::load_from_path(&abi_path).map_err(|e| {
                DeltaFallbackReason::BaselineUnavailable(format!(
                    "driver ABI sidecar unavailable ({e})"
                ))
            })?;
            &loaded_baseline
        }
    };

    // For `.rlib` crates, verify the exact BLAKE3 identity recorded at baseline. When Cargo
    // itself invokes a warm rebuild, it removes the `.rlib` before spawning `rustc` (the
    // driver restores it from `<leaf>.whizzler-base-rlib` after `delta_hit`); verify that
    // backup copy against the recorded `(size, blake3)` when `delta_rlib` is absent.
    // Executables are patched in place between consecutive edits while `hotedit` guards
    // snapshot integrity (`image.snap` + inode stamp) and deletes `.whizzler-abi` before
    // every full executable rebuild.
    if delta_rlib.extension().is_some_and(|e| e == "rlib") {
        let verified = if delta_rlib.exists() {
            baseline.verify_artifacts()
        } else {
            let base_copy = driver_sidecar_path(delta_rlib, "whizzler-base-rlib");
            match baseline.artifacts.as_slice() {
                [recorded] => hash_file(&base_copy).and_then(|(sz, digest)| {
                    if sz == recorded.size && digest == recorded.blake3 {
                        Ok(())
                    } else {
                        Err(format!(
                            "baseline copy `{}` does not match recorded rlib digest",
                            base_copy.display()
                        ))
                    }
                }),
                _ => Err("driver ABI baseline missing recorded rlib identity".to_string()),
            }
        };
        verified.map_err(|e| {
            DeltaFallbackReason::BaselineUnavailable(format!(
                "driver ABI sidecar `{}` is stale ({e})",
                abi_path.display()
            ))
        })?;
    }

    let changed = canonicalize_changed_set(changed_files);
    let crate_name = tcx.crate_name(LOCAL_CRATE).as_str().to_string();

    let (root_instances, root_symbol_names, new_local_defs) = if !changed.is_empty() {
        collect_changed_file_delta(
            tcx,
            baseline,
            &changed,
            true,
            fast_ctx.pruned_files,
            fast_ctx.read_digests,
        )?
    } else {
        // Warm Cargo incremental rlib rebuild without explicit `changed_files`: perform full
        // crate ABI verification (never runs under speculative body pruning).
        if fast_ctx.pruned_files.is_some_and(|s| !s.is_empty()) {
            return Err(DeltaFallbackReason::BaselineUnavailable(
                "refusing full-crate diff under speculative pruning".to_string(),
            ));
        }
        let current = compute_crate_abi_fingerprint(tcx);
        if baseline.schema_version != current.schema_version {
            return Err(DeltaFallbackReason::BaselineUnavailable(format!(
                "ABI schema version changed ({} -> {})",
                baseline.schema_version, current.schema_version
            )));
        }
        if baseline.crate_name != current.crate_name
            || baseline.target_triple != current.target_triple
        {
            return Err(DeltaFallbackReason::BaselineUnavailable(format!(
                "baseline crate/target mismatch ({}/{} vs {}/{})",
                baseline.crate_name,
                baseline.target_triple,
                current.crate_name,
                current.target_triple
            )));
        }
        let all_defs = collect_all_local_defs(tcx);
        let mut key_to_def: FxHashMap<String, LocalDefId> =
            FxHashMap::with_capacity_and_hasher(all_defs.len(), Default::default());
        for &local_def_id in &all_defs {
            key_to_def.insert(canonical_item_key(tcx, local_def_id), local_def_id);
        }
        for (k, base_h) in &baseline.items {
            match current.items.get(k) {
                Some(cur_h) if cur_h == base_h => {}
                Some(cur_h) => return Err(item_mismatch_reason(k, base_h, cur_h)),
                None => {
                    return Err(DeltaFallbackReason::SignatureChanged(format!(
                        "item `{k}` removed since baseline"
                    )));
                }
            }
        }
        let mut new_local_defs: HashSet<LocalDefId> = HashSet::new();
        let eff_vis = tcx.effective_visibilities(());
        for k in current.items.keys() {
            if baseline.items.contains_key(k) {
                continue;
            }
            let Some(&local_def_id) = key_to_def.get(k) else {
                return Err(DeltaFallbackReason::NewMonoItem(format!(
                    "new item `{k}` added since baseline"
                )));
            };
            let def_kind = tcx.def_kind(local_def_id);
            let cfa = tcx.codegen_fn_attrs(local_def_id);
            let has_default_linkage_and_section = cfa.link_section.is_none()
                && cfa.symbol_name.is_none()
                && cfa.linkage.is_none()
                && !cfa.flags.contains(CodegenFnAttrFlags::USED_LINKER)
                && !cfa.flags.contains(CodegenFnAttrFlags::USED_COMPILER);
            let allowed_private_helper = matches!(def_kind, DefKind::Fn | DefKind::AssocFn)
                && !tcx.visibility(local_def_id).is_public()
                && !eff_vis.is_exported(local_def_id)
                && has_default_linkage_and_section
                && is_delta_eligible_fn(tcx, local_def_id);
            let allowed_plain_closure = def_kind == DefKind::Closure
                && tcx.coroutine_kind(local_def_id).is_none()
                && tcx
                    .generics_of(local_def_id)
                    .parent
                    .is_none_or(|p| !tcx.generics_of(p).requires_monomorphization(tcx));
            if allowed_private_helper || allowed_plain_closure {
                new_local_defs.insert(local_def_id);
            } else {
                return Err(DeltaFallbackReason::NewMonoItem(format!(
                    "new item `{k}` added since baseline"
                )));
            }
        }
        let mut dirty_keys: Vec<String> = Vec::new();
        for &local_def_id in &all_defs {
            if new_local_defs.contains(&local_def_id) || !is_delta_eligible_fn(tcx, local_def_id) {
                continue;
            }
            let key = canonical_item_key(tcx, local_def_id);
            let body_changed = match (
                baseline.body_hashes.get(&key),
                current.body_hashes.get(&key),
            ) {
                (Some(old_h), Some(new_h)) => old_h != new_h,
                (None, None) => false,
                _ => {
                    return Err(DeltaFallbackReason::SignatureChanged(format!(
                        "body tracking mismatch for `{}`",
                        tcx.def_path_str(local_def_id)
                    )));
                }
            };
            if body_changed {
                dirty_keys.push(key);
            }
        }
        if dirty_keys.is_empty() {
            // Newly added unreferenced private helpers, comment/whitespace edits, or
            // reverts to baseline leave every existing body and ABI item unchanged:
            // match `collect_changed_file_delta` and take the 0-root fast path below.
            (Vec::new(), Vec::new(), new_local_defs)
        } else {
            let dirty_set: BTreeSet<String> = dirty_keys.iter().cloned().collect();
            let mut added: BTreeSet<String> = BTreeSet::new();
            for key in &dirty_keys {
                let Some(dependents) = baseline.inline_dependents.get(key) else {
                    continue;
                };
                for dep in dependents {
                    if dirty_set.contains(dep) || added.contains(dep) {
                        continue;
                    }
                    let Some(&dep_def) = key_to_def.get(dep) else {
                        return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                            "inline dependent `{dep}` of `{key}` is not a local item"
                        )));
                    };
                    if !is_delta_eligible_fn(tcx, dep_def) {
                        return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                            "inline dependent `{}` of `{key}` is not a delta-eligible function body",
                            tcx.def_path_str(dep_def)
                        )));
                    }
                    added.insert(dep.clone());
                    if added.len() > MAX_INLINE_FANOUT {
                        return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                            "more than {MAX_INLINE_FANOUT} clean callers inline dirty bodies"
                        )));
                    }
                }
            }
            let mut instances = Vec::with_capacity(dirty_keys.len() + added.len());
            let mut syms = Vec::with_capacity(dirty_keys.len() + added.len());
            for key in dirty_keys.iter().chain(added.iter()) {
                let def = key_to_def[key];
                let inst = Instance::mono(tcx, def.to_def_id());
                syms.push(tcx.symbol_name(inst).name.to_string());
                instances.push(inst);
            }
            (instances, syms, new_local_defs)
        }
    };

    if root_instances.is_empty() {
        // Reverted to baseline (or comment/whitespace-only edit): remove any stale delta
        // sidecars so `splice::image::graft` restores the pristine snapshot cleanly with 0 roots.
        clear_previous_delta_output(&obj_path)?;
        clear_previous_delta_output(&roots_path)?;
        clear_guard.armed = false;
        let diff_us = u64::try_from(t_diff.elapsed().as_micros()).unwrap_or(u64::MAX);
        crate::timings::record_delta(&crate_name, diff_us, 0, 0, 0);
        crate::timings::record_snapshot(
            &crate_name,
            "delta",
            crate::pruning_loader::snapshot_vault_stats(),
        );
        return Ok(DeltaCompileReport {
            dirty_symbols: Vec::new(),
            required_externs: Vec::new(),
            object_path: None,
            verify_report: None,
        });
    }

    let diff_us = u64::try_from(t_diff.elapsed().as_micros()).unwrap_or(u64::MAX);
    let t_lower = std::time::Instant::now();
    let mut wz_mod = lower_driver_delta_module(
        tcx,
        "wz_driver_delta",
        &root_instances,
        &new_local_defs,
        fast_ctx.pruned_files,
    )?;
    let lower_us = u64::try_from(t_lower.elapsed().as_micros()).unwrap_or(u64::MAX);
    let t_codegen = std::time::Instant::now();
    let tm = active_target_machine(tcx, Some(obj_path.clone()));
    tm.optimize_module(&mut wz_mod, tm.opt_level)
        .map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!("delta IR optimization failed: {e}"))
        })?;
    if !tm.emitter.produces_executable_code() {
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "active emitter `{}` does not produce executable machine code",
            tm.emitter.identity()
        )));
    }
    let opts = EmitOptions {
        opt_level: tm.opt_level,
        pic: tm.pic,
        emit_debug: false,
        object_options: ObjectOptions {
            emit_per_symbol_comdats: false,
            ..ObjectOptions::default()
        },
    };
    let obj_bytes = tm
        .emitter
        .emit_wz_object(&wz_mod, &wz_mod.ir.target, &opts)
        .map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!("delta object emission failed: {e}"))
        })?;

    if let Err(e) = save_sidecar_bytes_with(&obj_path, &obj_bytes, |f, b| f.write_all(b)) {
        let _ = fs::remove_file(&obj_path);
        return Err(DeltaFallbackReason::EmitFailed(e));
    }
    let mut roots_text = String::new();
    for sym in &root_symbol_names {
        roots_text.push_str(sym);
        roots_text.push('\n');
    }
    if let Err(e) = save_sidecar_bytes_with(&roots_path, roots_text.as_bytes(), |f, b| {
        f.write_all(b)
    }) {
        let _ = fs::remove_file(&obj_path);
        let _ = fs::remove_file(&roots_path);
        return Err(DeltaFallbackReason::EmitFailed(e));
    }

    clear_guard.armed = false;
    drop(clear_guard);
    let codegen_us = u64::try_from(t_codegen.elapsed().as_micros()).unwrap_or(u64::MAX);
    crate::timings::record_delta(
        &crate_name,
        diff_us,
        lower_us,
        codegen_us,
        obj_bytes.len() as u64,
    );
    crate::timings::record_snapshot(
        &crate_name,
        "delta",
        crate::pruning_loader::snapshot_vault_stats(),
    );

    Ok(DeltaCompileReport {
        dirty_symbols: root_symbol_names,
        required_externs: Vec::new(),
        object_path: Some(obj_path),
        verify_report: None,
    })
}

/// Returns `true` if a transitively referenced `Instance` should be lowered directly into
/// the driver delta object as an internal helper (newly added private local fn/closure,
/// compiler-generated shim such as `DropGlue`/`VTableShim`/`ClosureOnceShim`, or generic
/// monomorphization whose MIR is available).
fn should_bundle_in_driver_delta<'tcx>(
    tcx: TyCtxt<'tcx>,
    inst: Instance<'tcx>,
    new_local_defs: &HashSet<LocalDefId>,
) -> bool {
    match inst.def {
        ty::InstanceKind::Intrinsic(_) | ty::InstanceKind::Virtual(_, _) => return false,
        ty::InstanceKind::Item(def_id) => {
            if tcx.is_foreign_item(def_id) {
                return false;
            }
            let is_new_local = def_id
                .as_local()
                .is_some_and(|l| new_local_defs.contains(&l));
            let is_generic_or_inlinable = inst.args.non_erasable_generics().next().is_some()
                || tcx.def_kind(def_id) == DefKind::Closure
                || (!def_id.is_local() && tcx.cross_crate_inlinable(def_id));
            if !is_new_local && !is_generic_or_inlinable {
                return false;
            }
            tcx.is_mir_available(def_id)
        }
        // Compiler-synthesized shims (`VTableShim`, `ReifyShim`, `DropGlue`, `ClosureOnceShim`,
        // `FnPtrShim`, `FnPtrAddrShim`, etc.) always provide MIR via `instance_mir`.
        _ => true,
    }
}

/// Lowers `root_instances` (External linkage) plus all transitively referenced new private
/// helpers, closures, generic instantiations, and vtable/drop shims (Internal linkage) into
/// a single verified [`WzModule`].
///
/// Optimizes the common zero-helper case to a single lowering pass, falling back to the
/// two-pass predefine only when a transitive helper was not already predefined.
/// Predefines `inst` as `Internal` in `cx`, or promotes an existing `FuncEntry::Extern`
/// slot to `FuncEntry::Defined` in place while preserving its `FuncId` so already-lowered
/// callers and relocations resolve cleanly without rebuilding the module.
///
/// Returns `false` if the instance requires EII alias stubs or has a mismatched extern
/// signature, signaling the caller to fall back to a two-pass rebuild.
fn promote_or_predefine_internal_fn<'tcx>(
    cx: &mut WzCodegenCx<'tcx>,
    inst: Instance<'tcx>,
    raw_sym: &str,
) -> bool {
    let symbol_name = cx.normalize_symbol_name(raw_sym);
    let existing_fid = cx.state.borrow().func_by_name.get(symbol_name).copied();
    let Some(fid) = existing_fid else {
        cx.predefine_fn(inst, RustcLinkage::Internal, RustcVisibility::Default, raw_sym);
        return true;
    };
    let entry = cx.state.borrow().module.func_index.get(fid.index()).copied();
    let Some(FuncEntry::Extern(ei)) = entry else {
        return true;
    };

    let attrs = if cx.tcx.def_kind(inst.def_id()).has_codegen_attrs() {
        Some(cx.tcx.codegen_instance_attrs(inst.def))
    } else {
        None
    };
    let attrs_ref = attrs.as_deref();
    if attrs_ref.is_some_and(|a| !a.foreign_item_symbol_aliases.is_empty()) {
        return false;
    }

    let fn_abi = cx.fn_abi_of_instance(inst, ty::List::empty());
    let sig_def = lower_fn_abi(cx, fn_abi);
    let param_deref = compute_param_deref(cx, fn_abi, &sig_def);
    let blocked_noalias = compute_noalias_blocked_params(cx, fn_abi, &sig_def);
    let ir_sig = sig_def.ir_sig.clone();

    let target_features = effective_fn_features(&cx.target, cx.tcx.sess, attrs_ref);
    let mut meta = FunctionMeta::new(target_features);
    meta.opt_level = effective_fn_opt_level(
        opt_level_from_rustc(cx.tcx.sess.opts.optimize),
        attrs_ref,
    );
    meta.calling_conv = ir_sig.calling_conv;
    meta.linkage = Linkage::Internal;
    meta.visibility = Visibility::Default;

    if let Some(a) = attrs_ref {
        meta.cold = a.flags.contains(CodegenFnAttrFlags::COLD);
        match a.inline {
            InlineAttr::Hint => meta.inline_hint = true,
            InlineAttr::Always | InlineAttr::Force { .. } => meta.always_inline = true,
            InlineAttr::Never => meta.no_inline = true,
            InlineAttr::None => {}
        }
        if a.flags.contains(CodegenFnAttrFlags::NAKED) {
            meta.calling_conv = CallingConv::Naked;
        }
    }

    let mut st = cx.state.borrow_mut();
    if st.module.extern_funcs[ei as usize].sig != ir_sig {
        return false;
    }
    let sig_id = st.intern_fn_sig(sig_def);
    let param_abis = st.fn_sigs[sig_id.0 as usize].param_abis.clone();
    let mut f = Function::new(fid, symbol_name.to_owned(), ir_sig, meta);
    let mut ir_idx = 0usize;
    for pabi in &param_abis {
        match pabi {
            ParamAbi::SRet { .. } => {
                if let Some(&vid) = f.params.get(ir_idx) {
                    let flags = &mut f.values[vid.index()].flags;
                    *flags = flags.union(ValueFlags::NO_ALIAS).union(ValueFlags::NON_NULL);
                }
                ir_idx += 1;
            }
            ParamAbi::Direct {
                ir_ty,
                nonnull,
                noalias,
                readonly,
                ..
            } => {
                if *ir_ty == TypeId::PTR
                    && let Some(&vid) = f.params.get(ir_idx)
                {
                    let flags = &mut f.values[vid.index()].flags;
                    if *noalias && !blocked_noalias.get(ir_idx).copied().unwrap_or(false) {
                        *flags = flags.union(ValueFlags::NO_ALIAS);
                    }
                    if *nonnull {
                        *flags = flags.union(ValueFlags::NON_NULL);
                    }
                    if *readonly {
                        *flags = flags.union(ValueFlags::READ_ONLY);
                    }
                }
                ir_idx += 1;
            }
            ParamAbi::ByVal { .. } => {
                if let Some(&vid) = f.params.get(ir_idx) {
                    let flags = &mut f.values[vid.index()].flags;
                    *flags = flags.union(ValueFlags::NON_NULL);
                }
                ir_idx += 1;
            }
            ParamAbi::Cast { units, .. } => {
                ir_idx += units.len();
            }
        }
    }
    for &(param_idx, bytes, align) in &param_deref {
        f.set_param_deref(param_idx, bytes, align);
    }

    let new_fi = st.module.functions.len() as u32;
    st.module.functions.push(f);
    st.module.func_index[fid.index()] = FuncEntry::Defined(new_fi);
    st.module.extern_funcs.swap_remove(ei as usize);
    if (ei as usize) < st.module.extern_funcs.len() {
        let moved_id = st.module.extern_funcs[ei as usize].id;
        st.module.func_index[moved_id.index()] = FuncEntry::Extern(ei);
    }

    if let Some(a) = attrs_ref {
        if let Some(sec) = a.link_section {
            st.fn_link_sections.insert(fid, sec.as_str().to_owned());
        }
        if let Some(align) = a.alignment {
            st.fn_aligns.insert(fid, align.bytes() as u32);
        }
        if a.flags.contains(CodegenFnAttrFlags::USED_LINKER) {
            st.used_symbols.push(symbol_name.to_owned());
        }
    }
    st.func_sig_map.insert(fid, sig_id);
    true
}

pub(crate) fn lower_driver_delta_module<'tcx>(
    tcx: TyCtxt<'tcx>,
    module_name: &str,
    root_instances: &[Instance<'tcx>],
    new_local_defs: &HashSet<LocalDefId>,
    pruned_files: Option<&HashSet<PathBuf>>,
) -> Result<WzModule, DeltaFallbackReason> {
    const MAX_TRANSITIVE_HELPERS: usize = 4096;

    let cwd = std::env::current_dir().ok();
    let mut sf_cache = SourceFileCache::new(tcx, cwd.as_deref());

    let mut seen_syms: HashSet<String> = HashSet::with_capacity(root_instances.len());
    let mut helper_instances: Vec<Instance<'tcx>> = Vec::new();
    let mut worklist: Vec<Instance<'tcx>> = Vec::new();

    // Fast path: lower roots once with instance recording enabled.
    let mut first_cx = WzCodegenCx::new(tcx, module_name.to_string());
    first_cx.enable_fn_instance_recording();
    for &inst in root_instances {
        let sym = tcx.symbol_name(inst).name;
        seen_syms.insert(sym.to_string());
        first_cx.predefine_fn(
            inst,
            RustcLinkage::External,
            RustcVisibility::Default,
            sym,
        );
    }
    for &inst in root_instances {
        codegen_mir::<WzBuilder<'_, 'tcx>>(&first_cx, inst);
    }
    for dep in first_cx.drain_recorded_fn_instances() {
        if !should_bundle_in_driver_delta(tcx, dep, new_local_defs) {
            continue;
        }
        if def_is_in_pruned_files(&mut sf_cache, dep.def_id(), pruned_files) {
            return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                "transitive helper `{}` lives in a speculatively pruned file",
                tcx.symbol_name(dep).name
            )));
        }
        let dep_sym = tcx.symbol_name(dep).name.to_string();
        if seen_syms.insert(dep_sym) {
            if helper_instances.len() >= MAX_TRANSITIVE_HELPERS {
                return Err(DeltaFallbackReason::EmitFailed(format!(
                    "delta transitive helper limit ({MAX_TRANSITIVE_HELPERS}) exceeded"
                )));
            }
            helper_instances.push(dep);
            worklist.push(dep);
        }
    }

    // Transitive discovery and lowering in-place inside `first_cx` so every root and
    // helper is lowered exactly once (falling back to a single `probe_cx` + rebuild only
    // when an EII alias or extern signature mismatch prevents in-place promotion).
    let mut need_fallback = false;
    while let Some(inst) = worklist.pop() {
        let sym = tcx.symbol_name(inst).name;
        if !promote_or_predefine_internal_fn(&mut first_cx, inst, sym) {
            worklist.push(inst);
            need_fallback = true;
            break;
        }
        codegen_mir::<WzBuilder<'_, 'tcx>>(&first_cx, inst);
        for dep in first_cx.drain_recorded_fn_instances() {
            if !should_bundle_in_driver_delta(tcx, dep, new_local_defs) {
                continue;
            }
            if def_is_in_pruned_files(&mut sf_cache, dep.def_id(), pruned_files) {
                return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                    "transitive helper `{}` lives in a speculatively pruned file",
                    tcx.symbol_name(dep).name
                )));
            }
            let dep_sym = tcx.symbol_name(dep).name.to_string();
            if seen_syms.insert(dep_sym) {
                if helper_instances.len() >= MAX_TRANSITIVE_HELPERS {
                    return Err(DeltaFallbackReason::EmitFailed(format!(
                        "delta transitive helper limit ({MAX_TRANSITIVE_HELPERS}) exceeded"
                    )));
                }
                helper_instances.push(dep);
                worklist.push(dep);
            }
        }
    }

    if !need_fallback {
        let wz_mod = first_cx.finalize();
        if (cfg!(debug_assertions) || std::env::var_os("WHIZZLER_VERIFY_IR").is_some())
            && let Err(errs) = verify_module(&wz_mod.ir)
        {
            let msg = errs
                .iter()
                .take(5)
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            return Err(DeltaFallbackReason::IrVerificationFailed(msg));
        }
        return Ok(wz_mod);
    }
    drop(first_cx);

    let mut probe_cx = WzCodegenCx::new(tcx, format!("{module_name}_probe"));
    probe_cx.enable_fn_instance_recording();
    while let Some(inst) = worklist.pop() {
        let sym = tcx.symbol_name(inst).name;
        let can_reuse = promote_or_predefine_internal_fn(&mut probe_cx, inst, sym);
        let deps = if can_reuse {
            codegen_mir::<WzBuilder<'_, 'tcx>>(&probe_cx, inst);
            probe_cx.drain_recorded_fn_instances()
        } else {
            let mut single_cx = WzCodegenCx::new(tcx, format!("{module_name}_probe_eii"));
            single_cx.enable_fn_instance_recording();
            single_cx.predefine_fn(inst, RustcLinkage::Internal, RustcVisibility::Default, sym);
            codegen_mir::<WzBuilder<'_, 'tcx>>(&single_cx, inst);
            single_cx.drain_recorded_fn_instances()
        };
        for dep in deps {
            if !should_bundle_in_driver_delta(tcx, dep, new_local_defs) {
                continue;
            }
            if def_is_in_pruned_files(&mut sf_cache, dep.def_id(), pruned_files) {
                return Err(DeltaFallbackReason::InlineFanoutExceeded(format!(
                    "transitive helper `{}` lives in a speculatively pruned file",
                    tcx.symbol_name(dep).name
                )));
            }
            let dep_sym = tcx.symbol_name(dep).name.to_string();
            if seen_syms.insert(dep_sym) {
                if helper_instances.len() >= MAX_TRANSITIVE_HELPERS {
                    return Err(DeltaFallbackReason::EmitFailed(format!(
                        "delta transitive helper limit ({MAX_TRANSITIVE_HELPERS}) exceeded"
                    )));
                }
                helper_instances.push(dep);
                worklist.push(dep);
            }
        }
    }
    drop(probe_cx);

    let mut cx = WzCodegenCx::new(tcx, module_name.to_string());
    for &inst in root_instances {
        cx.predefine_fn(
            inst,
            RustcLinkage::External,
            RustcVisibility::Default,
            tcx.symbol_name(inst).name,
        );
    }
    for &inst in &helper_instances {
        cx.predefine_fn(
            inst,
            RustcLinkage::Internal,
            RustcVisibility::Default,
            tcx.symbol_name(inst).name,
        );
    }
    for &inst in root_instances.iter().chain(helper_instances.iter()) {
        codegen_mir::<WzBuilder<'_, 'tcx>>(&cx, inst);
    }
    let wz_mod = cx.finalize();
    if (cfg!(debug_assertions) || std::env::var_os("WHIZZLER_VERIFY_IR").is_some())
        && let Err(errs) = verify_module(&wz_mod.ir)
    {
        let msg = errs
            .iter()
            .take(5)
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(DeltaFallbackReason::IrVerificationFailed(msg));
    }
    Ok(wz_mod)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let n = SIDECAR_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("wz_mir_sidecar_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    fn dir_entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .expect("read scratch dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A temp-sidecar write that fails partway must remove the partial temp file and the
    /// previous (now unvouched-for) baseline, and report the failure.
    #[test]
    fn failed_partial_sidecar_write_removes_temp_and_previous_baseline() {
        let dir = scratch_dir("partial");
        let path = delta_abi_sidecar_path(&dir);
        fs::write(&path, b"{\"previous\":\"baseline\"}").unwrap();

        let err =
            save_sidecar_bytes_with(&path, b"{\"schema_version\":2,\"partial\":true}", |f, b| {
                f.write_all(&b[..b.len() / 2])?;
                Err(std::io::Error::other("injected short write"))
            })
            .expect_err("injected write failure must fail the save");
        assert!(err.contains("injected short write"), "{err}");
        assert_eq!(
            dir_entries(&dir),
            Vec::<String>::new(),
            "no partial temp sidecar and no stale baseline may remain"
        );

        // A successful save still commits atomically and leaves no temp sibling.
        save_sidecar_bytes_with(&path, b"{}", |f, b| f.write_all(b)).expect("clean save");
        assert_eq!(
            dir_entries(&dir),
            vec![DELTA_ABI_SIDECAR_FILENAME.to_string()]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalidating_a_missing_or_directory_sidecar_is_not_an_error() {
        let dir = scratch_dir("inval");
        let path = delta_abi_sidecar_path(&dir);
        invalidate_delta_abi_sidecar(&path).expect("missing sidecar");
        fs::write(&path, b"{}").unwrap();
        invalidate_delta_abi_sidecar(&path).expect("regular sidecar is removed");
        assert!(!path.exists());
        fs::create_dir(&path).unwrap();
        invalidate_delta_abi_sidecar(&path).expect("a directory can never load as a baseline");
        let blocker = dir.join("blocker");
        fs::write(&blocker, b"file").unwrap();
        invalidate_delta_abi_baseline(&blocker.join("delta"))
            .expect("no sidecar can exist under a regular file");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_to_json_string_matches_serde_dom_and_roundtrips() {
        let mut items = BTreeMap::new();
        items.insert("crate::a".to_string(), "sig:0123".to_string());
        items.insert("dep:C:\\win\\file\"1\n.txt".to_string(), "layout:4:abcd".to_string());

        let mut body_hashes = BTreeMap::new();
        body_hashes.insert("crate::a".to_string(), "deadbeef".to_string());

        let mut inline_dependents = BTreeMap::new();
        inline_dependents.insert(
            "crate::inl".to_string(),
            vec!["crate::c1".to_string(), "crate::c2".to_string()],
        );

        let mut source_files = BTreeMap::new();
        source_files.insert("/ws/src/lib.rs".to_string(), "12:aaaa".to_string());
        source_files.insert("C:\\ws\\src\\sub.rs".to_string(), "99:bbbb".to_string());

        let mut inline_callee_files = BTreeSet::new();
        inline_callee_files.insert("/ws/src/lib.rs".to_string());

        let crate_name = "demo_crate".to_string();
        let target_triple = "aarch64-apple-darwin".to_string();
        let crate_abi_hash = DeltaAbiFingerprint::compute_crate_abi_hash(
            DELTA_ABI_SCHEMA_VERSION,
            &crate_name,
            &target_triple,
            &items,
        );
        let source_files_hash =
            DeltaAbiFingerprint::compute_source_files_hash(&source_files, &inline_callee_files);

        let fp = DeltaAbiFingerprint {
            schema_version: DELTA_ABI_SCHEMA_VERSION,
            crate_name,
            target_triple,
            crate_abi_hash,
            items,
            body_hashes,
            inline_dependents,
            source_files,
            inline_callee_files,
            source_files_hash,
            artifacts: vec![
                BaselineArtifact {
                    path: PathBuf::from("/ws/target/libdemo.rlib"),
                    size: 12345,
                    blake3: "cafe01".to_string(),
                },
                BaselineArtifact {
                    path: PathBuf::from("C:\\ws\\out\\app\"x.exe"),
                    size: 67890,
                    blake3: "babe02".to_string(),
                },
            ],
        };

        let streamed = fp.to_json_string().expect("streamed json");

        // Compare byte-for-byte against a reference `serde_json::Value` DOM build.
        let mut root = serde_json::Map::new();
        root.insert(
            "schema_version".to_string(),
            serde_json::Value::from(fp.schema_version),
        );
        root.insert(
            "crate_name".to_string(),
            serde_json::Value::String(fp.crate_name.clone()),
        );
        root.insert(
            "target_triple".to_string(),
            serde_json::Value::String(fp.target_triple.clone()),
        );
        root.insert(
            "crate_abi_hash".to_string(),
            serde_json::Value::String(fp.crate_abi_hash.clone()),
        );
        root.insert(
            "items".to_string(),
            serde_json::Value::Object(
                fp.items
                    .iter()
                    .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
                    .collect(),
            ),
        );
        root.insert(
            "body_hashes".to_string(),
            serde_json::Value::Object(
                fp.body_hashes
                    .iter()
                    .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
                    .collect(),
            ),
        );
        root.insert(
            "inline_dependents".to_string(),
            serde_json::Value::Object(
                fp.inline_dependents
                    .iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            serde_json::Value::Array(
                                v.iter()
                                    .map(|s| serde_json::Value::String(s.clone()))
                                    .collect(),
                            ),
                        )
                    })
                    .collect(),
            ),
        );
        root.insert(
            "source_files".to_string(),
            serde_json::Value::Object(
                fp.source_files
                    .iter()
                    .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
                    .collect(),
            ),
        );
        root.insert(
            "inline_callee_files".to_string(),
            serde_json::Value::Array(
                fp.inline_callee_files
                    .iter()
                    .map(|s| serde_json::Value::String(s.clone()))
                    .collect(),
            ),
        );
        root.insert(
            "source_files_hash".to_string(),
            serde_json::Value::String(fp.source_files_hash.clone()),
        );
        root.insert(
            "artifacts".to_string(),
            serde_json::Value::Array(
                fp.artifacts
                    .iter()
                    .map(|a| {
                        serde_json::json!({
                            "path": a.path.to_str().unwrap(),
                            "size": a.size,
                            "blake3": a.blake3,
                        })
                    })
                    .collect(),
            ),
        );
        let expected = serde_json::to_string(&serde_json::Value::Object(root)).unwrap();
        assert_eq!(streamed, expected);

        let decoded = DeltaAbiFingerprint::from_json_str(&streamed).expect("roundtrip decode");
        assert_eq!(decoded, fp);

        // Verify pre-serialized suffix save matches `to_json_string` byte-for-byte.
        let dir = scratch_dir("suffix_json");
        let suffix_path = dir.join("sidecar.json");
        let suffix = fp.to_json_suffix_bytes();
        fp.save_to_path_with_suffix(&suffix_path, &suffix)
            .expect("save with suffix");
        let saved = fs::read_to_string(&suffix_path).expect("read saved suffix json");
        assert_eq!(saved, expected);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hash_file_blake3_and_fnv1a_matches_separate_passes() {
        let dir = scratch_dir("dual_hash");
        let file = dir.join("payload.bin");
        let payload: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        fs::write(&file, &payload).unwrap();

        let (sz1, b1) = hash_file(&file).unwrap();
        let f1 = fnv1a_64(&payload);
        let (sz2, b2, f2) = hash_file_blake3_and_fnv1a(&file).unwrap();
        assert_eq!((sz1, b1, f1), (sz2, b2, f2));

        let _ = fs::remove_dir_all(&dir);
    }

    fn test_rustc_sysroot() -> String {
        std::process::Command::new(
            std::env::var_os("RUSTC").unwrap_or_else(|| std::ffi::OsString::from("rustc")),
        )
        .args(["--print", "sysroot"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .expect("resolve sysroot")
    }

    #[test]
    fn item_digests_survive_def_index_shifts_and_reject_real_changes() {
        extern crate rustc_interface;
        use rustc_driver::{Callbacks, Compilation};
        use rustc_interface::interface;

        let sysroot = test_rustc_sysroot();
        let dir = scratch_dir("def_index_stability");
        let incr_dir = dir.join("incr");
        let src = dir.join("lib.rs");
        let out_rlib = dir.join("librepro.rlib");
        fs::write(&out_rlib, b"stand-in baseline rlib").unwrap();

        let base_src = r#"
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run { pub count: u32, pub added: bool, pub removed: bool }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change<V> { pub value: V, pub count: u32, pub added: bool, pub removed: bool }

#[repr(u8)]
pub enum ExplicitDiscr { A = 1, B = 2 }

pub(crate) mod inner {
    #[allow(dead_code)]
    pub(crate) fn helper(x: u64) -> u64 { x + 1 }
}

pub fn build_changes<'a, T: ?Sized, V>(
    runs: &[Run],
    old_tokens: &[&'a T],
    new_tokens: &[&'a T],
    join: impl Fn(&[&'a T]) -> V,
) -> Vec<Change<V>> {
    let mut old_pos = 0usize;
    let mut new_pos = 0usize;
    runs.iter()
        .map(|run| {
            let count = run.count as usize;
            let value = if run.removed {
                let value = join(&old_tokens[old_pos..old_pos + count]);
                old_pos += count;
                value
            } else {
                let value = join(&new_tokens[new_pos..new_pos + count]);
                new_pos += count;
                if !run.added {
                    old_pos += count;
                }
                value
            };
            Change { value, count: run.count, added: run.added, removed: run.removed }
        })
        .collect()
}

pub fn takes_fn_ptr(f: fn(&str) -> usize, s: &str) -> usize { f(s) }
pub struct WithFnPtr { pub cb: fn(&str) -> usize }
pub type FnAlias = fn(&str) -> usize;
pub fn has_closure(xs: &[u64]) -> Vec<u64> { xs.iter().map(|x| x + 1).collect() }
pub fn rpit<'a>(xs: &'a [u64]) -> impl Iterator<Item = &'a u64> + 'a { xs.iter() }
pub async fn async_helper(s: &str) -> usize { s.len() }
pub trait MyTrait {
    type Assoc;
    fn call(&self, cb: impl Fn(&str));
}
impl MyTrait for Run {
    type Assoc = fn(&str) -> usize;
    fn call(&self, cb: impl Fn(&str)) { cb("ok"); }
}
pub const MY_CONST: usize = 42;
pub static MY_STATIC: u64 = 123;
"#;

        enum Mode {
            RecordDriverBaseline(PathBuf),
            DriverDelta { rlib: PathBuf, changed: Vec<PathBuf> },
        }

        struct Probe {
            mode: Mode,
            fp: Option<DeltaAbiFingerprint>,
            delta_res: Option<Result<DeltaCompileReport, DeltaFallbackReason>>,
        }
        impl Callbacks for Probe {
            fn after_analysis<'tcx>(
                &mut self,
                _compiler: &interface::Compiler,
                tcx: TyCtxt<'tcx>,
            ) -> Compilation {
                match &self.mode {
                    Mode::RecordDriverBaseline(rlib) => {
                        let pending = PendingDriverBaseline::capture(tcx, rlib.clone());
                        self.fp = Some(pending.fingerprint.clone());
                        pending.persist().expect("persist baseline");
                    }
                    Mode::DriverDelta { rlib, changed } => {
                        self.fp = Some(compute_crate_abi_fingerprint(tcx));
                        self.delta_res = Some(compile_driver_rlib_delta(tcx, rlib, changed));
                    }
                }
                Compilation::Stop
            }
        }

        let run_probe = |source: &str, extra: &[String], mode: Mode| -> Probe {
            fs::write(&src, source).unwrap();
            let mut args = vec![
                "rustc".to_string(),
                "--crate-type=lib".to_string(),
                "--crate-name=repro_diff".to_string(),
                "--edition=2024".to_string(),
                "--sysroot".to_string(),
                sysroot.clone(),
            ];
            args.extend(extra.iter().cloned());
            args.extend([
                src.to_str().unwrap().to_string(),
                "-o".to_string(),
                out_rlib.to_str().unwrap().to_string(),
            ]);
            let mut p = Probe {
                mode,
                fp: None,
                delta_res: None,
            };
            let st = rustc_driver::catch_with_exit_code(|| {
                rustc_driver::compiler_entrypoint(&args, &mut p);
            });
            assert_eq!(st, std::process::ExitCode::SUCCESS);
            p
        };

        // 1. Record baseline WITH `-C incremental=<incr_dir>` (matching cold debug builds).
        let incr_args = vec!["-C".to_string(), format!("incremental={}", incr_dir.display())];
        let base_probe = run_probe(
            base_src,
            &incr_args,
            Mode::RecordDriverBaseline(out_rlib.clone()),
        );
        let base_fp = base_probe.fp.unwrap();

        // 2. Append a dead private leaf fn at the bottom WITHOUT `-C incremental`
        //    (mirrors `hotedit` speculative/non-incremental delta compile on `omp-diff`).
        let appended_src = format!(
            "{base_src}\n#[allow(dead_code)]\nfn __wz_bench_leaf_1(x: u64) -> u64 {{ x.wrapping_add(1) }}\n"
        );
        let p_append = run_probe(
            &appended_src,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        );
        let append_fp = p_append.fp.unwrap();
        for (k, v1) in &base_fp.items {
            assert_eq!(
                append_fp.items.get(k),
                Some(v1),
                "appended dead leaf fn must not alter digest of existing item `{k}`"
            );
        }
        let append_report = p_append
            .delta_res
            .unwrap()
            .expect("appended dead leaf fn must succeed as 0-root delta hit");
        assert!(append_report.dirty_symbols.is_empty());
        assert!(append_report.object_path.is_none());

        // 3. Prepend a dead private leaf fn at the TOP of the file (shifting every line & DefIndex).
        let prepended_src = format!(
            "#[allow(dead_code)]\nfn __wz_bench_leaf_0(x: u64) -> u64 {{ x.wrapping_add(1) }}\n{base_src}"
        );
        let p_prepend = run_probe(
            &prepended_src,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        );
        let prepend_fp = p_prepend.fp.unwrap();
        for (k, v1) in &base_fp.items {
            assert_eq!(
                prepend_fp.items.get(k),
                Some(v1),
                "prepended dead leaf fn must not alter digest of existing item `{k}`"
            );
        }
        let prepend_report = p_prepend
            .delta_res
            .unwrap()
            .expect("prepended dead leaf fn must succeed as 0-root delta hit");
        assert!(prepend_report.dirty_symbols.is_empty());
        assert!(prepend_report.object_path.is_none());

        // 4. Revert back to baseline bytes -> still a clean 0-root delta hit.
        let p_revert = run_probe(
            base_src,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        );
        let revert_report = p_revert
            .delta_res
            .unwrap()
            .expect("revert to baseline must succeed as 0-root delta hit");
        assert!(revert_report.dirty_symbols.is_empty());
        assert!(revert_report.object_path.is_none());

        // 5. Real APIT trait clause change (`Fn` -> `FnMut`) MUST still fail closed.
        let changed_clause = base_src.replace(
            "join: impl Fn(&[&'a T]) -> V,",
            "mut join: impl FnMut(&[&'a T]) -> V,",
        );
        let res_clause = run_probe(
            &changed_clause,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        )
        .delta_res
        .unwrap();
        assert!(
            matches!(res_clause, Err(DeltaFallbackReason::SignatureChanged(_))),
            "expected SignatureChanged for APIT clause change, got {res_clause:?}"
        );

        // 6. Real nested fn-ptr signature change MUST still fail closed.
        let changed_fn_ptr = base_src.replace(
            "pub fn takes_fn_ptr(f: fn(&str) -> usize, s: &str) -> usize { f(s) }",
            "pub fn takes_fn_ptr(f: fn(&[u8]) -> usize, s: &str) -> usize { f(s.as_bytes()) }",
        );
        let res_fn_ptr = run_probe(
            &changed_fn_ptr,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        )
        .delta_res
        .unwrap();
        assert!(
            matches!(res_fn_ptr, Err(DeltaFallbackReason::SignatureChanged(_))),
            "expected SignatureChanged for nested fn-ptr change, got {res_fn_ptr:?}"
        );

        // 7. Real explicit enum discriminant value change MUST still fail closed.
        let changed_discr = base_src.replace("B = 2", "B = 3");
        let res_discr = run_probe(
            &changed_discr,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        )
        .delta_res
        .unwrap();
        assert!(
            matches!(res_discr, Err(DeltaFallbackReason::LayoutChanged(_))),
            "expected LayoutChanged for enum discriminant change, got {res_discr:?}"
        );

        // 8. Real generic function body edit MUST still fail closed.
        let changed_generic_body = base_src.replace("let mut old_pos = 0usize;", "let mut old_pos = 1usize;");
        let res_generic_body = run_probe(
            &changed_generic_body,
            &[],
            Mode::DriverDelta {
                rlib: out_rlib.clone(),
                changed: vec![src.clone()],
            },
        )
        .delta_res
        .unwrap();
        assert!(
            matches!(res_generic_body, Err(DeltaFallbackReason::SignatureChanged(_))),
            "expected SignatureChanged for generic body edit, got {res_generic_body:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_rustc_delta_baseline_env_records_sidecars_and_respects_hook() {
        extern crate rustc_interface;
        use rustc_driver::Callbacks;
        use rustc_interface::interface;
        use std::sync::atomic::AtomicUsize;

        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let sysroot = test_rustc_sysroot();
        let dir = scratch_dir("direct_rustc_baseline");
        let src = dir.join("lib.rs");
        let out_rlib = dir.join("libdirect_base.rlib");
        fs::write(&src, "pub fn answer() -> u64 { 42 }\n").unwrap();

        struct DirectBackendCallbacks;
        impl Callbacks for DirectBackendCallbacks {
            fn config(&mut self, config: &mut interface::Config) {
                config.make_codegen_backend =
                    Some(Box::new(|_sess| Box::new(WzCodegenBackend::new())));
            }
        }

        let run_rustc = |artifact_out: &Path| {
            let args = vec![
                "rustc".to_string(),
                "--crate-type=rlib".to_string(),
                "--crate-name=direct_base".to_string(),
                "--edition=2024".to_string(),
                "--sysroot".to_string(),
                sysroot.clone(),
                src.to_str().unwrap().to_string(),
                "-o".to_string(),
                artifact_out.to_str().unwrap().to_string(),
            ];
            let mut cb = DirectBackendCallbacks;
            let st = rustc_driver::catch_with_exit_code(|| {
                rustc_driver::compiler_entrypoint(&args, &mut cb);
            });
            assert_eq!(st, std::process::ExitCode::SUCCESS);
        };

        let prev = std::env::var_os(crate::driver::DELTA_BASELINE_ENV);
        // SAFETY: guarded by `ENV_LOCK` for the duration of this test.
        unsafe {
            std::env::set_var(crate::driver::DELTA_BASELINE_ENV, &out_rlib);
        }
        run_rustc(&out_rlib);

        let abi_path = driver_sidecar_path(&out_rlib, DRIVER_ABI_SUFFIX);
        let inputs_path = driver_sidecar_path(&out_rlib, DRIVER_INPUTS_SUFFIX);
        assert!(abi_path.is_file(), "expected direct baseline ABI sidecar at {}", abi_path.display());
        assert!(inputs_path.is_file(), "expected direct baseline inputs sidecar at {}", inputs_path.display());

        let loaded = DeltaAbiFingerprint::load_from_path(&abi_path).expect("load direct ABI baseline");
        assert_eq!(loaded.crate_name, "direct_base");
        loaded.verify_artifacts().expect("direct baseline must bind freshly linked rlib");
        let inputs_text = fs::read_to_string(&inputs_path).expect("read inputs sidecar");
        assert!(inputs_text.starts_with("whizzler-inputs-v2\n"));
        assert!(inputs_text.contains("lib.rs"));

        // Verify an installed `post_codegen_tcx_hook` takes precedence and suppresses
        // the direct `WHIZZLER_DELTA_BASELINE` path.
        let out_rlib2 = dir.join("libdirect_base_hooked.rlib");
        let hook_calls = std::sync::Arc::new(AtomicUsize::new(0));
        let hook_calls_clone = std::sync::Arc::clone(&hook_calls);
        // SAFETY: guarded by `ENV_LOCK`.
        unsafe {
            std::env::set_var(crate::driver::DELTA_BASELINE_ENV, &out_rlib2);
        }
        crate::driver::set_post_codegen_tcx_hook(move |_tcx| {
            hook_calls_clone.fetch_add(1, Ordering::SeqCst);
        });
        run_rustc(&out_rlib2);
        assert_eq!(hook_calls.load(Ordering::SeqCst), 1);
        assert!(
            !driver_sidecar_path(&out_rlib2, DRIVER_ABI_SUFFIX).exists(),
            "direct baseline must not run when post_codegen_tcx_hook is installed"
        );

        // Restore original env var.
        // SAFETY: guarded by `ENV_LOCK`.
        unsafe {
            match prev {
                Some(v) => std::env::set_var(crate::driver::DELTA_BASELINE_ENV, v),
                None => std::env::remove_var(crate::driver::DELTA_BASELINE_ENV),
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
