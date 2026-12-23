//! Pre-LTO serialization (`WZIR` v2 + `WZLT` v1) and in-memory zero-copy
//! `WzModuleBuffer` implementing `rustc_codegen_ssa::traits::ModuleBufferMethods`.

use std::sync::{Arc, OnceLock};

use rustc_codegen_ssa::traits::ModuleBufferMethods;
use rustc_hash::{FxHashMap, FxHashSet};

use wz_ir::{DataId, FuncEntry, FuncId, Linkage, Module, Visibility, decode_module, encode_module};
use wz_runtime::lto_envelope::{LtoEnvelopeBuilder, LtoEnvelopeRef, RecordKind};

use crate::cx::WzModule;

/// Complete side-table metadata preserved alongside `wz_ir::Module` inside `WZLT` v1 bundles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WzModuleMeta {
    pub module_name: String,
    pub extern_data: FxHashSet<DataId>,
    pub fn_link_sections: FxHashMap<FuncId, String>,
    pub data_link_sections: FxHashMap<DataId, String>,
    pub fn_aligns: FxHashMap<FuncId, u32>,
    pub data_aliases: Vec<(DataId, DataId, Linkage, Visibility)>,
    pub used_symbols: Vec<String>,
}

impl WzModuleMeta {
    /// Captures all serializable side-table metadata from `module`.
    pub fn from_module(module: &WzModule) -> Self {
        Self::new_from_tables(
            &module.name,
            &module.extern_data,
            &module.fn_link_sections,
            &module.data_link_sections,
            &module.fn_aligns,
            &module.data_aliases,
            &module.used_symbols,
        )
    }

    fn new_from_tables(
        name: &str,
        extern_data: &FxHashSet<DataId>,
        fn_link_sections: &FxHashMap<FuncId, String>,
        data_link_sections: &FxHashMap<DataId, String>,
        fn_aligns: &FxHashMap<FuncId, u32>,
        data_aliases: &[(DataId, DataId, Linkage, Visibility)],
        used_symbols: &[String],
    ) -> Self {
        let mut out = Self::with_extern_data(name, extern_data.clone());
        out.fn_link_sections.extend(
            fn_link_sections
                .iter()
                .map(|(&fid, sec)| (fid, sec.clone())),
        );
        out.data_link_sections.extend(
            data_link_sections
                .iter()
                .map(|(&did, sec)| (did, sec.clone())),
        );
        out.fn_aligns.extend(fn_aligns.iter().map(|(&f, &a)| (f, a)));
        out.data_aliases.extend_from_slice(data_aliases);
        out.used_symbols.extend(used_symbols.iter().cloned());
        out
    }

    /// Constructs metadata holding only a module name and `extern_data` declarations.
    pub fn with_extern_data(module_name: impl Into<String>, extern_data: FxHashSet<DataId>) -> Self {
        Self {
            module_name: module_name.into(),
            extern_data,
            ..Self::default()
        }
    }

    /// Applies this metadata onto a `WzModule`.
    pub fn apply_to(self, module: &mut WzModule) {
        module.extern_data = self.extern_data;
        module.fn_link_sections = self.fn_link_sections;
        module.data_link_sections = self.data_link_sections;
        module.fn_aligns = self.fn_aligns;
        module.data_aliases = self.data_aliases;
        module.used_symbols = self.used_symbols;
    }
}

/// Envelope header flag indicating a ThinLTO module payload (versus FatLTO).
pub const WZLT_FLAG_THIN_LTO: u16 = 1 << 0;

/// Serialized module buffer returned by `WriteBackendMethods::serialize_module`.
///
/// Retains both an optional live `Arc<WzModule>` for zero-copy same-process LTO
/// and lazily encoded canonical `WZLT` v1 wire bytes so `ModuleBufferMethods::data()`
/// works seamlessly for incremental caching / cross-process LTO while skipping
/// wire encoding entirely when `ThinLocal` consumes the live module in memory.
pub struct WzModuleBuffer {
    wire: OnceLock<Vec<u8>>,
    live: Option<Arc<WzModule>>,
    is_thin: bool,
}

impl WzModuleBuffer {
    /// Wraps `module` for in-process LTO, encoding the verified `WZLT` v1 envelope
    /// lazily on the first call to [`ModuleBufferMethods::data`].
    pub fn from_module(module: WzModule, is_thin: bool) -> Self {
        Self {
            wire: OnceLock::new(),
            live: Some(Arc::new(module)),
            is_thin,
        }
    }

    /// Constructs a buffer directly from pre-encoded `WZLT` v1 bytes.
    pub fn from_bytes(wire: Vec<u8>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(wire);
        Self {
            wire: cell,
            live: None,
            is_thin: false,
        }
    }

    /// Returns the live in-memory `WzModule` if this buffer originated in-process.
    pub fn live_module(&self) -> Option<&Arc<WzModule>> {
        self.live.as_ref()
    }

    /// Decodes the `wz_ir::Module` (preferring the live in-memory clone if present,
    /// otherwise strictly verifying and decoding the `WZLT` v1 + `WZIR` v2 wire bytes).
    pub fn to_ir_module(&self) -> Result<Module, String> {
        if let Some(live) = &self.live {
            return Ok(live.ir.clone());
        }
        decode_wzlt_module(self.data())
    }

    /// Decodes both the `wz_ir::Module` and its `extern_data` declaration set.
    pub fn to_ir_and_extern_data(&self) -> Result<(Module, FxHashSet<DataId>), String> {
        self.to_ir_and_meta().map(|(ir, meta)| (ir, meta.extern_data))
    }

    /// Decodes both the `wz_ir::Module` and its complete [`WzModuleMeta`] side tables.
    pub fn to_ir_and_meta(&self) -> Result<(Module, WzModuleMeta), String> {
        if let Some(live) = &self.live {
            return Ok((live.ir.clone(), WzModuleMeta::from_module(live)));
        }
        decode_wzlt_bundle_full(self.data())
    }
}

impl ModuleBufferMethods for WzModuleBuffer {
    fn data(&self) -> &[u8] {
        self.wire.get_or_init(|| {
            let live = self
                .live
                .as_ref()
                .expect("WzModuleBuffer without wire bytes must hold a live module");
            encode_wzlt_bundle_full(live, self.is_thin)
                .expect("WZIR/WZLT serialization of verified module should never fail")
        })
    }
}

/// Symbol summary stored in `RecordKind::ModuleSummary` for ThinLTO and cross-crate indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSymbolSummary {
    pub module_name: String,
    pub defined_funcs: Vec<String>,
    pub extern_funcs: Vec<String>,
    pub defined_data: Vec<String>,
    pub used_symbols: Vec<String>,
}

impl ModuleSymbolSummary {
    pub fn from_ir(module_name: &str, ir: &Module) -> Self {
        Self::from_ir_with_used(module_name, ir, &[])
    }

    pub fn from_ir_with_used(module_name: &str, ir: &Module, used_symbols: &[String]) -> Self {
        let mut defined_funcs = Vec::with_capacity(ir.functions.len());
        let mut extern_funcs = Vec::with_capacity(ir.extern_funcs.len());
        for entry in &ir.func_index {
            match *entry {
                FuncEntry::Defined(fi) => {
                    defined_funcs.push(ir.functions[fi as usize].name.clone());
                }
                FuncEntry::Extern(ei) => {
                    extern_funcs.push(ir.extern_funcs[ei as usize].name.clone());
                }
            }
        }
        let defined_data = ir.data_objects.iter().map(|d| d.name.clone()).collect();
        Self {
            module_name: module_name.to_string(),
            defined_funcs,
            extern_funcs,
            defined_data,
            used_symbols: used_symbols.to_vec(),
        }
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        serde_json::json!({
            "module_name": self.module_name,
            "defined_funcs": self.defined_funcs,
            "extern_funcs": self.extern_funcs,
            "defined_data": self.defined_data,
            "used_symbols": self.used_symbols,
        })
        .to_string()
        .into_bytes()
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let val: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid WZLT ModuleSummary JSON: {e}"))?;
        let module_name = val["module_name"].as_str().unwrap_or_default().to_string();
        let read_str_array = |field: &str| -> Vec<String> {
            val[field]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(Self {
            module_name,
            defined_funcs: read_str_array("defined_funcs"),
            extern_funcs: read_str_array("extern_funcs"),
            defined_data: read_str_array("defined_data"),
            used_symbols: read_str_array("used_symbols"),
        })
    }
}

fn linkage_to_tag(linkage: Linkage) -> u8 {
    match linkage {
        Linkage::External => 0,
        Linkage::Internal => 1,
        Linkage::Private => 2,
        Linkage::WeakOdr => 3,
        Linkage::LinkOnceOdr => 4,
        Linkage::WeakAny => 5,
        Linkage::LinkOnceAny => 6,
        Linkage::AvailableExternally => 7,
        Linkage::Common => 8,
    }
}

fn linkage_from_tag(tag: u64) -> Option<Linkage> {
    match tag {
        0 => Some(Linkage::External),
        1 => Some(Linkage::Internal),
        2 => Some(Linkage::Private),
        3 => Some(Linkage::WeakOdr),
        4 => Some(Linkage::LinkOnceOdr),
        5 => Some(Linkage::WeakAny),
        6 => Some(Linkage::LinkOnceAny),
        7 => Some(Linkage::AvailableExternally),
        8 => Some(Linkage::Common),
        _ => None,
    }
}

fn visibility_to_tag(vis: Visibility) -> u8 {
    match vis {
        Visibility::Default => 0,
        Visibility::Hidden => 1,
        Visibility::Protected => 2,
    }
}

fn visibility_from_tag(tag: u64) -> Option<Visibility> {
    match tag {
        0 => Some(Visibility::Default),
        1 => Some(Visibility::Hidden),
        2 => Some(Visibility::Protected),
        _ => None,
    }
}

/// Encodes a full [`WzModule`] (SSA IR plus all side-table metadata) into a
/// BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_full(module: &WzModule, is_thin: bool) -> Result<Vec<u8>, String> {
    let meta = WzModuleMeta::from_module(module);
    encode_wzlt_bundle_with_meta(&module.ir, &meta, is_thin)
}

/// Encodes a `wz_ir::Module` into a BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle(
    module_name: &str,
    ir: &Module,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    encode_wzlt_bundle_with_externs(module_name, ir, &FxHashSet::default(), is_thin)
}

/// Encodes a `wz_ir::Module` and its `extern_data` declaration set into a
/// BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_with_externs(
    module_name: &str,
    ir: &Module,
    extern_data: &FxHashSet<DataId>,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let meta = WzModuleMeta::with_extern_data(module_name, extern_data.clone());
    encode_wzlt_bundle_with_meta(ir, &meta, is_thin)
}

/// Encodes a `wz_ir::Module` together with all [`WzModuleMeta`] side tables into a
/// deterministic BLAKE3-verified `WZLT` v1 envelope.
pub fn encode_wzlt_bundle_with_meta(
    ir: &Module,
    meta: &WzModuleMeta,
    is_thin: bool,
) -> Result<Vec<u8>, String> {
    let wzir_bytes = encode_module(ir);

    let mut extern_ids: Vec<u32> = meta.extern_data.iter().map(|d| d.raw()).collect();
    extern_ids.sort_unstable();

    let mut fn_sections: Vec<(u32, &str)> = meta
        .fn_link_sections
        .iter()
        .map(|(f, s)| (f.raw(), s.as_str()))
        .collect();
    fn_sections.sort_unstable();

    let mut data_sections: Vec<(u32, &str)> = meta
        .data_link_sections
        .iter()
        .map(|(d, s)| (d.raw(), s.as_str()))
        .collect();
    data_sections.sort_unstable();

    let mut fn_aligns: Vec<(u32, u32)> = meta
        .fn_aligns
        .iter()
        .map(|(f, a)| (f.raw(), *a))
        .collect();
    fn_aligns.sort_unstable();

    let data_aliases: Vec<(u32, u32, u8, u8)> = meta
        .data_aliases
        .iter()
        .map(|&(a, t, l, v)| (a.raw(), t.raw(), linkage_to_tag(l), visibility_to_tag(v)))
        .collect();

    let target_meta = serde_json::json!({
        "module_name": meta.module_name,
        "arch": format!("{:?}", ir.target.arch),
        "os": format!("{:?}", ir.target.os),
        "abi": format!("{:?}", ir.target.abi),
        "thin": is_thin,
        "extern_data": extern_ids,
        "fn_link_sections": fn_sections,
        "data_link_sections": data_sections,
        "fn_aligns": fn_aligns,
        "data_aliases": data_aliases,
        "used_symbols": meta.used_symbols,
    })
    .to_string()
    .into_bytes();
    let flags = if is_thin { WZLT_FLAG_THIN_LTO } else { 0 };
    let mut builder = LtoEnvelopeBuilder::with_flags(flags);
    builder
        .add_record(RecordKind::WzirBitcode, 0, wzir_bytes)
        .add_record(RecordKind::TargetMeta, 0, target_meta);
    // Only emit JSON `ModuleSummary` for ThinLocal/ThinLTO bitcode where `prepare_thin`
    // indexes summaries without decoding IR. Lazy `.rlib` bundles (`!is_thin`) are read
    // via `decode_wzlt_bundle_full` directly, and `decode_wzlt_summary` already falls back
    // to decoding IR if ever invoked on a non-thin bundle.
    if is_thin {
        let sym_summary =
            ModuleSymbolSummary::from_ir_with_used(&meta.module_name, ir, &meta.used_symbols)
                .to_json_bytes();
        builder.add_record(RecordKind::ModuleSummary, 0, sym_summary);
    }
    builder
        .encode()
        .map_err(|e| format!("failed to encode WZLT v1 envelope: {e}"))
}

/// Strictly validates and decodes a `WZLT` v1 envelope (or raw `WZIR` v2 bytes)
/// back into a `wz_ir::Module`.
pub fn decode_wzlt_module(bytes: &[u8]) -> Result<Module, String> {
    decode_wzlt_bundle_full(bytes).map(|(m, _)| m)
}

/// Strictly validates and decodes a `WZLT` v1 envelope (or raw `WZIR` v2 bytes)
/// back into a `(wz_ir::Module, extern_data)` pair.
pub fn decode_wzlt_module_with_externs(bytes: &[u8]) -> Result<(Module, FxHashSet<DataId>), String> {
    decode_wzlt_bundle_full(bytes).map(|(m, meta)| (m, meta.extern_data))
}

/// Strictly validates and decodes a `WZLT` v1 envelope (or raw `WZIR` v2 bytes)
/// back into a `(wz_ir::Module, WzModuleMeta)` pair preserving every side table.
pub fn decode_wzlt_bundle_full(bytes: &[u8]) -> Result<(Module, WzModuleMeta), String> {
    if bytes.starts_with(b"WZLT") {
        let env =
            LtoEnvelopeRef::decode(bytes).map_err(|e| format!("invalid WZLT v1 envelope: {e}"))?;
        let rec = env
            .first_of_kind(RecordKind::WzirBitcode)
            .ok_or_else(|| "WZLT v1 envelope missing WzirBitcode record".to_string())?;
        let ir = decode_module(rec.payload)
            .map_err(|e| format!("invalid WZIR v2 payload inside WZLT: {e}"))?;
        let mut meta = WzModuleMeta::default();
        if let Some(meta_rec) = env.first_of_kind(RecordKind::TargetMeta)
            && let Ok(val) = serde_json::from_slice::<serde_json::Value>(meta_rec.payload)
        {
            if let Some(name) = val.get("module_name").and_then(|v| v.as_str()) {
                meta.module_name = name.to_owned();
            }
            if let Some(arr) = val.get("extern_data").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(raw) = item.as_u64()
                        && let Ok(raw_u32) = u32::try_from(raw)
                    {
                        let did = DataId::new(raw_u32);
                        if did.index() < ir.data_objects.len() {
                            meta.extern_data.insert(did);
                        }
                    }
                }
            }
            if let Some(arr) = val.get("fn_link_sections").and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(pair) = entry.as_array()
                        && pair.len() == 2
                        && let Some(raw) = pair[0].as_u64().and_then(|n| u32::try_from(n).ok())
                        && let Some(sec) = pair[1].as_str()
                    {
                        let fid = FuncId::new(raw);
                        if fid.index() < ir.func_index.len() {
                            meta.fn_link_sections.insert(fid, sec.to_owned());
                        }
                    }
                }
            }
            if let Some(arr) = val.get("data_link_sections").and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(pair) = entry.as_array()
                        && pair.len() == 2
                        && let Some(raw) = pair[0].as_u64().and_then(|n| u32::try_from(n).ok())
                        && let Some(sec) = pair[1].as_str()
                    {
                        let did = DataId::new(raw);
                        if did.index() < ir.data_objects.len() {
                            meta.data_link_sections.insert(did, sec.to_owned());
                        }
                    }
                }
            }
            if let Some(arr) = val.get("fn_aligns").and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(pair) = entry.as_array()
                        && pair.len() == 2
                        && let Some(raw) = pair[0].as_u64().and_then(|n| u32::try_from(n).ok())
                        && let Some(align) = pair[1].as_u64().and_then(|n| u32::try_from(n).ok())
                    {
                        let fid = FuncId::new(raw);
                        if fid.index() < ir.func_index.len() {
                            meta.fn_aligns.insert(fid, align);
                        }
                    }
                }
            }
            if let Some(arr) = val.get("data_aliases").and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(quad) = entry.as_array()
                        && quad.len() == 4
                        && let Some(a) = quad[0].as_u64().and_then(|n| u32::try_from(n).ok())
                        && let Some(t) = quad[1].as_u64().and_then(|n| u32::try_from(n).ok())
                        && let Some(l) = quad[2].as_u64().and_then(linkage_from_tag)
                        && let Some(v) = quad[3].as_u64().and_then(visibility_from_tag)
                    {
                        let ad = DataId::new(a);
                        let td = DataId::new(t);
                        if ad.index() < ir.data_objects.len() && td.index() < ir.data_objects.len() {
                            meta.data_aliases.push((ad, td, l, v));
                        }
                    }
                }
            }
            if let Some(arr) = val.get("used_symbols").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        meta.used_symbols.push(s.to_owned());
                    }
                }
            }
        }
        Ok((ir, meta))
    } else if bytes.starts_with(b"WZIR") {
        let ir =
            decode_module(bytes).map_err(|e| format!("invalid WZIR v2 payload: {e}"))?;
        Ok((ir, WzModuleMeta::default()))
    } else {
        Err(format!(
            "unrecognized pre-LTO bitcode magic ({} bytes; expected WZLT or WZIR)",
            bytes.len()
        ))
    }
}

/// Extracts the `ModuleSymbolSummary` from a `WZLT` v1 envelope without decoding
/// the full SSA IR bodies (fast path for ThinLTO indexing).
pub fn decode_wzlt_summary(bytes: &[u8]) -> Result<ModuleSymbolSummary, String> {
    let env =
        LtoEnvelopeRef::decode(bytes).map_err(|e| format!("invalid WZLT v1 envelope: {e}"))?;
    if let Some(rec) = env.first_of_kind(RecordKind::ModuleSummary) {
        return ModuleSymbolSummary::from_json_bytes(rec.payload);
    }
    let (ir, meta) = decode_wzlt_bundle_full(bytes)?;
    Ok(ModuleSymbolSummary::from_ir_with_used(
        &meta.module_name,
        &ir,
        &meta.used_symbols,
    ))
}
