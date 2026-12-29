//! Dedicated live-image verifier for in-memory Mach-O ARM64 and ELF64
//! (`x86_64` / `aarch64`) delta objects.
//!
//! Runs ahead of executable-slack checks so live in-process dispatch patching
//! does not depend on on-disk slack segments. Fails closed on:
//! - Malformed or unsupported object formats/architectures
//! - Empty defined-function sets
//! - Any TLS relocation (deferred/explicitly escalated to True Restart)
//! - Any relocation kind outside the range-safe loader's supported set
//! - Missing or ambiguous external/private symbol targets in the base binary
//! - Missing DWARF `__eh_frame` on Darwin ARM64 when compact unwind is emitted
//! - Missing dispatch table slot when validating against a dispatch-enabled base

use std::collections::BTreeSet;
use std::fmt;

use object::read::ObjectSection as _;
use object::{
    Architecture, BinaryFormat, Object as _, ObjectSymbol as _, RelocationFlags, RelocationTarget,
    SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// 4-byte framing magic for supervisor -> agent live-patch packets.
pub const PATCH_PACKET_MAGIC: [u8; 4] = *b"WZP1";
/// Widened patches carry an explicit allowlist between the header and the object.
pub const BOUNDARY_PACKET_MAGIC: [u8; 4] = *b"WZP2";

/// Maximum accepted live-patch object size (32 MiB).
pub const MAX_PATCH_OBJ_BYTES: usize = 32 * 1024 * 1024;

/// Encodes one framed `WZP1` live-patch request packet for sending from supervisor to agent.
pub fn encode_patch_packet(expected_generation: u64, obj_bytes: &[u8]) -> Result<Vec<u8>, String> {
    encode_packet(PATCH_PACKET_MAGIC, expected_generation, obj_bytes, &[])
}

/// WZP2 uses the same big-endian generation and object length as WZP1.
/// A u8 count precedes the list of u16-length-prefixed UTF-8 compiler symbols.
/// The object length excludes this list.
pub fn encode_boundary_patch_packet(
    expected_generation: u64,
    obj_bytes: &[u8],
    boundaries: &[String],
) -> Result<Vec<u8>, String> {
    validate_boundary_names(boundaries)?;
    encode_packet(BOUNDARY_PACKET_MAGIC, expected_generation, obj_bytes, boundaries)
}

fn encode_packet(
    magic: [u8; 4],
    expected_generation: u64,
    obj_bytes: &[u8],
    boundaries: &[String],
) -> Result<Vec<u8>, String> {
    let len = u32::try_from(obj_bytes.len())
        .ok()
        .filter(|&n| (n as usize) <= MAX_PATCH_OBJ_BYTES && n > 0)
        .ok_or_else(|| format!("patch object length {} out of bounds", obj_bytes.len()))?;
    let extra = if boundaries.is_empty() {
        0
    } else {
        1 + boundaries.iter().map(|s| 2 + s.len()).sum::<usize>()
    };
    let mut pkt = Vec::with_capacity(16 + extra + obj_bytes.len());
    pkt.extend_from_slice(&magic);
    pkt.extend_from_slice(&expected_generation.to_be_bytes());
    pkt.extend_from_slice(&len.to_be_bytes());
    if magic == BOUNDARY_PACKET_MAGIC {
        pkt.push(boundaries.len() as u8);
        for name in boundaries {
            pkt.extend_from_slice(&(name.len() as u16).to_be_bytes());
            pkt.extend_from_slice(name.as_bytes());
        }
    }
    pkt.extend_from_slice(obj_bytes);
    Ok(pkt)
}

/// Symbol and dispatch-slot index extracted from a running base executable.
#[derive(Clone, Debug, Default)]
pub struct LiveBaseImageIndex {
    pub format: Option<BinaryFormat>,
    pub architecture: Option<Architecture>,
    /// Unambiguously defined symbols in the base image (normalized without leading Mach-O `_`).
    pub defined_symbols: FxHashSet<String>,
    /// Symbols defined more than once locally in the base image; referencing one fails closed.
    pub ambiguous_symbols: FxHashSet<String>,
    /// Undefined dynamic symbols imported from shared libraries (resolvable via `dlsym`).
    pub dynamic_imports: FxHashSet<String>,
    /// Symbols present in the base image's dispatch table (`__DATA,__wz_jtm` / `wz_jt_meta`).
    pub dispatch_slots: FxHashSet<String>,
    /// True if the base image carries a dispatch metadata section at all.
    pub has_dispatch_table: bool,
}

// wz-core's unique_local_name appends a decimal u32 only on collision.
fn dispatch_slot_stem(name: &str) -> Option<&str> {
    let (stem, suffix) = name.rsplit_once(".__wz_slot")?;
    if !suffix.is_empty() {
        let id = suffix.strip_prefix('.')?;
        if id.parse::<u32>().ok()?.to_string() != id {
            return None;
        }
    }
    (!stem.is_empty()).then_some(stem)
}

struct WantedExterns<'a> {
    // Bucket byte lengths modulo 256, with one bit per low six bits of the last byte.
    // Collisions only trigger an extra exact lookup. Rust names often share prefixes.
    endings: [u64; 256],
    names: FxHashMap<&'a [u8], &'a str>,
}

impl<'a> WantedExterns<'a> {
    fn bucket(name: &[u8]) -> (usize, u64) {
        let last = name.last().copied().unwrap_or_default();
        (name.len() % 256, 1u64 << (last & 63))
    }

    fn new(wanted: &FxHashSet<&'a str>) -> Self {
        let mut endings = [0; 256];
        let mut names = FxHashMap::with_capacity_and_hasher(wanted.len(), Default::default());

        for &name in wanted {
            let bytes = name.as_bytes();
            let (bucket, bit) = Self::bucket(bytes);
            endings[bucket] |= bit;
            names.insert(bytes, name);
        }
        Self { endings, names }
    }
}

fn indexed_name<'a>(
    sym: &impl object::ObjectSymbol<'a>,
    fmt: BinaryFormat,
    wanted: Option<&WantedExterns<'a>>,
) -> Option<&'a str> {
    let Some(wanted) = wanted else {
        let raw = sym.name().ok()?;
        return (!raw.is_empty()).then(|| normalized_name(raw, fmt));
    };
    let raw = sym.name_bytes().ok()?;
    if raw.is_empty() {
        return None;
    }
    let name = if fmt == BinaryFormat::MachO { raw.strip_prefix(b"_").unwrap_or(raw) } else { raw };
    let (bucket, bit) = WantedExterns::bucket(name);
    if wanted.endings[bucket] & bit == 0 {
        return None;
    }
    // An exact byte match lets us reuse the already valid UTF-8 requested by the patch.
    wanted.names.get(name).copied()
}

impl LiveBaseImageIndex {
    /// Parses a Mach-O 64 or ELF64 base executable into a [`LiveBaseImageIndex`].
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::index(bytes, None)
    }

    fn index(bytes: &[u8], wanted: Option<&FxHashSet<&str>>) -> Result<Self, String> {
        let file = object::File::parse(bytes)
            .map_err(|e| format!("failed to parse live base executable: {e}"))?;
        let fmt = file.format();
        let arch = file.architecture();
        let mut idx = Self {
            format: Some(fmt),
            architecture: Some(arch),
            ..Self::default()
        };

        // Classify sections once so only actual jump-table labels need suffix parsing.
        let mut text_sections = FxHashSet::default();
        let mut slot_sections = FxHashSet::default();
        for sec in file.sections() {
            if sec.kind() == SectionKind::Text {
                text_sections.insert(sec.index());
            }
            if fmt == BinaryFormat::MachO && sec.segment_name() != Ok(Some("__DATA")) {
                continue;
            }
            match (fmt, sec.name()) {
                (BinaryFormat::MachO, Ok("__wz_jt")) | (BinaryFormat::Elf, Ok("wz_jt")) => {
                    slot_sections.insert(sec.index());
                }
                (BinaryFormat::MachO, Ok("__wz_jtm")) | (BinaryFormat::Elf, Ok("wz_jt_meta")) => {
                    idx.has_dispatch_table |= sec.size() > 0;
                }
                _ => {}
            }
        }

        if wanted.is_some_and(|names| names.is_empty()) {
            return Ok(idx);
        }
        let wanted = wanted.map(WantedExterns::new);
        let track_slots = wanted.is_none() && idx.has_dispatch_table && !slot_sections.is_empty();
        let mut seen_locals = FxHashSet::default();
        let mut slot_owners = FxHashMap::<&str, Option<&str>>::default();
        let mut text_names = Vec::new();
        for sym in file.symbols() {
            let Some(norm) = indexed_name(&sym, fmt, wanted.as_ref()) else { continue };
            let kind = sym.kind();
            if matches!(kind, SymbolKind::Section | SymbolKind::File) {
                continue;
            }
            if sym.is_undefined() {
                idx.dynamic_imports.insert(norm.to_owned());
                continue;
            }
            let global = sym.is_global();
            if track_slots && let Some(section) = sym.section_index() {
                if !global
                    && slot_sections.contains(&section)
                    && let Some(stem) = dispatch_slot_stem(norm)
                {
                    slot_owners.insert(stem, None);
                }
                // Keep every occurrence, including duplicates and names preceding their slots.
                if is_function_kind(fmt, kind) && text_sections.contains(&section) {
                    text_names.push(norm);
                }
            }
            if global || seen_locals.insert(norm) {
                idx.defined_symbols.insert(norm.to_owned());
            } else if let Some(name) = idx.defined_symbols.take(norm) {
                // Move the first local's allocation. Later globals may define it again.
                idx.ambiguous_symbols.insert(name);
            }
        }
        drop(seen_locals);
        for sym in file.dynamic_symbols() {
            let Some(norm) = indexed_name(&sym, fmt, wanted.as_ref()) else { continue };
            let symbols = if sym.is_undefined() {
                &mut idx.dynamic_imports
            } else {
                &mut idx.defined_symbols
            };
            if !symbols.contains(norm) {
                symbols.insert(norm.to_owned());
            }
        }

        // Only the local label is sanitized. Recover the exact compiler name
        // from a unique text definition, never by sanitizing the patch allowlist.
        if !slot_owners.is_empty() {
            let literal = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.');
            let mut scratch = String::new();
            for name in text_names {
                let stem = if name.chars().all(literal) {
                    name
                } else {
                    scratch.clear();
                    scratch.extend(name.chars().map(|c| if literal(c) { c } else { '_' }));
                    scratch.as_str()
                };
                if let Some(owner) = slot_owners.get_mut(stem)
                    && owner.replace(name).is_some()
                {
                    // Even a literal spelling can collide with a sanitized one.
                    slot_owners.remove(stem);
                }
            }
            idx.dispatch_slots.extend(slot_owners.into_values().flatten().map(str::to_owned));
        }

        Ok(idx)
    }

    /// Returns `Ok(())` if `sym` is uniquely resolvable against this base image,
    /// or `Err(LivePatchReject)` if missing or ambiguous.
    pub fn check_extern_resolvable(&self, sym: &str) -> Result<(), LivePatchReject> {
        let norm = normalize_symbol(sym, self.format.unwrap_or(BinaryFormat::Elf));
        self.check_normalized_extern(&norm)
    }

    fn check_normalized_extern(&self, norm: &str) -> Result<(), LivePatchReject> {
        if self.ambiguous_symbols.contains(norm) && !self.defined_symbols.contains(norm) {
            return Err(LivePatchReject::AmbiguousBaseSymbol(norm.to_owned()));
        }
        if self.defined_symbols.contains(norm) || self.dynamic_imports.contains(norm) {
            return Ok(());
        }
        Err(LivePatchReject::MissingExternalSymbol(norm.to_owned()))
    }
}

/// Verified metadata for an in-memory Mach-O/ELF live-patch object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LivePatchVerifyReport {
    pub format: BinaryFormat,
    pub architecture: Architecture,
    pub defined_functions: Vec<String>,
    pub private_definitions: Vec<String>,
    pub required_externs: Vec<String>,
    pub has_eh_frame: bool,
    pub has_lsda: bool,
    pub reloc_count: usize,
}

/// Fail-closed rejection reason explaining why an object cannot be hot-patched in-process
/// and must escalate to Phase 0 True Restart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LivePatchReject {
    MalformedObject(String),
    UnsupportedTarget(String),
    ImageTargetMismatch { expected: String, actual: String },
    NoDefinedFunctions,
    UnsupportedTlsRelocation { section: String, offset: u64, symbol: String },
    UnsupportedRelocation { section: String, offset: u64, kind: String },
    MissingExternalSymbol(String),
    AmbiguousBaseSymbol(String),
    MissingDarwinDwarfUnwind,
    MissingDispatchTable,
}

impl fmt::Display for LivePatchReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedObject(m) => write!(f, "malformed live-patch object: {m}"),
            Self::UnsupportedTarget(t) => write!(f, "unsupported live-patch target: {t}"),
            Self::ImageTargetMismatch { expected, actual } => {
                write!(f, "live-patch target mismatch: base is {expected}, patch is {actual}")
            }
            Self::NoDefinedFunctions => write!(f, "live-patch object defines no functions"),
            Self::UnsupportedTlsRelocation { section, offset, symbol } => write!(
                f,
                "unsupported TLS relocation at {section}+{offset:#x} targeting `{symbol}`"
            ),
            Self::UnsupportedRelocation { section, offset, kind } => write!(
                f,
                "unsupported relocation {kind} at {section}+{offset:#x}"
            ),
            Self::MissingExternalSymbol(s) => {
                write!(f, "external symbol `{s}` not found in live base image")
            }
            Self::AmbiguousBaseSymbol(s) => {
                write!(f, "base image symbol `{s}` is ambiguous across local definitions")
            }
            Self::MissingDarwinDwarfUnwind => {
                write!(f, "Darwin ARM64 live patch missing forced DWARF __eh_frame section")
            }
            Self::MissingDispatchTable => {
                write!(f, "base executable was not built with live dispatch tables")
            }
        }
    }
}

/// Normalizes a symbol name across Mach-O (single leading `_`) and ELF.
pub fn normalize_symbol(raw: &str, format: BinaryFormat) -> String {
    normalized_name(raw, format).to_owned()
}

pub(crate) fn normalized_name(raw: &str, format: BinaryFormat) -> &str {
    match format {
        BinaryFormat::MachO => raw.strip_prefix('_').unwrap_or(raw),
        _ => raw,
    }
}

/// An undefined ELF DW.ref names a slab-local pointer to the underlying
/// external. Verification and relocation must agree on the base lookup key.
pub(crate) fn external_relocation_target(name: &str, format: BinaryFormat) -> (&str, bool) {
    if format == BinaryFormat::Elf
        && let Some(inner) = name.strip_prefix("DW.ref.")
    {
        return (inner, true);
    }
    (name, false)
}

pub const MAX_PATCH_BOUNDARIES: usize = 8;

// Mach-O nlist entries can lack an explicit type. The caller must
// additionally validate that the containing section is executable text.
pub(crate) fn is_function_kind(format: BinaryFormat, kind: SymbolKind) -> bool {
    kind == SymbolKind::Text || (format == BinaryFormat::MachO && kind == SymbolKind::Unknown)
}

/// A suspended frame must keep its original poll and drop code. Recognize
/// rustc's v0 closure namespace (also used for coroutine bodies), legacy
/// escaped names and unmangled names at both ends of dispatch.
pub fn is_generation_private(name: &str) -> bool {
    let raw = name.trim_start_matches('_');
    raw.starts_with("RNC")
        || raw.starts_with("RINC")
        || raw.contains("drop_in_place")
        || raw.contains("{closure")
        || raw.contains("{coroutine")
        || raw.contains("{async")
        || raw.contains("$u7b$closure")
        || raw.contains("$u7b$coroutine")
        || raw.contains("$u7b$async")
        || raw.contains("Future4poll")
        || raw.contains("Future$GT$4poll")
        || raw.ends_with("::poll")
}

pub(crate) fn validate_boundary_names(names: &[String]) -> Result<(), String> {
    if !(1..=MAX_PATCH_BOUNDARIES).contains(&names.len()) {
        return Err(format!("invalid WZP2 boundary count {}", names.len()));
    }
    for (i, name) in names.iter().enumerate() {
        // ACKs are one line with a comma-separated symbol list.
        if name.is_empty()
            || name.len() > u16::MAX as usize
            || name.chars().any(|c| c.is_whitespace() || c.is_control() || c == ',')
            || name.contains(".__wz_")
            || is_generation_private(name)
            || names[..i].contains(name)
        {
            return Err(format!("invalid or duplicate WZP2 boundary at index {i}"));
        }
    }
    Ok(())
}

/// Compiler preflight. Only externs used by this object's relocations can be
/// queried by the object verifier. Scan all definitions of those names, including
/// local duplicates and dynamic imports. The loader still uses its complete
/// index to check the declared boundaries and dispatch slots before publication.
/// The outer error describes an unreadable base, the inner error a rejected patch.
pub fn verify_live_patch_against_binary(
    obj: &[u8],
    binary: &[u8],
    require_dispatch_table: bool,
) -> Result<Result<LivePatchVerifyReport, LivePatchReject>, String> {
    let report = match verify_live_patch_object(obj, None, false) {
        Ok(report) => report,
        Err(reject) => return Ok(Err(reject)),
    };
    let names = report.required_externs.iter().map(String::as_str).collect();
    let base = LiveBaseImageIndex::index(binary, Some(&names))?;
    // Use the ordinary verifier for the definitive decision, including the
    // format, architecture and metadata checks. Objects are small relative to
    // the linked image and neither index nor bytes survive this request.
    Ok(verify_live_patch_object(obj, Some(&base), require_dispatch_table))
}

/// Verifies an in-memory Mach-O 64 (ARM64) or ELF64 (`x86_64` / `aarch64`) delta
/// object before publication to the live process.
pub fn verify_live_patch_object(
    obj_bytes: &[u8],
    base: Option<&LiveBaseImageIndex>,
    require_dispatch_table: bool,
) -> Result<LivePatchVerifyReport, LivePatchReject> {
    verify_object(obj_bytes, base, require_dispatch_table, None)
}

/// Verifies an exact WZP2 allowlist of compiler names (no Mach-O decoration).
pub fn verify_live_patch_boundaries(
    obj_bytes: &[u8],
    base: Option<&LiveBaseImageIndex>,
    require_dispatch_table: bool,
    boundaries: &[String],
) -> Result<LivePatchVerifyReport, LivePatchReject> {
    validate_boundary_names(boundaries).map_err(LivePatchReject::MalformedObject)?;
    if require_dispatch_table && base.is_none() {
        return Err(LivePatchReject::MissingDispatchTable);
    }
    verify_object(obj_bytes, base, require_dispatch_table, Some(boundaries))
}

fn verify_object(
    obj_bytes: &[u8],
    base: Option<&LiveBaseImageIndex>,
    require_dispatch_table: bool,
    boundaries: Option<&[String]>,
) -> Result<LivePatchVerifyReport, LivePatchReject> {
    let file = object::File::parse(obj_bytes)
        .map_err(|e| LivePatchReject::MalformedObject(e.to_string()))?;
    let format = file.format();
    let arch = file.architecture();

    if file.kind() != object::ObjectKind::Relocatable || !file.is_64() || !file.is_little_endian() {
        return Err(LivePatchReject::MalformedObject(
            "expected a little-endian 64-bit relocatable object".into(),
        ));
    }

    if !matches!(
        (format, arch),
        (BinaryFormat::MachO, Architecture::Aarch64)
            | (BinaryFormat::Elf, Architecture::X86_64 | Architecture::Aarch64)
    ) {
        return Err(LivePatchReject::UnsupportedTarget(format!(
            "{format:?}/{arch:?}"
        )));
    }

    if let Some(b) = base {
        if let (Some(bf), Some(ba)) = (b.format, b.architecture)
            && (bf != format || ba != arch)
        {
            return Err(LivePatchReject::ImageTargetMismatch {
                expected: format!("{bf:?}/{ba:?}"),
                actual: format!("{format:?}/{arch:?}"),
            });
        }
        if require_dispatch_table && !b.has_dispatch_table {
            return Err(LivePatchReject::MissingDispatchTable);
        }
    }

    let mut defined_functions: BTreeSet<String> = BTreeSet::new();
    let mut private_definitions: BTreeSet<String> = BTreeSet::new();
    let mut local_defined_all: FxHashSet<String> = FxHashSet::default();
    let mut private_entries = FxHashSet::default();
    let mut boundary_entries = Vec::new();

    for sym in file.symbols() {
        if sym.is_undefined()
            || sym.kind() == SymbolKind::Section
            || sym.kind() == SymbolKind::File
        {
            continue;
        }
        let raw = sym.name().unwrap_or_default();
        if raw.is_empty() {
            if sym.is_global() {
                return Err(LivePatchReject::MalformedObject("unnamed global definition".into()));
            }
            continue;
        }
        let norm = normalize_symbol(raw, format);
        local_defined_all.insert(norm.clone());

        if !sym.is_global() {
            // Ordinary local labels can mark an entry too, especially on Mach-O.
            if boundaries.is_some() && is_generation_private(&norm) {
                private_entries.insert((sym.section_index(), sym.address()));
            }
            private_definitions.insert(norm);
            continue;
        }
        if !is_function_kind(format, sym.kind()) {
            // The ELF writer emits weak unwind indirections even for a
            // completely private group. They never designate code entries.
            let dw_ref = format == BinaryFormat::Elf
                && sym.kind() == SymbolKind::Data
                && sym.is_weak()
                && norm.starts_with("DW.ref.")
                && sym.section_index()
                    .and_then(|si| file.section_by_index(si).ok())
                    .is_some_and(|sec| sec.name().is_ok_and(|s| s.starts_with(".data.DW.ref.")));
            if boundaries.is_some() && !dw_ref {
                return Err(LivePatchReject::MalformedObject(format!(
                    "unexpected WZP2 global data or alias `{norm}`"
                )));
            }
            continue;
        }
        let valid_entry = sym
            .section_index()
            .and_then(|si| file.section_by_index(si).ok())
            .filter(|sec| sec.kind() == SectionKind::Text)
            .is_some_and(|sec| {
                let Some(off) = sym.address().checked_sub(sec.address()) else {
                    return false;
                };
                off < sec.size()
                    && sym.size() <= sec.size() - off
                    && (arch != Architecture::Aarch64 || (off % 4 == 0 && sec.size() - off >= 4))
            });
        if !valid_entry
            || is_generation_private(&norm)
            || (boundaries.is_some() && sym.is_weak())
            || !defined_functions.insert(norm.clone())
        {
            return Err(LivePatchReject::MalformedObject(format!(
                "invalid or duplicate global function `{norm}`"
            )));
        }
        if boundaries.is_some() {
            boundary_entries.push((sym.section_index(), sym.address()));
        }
    }

    if defined_functions.is_empty() {
        return Err(LivePatchReject::NoDefinedFunctions);
    }
    if let Some(names) = boundaries {
        if defined_functions.len() != names.len()
            || names.iter().any(|n| !defined_functions.contains(n) || private_definitions.contains(n))
        {
            return Err(LivePatchReject::MalformedObject(
                "WZP2 boundary list does not match global function definitions".into(),
            ));
        }
        // Symbol order varies by format. Within one section, equal addresses
        // mean equal offsets even when the section has a nonzero virtual base.
        if boundary_entries.iter().any(|entry| private_entries.contains(entry)) {
            return Err(LivePatchReject::MalformedObject(
                "WZP2 boundary aliases a generation-private entry".into(),
            ));
        }
        if require_dispatch_table
            && let Some(b) = base
            && names.iter().any(|n| !b.dispatch_slots.contains(n))
        {
            return Err(LivePatchReject::MissingDispatchTable);
        }
    }

    let mut has_eh_frame = false;
    let mut has_compact_unwind = false;
    let mut has_lsda = false;
    let mut required_externs: BTreeSet<String> = BTreeSet::new();
    let mut reloc_count = 0usize;

    for sec in file.sections() {
        let sec_name = sec.name().unwrap_or("");
        if sec_name == "__eh_frame" || sec_name == ".eh_frame" {
            has_eh_frame = true;
        } else if sec_name == "__compact_unwind" {
            has_compact_unwind = true;
        } else if sec_name == "__gcc_except_table" || sec_name == ".gcc_except_table" {
            has_lsda = true;
        }

        // Skip non-alloc debug/metadata sections; verify all allocatable & unwind sections.
        let is_checked = matches!(
            sec.kind(),
            SectionKind::Text
                | SectionKind::Data
                | SectionKind::ReadOnlyData
                | SectionKind::ReadOnlyDataWithRel
                | SectionKind::ReadOnlyString
        ) || matches!(
            sec_name,
            "__eh_frame" | ".eh_frame" | "__gcc_except_table" | ".gcc_except_table"
        ) || (boundaries.is_some() && sec.kind() == SectionKind::UninitializedData);
        if !is_checked {
            continue;
        }

        for (offset, reloc) in sec.relocations() {
            reloc_count += 1;
            let sym_name = match reloc.target() {
                RelocationTarget::Symbol(sym_idx) => file.symbol_by_index(sym_idx).ok().map(|s| {
                    let name = s.name().ok().unwrap_or("");
                    let is_undef = s.is_undefined() && !name.is_empty();
                    (normalize_symbol(name, format), is_undef)
                }),
                RelocationTarget::Section(_) | RelocationTarget::Absolute => None,
                _ => None,
            };

            let target_label = sym_name
                .as_ref()
                .map(|(n, _)| n.as_str())
                .unwrap_or("<section>");

            validate_reloc_flags(format, arch, sec_name, offset, reloc.flags(), target_label)?;

            if let Some((norm, is_undef)) = sym_name
                && is_undef
            {
                let (target, indirect) = external_relocation_target(&norm, format);
                let shadows = local_defined_all.contains(&norm);
                if boundaries.is_some()
                    && (shadows || (indirect && local_defined_all.contains(target)))
                {
                    return Err(LivePatchReject::MalformedObject(format!(
                        "external relocation `{norm}` shadows a WZP2 definition"
                    )));
                }
                if !shadows {
                    required_externs.insert(target.to_owned());
                }
            }
        }
    }

    if format == BinaryFormat::MachO
        && arch == Architecture::Aarch64
        && has_compact_unwind
        && !has_eh_frame
    {
        return Err(LivePatchReject::MissingDarwinDwarfUnwind);
    }

    if let Some(b) = base {
        for ext in &required_externs {
            b.check_normalized_extern(ext)?;
        }
    }

    Ok(LivePatchVerifyReport {
        format,
        architecture: arch,
        defined_functions: defined_functions.into_iter().collect(),
        private_definitions: private_definitions.into_iter().collect(),
        required_externs: required_externs.into_iter().collect(),
        has_eh_frame,
        has_lsda,
        reloc_count,
    })
}

fn validate_reloc_flags(
    format: BinaryFormat,
    arch: Architecture,
    sec_name: &str,
    offset: u64,
    flags: RelocationFlags,
    target_label: &str,
) -> Result<(), LivePatchReject> {
    use object::{elf, macho};

    match (format, arch, flags) {
        (BinaryFormat::MachO, Architecture::Aarch64, RelocationFlags::MachO { r_type, .. }) => {
            match r_type {
                macho::ARM64_RELOC_TLVP_LOAD_PAGE21 | macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12 => {
                    Err(LivePatchReject::UnsupportedTlsRelocation {
                        section: sec_name.to_owned(),
                        offset,
                        symbol: target_label.to_owned(),
                    })
                }
                macho::ARM64_RELOC_UNSIGNED
                | macho::ARM64_RELOC_SUBTRACTOR
                | macho::ARM64_RELOC_BRANCH26
                | macho::ARM64_RELOC_PAGE21
                | macho::ARM64_RELOC_PAGEOFF12
                | macho::ARM64_RELOC_GOT_LOAD_PAGE21
                | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12
                | macho::ARM64_RELOC_POINTER_TO_GOT
                | macho::ARM64_RELOC_ADDEND => Ok(()),
                other => Err(LivePatchReject::UnsupportedRelocation {
                    section: sec_name.to_owned(),
                    offset,
                    kind: format!("MachO_ARM64({other})"),
                }),
            }
        }
        (BinaryFormat::Elf, Architecture::X86_64, RelocationFlags::Elf { r_type }) => {
            match r_type {
                elf::R_X86_64_TLSGD
                | elf::R_X86_64_TLSLD
                | elf::R_X86_64_DTPOFF32
                | elf::R_X86_64_GOTTPOFF
                | elf::R_X86_64_TPOFF32
                | elf::R_X86_64_TPOFF64
                | elf::R_X86_64_DTPMOD64
                | elf::R_X86_64_DTPOFF64 => Err(LivePatchReject::UnsupportedTlsRelocation {
                    section: sec_name.to_owned(),
                    offset,
                    symbol: target_label.to_owned(),
                }),
                elf::R_X86_64_64
                | elf::R_X86_64_PC32
                | elf::R_X86_64_PLT32
                | elf::R_X86_64_GOTPCREL
                | elf::R_X86_64_GOTPCRELX
                | elf::R_X86_64_REX_GOTPCRELX
                | elf::R_X86_64_32
                | elf::R_X86_64_32S
                | elf::R_X86_64_PC64 => Ok(()),
                other => Err(LivePatchReject::UnsupportedRelocation {
                    section: sec_name.to_owned(),
                    offset,
                    kind: format!("ELF_X86_64({other})"),
                }),
            }
        }
        (BinaryFormat::Elf, Architecture::Aarch64, RelocationFlags::Elf { r_type }) => {
            match r_type {
                elf::R_AARCH64_TLSGD_ADR_PAGE21
                | elf::R_AARCH64_TLSGD_ADD_LO12_NC
                | elf::R_AARCH64_TLSLD_ADR_PAGE21
                | elf::R_AARCH64_TLSLD_ADD_LO12_NC
                | elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21
                | elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC
                | elf::R_AARCH64_TLSLE_ADD_TPREL_HI12
                | elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC
                | elf::R_AARCH64_TLSDESC_ADR_PAGE21
                | elf::R_AARCH64_TLSDESC_LD64_LO12
                | elf::R_AARCH64_TLSDESC_ADD_LO12
                | elf::R_AARCH64_TLSDESC_CALL => Err(LivePatchReject::UnsupportedTlsRelocation {
                    section: sec_name.to_owned(),
                    offset,
                    symbol: target_label.to_owned(),
                }),
                elf::R_AARCH64_ABS64
                | elf::R_AARCH64_PREL32
                | elf::R_AARCH64_PREL64
                | elf::R_AARCH64_CALL26
                | elf::R_AARCH64_JUMP26
                | elf::R_AARCH64_ADR_PREL_PG_HI21
                | elf::R_AARCH64_ADD_ABS_LO12_NC
                | elf::R_AARCH64_LDST8_ABS_LO12_NC
                | elf::R_AARCH64_LDST16_ABS_LO12_NC
                | elf::R_AARCH64_LDST32_ABS_LO12_NC
                | elf::R_AARCH64_LDST64_ABS_LO12_NC
                | elf::R_AARCH64_LDST128_ABS_LO12_NC
                | elf::R_AARCH64_ADR_GOT_PAGE
                | elf::R_AARCH64_LD64_GOT_LO12_NC => Ok(()),
                other => Err(LivePatchReject::UnsupportedRelocation {
                    section: sec_name.to_owned(),
                    offset,
                    kind: format!("ELF_AARCH64({other})"),
                }),
            }
        }
        other => Err(LivePatchReject::UnsupportedRelocation {
            section: sec_name.to_owned(),
            offset,
            kind: format!("{other:?}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::write::{Object, Relocation, StandardSection, Symbol, SymbolSection};
    use object::{Endianness, SymbolFlags, SymbolScope};

    fn make_elf_x86_obj(with_tls: bool, ext_name: Option<&str>) -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text = obj.section_id(StandardSection::Text);
        let fn_sym = obj.add_symbol(Symbol {
            name: b"demo::tick".to_vec(),
            value: 0,
            size: 6,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Section(text),
            flags: SymbolFlags::None,
        });
        let off = obj.append_section_data(text, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
        obj.set_symbol_data(fn_sym, text, off, 6);

        if let Some(ext) = ext_name {
            let ext_sym = obj.add_symbol(Symbol {
                name: ext.as_bytes().to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Unknown,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            let flags = if with_tls {
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_GOTTPOFF,
                }
            } else {
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_PLT32,
                }
            };
            obj.add_relocation(
                text,
                Relocation {
                    offset: off + 1,
                    symbol: ext_sym,
                    addend: -4,
                    flags,
                },
            )
            .unwrap();
        }
        obj.write().unwrap()
    }

    fn dispatch_base(functions: &[&str], slots: &[&str]) -> LiveBaseImageIndex {
        dispatch_image(BinaryFormat::Elf, functions, &[], slots)
    }

    fn dispatch_image(
        format: BinaryFormat,
        functions: &[&str],
        locals: &[&str],
        slots: &[&str],
    ) -> LiveBaseImageIndex {
        let bytes = dispatch_bytes(format, functions, locals, slots);
        LiveBaseImageIndex::from_binary_bytes(&bytes).unwrap()
    }

    fn dispatch_bytes(
        format: BinaryFormat,
        functions: &[&str],
        locals: &[&str],
        slots: &[&str],
    ) -> Vec<u8> {
        let (arch, segment, table, metadata) = match format {
            BinaryFormat::Elf => (Architecture::X86_64, "", "wz_jt", "wz_jt_meta"),
            BinaryFormat::MachO => (Architecture::Aarch64, "__DATA", "__wz_jt", "__wz_jtm"),
            _ => unreachable!(),
        };
        let mut obj = Object::new(format, arch, Endianness::Little);
        obj.set_mangling(object::write::Mangling::None);
        let text = obj.section_id(StandardSection::Text);
        let segment = segment.as_bytes().to_vec();
        let jt = obj.add_section(segment.clone(), table.as_bytes().to_vec(), SectionKind::Data);
        let meta = obj.add_section(segment, metadata.as_bytes().to_vec(), SectionKind::Data);
        obj.append_section_data(meta, &[0; 24], 8);
        for (section, names, kind, scope) in [
            (text, locals, SymbolKind::Text, SymbolScope::Compilation),
            (text, functions, SymbolKind::Text, SymbolScope::Dynamic),
            (jt, slots, SymbolKind::Data, SymbolScope::Compilation),
        ] {
            for name in names {
                let value = obj.append_section_data(section, &[0; 8], 8);
                obj.add_symbol(Symbol {
                    name: name.as_bytes().to_vec(),
                    value,
                    size: 8,
                    kind,
                    scope,
                    weak: false,
                    section: SymbolSection::Section(section),
                    flags: SymbolFlags::None,
                });
            }
        }
        obj.write().unwrap()
    }

    #[test]
    fn empty_selection_preserves_base_metadata() {
        let bytes = dispatch_bytes(BinaryFormat::MachO, &["_tick"], &[], &["_tick.__wz_slot"]);
        let wanted = FxHashSet::default();
        let base = LiveBaseImageIndex::index(&bytes, Some(&wanted)).unwrap();
        assert_eq!(base.format, Some(BinaryFormat::MachO));
        assert_eq!(base.architecture, Some(Architecture::Aarch64));
        assert!(base.has_dispatch_table);
        assert!(base.dispatch_slots.is_empty());
        assert!(base.defined_symbols.is_empty());
        assert!(base.ambiguous_symbols.is_empty());
        assert!(base.dynamic_imports.is_empty());
        assert!(LiveBaseImageIndex::index(&[], Some(&wanted)).is_err());
    }

    #[test]
    fn selective_names_keep_duplicates_and_strip_only_one_macho_prefix() {
        for format in [BinaryFormat::MachO, BinaryFormat::Elf] {
            let bytes = dispatch_bytes(
                format,
                &["_bπ", "_cπ", "plain"],
                &["__dup", "__dup", "_dup"],
                &[],
            );
            let (dup, unique, unicode) = match format {
                BinaryFormat::MachO => ("_dup", "dup", "bπ"),
                _ => ("__dup", "_dup", "_bπ"),
            };
            let wanted = [dup, unique, unicode, "plain"].into_iter().collect();
            let base = LiveBaseImageIndex::index(&bytes, Some(&wanted)).unwrap();
            assert_eq!(base.ambiguous_symbols, [dup.to_owned()].into_iter().collect());
            // cπ shares the length and last byte of bπ but is not requested.
            let expected = [unique, unicode, "plain"].map(str::to_owned);
            assert_eq!(base.defined_symbols, expected.into_iter().collect());
        }
    }

    #[test]
    fn selective_index_reads_elf_dynamic_definitions_and_imports() {
        let mut bytes = make_elf_x86_obj(false, Some("demo::import"));
        // Reclassify the fixture's sole symbol table so only dynamic_symbols sees it.
        let file = object::File::parse(bytes.as_slice()).unwrap();
        let index = file.section_by_name(".symtab").unwrap().index().0;
        // ELF64 little-endian e_shoff, e_shentsize and section header sh_type.
        let start = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
        let stride = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
        let offset = start + index * stride + 4;
        bytes[offset..offset + 4].copy_from_slice(&object::elf::SHT_DYNSYM.to_le_bytes());

        let wanted = ["demo::import"].into_iter().collect();
        let base = LiveBaseImageIndex::index(&bytes, Some(&wanted)).unwrap();
        assert!(base.dynamic_imports.contains("demo::import"));
        assert!(base.defined_symbols.is_empty());

        let wanted = ["demo::tick"].into_iter().collect();
        let base = LiveBaseImageIndex::index(&bytes, Some(&wanted)).unwrap();
        assert!(base.defined_symbols.contains("demo::tick"));
        assert!(base.dynamic_imports.is_empty());
    }

    #[test]
    fn duplicate_locals_stay_ambiguous_but_a_later_global_can_resolve() {
        let base = dispatch_image(
            BinaryFormat::Elf,
            &["export"],
            &["unique", "dup", "dup", "dup", "export", "export"],
            &["unique.__wz_slot", "dup.__wz_slot", "export.__wz_slot"],
        );
        assert_eq!(base.check_extern_resolvable("unique"), Ok(()));
        assert_eq!(
            base.check_extern_resolvable("dup"),
            Err(LivePatchReject::AmbiguousBaseSymbol("dup".into()))
        );
        assert!(base.ambiguous_symbols.contains("export"));
        assert_eq!(base.check_extern_resolvable("export"), Ok(()));
        assert_eq!(base.dispatch_slots.len(), 1);
        assert!(base.dispatch_slots.contains("unique"));
    }

    #[test]
    fn macho_strips_one_prefix_and_counts_each_sanitized_owner() {
        let base = dispatch_image(
            BinaryFormat::MachO,
            &[],
            &["__dup", "__dup", "_dup", "_aπ", "_a_", "_bπ"],
            &["__dup.__wz_slot", "_dup.__wz_slot", "_a_.__wz_slot", "_b_.__wz_slot"],
        );
        assert_eq!(
            base.check_extern_resolvable("__dup"),
            Err(LivePatchReject::AmbiguousBaseSymbol("_dup".into()))
        );
        assert_eq!(base.check_extern_resolvable("_dup"), Ok(()));
        assert_eq!(base.dispatch_slots.len(), 2);
        assert!(base.dispatch_slots.contains("dup"));
        assert!(base.dispatch_slots.contains("bπ"));
    }

    #[test]
    fn selective_preflight_matches_full_index() {
        let base_bytes = make_elf_x86_obj(false, Some("demo::import"));
        let full = LiveBaseImageIndex::from_binary_bytes(&base_bytes).unwrap();
        for name in ["demo::tick", "demo::import", "demo::missing"] {
            let obj = make_elf_x86_obj(false, Some(name));
            for require_slots in [false, true] {
                assert_eq!(
                    verify_live_patch_against_binary(&obj, &base_bytes, require_slots).unwrap(),
                    verify_live_patch_object(&obj, Some(&full), require_slots),
                );
            }
        }
    }

    #[test]
    fn wzp2_resolves_only_unambiguous_dispatch_names() {
        let bytes = make_elf_x86_obj(false, None);
        let names = ["demo::tick".to_owned()];
        let base = dispatch_base(
            &["my_crate::compute", "demo::tick", "_Rfoo.$1"],
            &["my_crate__compute.__wz_slot", "demo__tick.__wz_slot.42", "_Rfoo.$1.__wz_slot"],
        );
        assert!(base.dispatch_slots.contains("my_crate::compute"));
        assert!(!base.dispatch_slots.contains("my_crate__compute"));
        assert!(base.dispatch_slots.contains("_Rfoo.$1"));
        verify_live_patch_boundaries(&bytes, Some(&base), true, &names).unwrap();

        let collision = dispatch_base(
            &["demo::tick", "demo__tick"],
            &["demo__tick.__wz_slot", "demo__tick.__wz_slot.42"],
        );
        assert!(collision.dispatch_slots.is_empty());
        for base in [
            collision,
            dispatch_base(&["demo__tick"], &["demo__tick.__wz_slot"]),
            dispatch_base(&["demo::tick"], &["demo__tick.__wz_slot.42.extra"]),
        ] {
            assert_eq!(
                verify_live_patch_boundaries(&bytes, Some(&base), true, &names),
                Err(LivePatchReject::MissingDispatchTable)
            );
        }
    }

    #[test]
    fn wzp2_checks_the_exact_set_against_base_slots() {
        let bytes = make_elf_x86_obj(false, None);
        let names = ["demo::tick".to_owned()];
        let mut base = LiveBaseImageIndex {
            has_dispatch_table: true,
            ..Default::default()
        };
        assert_eq!(
            verify_live_patch_boundaries(&bytes, Some(&base), true, &names),
            Err(LivePatchReject::MissingDispatchTable)
        );
        base.dispatch_slots.insert(names[0].clone());
        let report = verify_live_patch_boundaries(&bytes, Some(&base), true, &names).unwrap();
        assert_eq!(report.defined_functions, names);
        assert!(validate_boundary_names(&["core::ptr::drop_in_place".into()]).is_err());
        assert!(validate_boundary_names(&["_RNCNvCs123_3app6handle0B3_".into()]).is_err());
    }

    #[test]
    fn verifier_accepts_valid_elf_patch_and_rejects_tls_and_missing_externs() {
        let mut base = LiveBaseImageIndex {
            format: Some(BinaryFormat::Elf),
            architecture: Some(Architecture::X86_64),
            has_dispatch_table: true,
            ..Default::default()
        };
        base.defined_symbols.insert("demo::helper".into());

        let ok_bytes = make_elf_x86_obj(false, Some("demo::helper"));
        let report = verify_live_patch_object(&ok_bytes, Some(&base), true).unwrap();
        assert_eq!(report.defined_functions, vec!["demo::tick"]);
        assert_eq!(report.required_externs, vec!["demo::helper"]);

        let missing_bytes = make_elf_x86_obj(false, Some("demo::missing"));
        assert_eq!(
            verify_live_patch_object(&missing_bytes, Some(&base), true),
            Err(LivePatchReject::MissingExternalSymbol("demo::missing".into()))
        );

        let tls_bytes = make_elf_x86_obj(true, Some("demo::tls_var"));
        assert!(matches!(
            verify_live_patch_object(&tls_bytes, Some(&base), true),
            Err(LivePatchReject::UnsupportedTlsRelocation { .. })
        ));
    }
}
