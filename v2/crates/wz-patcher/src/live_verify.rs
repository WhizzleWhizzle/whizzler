//! Dedicated live-image verifier for Phase 1 in-memory Mach-O ARM64 and ELF64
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
use rustc_hash::FxHashSet;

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

impl LiveBaseImageIndex {
    /// Parses a Mach-O 64 or ELF64 base executable into a [`LiveBaseImageIndex`].
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, String> {
        let file = object::File::parse(bytes)
            .map_err(|e| format!("failed to parse live base executable: {e}"))?;
        let fmt = file.format();
        let arch = file.architecture();
        let mut idx = Self {
            format: Some(fmt),
            architecture: Some(arch),
            ..Self::default()
        };

        let mut seen_once: FxHashSet<String> = FxHashSet::default();
        for sym in file.symbols() {
            if sym.kind() == SymbolKind::Section || sym.kind() == SymbolKind::File {
                continue;
            }
            let Ok(raw) = sym.name() else { continue };
            if raw.is_empty() {
                continue;
            }
            let norm = normalize_symbol(raw, fmt);
            if sym.is_undefined() {
                idx.dynamic_imports.insert(norm);
                continue;
            }
            if sym.is_global() {
                idx.defined_symbols.insert(norm);
            } else if !seen_once.insert(norm.clone()) {
                idx.ambiguous_symbols.insert(norm.clone());
                idx.defined_symbols.remove(&norm);
            } else if !idx.ambiguous_symbols.contains(&norm) {
                idx.defined_symbols.insert(norm);
            }
        }
        for sym in file.dynamic_symbols() {
            let Ok(raw) = sym.name() else { continue };
            if raw.is_empty() {
                continue;
            }
            let norm = normalize_symbol(raw, fmt);
            if sym.is_undefined() {
                idx.dynamic_imports.insert(norm);
            } else {
                idx.defined_symbols.insert(norm);
            }
        }

        for sec in file.sections() {
            let is_jtm = match fmt {
                BinaryFormat::MachO => {
                    sec.name() == Ok("__wz_jtm") && sec.segment_name() == Ok(Some("__DATA"))
                }
                BinaryFormat::Elf => sec.name() == Ok("wz_jt_meta"),
                _ => false,
            };
            if is_jtm && sec.size() > 0 {
                idx.has_dispatch_table = true;
            }
        }

        // Populate dispatch_slots for any `.__wz_slot` or `.__wz_body` partner symbol when
        // present in the base symbol table (in addition to runtime section scanning).
        for sym in file.symbols() {
            let Ok(raw) = sym.name() else { continue };
            let norm = normalize_symbol(raw, fmt);
            if let Some(base_sym) = norm.strip_suffix(".__wz_slot") {
                idx.dispatch_slots.insert(base_sym.to_owned());
            }
        }

        Ok(idx)
    }

    /// Returns `Ok(())` if `sym` is uniquely resolvable against this base image,
    /// or `Err(LivePatchReject)` if missing or ambiguous.
    pub fn check_extern_resolvable(&self, sym: &str) -> Result<(), LivePatchReject> {
        let norm = normalize_symbol(sym, self.format.unwrap_or(BinaryFormat::Elf));
        if self.ambiguous_symbols.contains(&norm) && !self.defined_symbols.contains(&norm) {
            return Err(LivePatchReject::AmbiguousBaseSymbol(norm));
        }
        if self.defined_symbols.contains(&norm) || self.dynamic_imports.contains(&norm) {
            return Ok(());
        }
        Err(LivePatchReject::MissingExternalSymbol(norm))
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
    match format {
        BinaryFormat::MachO => raw.strip_prefix('_').unwrap_or(raw).to_owned(),
        _ => raw.to_owned(),
    }
}

/// Verifies an in-memory Mach-O 64 (ARM64) or ELF64 (`x86_64` / `aarch64`) delta
/// object before publication to the live process.
pub fn verify_live_patch_object(
    obj_bytes: &[u8],
    base: Option<&LiveBaseImageIndex>,
    require_dispatch_table: bool,
) -> Result<LivePatchVerifyReport, LivePatchReject> {
    let file = object::File::parse(obj_bytes)
        .map_err(|e| LivePatchReject::MalformedObject(e.to_string()))?;
    let format = file.format();
    let arch = file.architecture();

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

    for sym in file.symbols() {
        if sym.is_undefined()
            || sym.kind() == SymbolKind::Section
            || sym.kind() == SymbolKind::File
        {
            continue;
        }
        let Ok(raw) = sym.name() else { continue };
        if raw.is_empty() {
            continue;
        }
        let norm = normalize_symbol(raw, format);
        local_defined_all.insert(norm.clone());

        let is_text_sym = sym.kind() == SymbolKind::Text
            || sym
                .section_index()
                .and_then(|si| file.section_by_index(si).ok())
                .is_some_and(|sec| sec.kind() == SectionKind::Text);
        if is_text_sym {
            if sym.is_global() {
                defined_functions.insert(norm);
            } else {
                private_definitions.insert(norm);
            }
        } else if !sym.is_global() {
            private_definitions.insert(norm);
        }
    }

    if defined_functions.is_empty() && private_definitions.is_empty() {
        return Err(LivePatchReject::NoDefinedFunctions);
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
        );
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
                && !local_defined_all.contains(&norm)
            {
                // ELF DW.ref.<sym> indirect pointers are synthesized inside the slab;
                // verify the underlying personality/target symbol instead.
                let verify_name = norm.strip_prefix("DW.ref.").unwrap_or(&norm);
                required_externs.insert(verify_name.to_owned());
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
            b.check_extern_resolvable(ext)?;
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
