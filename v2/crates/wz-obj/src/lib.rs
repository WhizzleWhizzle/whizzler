//! Clean-room relocatable object file writer for Whizzler v2.
//!
//! `wz-obj` transforms target-encoded machine code, static data, relocations,
//! unwind metadata, and debug information into standards-compliant relocatable
//! object files across:
//! - **ELF64** (`aarch64`, `x86_64`)
//! - **Mach-O 64-bit** (`aarch64`, `x86_64`)
//! - **PE/COFF 64-bit** (`x86_64`, `aarch64`)
//!
//! All emissions are strictly validated prior to serialization and produce
//! bit-for-bit deterministic byte sequences across runs and hosts.

mod codeview;
mod coff;
mod coff_arm64_unwind;
mod dwarf;
mod dwarf_names;
mod eh_frame;
mod elf;
mod fold;
mod fold_icf;
mod leb128;
mod macho;
mod macho_priv;
mod macho_writer;
mod model;
mod validate;

pub use codeview::{
    CV_SIGNATURE_C13, DEBUG_S_FILECHKSMS, DEBUG_S_LINES, DEBUG_S_STRINGTABLE, DEBUG_S_SYMBOLS,
};
pub use coff_arm64_unwind::unpack_win_arm64_packed_unwind;
pub use elf::SHT_LLVM_ADDRSIG;
pub use model::*;

use wz_target::{ObjectFormat, TargetSpec};

fn verify_obj_env_truthy() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("WHIZZLER_VERIFY_OBJ")
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
    })
}

fn serialize_module(
    target: &TargetSpec,
    module: &ObjectModule,
    options: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let prepared = fold::prepare_module(target, module, options);
    match target.object_format() {
        ObjectFormat::Elf => elf::emit_elf(target, &prepared, options),
        ObjectFormat::MachO => macho::emit_macho(target, &prepared, options),
        ObjectFormat::Coff => coff::emit_coff(target, &prepared, options),
        ObjectFormat::Wasm => Err(ObjectError::EmitError(
            "ObjectFormat::Wasm is emitted by `wz-wasm`, not `wz-obj`".into(),
        )),
    }
}

fn serialize_module_to<W: std::io::Write + std::io::Seek>(
    target: &TargetSpec,
    module: &ObjectModule,
    options: &ObjectOptions,
    sink: W,
) -> Result<(), ObjectError> {
    let prepared = fold::prepare_module(target, module, options);
    match target.object_format() {
        ObjectFormat::Elf => elf::emit_elf_to(target, &prepared, options, sink),
        ObjectFormat::MachO => macho::emit_macho_to(target, &prepared, options, sink),
        ObjectFormat::Coff => coff::emit_coff_to(target, &prepared, options, sink),
        ObjectFormat::Wasm => Err(ObjectError::EmitError(
            "ObjectFormat::Wasm is emitted by `wz-wasm`, not `wz-obj`".into(),
        )),
    }
}

/// Validates `module`, applies deterministic canonical ordering and optional
/// read-only data / identical-function folding, and serializes a relocatable
/// object file for `target`.
pub fn write_object(
    target: &TargetSpec,
    module: &ObjectModule,
    options: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    validate::validate_module(target, module, options)?;
    serialize_module(target, module, options)
}

/// Validates `module` and streams the relocatable object directly into `sink`
/// (e.g. a `BufWriter<File>`) without allocating a contiguous full-object `Vec<u8>`.
pub fn write_object_to<W: std::io::Write + std::io::Seek>(
    target: &TargetSpec,
    module: &ObjectModule,
    options: &ObjectOptions,
    sink: W,
) -> Result<(), ObjectError> {
    validate::validate_module(target, module, options)?;
    serialize_module_to(target, module, options, sink)
}

/// Fast-path object emission for trusted compiler backends (e.g. `-O0` CGU emission):
/// runs full validation in debug builds or when `WHIZZLER_VERIFY_OBJ` is truthy
/// (`1`/`true`/`yes`/`on`), and skips validation in release builds otherwise.
pub fn write_object_unchecked(module: &ObjectModule) -> Result<Vec<u8>, ObjectError> {
    if cfg!(debug_assertions) || verify_obj_env_truthy() {
        validate::validate_module(&module.target, module, &module.options)?;
    }
    serialize_module(&module.target, module, &module.options)
}

/// Fast-path streaming counterpart to [`write_object_unchecked`], writing directly into `sink`.
pub fn write_object_unchecked_to<W: std::io::Write + std::io::Seek>(
    module: &ObjectModule,
    sink: W,
) -> Result<(), ObjectError> {
    if cfg!(debug_assertions) || verify_obj_env_truthy() {
        validate::validate_module(&module.target, module, &module.options)?;
    }
    serialize_module_to(&module.target, module, &module.options, sink)
}

/// Convenience wrapper invoking [`write_object`] with `module.target` and
/// `module.options`.
pub fn emit_object(module: &ObjectModule) -> Result<Vec<u8>, ObjectError> {
    write_object(&module.target, module, &module.options)
}

/// Single-pass borrowed metadata extracted from a relocatable ELF64, Mach-O 64, or PE/COFF 64
/// object file (including COFF bigobj inputs) without cloning the embedded `.wzir` payload.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WzirMemberRef<'a> {
    /// Borrowed embedded non-alloc `.wzir` (`__WZIR,__wzir` on Mach-O) payload, if non-empty.
    pub wzir: Option<&'a [u8]>,
    /// Whether any `__wz_deferred_*` marker symbol (allowing Mach-O's leading `_`) exists.
    pub is_deferred: bool,
    /// Undefined external symbol names (excluding section symbols).
    pub undefined_symbols: Vec<String>,
}

/// Single-pass metadata extracted from a relocatable ELF64, Mach-O 64, or PE/COFF 64
/// object file (including COFF bigobj inputs).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WzirMemberInfo {
    /// Embedded non-alloc `.wzir` (`__WZIR,__wzir` on Mach-O) payload, if non-empty.
    pub wzir: Option<Vec<u8>>,
    /// Whether any `__wz_deferred_*` marker symbol (allowing Mach-O's leading `_`) exists.
    pub is_deferred: bool,
    /// Undefined external symbol names (excluding section symbols).
    pub undefined_symbols: Vec<String>,
}

/// Parses `obj_bytes` once with `object::File::parse` and borrows the embedded `.wzir`
/// section bytes directly from `obj_bytes` without copying them, along with whether any
/// `__wz_deferred_*` marker symbol exists and all undefined external symbol names.
pub fn inspect_wzir_member_borrowed<'a>(obj_bytes: &'a [u8]) -> Result<WzirMemberRef<'a>, String> {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let file = object::File::parse(obj_bytes)
        .map_err(|e| format!("failed to parse object file: {e}"))?;
    let mut wzir = None;
    for section in file.sections() {
        let is_wzir = match section.name() {
            Ok(".wzir") => true,
            Ok("__wzir") => section.segment_name() == Ok(Some("__WZIR")),
            _ => false,
        };
        if is_wzir {
            wzir = section.data().ok().filter(|d| !d.is_empty());
            break;
        }
    }
    let mut is_deferred = false;
    let mut undefined_symbols = Vec::new();
    for sym in file.symbols() {
        if sym.kind() == object::SymbolKind::Section {
            continue;
        }
        let Ok(name) = sym.name() else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        if !is_deferred
            && sym.is_global()
            && sym.kind() != object::SymbolKind::File
            && (name.starts_with("__wz_deferred_")
                || name
                    .strip_prefix('_')
                    .is_some_and(|s| s.starts_with("__wz_deferred_")))
        {
            is_deferred = true;
            if wzir.is_some() {
                // Callers never consume `undefined_symbols` for deferred `.wzir` stubs.
                return Ok(WzirMemberRef {
                    wzir,
                    is_deferred: true,
                    undefined_symbols: Vec::new(),
                });
            }
        }
        if sym.is_undefined() {
            undefined_symbols.push(name.to_owned());
        }
    }
    Ok(WzirMemberRef {
        wzir,
        is_deferred,
        undefined_symbols,
    })
}

/// Parses `obj_bytes` once with `object::File::parse` and extracts the embedded `.wzir`
/// section bytes, whether any `__wz_deferred_*` marker symbol exists, and all undefined
/// external symbol names.
pub fn inspect_wzir_member(obj_bytes: &[u8]) -> Result<WzirMemberInfo, String> {
    let info = inspect_wzir_member_borrowed(obj_bytes)?;
    Ok(WzirMemberInfo {
        wzir: info.wzir.map(<[u8]>::to_vec),
        is_deferred: info.is_deferred,
        undefined_symbols: info.undefined_symbols,
    })
}

/// Extracts the non-alloc `.wzir` (`__WZIR,__wzir` on Mach-O) payload embedded in a
/// relocatable ELF64, Mach-O 64, or PE/COFF 64 object file, if present.
pub fn read_embedded_wzir(obj_bytes: &[u8]) -> Option<Vec<u8>> {
    use object::{Object as _, ObjectSection as _};
    let file = object::File::parse(obj_bytes).ok()?;
    for section in file.sections() {
        let is_wzir = match section.name() {
            Ok(".wzir") => true,
            Ok("__wzir") => section.segment_name() == Ok(Some("__WZIR")),
            _ => false,
        };
        if is_wzir {
            return section
                .data()
                .ok()
                .filter(|d| !d.is_empty())
                .map(|d| d.to_vec());
        }
    }
    None
}

/// Returns all undefined external symbol names referenced by a relocatable ELF64,
/// Mach-O 64, or PE/COFF 64 object file (handles standard and COFF bigobj inputs).
pub fn read_undefined_symbols(obj_bytes: &[u8]) -> Option<Vec<String>> {
    use object::{Object as _, ObjectSymbol as _};
    let file = object::File::parse(obj_bytes).ok()?;
    let mut out = Vec::new();
    for sym in file.symbols() {
        if sym.is_undefined()
            && sym.kind() != object::SymbolKind::Section
            && let Ok(name) = sym.name()
            && !name.is_empty()
        {
            out.push(name.to_owned());
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::{Object as _, ObjectSection as _, SectionFlags as ObjSecFlags};

    #[test]
    fn embedded_wzir_roundtrips_as_discarded_non_alloc_section_across_formats() {
        let payload = b"WZLT\x01\x00\x00\x00hello-wzir-payload".to_vec();
        for (triple, expect_name) in [
            ("x86_64-pc-windows-msvc", ".wzir"),
            ("aarch64-pc-windows-msvc", ".wzir"),
            ("x86_64-unknown-linux-gnu", ".wzir"),
            ("aarch64-unknown-linux-gnu", ".wzir"),
            ("aarch64-apple-darwin", "__wzir"),
            ("x86_64-apple-darwin", "__wzir"),
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut module = ObjectModule::new(target);
            module.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(1),
                    name: "__wz_deferred_unit0".to_owned(),
                    linkage: Linkage::Global,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: SectionKind::Rodata,
                bytes: vec![0u8; 8],
                zero_fill_len: 0,
                align: 8,
                relocs: Vec::new(),
                address_significant: false,
                comdat: (target.object_format() == ObjectFormat::Coff)
                    .then(|| "__wz_deferred_unit0".to_owned()),
                section_override: (target.object_format() == ObjectFormat::Coff)
                    .then(|| ".rdata$wzd".to_owned()),
            });
            module.embedded_wzir = Some(payload.clone());

            let bytes = emit_object(&module).unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(
                read_embedded_wzir(&bytes).as_deref(),
                Some(payload.as_slice()),
                "{triple}"
            );

            let parsed = object::File::parse(bytes.as_slice()).unwrap();
            if target.object_format() == ObjectFormat::Coff {
                assert!(parsed.sections().count() >= 2, "{triple}: COFF must have >= 2 sections");
            }
            let sec = parsed
                .sections()
                .find(|s| s.name() == Ok(expect_name))
                .unwrap_or_else(|| panic!("{triple}: missing {expect_name}"));
            match target.object_format() {
                ObjectFormat::Coff => match sec.flags() {
                    ObjSecFlags::Coff { characteristics } => {
                        let req = object::pe::IMAGE_SCN_CNT_INITIALIZED_DATA
                            | object::pe::IMAGE_SCN_LNK_REMOVE;
                        assert_eq!(characteristics & req, req, "{triple}: 0x{characteristics:x}");
                    }
                    other => panic!("{triple}: unexpected flags {other:?}"),
                },
                ObjectFormat::Elf => match sec.flags() {
                    ObjSecFlags::Elf { sh_flags } => {
                        assert_ne!(sh_flags & u64::from(object::elf::SHF_EXCLUDE), 0, "{triple}");
                        assert_eq!(sh_flags & u64::from(object::elf::SHF_ALLOC), 0, "{triple}");
                    }
                    other => panic!("{triple}: unexpected flags {other:?}"),
                },
                ObjectFormat::MachO => {
                    assert_eq!(sec.segment_name(), Ok(Some("__WZIR")), "{triple}");
                    match sec.flags() {
                        ObjSecFlags::MachO { flags } => {
                            assert_ne!(flags & object::macho::S_ATTR_DEBUG, 0, "{triple}");
                        }
                        other => panic!("{triple}: unexpected flags {other:?}"),
                    }
                }
                ObjectFormat::Wasm => unreachable!("wasm32 is not in this test matrix"),
            }
        }
    }

    #[test]
    fn inspect_wzir_member_extracts_wzir_deferred_and_undefs_in_one_pass() {
        let payload = b"WZLT\x01\x00\x00\x00single-pass-test".to_vec();
        for triple in [
            "x86_64-pc-windows-msvc",
            "x86_64-unknown-linux-gnu",
            "aarch64-apple-darwin",
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut module = ObjectModule::new(target);
            module.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(1),
                    name: "__wz_deferred_unit7".to_owned(),
                    linkage: Linkage::Global,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: SectionKind::Rodata,
                bytes: vec![0u8; 8],
                zero_fill_len: 0,
                align: 8,
                relocs: Vec::new(),
                address_significant: false,
                comdat: (target.object_format() == ObjectFormat::Coff)
                    .then(|| "__wz_deferred_unit7".to_owned()),
                section_override: (target.object_format() == ObjectFormat::Coff)
                    .then(|| ".rdata$wzd".to_owned()),
            });
            module.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(2),
                name: "ext_needed_sym".to_owned(),
                linkage: Linkage::External,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
            module.functions.push(DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(3),
                    name: "caller".to_owned(),
                    linkage: Linkage::Global,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            module.embedded_wzir = Some(payload.clone());

            let bytes = emit_object(&module).unwrap_or_else(|e| panic!("{triple}: {e}"));
            let borrowed =
                inspect_wzir_member_borrowed(&bytes).unwrap_or_else(|e| panic!("{triple}: {e}"));
            let borrowed_slice = borrowed.wzir.expect("borrowed wzir slice");
            assert_eq!(borrowed_slice, payload.as_slice(), "{triple}");
            let buf_start = bytes.as_ptr() as usize;
            let buf_end = buf_start + bytes.len();
            let slice_start = borrowed_slice.as_ptr() as usize;
            assert!(
                slice_start >= buf_start && slice_start + borrowed_slice.len() <= buf_end,
                "{triple}: inspect_wzir_member_borrowed must borrow directly inside obj_bytes"
            );
            assert!(borrowed.is_deferred, "{triple}: expected deferred marker");
            assert!(borrowed.undefined_symbols.is_empty(), "{triple}");

            let info = inspect_wzir_member(&bytes).unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(info.wzir.as_deref(), Some(payload.as_slice()), "{triple}");
            assert!(info.is_deferred, "{triple}: expected deferred marker");
            assert!(
                info.undefined_symbols.is_empty(),
                "{triple}: deferred .wzir stub should skip collecting undefined_symbols, got {:?}",
                info.undefined_symbols
            );

            // Non-deferred `.wzir` object still reports undefined symbols.
            let mut eager_wzir = module.clone();
            eager_wzir.data.clear();
            let eager_wzir_bytes =
                emit_object(&eager_wzir).unwrap_or_else(|e| panic!("{triple}: {e}"));
            let eager_wzir_info = inspect_wzir_member(&eager_wzir_bytes)
                .unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(
                eager_wzir_info.wzir.as_deref(),
                Some(payload.as_slice()),
                "{triple}"
            );
            assert!(!eager_wzir_info.is_deferred, "{triple}");
            assert!(
                eager_wzir_info
                    .undefined_symbols
                    .iter()
                    .any(|s| s.ends_with("ext_needed_sym")),
                "{triple}: missing ext_needed_sym in {:?}",
                eager_wzir_info.undefined_symbols
            );

            // Eager object without `.wzir` or deferred marker still reports undefined symbols.
            let mut eager = ObjectModule::new(target);
            eager.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(10),
                name: "only_undef".to_owned(),
                linkage: Linkage::External,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
            eager.functions.push(DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(11),
                    name: "eager_fn".to_owned(),
                    linkage: Linkage::Global,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            let eager_bytes = emit_object(&eager).unwrap_or_else(|e| panic!("{triple}: {e}"));
            let eager_info = inspect_wzir_member(&eager_bytes).unwrap();
            assert!(eager_info.wzir.is_none(), "{triple}");
            assert!(!eager_info.is_deferred, "{triple}");
            assert!(
                eager_info
                    .undefined_symbols
                    .iter()
                    .any(|s| s.ends_with("only_undef")),
                "{triple}: {:?}",
                eager_info.undefined_symbols
            );
        }

        assert!(inspect_wzir_member(b"not-an-object").is_err());
    }

    #[test]
    fn inspect_wzir_member_ignores_local_and_file_deferred_symbols() {
        // 1. Local symbols named `__wz_deferred_*` must NOT mark a member as deferred.
        for triple in [
            "x86_64-pc-windows-msvc",
            "x86_64-unknown-linux-gnu",
            "aarch64-apple-darwin",
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut m = ObjectModule::new(target);
            m.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(1),
                    name: "__wz_deferred_local_only".to_owned(),
                    linkage: Linkage::Local,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: SectionKind::Rodata,
                bytes: vec![0u8; 8],
                zero_fill_len: 0,
                align: 8,
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
            let bytes = emit_object(&m).unwrap_or_else(|e| panic!("{triple}: {e}"));
            let info = inspect_wzir_member(&bytes).unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert!(
                !info.is_deferred,
                "{triple}: local __wz_deferred_* symbol must not set is_deferred"
            );
        }

        // 2. `SymbolKind::File` symbols named `__wz_deferred_*` (e.g. ELF `STT_FILE`)
        //    must NOT mark a member as deferred.
        for (format, arch) in [
            (object::BinaryFormat::Elf, object::Architecture::X86_64),
            (object::BinaryFormat::Coff, object::Architecture::X86_64),
        ] {
            let mut obj =
                object::write::Object::new(format, arch, object::endian::Endianness::Little);
            let text = obj.section_id(object::write::StandardSection::Text);
            obj.append_section_data(text, &[0xc3], 1);
            obj.add_file_symbol(b"__wz_deferred_unit.rs".to_vec());
            let bytes = obj.write().expect("write object with File symbol");
            if format == object::BinaryFormat::Elf {
                use object::ObjectSymbol as _;
                let parsed = object::File::parse(bytes.as_slice()).unwrap();
                assert!(
                    parsed.symbols().any(|s| {
                        s.kind() == object::SymbolKind::File
                            && s.name() == Ok("__wz_deferred_unit.rs")
                    }),
                    "expected ELF STT_FILE __wz_deferred_unit.rs symbol in test object"
                );
            }
            let info = inspect_wzir_member(&bytes).expect("inspect object with File symbol");
            assert!(
                !info.is_deferred,
                "{format:?}: SymbolKind::File __wz_deferred_* must not set is_deferred"
            );
        }
    }

    #[test]
    fn write_object_to_matches_write_object_and_supports_pcrel32_rodata_all_formats() {
        use object::{Object as _, ObjectSection as _};
        for triple in [
            "aarch64-apple-darwin",
            "x86_64-apple-darwin",
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-pc-windows-msvc",
            "aarch64-pc-windows-msvc",
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut m = ObjectModule::new(target);
            m.functions.push(DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(1),
                    name: "f_entry".to_owned(),
                    linkage: Linkage::Global,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                cold: false,
                bytes: vec![0x00, 0x00, 0x00, 0x00],
                align: 4,
                relocs: Vec::new(),
                unwind: if target.object_format() != ObjectFormat::Coff {
                    Some(UnwindRecord::DwarfCfi {
                        cfi_ops: vec![CfiOp::AdvanceLoc(4)],
                        lsda: None,
                        personality: None,
                    })
                } else {
                    None
                },
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            m.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(2),
                    name: "str_pool".to_owned(),
                    linkage: Linkage::Local,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: SectionKind::Rodata,
                bytes: b"hello\0world\0".to_vec(),
                zero_fill_len: 0,
                align: 4,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            });
            m.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(3),
                    name: "switch_offsets".to_owned(),
                    linkage: Linkage::Local,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: false,
                },
                section: SectionKind::Rodata,
                bytes: vec![0u8; 8],
                zero_fill_len: 0,
                align: 4,
                relocs: vec![
                    Relocation {
                        offset: 0,
                        symbol: ObjSymbolId(2),
                        kind: RelocKind::PcRel32,
                        addend: 0,
                    },
                    Relocation {
                        offset: 4,
                        symbol: ObjSymbolId(2),
                        kind: RelocKind::PcRel32,
                        addend: 6,
                    },
                ],
                address_significant: false,
                comdat: None,
                section_override: None,
            });
            let opts = ObjectOptions {
                unwind_info: target.object_format() != ObjectFormat::Coff,
                ..ObjectOptions::default()
            };
            let buf_bytes = write_object(&target, &m, &opts).unwrap_or_else(|e| panic!("{triple}: {e}"));
            let mut cursor = std::io::Cursor::new(Vec::new());
            write_object_to(&target, &m, &opts, &mut cursor)
                .unwrap_or_else(|e| panic!("{triple} stream: {e}"));
            assert_eq!(
                cursor.into_inner(),
                buf_bytes,
                "{triple}: write_object_to must be bit-identical to write_object"
            );

            let parsed = object::File::parse(buf_bytes.as_slice()).unwrap();
            if target.object_format() == ObjectFormat::Elf {
                let eh = parsed
                    .section_by_name(".eh_frame")
                    .expect("ELF .eh_frame section present");
                assert_eq!(eh.align(), 8, "{triple}: ELF .eh_frame alignment must be 8B");
            }
        }
    }
}
