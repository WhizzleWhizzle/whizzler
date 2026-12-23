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
mod dwarf;
mod eh_frame;
mod elf;
mod fold;
mod leb128;
mod macho;
mod model;
mod validate;

pub use codeview::{
    CV_SIGNATURE_C13, DEBUG_S_FILECHKSMS, DEBUG_S_LINES, DEBUG_S_STRINGTABLE, DEBUG_S_SYMBOLS,
};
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

/// Fast-path object emission for trusted compiler backends (e.g. `-O0` CGU emission):
/// runs full validation in debug builds or when `WHIZZLER_VERIFY_OBJ` is truthy
/// (`1`/`true`/`yes`/`on`), and skips validation in release builds otherwise.
pub fn write_object_unchecked(module: &ObjectModule) -> Result<Vec<u8>, ObjectError> {
    if cfg!(debug_assertions) || verify_obj_env_truthy() {
        validate::validate_module(&module.target, module, &module.options)?;
    }
    serialize_module(&module.target, module, &module.options)
}

/// Convenience wrapper invoking [`write_object`] with `module.target` and
/// `module.options`.
pub fn emit_object(module: &ObjectModule) -> Result<Vec<u8>, ObjectError> {
    write_object(&module.target, module, &module.options)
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
            }
        }
    }
}
