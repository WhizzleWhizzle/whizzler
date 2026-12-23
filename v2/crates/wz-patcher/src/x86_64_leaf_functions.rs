//! Bounded replacement of relocation-free x86-64 leaf functions on a private
//! copy of the last full link. No segment growth, relinking or new unwind data.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use object::{
    Architecture, BinaryFormat, File, Object, ObjectKind, ObjectSection, ObjectSegment,
    ObjectSymbol, SectionKind, SymbolKind, macho,
};

use crate::PatchError;
use crate::arm64_macho::{PatchOutcome, PatchReport};
#[cfg(unix)]
use crate::code_signature;

type Result<T> = std::result::Result<T, String>;

fn parse(bytes: &[u8]) -> Result<File<'_>> {
    let file = File::parse(bytes).map_err(|e| e.to_string())?;
    if file.architecture() != Architecture::X86_64
        || !file.is_little_endian()
        || !matches!(file, File::MachO64(_) | File::Elf64(_))
    {
        return Err("expected x86-64 Mach-O or ELF".into());
    }
    Ok(file)
}

// Mach-O nlist has no symbol sizes. Require the linker to confirm each
// start and bound the slot even when an intervening function has no symbol.
fn macho_layout(file: &File<'_>, bytes: &[u8]) -> Result<(BTreeSet<u64>, bool)> {
    let mut starts = BTreeSet::new();
    let mut signed = false;
    if let File::MachO64(mach) = file {
        let mut address = file
            .segments()
            .find(|s| s.name() == Ok(Some("__TEXT")))
            .ok_or("missing __TEXT")?
            .address();
        for command in mach.macho_load_commands().map_err(|e| e.to_string())? {
            let cmd = command.map_err(|e| e.to_string())?;
            match cmd.cmd() {
                macho::LC_CODE_SIGNATURE => signed = true,
                macho::LC_FUNCTION_STARTS => {
                    let data = cmd
                        .data::<macho::LinkeditDataCommand<object::LittleEndian>>()
                        .map_err(|e| e.to_string())?;
                    let off = data.dataoff.get(object::LittleEndian) as usize;
                    let len = data.datasize.get(object::LittleEndian) as usize;
                    let mut table = object::read::Bytes(
                        bytes.get(off..off + len).ok_or("bad function starts")?,
                    );
                    loop {
                        let delta = table.read_uleb128().map_err(|_| "invalid function start")?;
                        if delta == 0 {
                            break;
                        }
                        address = address
                            .checked_add(delta)
                            .ok_or("function start overflow")?;
                        starts.insert(address);
                    }
                }
                _ => {}
            }
        }
    }
    Ok((starts, signed))
}

struct Patch {
    offset: usize,
    code: Vec<u8>,
}

// SysV x86-64 emitters start every non-leaf or stack frame with push rbp.
// Keep the original unwind description valid by declining framed functions on
// either side as well as anything with a call relocation.
fn frameless(code: &[u8]) -> bool {
    !matches!(code.first(), None | Some(0x50..=0x57 | 0xe8 | 0xe9 | 0xff))
        && !matches!(
            code,
            [0x48, 0x81 | 0x83, 0xec, ..] | [0x41, 0x50..=0x57, ..]
        )
}

fn plan(bytes: &[u8], objects: &[&Path], roots: &[&str]) -> Result<(Vec<Patch>, bool)> {
    let base = parse(bytes)?;
    let mac = base.format() == BinaryFormat::MachO;
    if !(base.kind() == ObjectKind::Executable
        || (!mac && base.kind() == ObjectKind::Dynamic && base.entry() != 0))
    {
        return Err("expected an executable or PIE".into());
    }
    let (starts, signed) = macho_layout(&base, bytes)?;
    let text = base
        .section_by_name(if mac { "__text" } else { ".text" })
        .ok_or("missing text")?;
    if text.kind() != SectionKind::Text {
        return Err("invalid text".into());
    }
    let (text_off, text_len) = text.file_range().ok_or("missing text bytes")?;
    let end = text
        .address()
        .checked_add(text_len)
        .ok_or("text overflow")?;
    let mut boundaries = starts.clone();
    boundaries.insert(end);
    let mut slots = BTreeMap::new();
    let mut aliases = BTreeSet::new();
    for sym in base
        .symbols()
        .filter(|s| s.section_index() == Some(text.index()))
    {
        if sym.kind() == SymbolKind::Section {
            continue;
        }
        let addr = sym.address();
        if slots.insert(addr, sym.size()).is_some() {
            aliases.insert(addr);
        }
        boundaries.insert(addr);
    }

    let names: BTreeSet<_> = roots
        .iter()
        .map(|root| {
            let (name, verbatim) = crate::parse_symbol_name(root);
            if mac && !verbatim {
                format!("_{name}")
            } else {
                name.to_string()
            }
        })
        .collect();
    if names.is_empty() || names.len() != roots.len() {
        return Err("missing or duplicate roots".into());
    }

    let mut destinations = BTreeMap::new();
    for sym in base
        .symbols()
        .filter(|s| s.section_index() == Some(text.index()))
    {
        let Ok(name) = sym.name() else { continue };
        if !names.contains(name) {
            continue;
        }
        let addr = sym.address();
        if sym.kind() != SymbolKind::Text
            || sym.is_weak()
            || aliases.contains(&addr)
            || addr < text.address()
            || addr >= end
            || (mac && !starts.contains(&addr))
            || destinations.insert(name, addr).is_some()
        {
            return Err(format!("ambiguous or unsupported destination {name}"));
        }
    }

    let mut patches = Vec::new();
    for path in objects {
        let input = fs::read(path).map_err(|e| e.to_string())?;
        let delta = parse(&input)?;
        if delta.format() != base.format() || delta.kind() != ObjectKind::Relocatable {
            return Err("mismatched delta object".into());
        }
        for sym in delta
            .symbols()
            .filter(|s| s.is_definition() && s.kind() == SymbolKind::Text)
        {
            let name = sym.name().map_err(|e| e.to_string())?;
            let addr = destinations
                .remove(name)
                .ok_or_else(|| format!("unexpected or missing function {name}"))?;
            let section = delta
                .section_by_index(sym.section_index().ok_or("no function section")?)
                .map_err(|e| e.to_string())?;
            if sym.is_weak()
                || section.kind() != SectionKind::Text
                || section.relocations().next().is_some()
            {
                return Err(format!("unsupported linkage or relocation in {name}"));
            }
            let start = sym.address();
            let next = delta
                .symbols()
                .filter(|s| {
                    s.section_index() == Some(section.index())
                        && s.kind() != SymbolKind::Section
                        && s.index() != sym.index()
                        && s.address() >= start
                })
                .map(|s| s.address())
                .min()
                .unwrap_or(
                    section
                        .address()
                        .checked_add(section.size())
                        .ok_or("delta overflow")?,
                );
            let span = next.checked_sub(start).ok_or("bad function range")?;
            let len = if mac { span } else { sym.size() };
            let limit = boundaries
                .range((addr + 1)..)
                .next()
                .ok_or("missing slot end")?
                - addr;
            if len == 0 || len > span || len > limit || (!mac && len > slots[&addr]) {
                return Err(format!("function does not fit: {name}"));
            }
            let code = section
                .data_range(start, len)
                .map_err(|e| e.to_string())?
                .ok_or("bad delta range")?;
            let old = text
                .data_range(addr, limit)
                .map_err(|e| e.to_string())?
                .ok_or("bad slot")?;
            if !frameless(old) || !frameless(code) {
                return Err(format!("unsupported frame in {name}"));
            }
            let offset = text_off
                .checked_add(addr - text.address())
                .ok_or("file offset overflow")?;
            patches.push(Patch {
                offset: offset as usize,
                code: code.to_vec(),
            });
        }
    }
    if patches.len() != names.len() || !destinations.is_empty() {
        return Err("incomplete patch".into());
    }
    Ok((patches, signed))
}

#[cfg(unix)]
fn write_at(file: &mut fs::File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(bytes, offset)
}

#[cfg(not(unix))]
fn write_at(file: &mut fs::File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(bytes)
}

/// The caller publishes this private clone only on success. A fallback never
/// writes to the clone. Discard it on I/O or code-signing errors.
pub fn patch_clone(
    path: &Path,
    objects: &[&Path],
    roots: &[&str],
) -> std::result::Result<PatchOutcome, PatchError> {
    let bytes = fs::read(path).map_err(|e| PatchError::io(format!("read {}", path.display()), e))?;
    let (patches, signed) = match plan(&bytes, objects, roots) {
        Ok(plan) => plan,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    #[cfg(unix)]
    let dirs = if signed {
        code_signature::parse_code_directories(&bytes).map_err(PatchError::signature)?
    } else {
        Vec::new()
    };
    #[cfg(not(unix))]
    if signed {
        return Err(PatchError::signature(
            "incremental Mach-O signature update requires a Unix host",
        ));
    }
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| PatchError::io(format!("open {}", path.display()), e))?;
    #[cfg(unix)]
    let mut dirty = Vec::new();
    for patch in &patches {
        write_at(&mut file, &patch.code, patch.offset as u64)
            .map_err(|e| PatchError::io("write leaf function patch", e))?;
        #[cfg(unix)]
        dirty.push((patch.offset, patch.code.len()));
    }
    #[cfg(unix)]
    if signed {
        code_signature::update_dirty_pages_file(&file, &dirs, &dirty)
            .map_err(PatchError::signature)?;
    }
    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: 0,
        functions_patched_in_place: patches.len(),
        functions_trampolined: 0,
        patch_segment_bytes: 0,
        code_signature_updated: signed,
    }))
}
