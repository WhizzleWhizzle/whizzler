//! Darwin rlibs have a ranlib index mapping each external name to a member.
//! For one isolated strong definition, make its original copy local and move
//! its index entry to the new object. All other offsets stay unchanged.
use object::read::ReadCache;
use object::read::archive::{ArchiveFile, ArchiveKind, ArchiveOffset};
use object::{
    Architecture, BinaryFormat, FileFlags, Object, ObjectKind, ObjectSection, ObjectSymbol,
    RelocationTarget, SymbolKind,
};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

fn parse(bytes: &[u8]) -> Option<object::File<'_>> {
    let file = object::File::parse(bytes).ok()?;
    (file.format() == BinaryFormat::MachO && file.architecture() == Architecture::Aarch64
        && file.kind() == ObjectKind::Relocatable
        && matches!(file.flags(), FileFlags::MachO { flags } if flags & object::macho::MH_SUBSECTIONS_VIA_SYMBOLS != 0))
        .then_some(file)
}

fn imports<'a>(delta: &'a [u8], root: &str) -> Option<HashSet<&'a [u8]>> {
    let obj = parse(delta)?;
    let mut names = HashSet::new();
    let mut found = false;
    for s in obj.symbols().filter(|s| s.is_global()) {
        if s.is_undefined() {
            names.insert(s.name_bytes().ok()?);
        } else if !found && s.name().ok()? == root && s.kind() == SymbolKind::Text && !s.is_weak() {
            found = true;
        } else {
            return None;
        }
    }
    found.then_some(names)
}

fn isolated_obj(file: &object::File<'_>, root: &str) -> Option<()> {
    let text = file.section_by_name("__text")?;
    let mut defs = file.symbols().filter(|s| s.name().ok() == Some(root));
    let symbol = defs.next()?;
    if defs.next().is_some()
        || !symbol.is_global()
        || symbol.is_weak()
        || symbol.section_index() != Some(text.index())
        || symbol.kind() != SymbolKind::Text
        || file.symbols().any(|s| {
            s.index() != symbol.index()
                && s.section_index() == Some(text.index())
                && s.address() == symbol.address()
        })
    {
        return None;
    }
    // MH_SUBSECTIONS_VIA_SYMBOLS requires relocations between atoms. Any local
    // caller (including a pointer in data) would keep using the private copy.
    for section in file.sections() {
        if section.segment_name().ok()? == Some("__DWARF") {
            continue;
        }
        let unwind = section.segment_name().ok()? == Some("__LD")
            && section.name().ok()? == "__compact_unwind";
        for (offset, reloc) in section.relocations() {
            // Only the start address of a 64-bit unwind record follows the
            // original function. Its personality and LSDA are real references.
            if unwind && offset % 32 == 0 {
                continue;
            }
            match reloc.target() {
                RelocationTarget::Symbol(idx) if idx != symbol.index() => (),
                RelocationTarget::Section(idx) if idx != text.index() => (),
                _ => return None,
            }
        }
    }
    Some(())
}

fn le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
}

fn write_le_u32(bytes: &mut [u8], off: usize, value: u32) -> Option<()> {
    bytes.get_mut(off..off + 4)?.copy_from_slice(&value.to_le_bytes());
    Some(())
}

const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const MH_OBJECT: u32 = 1;
const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0b;
const LC_SEGMENT_64: u32 = 0x19;
const N_STAB: u8 = 0xe0;
const N_PEXT: u8 = 0x10;
const N_TYPE: u8 = 0x0e;
const N_SECT: u8 = 0x0e;
const N_EXT: u8 = 0x01;

/// Clears `N_EXT` on the single external defined ARM64 Mach-O symbol `root` in memory,
/// moving it to the `LC_DYSYMTAB` local/extdef boundary and remapping section relocations
/// in O(nreloc) without spawning `rust-objcopy`.
fn localize_in_memory(bytes: &[u8], root: &str) -> Option<Vec<u8>> {

    if bytes.len() < 32
        || le_u32(bytes, 0)? != MH_MAGIC_64
        || le_u32(bytes, 4)? != CPU_TYPE_ARM64
        || le_u32(bytes, 12)? != MH_OBJECT
    {
        return None;
    }
    let ncmds = le_u32(bytes, 16)? as usize;
    let sizeofcmds = le_u32(bytes, 20)? as usize;
    if 32usize.checked_add(sizeofcmds)? > bytes.len() {
        return None;
    }

    let mut symtab: Option<(usize, usize, usize, usize)> = None;
    let mut dysym: Option<(usize, u32, u32, u32, u32, u32, u32)> = None;
    let mut reloc_tables: Vec<(usize, usize)> = Vec::new();
    let mut pos = 32usize;
    let cmds_end = 32 + sizeofcmds;
    for _ in 0..ncmds {
        let cmd = le_u32(bytes, pos)?;
        let cmdsize = le_u32(bytes, pos + 4)? as usize;
        if cmdsize < 8 || pos.checked_add(cmdsize)? > cmds_end {
            return None;
        }
        match cmd {
            LC_SYMTAB => {
                if cmdsize < 24 || symtab.is_some() {
                    return None;
                }
                let symoff = le_u32(bytes, pos + 8)? as usize;
                let nsyms = le_u32(bytes, pos + 12)? as usize;
                let stroff = le_u32(bytes, pos + 16)? as usize;
                let strsize = le_u32(bytes, pos + 20)? as usize;
                symtab = Some((symoff, nsyms, stroff, strsize));
            }
            LC_DYSYMTAB => {
                if cmdsize < 80 || dysym.is_some() {
                    return None;
                }
                let ilocalsym = le_u32(bytes, pos + 8)?;
                let nlocalsym = le_u32(bytes, pos + 12)?;
                let iextdefsym = le_u32(bytes, pos + 16)?;
                let nextdefsym = le_u32(bytes, pos + 20)?;
                let iundefsym = le_u32(bytes, pos + 24)?;
                let nundefsym = le_u32(bytes, pos + 28)?;
                let nindirectsyms = le_u32(bytes, pos + 60)?;
                if nindirectsyms != 0 {
                    return None;
                }
                dysym = Some((pos, ilocalsym, nlocalsym, iextdefsym, nextdefsym, iundefsym, nundefsym));
            }
            LC_SEGMENT_64 => {
                if cmdsize < 72 {
                    return None;
                }
                let nsects = le_u32(bytes, pos + 64)? as usize;
                let sects_end = 72usize.checked_add(nsects.checked_mul(80)?)?;
                if sects_end > cmdsize {
                    return None;
                }
                for s in 0..nsects {
                    let soff = pos + 72 + s * 80;
                    let reloff = le_u32(bytes, soff + 56)? as usize;
                    let nreloc = le_u32(bytes, soff + 60)? as usize;
                    if nreloc > 0 {
                        if reloff.checked_add(nreloc.checked_mul(8)?)? > bytes.len() {
                            return None;
                        }
                        reloc_tables.push((reloff, nreloc));
                    }
                }
            }
            _ => {}
        }
        pos += cmdsize;
    }

    let (symoff, nsyms, stroff, strsize) = symtab?;
    if symoff.checked_add(nsyms.checked_mul(16)?)? > bytes.len()
        || stroff.checked_add(strsize)? > bytes.len()
    {
        return None;
    }
    let strtab = &bytes[stroff..stroff + strsize];
    let root_bytes = root.as_bytes();
    let mut target_idx: Option<usize> = None;
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_type = bytes[off + 4];
        if (n_type & N_STAB) != 0 {
            continue;
        }
        let strx = le_u32(bytes, off)? as usize;
        if strx >= strtab.len() {
            return None;
        }
        let tail = &strtab[strx..];
        let nul = tail.iter().position(|&b| b == 0)?;
        if &tail[..nul] != root_bytes {
            continue;
        }
        if (n_type & N_TYPE) != N_SECT || (n_type & N_EXT) == 0 || target_idx.replace(i).is_some() {
            return None;
        }
    }
    let idx = target_idx?;

    let mut out = bytes.to_vec();
    out[symoff + idx * 16 + 4] &= !(N_EXT | N_PEXT);

    if let Some((dpos, ilocalsym, nlocalsym, iextdefsym, nextdefsym, iundefsym, nundefsym)) = dysym {
        let locals_end = ilocalsym.checked_add(nlocalsym)?;
        let extdefs_end = iextdefsym.checked_add(nextdefsym)?;
        let undefs_end = iundefsym.checked_add(nundefsym)?;
        if ilocalsym != 0
            || locals_end != iextdefsym
            || extdefs_end != iundefsym
            || undefs_end as usize != nsyms
            || idx < iextdefsym as usize
            || idx >= extdefs_end as usize
        {
            return None;
        }
        let boundary = iextdefsym as usize;
        if idx != boundary {
            let a = symoff + boundary * 16;
            let b = symoff + idx * 16;
            let mut tmp = [0u8; 16];
            tmp.copy_from_slice(&out[a..a + 16]);
            out.copy_within(b..b + 16, a);
            out[b..b + 16].copy_from_slice(&tmp);

            let idx_u32 = u32::try_from(idx).ok()?;
            let boundary_u32 = u32::try_from(boundary).ok()?;
            for (reloff, nreloc) in reloc_tables {
                for r in 0..nreloc {
                    let roff = reloff + r * 8;
                    let r_addr = le_u32(&out, roff)?;
                    if (r_addr & 0x8000_0000) != 0 {
                        return None;
                    }
                    let r_info = le_u32(&out, roff + 4)?;
                    if ((r_info >> 27) & 1) == 1 {
                        let sym = r_info & 0x00ff_ffff;
                        if sym == idx_u32 {
                            write_le_u32(&mut out, roff + 4, (r_info & 0xff00_0000) | boundary_u32)?;
                        } else if sym == boundary_u32 {
                            write_le_u32(&mut out, roff + 4, (r_info & 0xff00_0000) | idx_u32)?;
                        }
                    }
                }
            }
        }
        write_le_u32(&mut out, dpos + 12, nlocalsym.checked_add(1)?)?;
        write_le_u32(&mut out, dpos + 16, iextdefsym.checked_add(1)?)?;
        write_le_u32(&mut out, dpos + 20, nextdefsym.checked_sub(1)?)?;
    }

    let verified = parse(&out)?;
    let has_local = verified
        .symbols()
        .any(|s| s.name().ok() == Some(root) && s.is_local() && s.kind() == SymbolKind::Text);
    let has_global = verified
        .symbols()
        .any(|s| s.name().ok() == Some(root) && s.is_global());
    (out.len() == bytes.len() && has_local && !has_global).then_some(out)
}

fn lookup(path: &Path, root: &str, delta: &[u8]) -> Option<(u64, u64, Vec<u8>)> {
    let mut required = imports(delta, root)?;
    let cache = ReadCache::new(File::open(path).ok()?);
    let archive = ArchiveFile::parse(&cache).ok()?;
    if archive.kind() != ArchiveKind::Bsd || archive.is_thin() {
        return None;
    }
    let mut loc = None;
    for (i, entry) in archive.symbols().ok()??.enumerate() {
        let entry = entry.ok()?;
        required.remove(entry.name());
        if entry.name() == root.as_bytes() && loc.replace((i, entry.offset())).is_some() {
            return None;
        }
    }
    let (index, member) = loc?;
    let old = archive.member(member).ok()?;
    if !old.name().ends_with(b".rcgu.o") {
        return None;
    }
    let old_bytes = old.data(&cache).ok()?;
    let old_obj = parse(old_bytes)?;
    isolated_obj(&old_obj, root)?;
    // Almost every undefined import in the replacement already appears in the original
    // member; drain those first so we avoid parsing other `.rcgu.o` members.
    if !required.is_empty() {
        for s in old_obj.symbols().filter(|s| s.is_undefined()) {
            required.remove(s.name_bytes().ok()?);
        }
    }
    let old_range = old.file_range();
    // Ensure the archive does not already carry a prior replacement member, and
    // resolve any remaining external imports against the remaining object members.
    for m in archive.members() {
        let m = m.ok()?;
        if m.name() == NAME {
            return None;
        }
        if required.is_empty() || m.file_range() == old_range || !m.name().ends_with(b".rcgu.o") {
            continue;
        }
        for s in parse(m.data(&cache).ok()?)?
            .symbols()
            .filter(|s| s.is_undefined())
        {
            required.remove(s.name_bytes().ok()?);
        }
    }
    if !required.is_empty() {
        return None;
    }
    let offset = index_offset(path, index, member)?;
    let local = localize_in_memory(old_bytes, root)?;
    Some((offset, old_range.0, local))
}

// Only accept the exact unsorted, little-endian 32-bit Darwin index emitted
// by rustc. Verify the slot against the independent object reader.
fn index_offset(path: &Path, index: usize, member: ArchiveOffset) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut header = [0; 84];
    file.read_exact(&mut header).ok()?;
    if &header[..13] != b"!<arch>\n#1/12" || &header[68..80] != b"__.SYMDEF\0\0\0" {
        return None;
    }
    let len = u32::from_le_bytes(header[80..84].try_into().ok()?);
    if !len.is_multiple_of(8) || index >= len as usize / 8 {
        return None;
    }
    let pos = 84 + index as u64 * 8 + 4;
    file.seek(SeekFrom::Start(pos)).ok()?;
    let mut slot = [0; 4];
    file.read_exact(&mut slot).ok()?;
    (u64::from(u32::from_le_bytes(slot)) == member.0).then_some(pos)
}

const NAME: &[u8] = b"wz-edit.rcgu.o";

pub(super) fn replace(path: &Path, root: &str, delta: &[u8]) -> Option<()> {
    let (slot, original, local) = lookup(path, root, delta)?;
    let mut file = File::options().read(true).write(true).open(path).ok()?;
    let end = u32::try_from(file.seek(SeekFrom::End(0)).ok()?).ok()?;
    if !end.is_multiple_of(8) || !delta.len().is_multiple_of(8) || delta.len() > 64 * 1024 * 1024 {
        return None;
    }
    // BSD long name with 20 bytes including padding, 60-byte header.
    let mut label = [0u8; 20];
    label[..NAME.len()].copy_from_slice(NAME);
    let header_str = format!(
        "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}\x60\n",
        "#1/20",
        0,
        0,
        0,
        "644",
        delta.len() + label.len()
    );
    if header_str.len() != 60 {
        return None;
    }
    file.write_all(header_str.as_bytes()).ok()?;
    file.write_all(&label).ok()?;
    file.write_all(delta).ok()?;
    file.seek(SeekFrom::Start(original)).ok()?;
    file.write_all(&local).ok()?;
    file.seek(SeekFrom::Start(slot)).ok()?;
    file.write_all(&end.to_le_bytes()).ok()?;
    // Verify the written index slot and appended member directly without re-parsing
    // the entire archive symbol table.
    file.seek(SeekFrom::Start(slot)).ok()?;
    let mut check_slot = [0u8; 4];
    file.read_exact(&mut check_slot).ok()?;
    if u32::from_le_bytes(check_slot) != end {
        return None;
    }
    file.seek(SeekFrom::Start(u64::from(end))).ok()?;
    let mut check_hdr = [0u8; 80];
    file.read_exact(&mut check_hdr).ok()?;
    if &check_hdr[..60] != header_str.as_bytes() || check_hdr[60..80] != label {
        return None;
    }
    let mut check_delta = vec![0u8; delta.len()];
    file.read_exact(&mut check_delta).ok()?;
    (check_delta == delta).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_macho_obj(syms: &[(&str, u8, u8, u64)], relocs: &[(u32, u32)]) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut nlists = Vec::new();
        for &(name, n_type, n_sect, n_value) in syms {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            nlists.extend_from_slice(&strx.to_le_bytes());
            nlists.push(n_type);
            nlists.push(n_sect);
            nlists.extend_from_slice(&0u16.to_le_bytes());
            nlists.extend_from_slice(&n_value.to_le_bytes());
        }
        let nlocals = syms.iter().take_while(|s| (s.1 & N_EXT) == 0).count() as u32;
        let nextdefs = syms
            .iter()
            .skip(nlocals as usize)
            .take_while(|s| (s.1 & N_TYPE) == N_SECT)
            .count() as u32;
        let nundefs = syms.len() as u32 - nlocals - nextdefs;

        // Header (32) + LC_SEGMENT_64 (72 + 80) + LC_SYMTAB (24) + LC_DYSYMTAB (80) = 288
        let hdr_len = 32usize;
        let seg_cmd_size = 72u32 + 80u32;
        let sym_cmd_size = 24u32;
        let dysym_cmd_size = 80u32;
        let sizeofcmds = seg_cmd_size + sym_cmd_size + dysym_cmd_size;
        let text_off = hdr_len + sizeofcmds as usize;
        let text_bytes = [0xc0u8, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6];
        let reloff = text_off + text_bytes.len();
        let symoff = reloff + relocs.len() * 8;
        let stroff = symoff + nlists.len();

        let mut out = Vec::new();
        // mach_header_64
        out.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        out.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MH_OBJECT.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&sizeofcmds.to_le_bytes());
        out.extend_from_slice(&object::macho::MH_SUBSECTIONS_VIA_SYMBOLS.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        // LC_SEGMENT_64
        out.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
        out.extend_from_slice(&seg_cmd_size.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&(text_off as u64).to_le_bytes());
        out.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&7u32.to_le_bytes());
        out.extend_from_slice(&7u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        // section_64 (__TEXT, __text)
        let mut sectname = [0u8; 16];
        sectname[..6].copy_from_slice(b"__text");
        let mut segname = [0u8; 16];
        segname[..6].copy_from_slice(b"__TEXT");
        out.extend_from_slice(&sectname);
        out.extend_from_slice(&segname);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&(text_off as u32).to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(reloff as u32).to_le_bytes());
        out.extend_from_slice(&(relocs.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x8000_0400u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        // LC_SYMTAB
        out.extend_from_slice(&LC_SYMTAB.to_le_bytes());
        out.extend_from_slice(&sym_cmd_size.to_le_bytes());
        out.extend_from_slice(&(symoff as u32).to_le_bytes());
        out.extend_from_slice(&(syms.len() as u32).to_le_bytes());
        out.extend_from_slice(&(stroff as u32).to_le_bytes());
        out.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
        // LC_DYSYMTAB
        out.extend_from_slice(&LC_DYSYMTAB.to_le_bytes());
        out.extend_from_slice(&dysym_cmd_size.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&nlocals.to_le_bytes());
        out.extend_from_slice(&nlocals.to_le_bytes());
        out.extend_from_slice(&nextdefs.to_le_bytes());
        out.extend_from_slice(&(nlocals + nextdefs).to_le_bytes());
        out.extend_from_slice(&nundefs.to_le_bytes());
        out.extend_from_slice(&[0u8; 48]);
        // payload
        out.extend_from_slice(&text_bytes);
        for &(r_addr, r_info) in relocs {
            out.extend_from_slice(&r_addr.to_le_bytes());
            out.extend_from_slice(&r_info.to_le_bytes());
        }
        out.extend_from_slice(&nlists);
        out.extend_from_slice(&strtab);
        out
    }

    #[test]
    fn localize_in_memory_handles_boundary_and_swapped_extdef_with_relocs() {
        // Case 1: target is at the exact extdef boundary (idx == 1).
        let obj1 = synthetic_macho_obj(
            &[
                ("_local_fn", N_SECT, 1, 0),
                ("_target_fn", N_SECT | N_EXT, 1, 0),
                ("_other_fn", N_SECT | N_EXT, 1, 4),
                ("_ext_callee", N_EXT, 0, 0),
            ],
            &[(0, (1 << 27) | 3)],
        );
        let loc1 = localize_in_memory(&obj1, "_target_fn").expect("boundary localize");
        assert_eq!(loc1.len(), obj1.len());
        let parsed1 = parse(&loc1).expect("valid mach-o");
        assert!(parsed1.symbols().any(|s| s.name().ok() == Some("_target_fn") && s.is_local()));
        assert!(parsed1.symbols().any(|s| s.name().ok() == Some("_other_fn") && s.is_global()));

        // Case 2: target is past boundary (idx == 2), requiring swap with idx == 1 and reloc remap.
        // Reloc at offset 0 targets `_other_fn` (idx 1 -> must remap to idx 2 after swap).
        let obj2 = synthetic_macho_obj(
            &[
                ("_local_fn", N_SECT, 1, 0),
                ("_other_fn", N_SECT | N_EXT, 1, 0),
                ("_target_fn", N_SECT | N_EXT, 1, 4),
                ("_ext_callee", N_EXT, 0, 0),
            ],
            &[(0, (1 << 27) | 1)],
        );
        let loc2 = localize_in_memory(&obj2, "_target_fn").expect("swapped localize");
        assert_eq!(loc2.len(), obj2.len());
        let parsed2 = parse(&loc2).expect("valid mach-o");
        assert!(parsed2.symbols().any(|s| s.name().ok() == Some("_target_fn") && s.is_local()));
        assert!(parsed2.symbols().any(|s| s.name().ok() == Some("_other_fn") && s.is_global()));
        // Verify the external relocation still points to `_other_fn` (now at symbol index 2).
        let text_sect = parsed2.sections().find(|s| s.name().ok() == Some("__text")).unwrap();
        let (_, reloc) = text_sect.relocations().next().unwrap();
        let object::RelocationTarget::Symbol(sym_idx) = reloc.target() else {
            panic!("expected symbol relocation");
        };
        assert_eq!(parsed2.symbol_by_index(sym_idx).unwrap().name().unwrap(), "_other_fn");
    }
}
