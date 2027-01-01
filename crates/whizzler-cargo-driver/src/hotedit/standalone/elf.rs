//! GNU/ELF64 rlibs have a `/` symbol index mapping each external name to a
//! big-endian 32-bit member offset. For one isolated strong definition in its
//! own `.text.<sym>` section, localize its original copy in memory and repoint
//! its index slot to the appended replacement object without rewriting the rlib.
use object::read::ReadCache;
use object::read::archive::{ArchiveFile, ArchiveKind, ArchiveOffset};
use object::{
    Architecture, BinaryFormat, Object, ObjectKind, ObjectSection, ObjectSymbol,
    RelocationFlags, RelocationTarget, SectionFlags, SectionKind, SymbolKind, SymbolScope,
};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const ELF_MAGIC_LE64: [u8; 6] = [0x7f, b'E', b'L', b'F', 2, 1];
const ET_REL: u16 = 1;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_REL: u32 = 9;
const SHT_GROUP: u32 = 17;
const SHT_SYMTAB_SHNDX: u32 = 18;
const SHT_LLVM_ADDRSIG: u32 = 0x6fff_4c03;
const SHF_GROUP: u64 = 0x200;
const SHN_LORESERVE: u16 = 0xff00;
const STB_GLOBAL: u8 = 1;
const STT_FUNC: u8 = 2;
const R_X86_64_PC32: u32 = 2;
const R_AARCH64_PREL32: u32 = 261;

fn parse(bytes: &[u8]) -> Option<object::File<'_>> {
    if bytes.len() < 64 || bytes[..6] != ELF_MAGIC_LE64 {
        return None;
    }
    let file = object::File::parse(bytes).ok()?;
    (file.format() == BinaryFormat::Elf
        && matches!(file.architecture(), Architecture::X86_64 | Architecture::Aarch64)
        && file.kind() == ObjectKind::Relocatable)
        .then_some(file)
}

fn is_comdat_dw_ref(obj: &object::File<'_>, s: &object::Symbol<'_, '_>) -> bool {
    let Ok(name) = s.name() else { return false };
    if !name.starts_with("DW.ref.")
        || !s.is_weak()
        || s.kind() != SymbolKind::Data
        || s.scope() != SymbolScope::Linkage
    {
        return false;
    }
    let Some(sec_idx) = s.section_index() else { return false };
    let Ok(sec) = obj.section_by_index(sec_idx) else { return false };
    matches!(sec.flags(), SectionFlags::Elf { sh_flags } if sh_flags & SHF_GROUP != 0)
}

fn imports<'a>(delta: &'a [u8], root: &str) -> Option<(Architecture, HashSet<&'a [u8]>)> {
    let obj = parse(delta)?;
    let arch = obj.architecture();
    let mut names = HashSet::new();
    let mut found = false;
    for s in obj.symbols().filter(|s| s.is_global()) {
        if s.is_undefined() {
            names.insert(s.name_bytes().ok()?);
        } else if !found && s.name().ok()? == root && s.kind() == SymbolKind::Text && !s.is_weak() {
            found = true;
        } else if is_comdat_dw_ref(&obj, &s) {
            // Weak hidden COMDAT `.eh_frame` personality slot (`DW.ref.rust_eh_personality`);
            // deduplicated by the linker and its personality target is checked via `names`.
        } else {
            return None;
        }
    }
    found.then_some((arch, names))
}

fn isolated_obj(file: &object::File<'_>, root: &str, expected_arch: Architecture) -> Option<()> {
    if file.architecture() != expected_arch {
        return None;
    }
    let mut defs = file.symbols().filter(|s| s.name().ok() == Some(root));
    let symbol = defs.next()?;
    let sec_idx = symbol.section_index()?;
    if defs.next().is_some()
        || !symbol.is_global()
        || symbol.is_weak()
        || symbol.kind() != SymbolKind::Text
        || symbol.address() != 0
    {
        return None;
    }
    let sec = file.section_by_index(sec_idx).ok()?;
    // Require a dedicated per-function section (`.text.<sym>`) with no other
    // defined symbols so no intra-section branch can bypass an ELF relocation.
    if sec.kind() != SectionKind::Text || !sec.name().ok()?.starts_with(".text.") {
        return None;
    }
    if file.symbols().any(|s| {
        s.index() != symbol.index()
            && s.section_index() == Some(sec_idx)
            && !matches!(s.kind(), SymbolKind::Section | SymbolKind::File)
    }) {
        return None;
    }
    let fde_reloc = match expected_arch {
        Architecture::X86_64 => R_X86_64_PC32,
        Architecture::Aarch64 => R_AARCH64_PREL32,
        _ => return None,
    };
    for section in file.sections() {
        let name = section.name().ok()?;
        if name.starts_with(".debug_") {
            continue;
        }
        let is_eh = name == ".eh_frame";
        for (_, reloc) in section.relocations() {
            let targets_root = match reloc.target() {
                RelocationTarget::Symbol(idx) => {
                    idx == symbol.index()
                        || file.symbol_by_index(idx).is_ok_and(|s| {
                            s.kind() == SymbolKind::Section && s.section_index() == Some(sec_idx)
                        })
                }
                RelocationTarget::Section(idx) => idx == sec_idx,
                _ => return None,
            };
            if !targets_root {
                continue;
            }
            if is_eh && matches!(reloc.flags(), RelocationFlags::Elf { r_type } if r_type == fde_reloc) {
                continue;
            }
            return None;
        }
    }
    Some(())
}

fn le_u16(bytes: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(off..off + 2)?.try_into().ok()?))
}

fn le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
}

fn le_u64(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(off..off + 8)?.try_into().ok()?))
}

fn write_le_u32(bytes: &mut [u8], off: usize, value: u32) -> Option<()> {
    bytes.get_mut(off..off + 4)?.copy_from_slice(&value.to_le_bytes());
    Some(())
}

fn write_le_u64(bytes: &mut [u8], off: usize, value: u64) -> Option<()> {
    bytes.get_mut(off..off + 8)?.copy_from_slice(&value.to_le_bytes());
    Some(())
}

fn remap_addrsig_uleb128(data: &[u8], idx: u32, boundary: u32) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() + 4);
    let mut pos = 0usize;
    while pos < data.len() {
        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *data.get(pos)?;
            pos += 1;
            if shift >= 35 {
                return None;
            }
            val |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        let mut sym = u32::try_from(val).ok()?;
        if sym == idx {
            sym = boundary;
        } else if sym == boundary {
            sym = idx;
        }
        let mut v = sym;
        loop {
            let mut byte = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if v == 0 {
                break;
            }
        }
    }
    Some(out)
}

/// Converts the single `STB_GLOBAL` `STT_FUNC` symbol `root` in a 64-bit LE ELF
/// relocatable object to `STB_LOCAL`, swapping it to the `sh_info` boundary and
/// remapping all `.rela.*` symbol references in memory without spawning `objcopy`.
fn localize_in_memory(bytes: &[u8], root: &str) -> Option<Vec<u8>> {
    if bytes.len() < 64 || bytes[..6] != ELF_MAGIC_LE64 || le_u16(bytes, 16)? != ET_REL {
        return None;
    }
    let machine = le_u16(bytes, 18)?;
    if machine != EM_X86_64 && machine != EM_AARCH64 {
        return None;
    }
    let shoff = usize::try_from(le_u64(bytes, 40)?).ok()?;
    let shentsize = le_u16(bytes, 58)? as usize;
    let shnum = le_u16(bytes, 60)? as usize;
    if shentsize != 64 || shnum == 0 || shnum >= SHN_LORESERVE as usize {
        return None;
    }
    let sh_end = shoff.checked_add(shnum.checked_mul(64)?)?;
    if sh_end > bytes.len() {
        return None;
    }

    let mut symtab: Option<(usize, usize, usize, usize, usize, u32)> = None;
    for s in 0..shnum {
        let h = shoff + s * 64;
        let sh_type = le_u32(bytes, h + 4)?;
        if sh_type == SHT_SYMTAB_SHNDX {
            return None;
        }
        if sh_type == SHT_SYMTAB {
            if symtab.is_some() {
                return None;
            }
            let off = usize::try_from(le_u64(bytes, h + 24)?).ok()?;
            let size = usize::try_from(le_u64(bytes, h + 32)?).ok()?;
            let link = le_u32(bytes, h + 40)? as usize;
            let info = le_u32(bytes, h + 44)?;
            let entsize = usize::try_from(le_u64(bytes, h + 56)?).ok()?;
            if entsize != 24 || !size.is_multiple_of(24) || link >= shnum {
                return None;
            }
            symtab = Some((s, h, off, size / 24, link, info));
        }
    }
    let (symtab_sec, symtab_hdr, symoff, nsyms, strtab_sec, sh_info) = symtab?;
    if symoff.checked_add(nsyms.checked_mul(24)?)? > bytes.len() {
        return None;
    }
    let str_hdr = shoff + strtab_sec * 64;
    let stroff = usize::try_from(le_u64(bytes, str_hdr + 24)?).ok()?;
    let strsize = usize::try_from(le_u64(bytes, str_hdr + 32)?).ok()?;
    let strtab = bytes.get(stroff..stroff.checked_add(strsize)?)?;

    let mut rela_tables: Vec<(usize, usize)> = Vec::new();
    let mut group_hdrs: Vec<(usize, u32)> = Vec::new();
    let mut addrsig_secs: Vec<(usize, usize, usize)> = Vec::new();
    for s in 0..shnum {
        let h = shoff + s * 64;
        let sh_type = le_u32(bytes, h + 4)?;
        let link = le_u32(bytes, h + 40)? as usize;
        if link != symtab_sec {
            continue;
        }
        match sh_type {
            SHT_REL => return None,
            SHT_RELA => {
                let off = usize::try_from(le_u64(bytes, h + 24)?).ok()?;
                let size = usize::try_from(le_u64(bytes, h + 32)?).ok()?;
                let entsize = usize::try_from(le_u64(bytes, h + 56)?).ok()?;
                if entsize != 24 || !size.is_multiple_of(24) || off.checked_add(size)? > bytes.len() {
                    return None;
                }
                rela_tables.push((off, size / 24));
            }
            SHT_GROUP => group_hdrs.push((h, le_u32(bytes, h + 44)?)),
            SHT_LLVM_ADDRSIG => {
                let off = usize::try_from(le_u64(bytes, h + 24)?).ok()?;
                let size = usize::try_from(le_u64(bytes, h + 32)?).ok()?;
                if off.checked_add(size)? > bytes.len() {
                    return None;
                }
                addrsig_secs.push((h, off, size));
            }
            _ => {}
        }
    }

    let root_bytes = root.as_bytes();
    let mut target_idx: Option<usize> = None;
    for i in 0..nsyms {
        let off = symoff + i * 24;
        let st_name = le_u32(bytes, off)? as usize;
        if st_name >= strtab.len() {
            return None;
        }
        let tail = &strtab[st_name..];
        let nul = tail.iter().position(|&b| b == 0)?;
        if &tail[..nul] != root_bytes {
            continue;
        }
        let st_info = bytes[off + 4];
        let st_shndx = le_u16(bytes, off + 6)?;
        if (st_info >> 4) != STB_GLOBAL
            || (st_info & 0x0f) != STT_FUNC
            || st_shndx == 0
            || st_shndx >= SHN_LORESERVE
            || target_idx.replace(i).is_some()
        {
            return None;
        }
    }
    let idx = target_idx?;
    let boundary = sh_info as usize;
    if idx < boundary || boundary >= nsyms {
        return None;
    }
    let idx_u32 = u32::try_from(idx).ok()?;
    let boundary_u32 = u32::try_from(boundary).ok()?;
    // Never localize a COMDAT group signature symbol itself.
    if group_hdrs.iter().any(|&(_, g)| g == idx_u32) {
        return None;
    }

    let mut out = bytes.to_vec();
    // Clear binding bits to STB_LOCAL (0), preserving STT_FUNC.
    out[symoff + idx * 24 + 4] &= 0x0f;

    if idx != boundary {
        let a = symoff + boundary * 24;
        let b = symoff + idx * 24;
        let mut tmp = [0u8; 24];
        tmp.copy_from_slice(&out[a..a + 24]);
        out.copy_within(b..b + 24, a);
        out[b..b + 24].copy_from_slice(&tmp);

        for (rela_off, rela_count) in rela_tables {
            for r in 0..rela_count {
                let roff = rela_off + r * 24;
                let r_info = le_u64(&out, roff + 8)?;
                let sym = (r_info >> 32) as u32;
                let rtype = r_info & 0xffff_ffff;
                if sym == idx_u32 {
                    write_le_u64(&mut out, roff + 8, (u64::from(boundary_u32) << 32) | rtype)?;
                } else if sym == boundary_u32 {
                    write_le_u64(&mut out, roff + 8, (u64::from(idx_u32) << 32) | rtype)?;
                }
            }
        }
        for (ghdr, ginfo) in group_hdrs {
            if ginfo == boundary_u32 {
                write_le_u32(&mut out, ghdr + 44, idx_u32)?;
            }
        }
        for (ahdr, aoff, asize) in addrsig_secs {
            let remapped = remap_addrsig_uleb128(&out[aoff..aoff + asize], idx_u32, boundary_u32)?;
            if remapped.len() <= asize {
                out[aoff..aoff + remapped.len()].copy_from_slice(&remapped);
                out[aoff + remapped.len()..aoff + asize].fill(0);
                write_le_u64(&mut out, ahdr + 32, remapped.len() as u64)?;
            } else {
                // Conservative ICF fallback: neutralize `.llvm_addrsig` so linkers treat
                // every symbol in this member as address-significant rather than misindexing.
                write_le_u32(&mut out, ahdr + 4, SHT_PROGBITS)?;
                write_le_u64(&mut out, ahdr + 32, 0)?;
                write_le_u32(&mut out, ahdr + 40, 0)?;
            }
        }
    }
    write_le_u32(&mut out, symtab_hdr + 44, sh_info.checked_add(1)?)?;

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
    let (arch, mut required) = imports(delta, root)?;
    let cache = ReadCache::new(File::open(path).ok()?);
    let archive = ArchiveFile::parse(&cache).ok()?;
    if archive.kind() != ArchiveKind::Gnu || archive.is_thin() {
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
    isolated_obj(&old_obj, root, arch)?;
    if !required.is_empty() {
        for s in old_obj.symbols().filter(|s| s.is_undefined()) {
            required.remove(s.name_bytes().ok()?);
        }
    }
    let old_range = old.file_range();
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

// Only accept the standard 32-bit big-endian GNU `/` symbol table emitted by rustc.
fn index_offset(path: &Path, index: usize, member: ArchiveOffset) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut header = [0u8; 72];
    file.read_exact(&mut header).ok()?;
    if &header[..8] != b"!<arch>\n"
        || &header[8..24] != b"/               "
        || &header[66..68] != b"\x60\n"
    {
        return None;
    }
    let count = u32::from_be_bytes(header[68..72].try_into().ok()?) as usize;
    if index >= count {
        return None;
    }
    let pos = 72 + index as u64 * 4;
    file.seek(SeekFrom::Start(pos)).ok()?;
    let mut slot = [0u8; 4];
    file.read_exact(&mut slot).ok()?;
    (u64::from(u32::from_be_bytes(slot)) == member.0).then_some(pos)
}

const NAME: &[u8] = b"wz-edit.rcgu.o";

pub(super) fn replace(path: &Path, root: &str, delta: &[u8]) -> Option<()> {
    let (slot, original, local) = lookup(path, root, delta)?;
    if delta.len() > 64 * 1024 * 1024 {
        return None;
    }
    let mut file = File::options().read(true).write(true).open(path).ok()?;
    let raw_end = file.seek(SeekFrom::End(0)).ok()?;
    if !raw_end.is_multiple_of(2) {
        file.write_all(b"\n").ok()?;
    }
    let member_start = u32::try_from(file.seek(SeekFrom::End(0)).ok()?).ok()?;
    let header_str = format!(
        "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}\x60\n",
        "wz-edit.rcgu.o/",
        0,
        0,
        0,
        "644",
        delta.len()
    );
    if header_str.len() != 60 {
        return None;
    }
    file.write_all(header_str.as_bytes()).ok()?;
    file.write_all(delta).ok()?;
    if !delta.len().is_multiple_of(2) {
        file.write_all(b"\n").ok()?;
    }
    file.seek(SeekFrom::Start(original)).ok()?;
    file.write_all(&local).ok()?;
    file.seek(SeekFrom::Start(slot)).ok()?;
    file.write_all(&member_start.to_be_bytes()).ok()?;

    // Direct read-back verification of the repointed index slot and appended member.
    file.seek(SeekFrom::Start(slot)).ok()?;
    let mut check_slot = [0u8; 4];
    file.read_exact(&mut check_slot).ok()?;
    if u32::from_be_bytes(check_slot) != member_start {
        return None;
    }
    file.seek(SeekFrom::Start(u64::from(member_start))).ok()?;
    let mut check_hdr = [0u8; 60];
    file.read_exact(&mut check_hdr).ok()?;
    if &check_hdr[..] != header_str.as_bytes() {
        return None;
    }
    let mut check_delta = vec![0u8; delta.len()];
    file.read_exact(&mut check_delta).ok()?;
    (check_delta == delta).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn push_shdr(
        out: &mut Vec<u8>,
        sh_name: u32,
        sh_type: u32,
        sh_flags: u64,
        sh_offset: u64,
        sh_size: u64,
        sh_link: u32,
        sh_info: u32,
        sh_addralign: u64,
        sh_entsize: u64,
    ) {
        out.extend_from_slice(&sh_name.to_le_bytes());
        out.extend_from_slice(&sh_type.to_le_bytes());
        out.extend_from_slice(&sh_flags.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
        out.extend_from_slice(&sh_offset.to_le_bytes());
        out.extend_from_slice(&sh_size.to_le_bytes());
        out.extend_from_slice(&sh_link.to_le_bytes());
        out.extend_from_slice(&sh_info.to_le_bytes());
        out.extend_from_slice(&sh_addralign.to_le_bytes());
        out.extend_from_slice(&sh_entsize.to_le_bytes());
    }

    /// Builds a minimal ELF64 relocatable object with two per-function text sections
    /// (`.text.other_fn` = sec 1, `.text.target_fn` = sec 2), optional relocs in sec 1,
    /// `.symtab`, `.strtab`, and `.shstrtab`.
    fn synthetic_elf_obj(
        machine: u16,
        syms: &[(&str, u8, u16)],
        relocs_sec1: &[(u64, u32, u32)],
    ) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut add_sh = |name: &[u8]| {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(name);
            shstrtab.push(0);
            off
        };
        let n_t1 = add_sh(b".text.other_fn");
        let n_t2 = add_sh(b".text.target_fn");
        let n_rela = add_sh(b".rela.text.other_fn");
        let n_sym = add_sh(b".symtab");
        let n_str = add_sh(b".strtab");
        let n_shstr = add_sh(b".shstrtab");

        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24]; // STN_UNDEF
        let mut first_non_local = 1u32;
        for (i, &(name, st_info, st_shndx)) in syms.iter().enumerate() {
            let st_name = if name.is_empty() {
                0u32
            } else {
                let off = strtab.len() as u32;
                strtab.extend_from_slice(name.as_bytes());
                strtab.push(0);
                off
            };
            if (st_info >> 4) == 0 {
                first_non_local = (i + 2) as u32;
            }
            symtab.extend_from_slice(&st_name.to_le_bytes());
            symtab.push(st_info);
            symtab.push(0); // st_other
            symtab.extend_from_slice(&st_shndx.to_le_bytes());
            symtab.extend_from_slice(&0u64.to_le_bytes()); // st_value
            symtab.extend_from_slice(&4u64.to_le_bytes()); // st_size
        }

        let mut rela = Vec::new();
        for &(r_offset, r_sym, r_type) in relocs_sec1 {
            let r_info = (u64::from(r_sym) << 32) | u64::from(r_type);
            rela.extend_from_slice(&r_offset.to_le_bytes());
            rela.extend_from_slice(&r_info.to_le_bytes());
            rela.extend_from_slice(&0i64.to_le_bytes());
        }

        let code = [0xc3u8, 0x90, 0x90, 0x90];
        let mut out = vec![0u8; 64];
        let off_t1 = out.len() as u64;
        out.extend_from_slice(&code);
        let off_t2 = out.len() as u64;
        out.extend_from_slice(&code);
        while !out.len().is_multiple_of(8) {
            out.push(0);
        }
        let off_rela = out.len() as u64;
        out.extend_from_slice(&rela);
        let off_sym = out.len() as u64;
        out.extend_from_slice(&symtab);
        let off_str = out.len() as u64;
        out.extend_from_slice(&strtab);
        let off_shstr = out.len() as u64;
        out.extend_from_slice(&shstrtab);
        while !out.len().is_multiple_of(8) {
            out.push(0);
        }
        let shoff = out.len() as u64;

        // 0: SHT_NULL
        push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // 1: .text.other_fn
        push_shdr(&mut out, n_t1, 1, 6, off_t1, code.len() as u64, 0, 0, 4, 0);
        // 2: .text.target_fn
        push_shdr(&mut out, n_t2, 1, 6, off_t2, code.len() as u64, 0, 0, 4, 0);
        // 3: .rela.text.other_fn (sh_link = 4 (.symtab), sh_info = 1)
        push_shdr(&mut out, n_rela, SHT_RELA, 0, off_rela, rela.len() as u64, 4, 1, 8, 24);
        // 4: .symtab (sh_link = 5 (.strtab), sh_info = first_non_local)
        push_shdr(&mut out, n_sym, SHT_SYMTAB, 0, off_sym, symtab.len() as u64, 5, first_non_local, 8, 24);
        // 5: .strtab
        push_shdr(&mut out, n_str, 3, 0, off_str, strtab.len() as u64, 0, 0, 1, 0);
        // 6: .shstrtab
        push_shdr(&mut out, n_shstr, 3, 0, off_shstr, shstrtab.len() as u64, 0, 0, 1, 0);

        // ELF64 header
        out[0..6].copy_from_slice(&ELF_MAGIC_LE64);
        out[6] = 1; // EV_CURRENT
        out[16..18].copy_from_slice(&ET_REL.to_le_bytes());
        out[18..20].copy_from_slice(&machine.to_le_bytes());
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&shoff.to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&7u16.to_le_bytes());
        out[62..64].copy_from_slice(&6u16.to_le_bytes());
        out
    }

    fn build_gnu_archive(member_name: &str, member_bytes: &[u8], sym_names: &[&str]) -> Vec<u8> {
        let mut sym_body = Vec::new();
        sym_body.extend_from_slice(&(sym_names.len() as u32).to_be_bytes());
        let offsets_pos = sym_body.len();
        sym_body.resize(offsets_pos + sym_names.len() * 4, 0);
        for s in sym_names {
            sym_body.extend_from_slice(s.as_bytes());
            sym_body.push(0);
        }
        let mut ar = Vec::from(&b"!<arch>\n"[..]);
        let sym_hdr = format!("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}\x60\n", "/", 0, 0, 0, "0", sym_body.len());
        ar.extend_from_slice(sym_hdr.as_bytes());
        let sym_body_start = ar.len();
        ar.extend_from_slice(&sym_body);
        if ar.len() % 2 != 0 {
            ar.push(b'\n');
        }
        let member_off = ar.len() as u32;
        for i in 0..sym_names.len() {
            let p = sym_body_start + offsets_pos + i * 4;
            ar[p..p + 4].copy_from_slice(&member_off.to_be_bytes());
        }
        let m_hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}\x60\n",
            format!("{member_name}/"),
            0,
            0,
            0,
            "644",
            member_bytes.len()
        );
        ar.extend_from_slice(m_hdr.as_bytes());
        ar.extend_from_slice(member_bytes);
        if ar.len() % 2 != 0 {
            ar.push(b'\n');
        }
        ar
    }

    #[test]
    fn elf_localize_and_archive_replace_work_on_x86_64_and_aarch64() {
        for (machine, rtype) in [(EM_X86_64, R_X86_64_PC32), (EM_AARCH64, R_AARCH64_PREL32)] {
            // Symbol indices: 0=UNDEF, 1=local_fn (LOCAL), 2=other_fn (GLOBAL, boundary), 3=target_fn (GLOBAL), 4=ext_callee (GLOBAL UNDEF)
            let old_obj = synthetic_elf_obj(
                machine,
                &[
                    ("local_fn", STT_FUNC, 1),
                    ("other_fn", (STB_GLOBAL << 4) | STT_FUNC, 1),
                    ("target_fn", (STB_GLOBAL << 4) | STT_FUNC, 2),
                    ("ext_callee", STB_GLOBAL << 4, 0),
                ],
                // Reloc in `.text.other_fn` targets `other_fn` (idx 2 -> must remap to idx 3 after swap).
                &[(0, 2, rtype)],
            );
            let loc = localize_in_memory(&old_obj, "target_fn").expect("swapped ELF localize");
            assert_eq!(loc.len(), old_obj.len());
            let parsed = parse(&loc).expect("valid ELF");
            assert!(parsed.symbols().any(|s| s.name().ok() == Some("target_fn") && s.is_local()));
            assert!(parsed.symbols().any(|s| s.name().ok() == Some("other_fn") && s.is_global()));
            let sec1 = parsed.section_by_name(".text.other_fn").unwrap();
            let (_, reloc) = sec1.relocations().next().unwrap();
            let RelocationTarget::Symbol(sym_idx) = reloc.target() else {
                panic!("expected symbol relocation");
            };
            assert_eq!(parsed.symbol_by_index(sym_idx).unwrap().name().unwrap(), "other_fn");

            // Full archive replace round-trip.
            let delta_obj = synthetic_elf_obj(
                machine,
                &[
                    ("target_fn", (STB_GLOBAL << 4) | STT_FUNC, 2),
                    ("ext_callee", STB_GLOBAL << 4, 0),
                ],
                &[],
            );
            let ar_bytes = build_gnu_archive("cgu0.rcgu.o", &old_obj, &["other_fn", "target_fn"]);
            let tmp = std::env::temp_dir().join(format!("wz-elf-ar-test-{}-{machine}.rlib", std::process::id()));
            std::fs::write(&tmp, &ar_bytes).unwrap();
            replace(&tmp, "target_fn", &delta_obj).expect("ELF archive replace");

            let updated = std::fs::read(&tmp).unwrap();
            let _ = std::fs::remove_file(&tmp);
            let archive = ArchiveFile::parse(updated.as_slice()).unwrap();
            let mut syms = archive.symbols().unwrap().unwrap();
            let s0 = syms.next().unwrap().unwrap();
            let s1 = syms.next().unwrap().unwrap();
            assert_eq!(s0.name(), b"other_fn");
            assert_eq!(s1.name(), b"target_fn");
            assert_eq!(archive.member(s0.offset()).unwrap().name(), b"cgu0.rcgu.o");
            assert_eq!(archive.member(s1.offset()).unwrap().name(), b"wz-edit.rcgu.o");

            // Reject intra-object caller targeting `target_fn` (idx 3).
            let caller_obj = synthetic_elf_obj(
                machine,
                &[
                    ("local_fn", STT_FUNC, 1),
                    ("other_fn", (STB_GLOBAL << 4) | STT_FUNC, 1),
                    ("target_fn", (STB_GLOBAL << 4) | STT_FUNC, 2),
                ],
                &[(0, 3, rtype)],
            );
            let parsed_caller = parse(&caller_obj).unwrap();
            assert!(isolated_obj(&parsed_caller, "target_fn", parsed_caller.architecture()).is_none());
        }
    }

    #[test]
    fn remap_addrsig_uleb128_swaps_indices_and_rejects_truncated() {
        // Indices: 5, 5123 (0x83 0x28), 8220 (0x9c 0x40), 99
        let raw = [5u8, 0x83, 0x28, 0x9c, 0x40, 99];
        let swapped = remap_addrsig_uleb128(&raw, 8220, 5123).unwrap();
        assert_eq!(swapped, vec![5u8, 0x9c, 0x40, 0x83, 0x28, 99]);
        // Swapping back restores the original bytes identically.
        assert_eq!(remap_addrsig_uleb128(&swapped, 8220, 5123).unwrap(), raw);
        // Truncated ULEB128 fails closed.
        assert!(remap_addrsig_uleb128(&[0x80], 1, 2).is_none());
    }
}
