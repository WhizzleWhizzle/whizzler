use super::{ELF_PAGE_SIZE, ELF64_EHDR_SIZE, Elf64Info, elf};

pub(super) fn segment_size(requested: usize, extra: u64) -> Result<u64, String> {
    (requested as u64)
        .checked_add(extra)
        .and_then(|n| n.max(1).checked_next_multiple_of(ELF_PAGE_SIZE))
        .ok_or_else(|| "ELF64 slack size overflow".into())
}

pub(super) fn patch_start(
    info: &Elf64Info,
    len: usize,
    in_place: bool,
) -> Result<(u64, u64), String> {
    let loads = info.phdrs.iter().filter(|p| p.p_type == elf::PT_LOAD);
    let first = loads.clone().next().ok_or("missing ELF64 PT_LOAD")?;
    if first.p_offset != 0
        || first.p_filesz < ELF64_EHDR_SIZE as u64
        || first.p_flags & elf::PF_R == 0
        || info.e_phoff < ELF64_EHDR_SIZE as u64
    {
        return Err("ELF64 missing readable offset-zero header mapping".into());
    }
    let base = first.p_vaddr;
    if info.phdrs.iter().any(|p| {
        p.p_type == elf::PT_PHDR
            && (p.p_offset != info.e_phoff || Some(p.p_vaddr) != base.checked_add(info.e_phoff))
    }) {
        return Err("inconsistent ELF64 PT_PHDR mapping".into());
    }
    let mut end = 0;
    for p in loads {
        let align = p.p_align.max(ELF_PAGE_SIZE);
        if p.p_vaddr < end
            || p.p_filesz > p.p_memsz
            || p.p_offset
                .checked_add(p.p_filesz)
                .is_none_or(|n| n > len as u64)
            || !p.p_align.max(1).is_power_of_two()
            || p.p_vaddr % align != p.p_offset % align
        {
            return Err("invalid ELF64 PT_LOAD layout".into());
        }
        end = p
            .p_vaddr
            .checked_add(p.p_memsz)
            .ok_or("ELF64 PT_LOAD overflow")?;
    }
    let end = end
        .checked_next_multiple_of(ELF_PAGE_SIZE)
        .ok_or("ELF64 page overflow")?;
    let eof = (len as u64).next_multiple_of(ELF_PAGE_SIZE);
    if in_place {
        return Ok((eof, end));
    }

    // Some loaders derive AT_PHDR from the mapped ELF header plus e_phoff.
    // Debug data can extend past the mapped image, and BSS can do the reverse.
    let off = eof.max(end - base);
    // Avoid materializing arbitrarily large virtual holes in the output Vec.
    if off - eof > 64 * 1024 * 1024 {
        return Err("excessive ELF64 padding before relocated PHDR".into());
    }
    let va = base
        .checked_add(off)
        .ok_or("ELF64 relocated PHDR overflow")?;
    Ok((off, va))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86_64_elf::{
        ELF64_PHDR_SIZE, SyntheticElfSpec, build_synthetic_elf64, write_le_u64,
    };
    use crate::x86_64_elf_ext::{append_elf_slack_segments, vaddr_to_fileoff};

    fn fixture(is_pie: bool) -> Vec<u8> {
        build_synthetic_elf64(&SyntheticElfSpec {
            is_pie,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 64],
            text_symbols: &[("target_fn", 0, 16)],
            dynamic_imports: &["puts"],
            rodata_symbols: &[],
        })
    }

    #[test]
    fn relocated_phdr_matches_loader_address() {
        for is_pie in [true, false] {
            for on_demand in [false, true] {
                let mut buf = fixture(is_pie);
                let expected = if on_demand {
                    // Extend the last load's p_memsz without increasing p_filesz.
                    write_le_u64(&mut buf, 64 + 2 * ELF64_PHDR_SIZE + 40, 0x20_001);
                    0x25_000
                } else {
                    // Unmapped debug bytes in the failing Linux PIE.
                    buf.resize(0x46_d123, 0xa5);
                    0x46_e000
                };
                let old = Elf64Info::parse(&buf, true).unwrap();
                append_elf_slack_segments(&mut buf, &old, 4096, 4096, None, on_demand).unwrap();
                let info = Elf64Info::parse(&buf, true).unwrap();
                let ph = info
                    .phdrs
                    .iter()
                    .find(|p| p.p_type == elf::PT_PHDR)
                    .unwrap();
                let base = if is_pie { 0 } else { 0x40_0000 };
                let size = u64::from(info.e_phnum) * ELF64_PHDR_SIZE as u64;
                assert_eq!(info.e_phoff, expected);
                assert_eq!((ph.p_offset, ph.p_vaddr), (expected, base + expected));
                assert_eq!((ph.p_filesz, ph.p_memsz), (size, size));
                assert_eq!(
                    vaddr_to_fileoff(&info.phdrs, base + info.e_phoff, size),
                    Some(expected as usize)
                );
                let loads: Vec<_> = info
                    .phdrs
                    .iter()
                    .filter(|p| p.p_type == elf::PT_LOAD)
                    .collect();
                assert_eq!(loads[2].p_flags, elf::PF_R | elf::PF_X);
                assert_eq!(loads[3].p_flags, elf::PF_R | elf::PF_W);
                assert!(loads[1].p_vaddr + loads[1].p_memsz <= loads[2].p_vaddr);
                assert_eq!(loads[2].p_vaddr + loads[2].p_memsz, loads[3].p_vaddr);
                assert_eq!(loads[2].p_offset, expected);
                assert_eq!(loads[2].p_vaddr, base + expected);
            }
        }
    }

    #[test]
    fn invalid_load_layout_leaves_input_intact() {
        for (field, value) in [(16, 0x4001), (40, 1), (40, u64::MAX), (40, 1 << 40)] {
            let mut buf = fixture(true);
            write_le_u64(&mut buf, 64 + 2 * ELF64_PHDR_SIZE + field, value);
            let old = Elf64Info::parse(&buf, true).unwrap();
            let before = buf.clone();
            assert!(append_elf_slack_segments(&mut buf, &old, 4096, 4096, None, false).is_err());
            assert_eq!(buf, before);
        }
    }
}
