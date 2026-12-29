//! dlopen runs image initializers even when the save is superseded before
//! activation. Check the linked product, including any selected registry
//! rlibs, before the image can become visible to the loader. This assumes
//! ordinary trusted Rust builds, not a sandbox for arbitrary binaries.

use super::super::elf_init::{is_benign_elf_init_array_symbol, is_benign_elf_init_symbol};
use object::{
    Endian, Object, ObjectSection, ObjectSymbol, ObjectSymbolTable, RelocationTarget, SectionFlags,
    elf, macho,
    read::elf::{Dyn, ElfFile64},
};
use std::{collections::HashMap, fs, io, path::Path};

const MAX_INIT_ARRAY_ENTRIES: u64 = 64;

fn refused() -> io::Error {
    io::Error::other("native library has an unsupported load-time initializer")
}

pub(super) fn check(product: &Path) -> io::Result<()> {
    let bytes = fs::read(product)?;
    let image = object::File::parse(&*bytes).map_err(io::Error::other)?;
    match image {
        object::File::MachO64(file) => {
            for command in file.macho_load_commands().map_err(io::Error::other)? {
                if matches!(
                    command.map_err(io::Error::other)?.cmd(),
                    macho::LC_ROUTINES | macho::LC_ROUTINES_64
                ) {
                    return Err(refused());
                }
            }
            for section in file.sections() {
                let SectionFlags::MachO { flags } = section.flags() else {
                    return Err(refused());
                };
                // Newer Apple linkers fold __mod_init_func into __init_offsets.
                // Non-lazy Objective-C classes/categories also run +load here.
                if section.size() != 0
                    && (matches!(
                        flags & macho::SECTION_TYPE,
                        macho::S_MOD_INIT_FUNC_POINTERS | macho::S_INIT_FUNC_OFFSETS
                    ) || matches!(
                        section.name().map_err(io::Error::other)?,
                        "__mod_init_func"
                            | "__init_offsets"
                            | "__objc_nlclslist"
                            | "__objc_nlcatlist"
                    ))
                {
                    return Err(refused());
                }
            }
            Ok(())
        }
        object::File::Elf64(file) => linux(&file),
        _ => Err(io::Error::other("unsupported native image format")),
    }
}

fn read_u64_at_vaddr(file: &ElfFile64<'_>, addr: u64) -> Option<u64> {
    let end_req = addr.checked_add(8)?;
    for sec in file.sections() {
        let start = sec.address();
        let Some(end) = start.checked_add(sec.size()) else {
            continue;
        };
        if addr >= start && end_req <= end {
            let offset = usize::try_from(addr - start).ok()?;
            let data = sec.data().ok()?;
            let bytes: [u8; 8] = data.get(offset..offset + 8)?.try_into().ok()?;
            return Some(file.endian().read_u64_bytes(bytes));
        }
    }
    None
}

// GNU/musl/LLVM CRT objects supply `_init`, `frame_dummy`, `__libc_csu_init`, and
// Rust's `std` supplies argv/runtime `.init_array` hooks. Verify every `DT_INIT` and
// `DT_INIT_ARRAY` slot using slot symbols, dynamic relocation targets (`R_*_RELATIVE`,
// symbolic relocs), and raw pointer words (covering `SHT_RELR`), while rejecting
// arbitrary user constructors and `DT_PREINIT_ARRAY`.
fn linux(file: &ElfFile64<'_>) -> io::Result<()> {
    let endian = file.endian();
    let (dynamic, _) = file
        .elf_section_table()
        .dynamic(endian, file.data())
        .map_err(io::Error::other)?
        .ok_or_else(refused)?;
    let (mut init, mut address, mut size) = (None, 0u64, 0u64);
    for entry in dynamic {
        let value = entry.d_val(endian);
        match entry.tag32(endian) {
            Some(elf::DT_INIT) if value != 0 => init = Some(value),
            Some(elf::DT_INIT_ARRAY) => address = value,
            Some(elf::DT_INIT_ARRAYSZ) => size = value,
            Some(elf::DT_PREINIT_ARRAY | elf::DT_PREINIT_ARRAYSZ) if value != 0 => {
                return Err(refused());
            }
            _ => (),
        }
    }
    if !size.is_multiple_of(8) || size / 8 > MAX_INIT_ARRAY_ENTRIES {
        return Err(refused());
    }
    if init.is_none() && size == 0 {
        return Ok(());
    }

    let mut symbols_by_addr: HashMap<u64, Vec<&str>> = HashMap::new();
    for symbol in file.symbols().chain(file.dynamic_symbols()) {
        if symbol.is_undefined() {
            continue;
        }
        let Ok(name) = symbol.name() else { continue };
        // Never allow linker-synthesized section boundary symbols to authorize slot 0.
        if name.is_empty()
            || matches!(
                name,
                "__init_array_start"
                    | "__init_array_end"
                    | "__preinit_array_start"
                    | "__preinit_array_end"
                    | "_edata"
                    | "__bss_start"
                    | "_end"
            )
        {
            continue;
        }
        symbols_by_addr
            .entry(symbol.address())
            .or_default()
            .push(name);
    }

    if let Some(init_addr) = init {
        let named_ok = symbols_by_addr
            .get(&init_addr)
            .is_some_and(|names| names.iter().any(|n| is_benign_elf_init_symbol(n)));
        let stripped_dot_init = !symbols_by_addr.contains_key(&init_addr)
            && file
                .sections()
                .any(|sec| sec.name() == Ok(".init") && sec.size() != 0 && sec.address() == init_addr);
        if !named_ok && !stripped_dot_init {
            return Err(refused());
        }
    }

    let mut dyn_relocs: HashMap<u64, (RelocationTarget, i64, bool)> = HashMap::new();
    if let Some(relocs) = file.dynamic_relocations() {
        for (offset, reloc) in relocs {
            dyn_relocs.insert(
                offset,
                (reloc.target(), reloc.addend(), reloc.has_implicit_addend()),
            );
        }
    }
    let dyn_symtab = file.dynamic_symbol_table();

    for i in 0..(size / 8) {
        let slot = address.checked_add(i * 8).ok_or_else(refused)?;
        let mut benign = symbols_by_addr
            .get(&slot)
            .is_some_and(|names| names.iter().any(|n| is_benign_elf_init_array_symbol(n)));
        if !benign && let Some(&(target, addend, implicit)) = dyn_relocs.get(&slot) {
            benign = match target {
                RelocationTarget::Absolute => {
                    let dest = if implicit {
                        read_u64_at_vaddr(file, slot).unwrap_or(0)
                    } else {
                        addend as u64
                    };
                    dest != 0
                        && symbols_by_addr.get(&dest).is_some_and(|names| {
                            names.iter().any(|n| is_benign_elf_init_array_symbol(n))
                        })
                }
                RelocationTarget::Symbol(sym_idx) => dyn_symtab
                    .as_ref()
                    .and_then(|tbl| tbl.symbol_by_index(sym_idx).ok())
                    .is_some_and(|sym| {
                        sym.name().is_ok_and(is_benign_elf_init_array_symbol)
                            || (!sym.is_undefined()
                                && sym.address() != 0
                                && symbols_by_addr.get(&sym.address()).is_some_and(|names| {
                                    names.iter().any(|n| is_benign_elf_init_array_symbol(n))
                                }))
                    }),
                RelocationTarget::Section(sec_idx) => file
                    .section_by_index(sec_idx)
                    .ok()
                    .map(|sec| sec.address().wrapping_add(addend as u64))
                    .is_some_and(|dest| {
                        dest != 0
                            && symbols_by_addr.get(&dest).is_some_and(|names| {
                                names.iter().any(|n| is_benign_elf_init_array_symbol(n))
                            })
                    }),
                _ => false,
            };
        }
        if !benign
            && let Some(raw_target) = read_u64_at_vaddr(file, slot)
            && raw_target != 0
        {
            benign = symbols_by_addr
                .get(&raw_target)
                .is_some_and(|names| names.iter().any(|n| is_benign_elf_init_array_symbol(n)));
        }
        if !benign {
            return Err(refused());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ElfSpec<'a> {
        init: Option<u64>,
        preinit: Option<u64>,
        init_array_words: &'a [u64],
        rela_relative: &'a [(u64, u64)],
        symbols: &'a [(&'a str, u64, u16)],
    }

    fn build_synthetic_elf64(spec: &ElfSpec<'_>) -> Vec<u8> {
        // Section indices:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: .symtab (sh_link = 2)
        // 4: .dynsym (sh_link = 2)
        // 5: .init (vaddr 0x1000)
        // 6: .text (vaddr 0x2000)
        // 7: .init_array (vaddr 0x3000)
        // 8: .rela.dyn (sh_link = 4)
        // 9: .dynamic (vaddr 0x4000, sh_link = 2)
        let mut shstrtab = vec![0u8];
        let add_str = |tbl: &mut Vec<u8>, s: &str| -> u32 {
            let off = tbl.len() as u32;
            tbl.extend_from_slice(s.as_bytes());
            tbl.push(0);
            off
        };
        let sh_shstrtab = add_str(&mut shstrtab, ".shstrtab");
        let sh_strtab = add_str(&mut shstrtab, ".strtab");
        let sh_symtab = add_str(&mut shstrtab, ".symtab");
        let sh_dynsym = add_str(&mut shstrtab, ".dynsym");
        let sh_init = add_str(&mut shstrtab, ".init");
        let sh_text = add_str(&mut shstrtab, ".text");
        let sh_init_array = add_str(&mut shstrtab, ".init_array");
        let sh_rela_dyn = add_str(&mut shstrtab, ".rela.dyn");
        let sh_dynamic = add_str(&mut shstrtab, ".dynamic");

        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24]; // null symbol
        for &(name, addr, shndx) in spec.symbols {
            let name_off = add_str(&mut strtab, name);
            symtab.extend_from_slice(&name_off.to_le_bytes());
            symtab.push((1u8 << 4) | 2u8); // STB_GLOBAL | STT_FUNC
            symtab.push(0);
            symtab.extend_from_slice(&shndx.to_le_bytes());
            symtab.extend_from_slice(&addr.to_le_bytes());
            symtab.extend_from_slice(&8u64.to_le_bytes());
        }
        let dynsym = vec![0u8; 24]; // null dynsym entry

        let init_bytes = vec![0xC3u8; 16]; // ret
        let text_bytes = vec![0xC3u8; 64];
        let mut init_array_bytes = Vec::new();
        for &word in spec.init_array_words {
            init_array_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let mut rela_bytes = Vec::new();
        for &(offset, addend) in spec.rela_relative {
            rela_bytes.extend_from_slice(&offset.to_le_bytes());
            // R_X86_64_RELATIVE = 8, r_sym = 0
            rela_bytes.extend_from_slice(&u64::from(elf::R_X86_64_RELATIVE).to_le_bytes());
            rela_bytes.extend_from_slice(&(addend as i64).to_le_bytes());
        }

        let mut dynamic_bytes = Vec::new();
        let mut push_dyn = |tag: u32, val: u64| {
            dynamic_bytes.extend_from_slice(&u64::from(tag).to_le_bytes());
            dynamic_bytes.extend_from_slice(&val.to_le_bytes());
        };
        if let Some(init_addr) = spec.init {
            push_dyn(elf::DT_INIT, init_addr);
        }
        if let Some(preinit_addr) = spec.preinit {
            push_dyn(elf::DT_PREINIT_ARRAY, preinit_addr);
            push_dyn(elf::DT_PREINIT_ARRAYSZ, 8);
        }
        if !spec.init_array_words.is_empty() {
            push_dyn(elf::DT_INIT_ARRAY, 0x3000);
            push_dyn(
                elf::DT_INIT_ARRAYSZ,
                (spec.init_array_words.len() * 8) as u64,
            );
        }
        push_dyn(elf::DT_NULL, 0);

        // Layout file: 64-byte Elf64_Ehdr, then section payloads (8-byte aligned), then 10 Shdrs.
        let mut buf = vec![0u8; 64];
        let mut append_sec = |data: &[u8]| -> (u64, u64) {
            while !buf.len().is_multiple_of(8) {
                buf.push(0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(data);
            (off, data.len() as u64)
        };
        let (off_shstrtab, sz_shstrtab) = append_sec(&shstrtab);
        let (off_strtab, sz_strtab) = append_sec(&strtab);
        let (off_symtab, sz_symtab) = append_sec(&symtab);
        let (off_dynsym, sz_dynsym) = append_sec(&dynsym);
        let (off_init, sz_init) = append_sec(&init_bytes);
        let (off_text, sz_text) = append_sec(&text_bytes);
        let (off_init_array, sz_init_array) = append_sec(&init_array_bytes);
        let (off_rela_dyn, sz_rela_dyn) = append_sec(&rela_bytes);
        let (off_dynamic, sz_dynamic) = append_sec(&dynamic_bytes);

        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        let shoff = buf.len() as u64;

        struct Shdr {
            name: u32,
            ty: u32,
            flags: u64,
            addr: u64,
            off: u64,
            sz: u64,
            link: u32,
            info: u32,
            entsize: u64,
        }
        let mut push_shdr = |s: Shdr| {
            buf.extend_from_slice(&s.name.to_le_bytes());
            buf.extend_from_slice(&s.ty.to_le_bytes());
            buf.extend_from_slice(&s.flags.to_le_bytes());
            buf.extend_from_slice(&s.addr.to_le_bytes());
            buf.extend_from_slice(&s.off.to_le_bytes());
            buf.extend_from_slice(&s.sz.to_le_bytes());
            buf.extend_from_slice(&s.link.to_le_bytes());
            buf.extend_from_slice(&s.info.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&s.entsize.to_le_bytes());
        };
        push_shdr(Shdr { name: 0, ty: elf::SHT_NULL, flags: 0, addr: 0, off: 0, sz: 0, link: 0, info: 0, entsize: 0 });
        push_shdr(Shdr { name: sh_shstrtab, ty: elf::SHT_STRTAB, flags: 0, addr: 0, off: off_shstrtab, sz: sz_shstrtab, link: 0, info: 0, entsize: 0 });
        push_shdr(Shdr { name: sh_strtab, ty: elf::SHT_STRTAB, flags: 0, addr: 0, off: off_strtab, sz: sz_strtab, link: 0, info: 0, entsize: 0 });
        push_shdr(Shdr { name: sh_symtab, ty: elf::SHT_SYMTAB, flags: 0, addr: 0, off: off_symtab, sz: sz_symtab, link: 2, info: 1, entsize: 24 });
        push_shdr(Shdr { name: sh_dynsym, ty: elf::SHT_DYNSYM, flags: u64::from(elf::SHF_ALLOC), addr: 0, off: off_dynsym, sz: sz_dynsym, link: 2, info: 1, entsize: 24 });
        push_shdr(Shdr { name: sh_init, ty: elf::SHT_PROGBITS, flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR), addr: 0x1000, off: off_init, sz: sz_init, link: 0, info: 0, entsize: 0 });
        push_shdr(Shdr { name: sh_text, ty: elf::SHT_PROGBITS, flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR), addr: 0x2000, off: off_text, sz: sz_text, link: 0, info: 0, entsize: 0 });
        push_shdr(Shdr { name: sh_init_array, ty: elf::SHT_INIT_ARRAY, flags: u64::from(elf::SHF_WRITE | elf::SHF_ALLOC), addr: 0x3000, off: off_init_array, sz: sz_init_array, link: 0, info: 0, entsize: 8 });
        push_shdr(Shdr { name: sh_rela_dyn, ty: elf::SHT_RELA, flags: u64::from(elf::SHF_ALLOC), addr: 0, off: off_rela_dyn, sz: sz_rela_dyn, link: 4, info: 0, entsize: 24 });
        push_shdr(Shdr { name: sh_dynamic, ty: elf::SHT_DYNAMIC, flags: u64::from(elf::SHF_WRITE | elf::SHF_ALLOC), addr: 0x4000, off: off_dynamic, sz: sz_dynamic, link: 2, info: 0, entsize: 16 });

        // Fill Elf64_Ehdr.
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = elf::ELFCLASS64;
        buf[5] = elf::ELFDATA2LSB;
        buf[6] = elf::EV_CURRENT;
        buf[16..18].copy_from_slice(&elf::ET_DYN.to_le_bytes());
        buf[18..20].copy_from_slice(&elf::EM_X86_64.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        buf[40..48].copy_from_slice(&shoff.to_le_bytes());
        buf[52..54].copy_from_slice(&64u16.to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&10u16.to_le_bytes());
        buf[62..64].copy_from_slice(&1u16.to_le_bytes());
        buf
    }

    #[test]
    fn elf_init_array_allowlist_accepts_benign_hooks_and_rejects_user_ctors() {
        for benign in [
            "__frame_dummy_init_array_entry",
            "frame_dummy",
            "__libc_csu_init",
            "__do_global_ctors_aux",
            "register_tm_clones",
            "__cpu_indicator_init",
            "_ZN3std3sys4args4unix3imp15ARGV_INIT_ARRAY17h0123456789abcdefE",
            "_ZN3std3sys3pal4unix4args3imp15ARGV_INIT_ARRAY17h0123456789abcdefE",
            "_RNvNtNtNtNtC3std3sys4args4unix3imp15ARGV_INIT_ARRAY",
            "_ZN3std3sys4args4unix3imp12init_wrapper17h1234E",
            "__rust_init",
            "__rustc_init",
        ] {
            assert!(is_benign_elf_init_array_symbol(benign), "must allow {benign}");
        }
        for rejected in [
            "my_user_constructor",
            "__init_array_start",
            "__init_array_end",
            "_ZN8my_crate10INIT_ARRAY17h1234E",
            "_ZN4ctor4init17h1234E",
            "evil_init_wrapper",
        ] {
            assert!(!is_benign_elf_init_array_symbol(rejected), "must reject {rejected}");
        }
    }

    #[test]
    fn elf64_verifier_accepts_empty_and_multi_entry_benign_init_arrays() {
        // 1. Empty init_array + no DT_INIT + empty symtab must pass cleanly.
        let empty = build_synthetic_elf64(&ElfSpec {
            init: None,
            preinit: None,
            init_array_words: &[],
            rela_relative: &[],
            symbols: &[],
        });
        let parsed = ElfFile64::<object::Endianness>::parse(empty.as_slice()).unwrap();
        assert!(linux(&parsed).is_ok());

        // 2. Three benign init_array entries (24 bytes > old 16-byte cap):
        //    - slot 0 resolved via R_X86_64_RELATIVE -> `frame_dummy`
        //    - slot 1 resolved via slot symbol -> modern std::sys::pal::unix::args ARGV_INIT_ARRAY
        //    - slot 2 resolved via direct pointer word -> `__libc_csu_init`
        let benign = build_synthetic_elf64(&ElfSpec {
            init: Some(0x1000),
            preinit: None,
            init_array_words: &[0, 0, 0x2010],
            rela_relative: &[(0x3000, 0x2000)],
            symbols: &[
                ("_init", 0x1000, 5),
                ("frame_dummy", 0x2000, 6),
                ("__libc_csu_init", 0x2010, 6),
                (
                    "_ZN3std3sys3pal4unix4args3imp15ARGV_INIT_ARRAY17h0123456789abcdefE",
                    0x3008,
                    7,
                ),
            ],
        });
        let parsed = ElfFile64::<object::Endianness>::parse(benign.as_slice()).unwrap();
        assert!(linux(&parsed).is_ok());
    }

    #[test]
    fn elf64_verifier_rejects_user_constructors_spoofed_start_and_preinit() {
        // 1. User constructor alongside benign entry must be rejected.
        let user_ctor = build_synthetic_elf64(&ElfSpec {
            init: Some(0x1000),
            preinit: None,
            init_array_words: &[0, 0],
            rela_relative: &[(0x3000, 0x2000), (0x3008, 0x2020)],
            symbols: &[
                ("_init", 0x1000, 5),
                ("frame_dummy", 0x2000, 6),
                ("my_user_constructor", 0x2020, 6),
            ],
        });
        let parsed = ElfFile64::<object::Endianness>::parse(user_ctor.as_slice()).unwrap();
        assert!(linux(&parsed).is_err());

        // 2. Linker boundary symbol `__init_array_start` at slot 0 must NOT bypass check.
        let spoofed = build_synthetic_elf64(&ElfSpec {
            init: None,
            preinit: None,
            init_array_words: &[0x2020],
            rela_relative: &[],
            symbols: &[
                ("__init_array_start", 0x3000, 7),
                ("evil_ctor", 0x2020, 6),
            ],
        });
        let parsed = ElfFile64::<object::Endianness>::parse(spoofed.as_slice()).unwrap();
        assert!(linux(&parsed).is_err());

        // 3. DT_PREINIT_ARRAY must remain rejected.
        let preinit = build_synthetic_elf64(&ElfSpec {
            init: None,
            preinit: Some(0x3000),
            init_array_words: &[],
            rela_relative: &[],
            symbols: &[],
        });
        let parsed = ElfFile64::<object::Endianness>::parse(preinit.as_slice()).unwrap();
        assert!(linux(&parsed).is_err());
    }
}
