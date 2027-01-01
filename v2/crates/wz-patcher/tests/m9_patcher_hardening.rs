//! Milestone 9C (`wz-patcher` ELF64, PE64 & JIT Bundle Hardening) integration tests.

use std::fs;
use std::path::PathBuf;

use object::write::{
    Comdat, Object, Relocation as WriteReloc, SectionId, StandardSection, Symbol, SymbolId,
    SymbolSection,
};
use object::{
    Architecture, BinaryFormat, ComdatKind, Endianness, RelocationFlags, SectionFlags,
    SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf, pe,
};
use wz_patcher::jit_patch_bundle::{
    JitData, JitDataRelocation, JitFunction, JitFunctionRelocation, JitRelocationKind,
    JitRelocationTarget, ParsedRelocationTarget, WJ1_MAGIC, WJ2_MAGIC, build_jit_patch_bundle,
    parse_jit_patch_bundle,
};
use wz_patcher::x86_64_elf::{
    ElfPatchOptions, patch_elf_x86_64_with_options, patch_elf_x86_64_with_roots,
    prepare_patchable_elf_base_with_sizes, read_elf_eh_frame_delta,
};
use wz_patcher::x86_64_pe::{
    PePatchOptions, patch_pe_amd64_with_options, patch_pe_amd64_with_roots,
    prepare_patchable_pe_base,
};
use wz_patcher::{BaseBinarySymbols, PatchError, PatchOutcome};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wz-m9c-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn w16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn w32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn w64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn r32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn r64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

#[allow(clippy::too_many_arguments)]
fn add_def(
    obj: &mut Object<'_>,
    name: &[u8],
    sec: SectionId,
    value: u64,
    size: u64,
    kind: SymbolKind,
    scope: SymbolScope,
    weak: bool,
) -> SymbolId {
    obj.add_symbol(Symbol {
        name: name.to_vec(),
        value,
        size,
        kind,
        scope,
        weak,
        section: SymbolSection::Section(sec),
        flags: SymbolFlags::None,
    })
}

fn add_undef(obj: &mut Object<'_>, name: &[u8], kind: SymbolKind) -> SymbolId {
    obj.add_symbol(Symbol {
        name: name.to_vec(),
        value: 0,
        size: 0,
        kind,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    })
}

fn add_rel(
    obj: &mut Object<'_>,
    sec: SectionId,
    offset: u64,
    symbol: SymbolId,
    addend: i64,
    flags: RelocationFlags,
) {
    obj.add_relocation(
        sec,
        WriteReloc {
            offset,
            symbol,
            addend,
            flags,
        },
    )
    .unwrap();
}

// ---------------------------------------------------------------------------
// Synthetic ELF64 Builder
// ---------------------------------------------------------------------------

fn enc_phdr(ty: u32, fl: u32, off: u64, va: u64, fsz: u64, msz: u64, align: u64) -> [u8; 56] {
    let mut b = [0u8; 56];
    w32(&mut b, 0, ty);
    w32(&mut b, 4, fl);
    w64(&mut b, 8, off);
    w64(&mut b, 16, va);
    w64(&mut b, 24, va);
    w64(&mut b, 32, fsz);
    w64(&mut b, 40, msz);
    w64(&mut b, 48, align);
    b
}

#[allow(clippy::too_many_arguments)]
fn enc_shdr(
    noff: u32,
    ty: u32,
    fl: u64,
    va: u64,
    off: u64,
    sz: u64,
    link: u32,
    info: u32,
    align: u64,
    ent: u64,
) -> [u8; 64] {
    let mut b = [0u8; 64];
    w32(&mut b, 0, noff);
    w32(&mut b, 4, ty);
    w64(&mut b, 8, fl);
    w64(&mut b, 16, va);
    w64(&mut b, 24, off);
    w64(&mut b, 32, sz);
    w32(&mut b, 40, link);
    w32(&mut b, 44, info);
    w64(&mut b, 48, align);
    w64(&mut b, 56, ent);
    b
}

fn enc_sym(noff: u32, bind: u8, ty: u8, shndx: u16, val: u64, sz: u64) -> [u8; 24] {
    let mut b = [0u8; 24];
    w32(&mut b, 0, noff);
    b[4] = (bind << 4) | (ty & 0x0F);
    w16(&mut b, 6, shndx);
    w64(&mut b, 8, val);
    w64(&mut b, 16, sz);
    b
}

fn enc_rela(off: u64, sym: u32, ty: u32, addend: i64) -> [u8; 24] {
    let mut b = [0u8; 24];
    w64(&mut b, 0, off);
    w64(&mut b, 8, ((sym as u64) << 32) | (ty as u64));
    w64(&mut b, 16, addend as u64);
    b
}

/// Build DWARF `.eh_frame` (1 CIE `DW_EH_PE_pcrel | sdata4` + N FDEs).
fn build_eh_frame_multi(fdes: &[(i32, u32, &[u8])]) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut cie = vec![0, 0, 0, 0, 1, b'z', b'R', 0, 1, 0x78, 16, 1, 0x1B, 0x0C, 0x07, 0x08, 0x90, 0x01];
    while !(cie.len() + 4).is_multiple_of(8) {
        cie.push(0);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(cie.len() as u32).to_le_bytes());
    out.extend_from_slice(&cie);

    let mut locs = Vec::with_capacity(fdes.len());
    for &(pc_rel, range, cfa) in fdes {
        let start = out.len();
        let mut body = Vec::new();
        body.extend_from_slice(&((start + 4) as u32).to_le_bytes());
        let pc_off = start + 4 + body.len();
        body.extend_from_slice(&pc_rel.to_le_bytes());
        body.extend_from_slice(&range.to_le_bytes());
        body.push(0); // aug len
        body.extend_from_slice(cfa);
        while !(body.len() + 4).is_multiple_of(8) {
            body.push(0);
        }
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        locs.push((start, pc_off));
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    (out, locs)
}

type ElfTlsSpec<'a> = (u64, u64, u64, &'a [(&'a str, u64)]);

struct TestElfCfg<'a> {
    is_pie: bool,
    pt_phdr: bool,
    pt_interp: bool,
    phdr_slack: usize,
    text: &'a [u8],
    text_syms: &'a [(&'a str, u64, u64, u8)],
    eh_fdes: &'a [(u64, u32, &'a [u8])],
    tls: Option<ElfTlsSpec<'a>>,
    plt: Option<(u64, &'a [&'a str])>,
    got_globals: &'a [&'a str],
    use_xindex: bool,
}

impl Default for TestElfCfg<'_> {
    fn default() -> Self {
        Self {
            is_pie: false,
            pt_phdr: true,
            pt_interp: false,
            phdr_slack: 256,
            text: &[0x90; 0x100],
            text_syms: &[],
            eh_fdes: &[],
            tls: None,
            plt: None,
            got_globals: &[],
            use_xindex: false,
        }
    }
}

fn build_test_elf64(cfg: &TestElfCfg<'_>) -> Vec<u8> {
    let base: u64 = if cfg.is_pie { 0 } else { 0x40_0000 };
    let (text_va, eh_va, hdr_va, plt_va) = (base + 0x1000, base + 0x1400, base + 0x1800, base + 0x1A00);
    let (got_va, rplt_va, rdyn_va, dyn_va) = (base + 0x2000, base + 0x2400, base + 0x2600, base + 0x2800);
    let mut buf = vec![0u8; 0x6000];
    buf[0x1000..0x1000 + cfg.text.len()].copy_from_slice(cfg.text);

    // Optional `.eh_frame` + `.eh_frame_hdr`
    let (mut eh_len, mut hdr_len) = (0usize, 0usize);
    if !cfg.eh_fdes.is_empty() {
        let ph: Vec<(i32, u32, &[u8])> = cfg.eh_fdes.iter().map(|&(_, r, ops)| (0, r, ops)).collect();
        let (mut eh, locs) = build_eh_frame_multi(&ph);
        let mut entries = Vec::new();
        for (i, &(fstart, pcoff)) in locs.iter().enumerate() {
            let fn_va = text_va + cfg.eh_fdes[i].0;
            let rel = (fn_va as i64 - (eh_va + pcoff as u64) as i64) as i32;
            eh[pcoff..pcoff + 4].copy_from_slice(&rel.to_le_bytes());
            entries.push((fn_va, eh_va + fstart as u64));
        }
        entries.sort_unstable_by_key(|&(l, _)| l);
        eh_len = eh.len();
        buf[0x1400..0x1400 + eh_len].copy_from_slice(&eh);
        let mut hdr = vec![1, 0x1B, 0x03, 0x3B];
        hdr.extend_from_slice(&((eh_va as i64 - (hdr_va + 4) as i64) as i32).to_le_bytes());
        hdr.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (l, f) in entries {
            hdr.extend_from_slice(&((l as i64 - hdr_va as i64) as i32).to_le_bytes());
            hdr.extend_from_slice(&((f as i64 - hdr_va as i64) as i32).to_le_bytes());
        }
        hdr_len = hdr.len();
        buf[0x1800..0x1800 + hdr_len].copy_from_slice(&hdr);
    }

    // Optional `.plt`, `.got`, `.rela.plt`, `.rela.dyn`, `.dynamic`
    let (mut dynstr, mut dynsym) = (vec![0u8], vec![0u8; 24]);
    let (mut rplt, mut rdyn, mut plt_bytes) = (Vec::new(), Vec::new(), Vec::new());
    let (mut plt_ent, mut got_cur) = (16u64, 0u64);
    if let Some((ent, imports)) = cfg.plt {
        plt_ent = ent;
        plt_bytes.resize((1 + imports.len()) * ent as usize, 0x90);
        for (i, &imp) in imports.iter().enumerate() {
            let noff = dynstr.len() as u32;
            dynstr.extend_from_slice(imp.as_bytes());
            dynstr.push(0);
            let sidx = (dynsym.len() / 24) as u32;
            dynsym.extend_from_slice(&enc_sym(noff, elf::STB_GLOBAL, elf::STT_FUNC, 0, 0, 0));
            let gva = got_va + got_cur;
            got_cur += 8;
            rplt.extend_from_slice(&enc_rela(gva, sidx, elf::R_X86_64_JUMP_SLOT, 0));
            let eoff = (i + 1) * ent as usize;
            let disp = (gva as i64 - (plt_va + eoff as u64 + 6) as i64) as i32;
            plt_bytes[eoff] = 0xFF;
            plt_bytes[eoff + 1] = 0x25;
            plt_bytes[eoff + 2..eoff + 6].copy_from_slice(&disp.to_le_bytes());
        }
        buf[0x1A00..0x1A00 + plt_bytes.len()].copy_from_slice(&plt_bytes);
        buf[0x2400..0x2400 + rplt.len()].copy_from_slice(&rplt);
    }
    for &g in cfg.got_globals {
        let noff = dynstr.len() as u32;
        dynstr.extend_from_slice(g.as_bytes());
        dynstr.push(0);
        let sidx = (dynsym.len() / 24) as u32;
        dynsym.extend_from_slice(&enc_sym(noff, elf::STB_GLOBAL, elf::STT_OBJECT, 0, 0, 8));
        rdyn.extend_from_slice(&enc_rela(got_va + got_cur, sidx, elf::R_X86_64_GLOB_DAT, 0));
        got_cur += 8;
    }
    if cfg.is_pie {
        rdyn.extend_from_slice(&enc_rela(got_va + 0x100, 0, 8, text_va as i64));
    }
    buf[0x2600..0x2600 + rdyn.len()].copy_from_slice(&rdyn);

    let mut dyn_bytes = Vec::new();
    if cfg.is_pie || !rdyn.is_empty() {
        for (tag, val) in [
            (7u64, rdyn_va),
            (8, rdyn.len() as u64),
            (9, 24),
            (if cfg.is_pie { 0x6fff_fff9 } else { 0 }, u64::from(cfg.is_pie)),
            (0, 0),
        ] {
            dyn_bytes.extend_from_slice(&tag.to_le_bytes());
            dyn_bytes.extend_from_slice(&val.to_le_bytes());
            if tag == 0 {
                break;
            }
        }
        buf[0x2800..0x2800 + dyn_bytes.len()].copy_from_slice(&dyn_bytes);
    }

    // `.symtab`, `.strtab`, optional `.symtab_shndx`
    let (mut strtab, mut symtab, mut shndx_tbl) = (vec![0u8], vec![0u8; 24], vec![0u32]);
    for &(name, off, sz, bind) in cfg.text_syms {
        let noff = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let sh = if cfg.use_xindex { elf::SHN_XINDEX } else { 1 };
        symtab.extend_from_slice(&enc_sym(noff, bind, elf::STT_FUNC, sh, text_va + off, sz));
        shndx_tbl.push(1);
    }
    if let Some((_, _, _, tsy)) = cfg.tls {
        for &(name, toff) in tsy {
            let noff = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            let sh = if cfg.use_xindex { elf::SHN_XINDEX } else { 11 };
            symtab.extend_from_slice(&enc_sym(noff, elf::STB_GLOBAL, elf::STT_TLS, sh, toff, 8));
            shndx_tbl.push(11);
        }
    }

    let mut cur = 0x3000usize;
    let append = |buf: &mut Vec<u8>, cur: &mut usize, d: &[u8]| -> usize {
        *cur = (*cur + 7) & !7;
        let o = *cur;
        if buf.len() < o + d.len() {
            buf.resize(o + d.len(), 0);
        }
        buf[o..o + d.len()].copy_from_slice(d);
        *cur += d.len();
        o
    };
    let dynsym_off = append(&mut buf, &mut cur, &dynsym);
    let dynstr_off = append(&mut buf, &mut cur, &dynstr);
    let symtab_off = append(&mut buf, &mut cur, &symtab);
    let strtab_off = append(&mut buf, &mut cur, &strtab);
    let shndx_raw: Vec<u8> = shndx_tbl.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shndx_off = if cfg.use_xindex {
        append(&mut buf, &mut cur, &shndx_raw)
    } else {
        0
    };

    // Build Program Headers (compute exact `ph_bytes` before encoding Load 0!).
    let mut phdrs = Vec::new();
    if cfg.pt_phdr {
        phdrs.push((elf::PT_PHDR, elf::PF_R, 64, base + 64, 0, 0, 8));
    }
    if cfg.pt_interp {
        phdrs.push((3, elf::PF_R, 0x200, base + 0x200, 16, 16, 1));
    }
    let load0_idx = phdrs.len();
    phdrs.push((elf::PT_LOAD, elf::PF_R, 0, base, 0x1000, 0x1000, 0x1000));
    phdrs.push((elf::PT_LOAD, elf::PF_R | elf::PF_X, 0x1000, text_va, 0x1000, 0x1000, 0x1000));
    phdrs.push((elf::PT_LOAD, elf::PF_R | elf::PF_W, 0x2000, got_va, 0x1000, 0x1000, 0x1000));
    if hdr_len > 0 {
        phdrs.push((elf::PT_GNU_EH_FRAME, elf::PF_R, 0x1800, hdr_va, hdr_len as u64, hdr_len as u64, 4));
    }
    if !dyn_bytes.is_empty() {
        phdrs.push((2, elf::PF_R | elf::PF_W, 0x2800, dyn_va, dyn_bytes.len() as u64, dyn_bytes.len() as u64, 8));
    }
    if let Some((tva, tmsz, tal, _)) = cfg.tls {
        phdrs.push((7, elf::PF_R, 0x2B00, tva, tmsz.min(16), tmsz, tal));
    }
    let ph_bytes = (phdrs.len() * 56) as u64;
    if cfg.pt_phdr {
        phdrs[0].4 = ph_bytes;
        phdrs[0].5 = ph_bytes;
    }
    if cfg.phdr_slack == 0 {
        phdrs[load0_idx].4 = 64 + ph_bytes;
        phdrs[load0_idx].5 = 64 + ph_bytes;
        buf[64 + ph_bytes as usize] = 0xAA;
    }
    for (i, &(ty, fl, off, va, fsz, msz, al)) in phdrs.iter().enumerate() {
        buf[64 + i * 56..64 + (i + 1) * 56].copy_from_slice(&enc_phdr(ty, fl, off, va, fsz, msz, al));
    }

    // Build Section Headers.
    let (ax, aw, a) = (
        (elf::SHF_ALLOC | elf::SHF_EXECINSTR) as u64,
        (elf::SHF_ALLOC | elf::SHF_WRITE) as u64,
        elf::SHF_ALLOC as u64,
    );
    let mut sh_defs = vec![
        ("", elf::SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0),
        (".text", elf::SHT_PROGBITS, ax, text_va, 0x1000, cfg.text.len() as u64, 0, 0, 16, 0),
        (".eh_frame", elf::SHT_PROGBITS, a, if eh_len > 0 { eh_va } else { 0 }, 0x1400, eh_len as u64, 0, 0, 8, 0),
        (".eh_frame_hdr", elf::SHT_PROGBITS, a, if hdr_len > 0 { hdr_va } else { 0 }, 0x1800, hdr_len as u64, 0, 0, 4, 0),
        (".plt", elf::SHT_PROGBITS, ax, plt_va, 0x1A00, plt_bytes.len() as u64, 0, 0, 16, plt_ent),
        (".got", elf::SHT_PROGBITS, aw, got_va, 0x2000, 0x200, 0, 0, 8, 8),
        (".dynsym", elf::SHT_DYNSYM, 0, 0, dynsym_off as u64, dynsym.len() as u64, 7, 1, 8, 24),
        (".dynstr", elf::SHT_STRTAB, 0, 0, dynstr_off as u64, dynstr.len() as u64, 0, 0, 1, 0),
        (".rela.plt", elf::SHT_RELA, a, rplt_va, 0x2400, rplt.len() as u64, 6, 4, 8, 24),
        (".rela.dyn", elf::SHT_RELA, a, rdyn_va, 0x2600, rdyn.len() as u64, 6, 0, 8, 24),
        (".dynamic", elf::SHT_DYNAMIC, aw, dyn_va, 0x2800, dyn_bytes.len() as u64, 7, 0, 8, 16),
        (
            ".tdata",
            elf::SHT_PROGBITS,
            aw | (elf::SHF_TLS as u64),
            cfg.tls.map_or(0, |t| t.0),
            0x2B00,
            cfg.tls.map_or(0, |t| t.1),
            0,
            0,
            cfg.tls.map_or(1, |t| t.2),
            0,
        ),
        (".symtab", elf::SHT_SYMTAB, 0, 0, symtab_off as u64, symtab.len() as u64, 13, 1, 8, 24),
        (".strtab", elf::SHT_STRTAB, 0, 0, strtab_off as u64, strtab.len() as u64, 0, 0, 1, 0),
    ];
    if cfg.use_xindex {
        sh_defs.push((".symtab_shndx", elf::SHT_SYMTAB_SHNDX, 0, 0, shndx_off as u64, shndx_raw.len() as u64, 12, 0, 4, 4));
    }
    let shstrndx = sh_defs.len();
    sh_defs.push((".shstrtab", elf::SHT_STRTAB, 0, 0, 0, 0, 0, 0, 1, 0));

    let mut shstrtab = vec![0u8];
    let mut noffs = Vec::with_capacity(sh_defs.len());
    for s in &sh_defs {
        if s.0.is_empty() {
            noffs.push(0u32);
        } else {
            noffs.push(shstrtab.len() as u32);
            shstrtab.extend_from_slice(s.0.as_bytes());
            shstrtab.push(0);
        }
    }
    let shstr_off = append(&mut buf, &mut cur, &shstrtab);
    sh_defs[shstrndx].4 = shstr_off as u64;
    sh_defs[shstrndx].5 = shstrtab.len() as u64;
    if cfg.use_xindex {
        sh_defs[0].5 = sh_defs.len() as u64;
        sh_defs[0].6 = shstrndx as u32;
    }

    let shoff = (cur + 7) & !7;
    if buf.len() < shoff + sh_defs.len() * 64 {
        buf.resize(shoff + sh_defs.len() * 64, 0);
    }
    for (i, s) in sh_defs.iter().enumerate() {
        buf[shoff + i * 64..shoff + (i + 1) * 64]
            .copy_from_slice(&enc_shdr(noffs[i], s.1, s.2, s.3, s.4, s.5, s.6, s.7, s.8, s.9));
    }

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    w16(&mut buf, 16, if cfg.is_pie { elf::ET_DYN } else { elf::ET_EXEC });
    w16(&mut buf, 18, elf::EM_X86_64);
    w32(&mut buf, 20, 1);
    w64(&mut buf, 24, text_va);
    w64(&mut buf, 32, 64);
    w64(&mut buf, 40, shoff as u64);
    w16(&mut buf, 52, 64);
    w16(&mut buf, 54, 56);
    w16(&mut buf, 56, phdrs.len() as u16);
    w16(&mut buf, 58, 64);
    w16(&mut buf, 60, if cfg.use_xindex { 0 } else { sh_defs.len() as u16 });
    w16(&mut buf, 62, if cfg.use_xindex { elf::SHN_XINDEX } else { shstrndx as u16 });
    buf
}

fn find_elf_phdr(buf: &[u8], target: u32) -> Option<(u64, u64, u64)> {
    let phoff = r64(buf, 32) as usize;
    let phnum = u16::from_le_bytes(buf[56..58].try_into().unwrap()) as usize;
    (0..phnum).find_map(|i| {
        let o = phoff + i * 56;
        (r32(buf, o) == target).then(|| (r64(buf, o + 8), r64(buf, o + 16), r64(buf, o + 32)))
    })
}

fn find_elf_section(buf: &[u8], target: &str) -> Option<(u64, u64, u64)> {
    let shoff = r64(buf, 40) as usize;
    let shnum_r = u16::from_le_bytes(buf[60..62].try_into().unwrap()) as usize;
    let shnum = if shnum_r == 0 { r64(buf, shoff + 32) as usize } else { shnum_r };
    let shstr_r = u16::from_le_bytes(buf[62..64].try_into().unwrap());
    let shstr_i = if shstr_r == elf::SHN_XINDEX { r32(buf, shoff + 40) as usize } else { shstr_r as usize };
    let s_off = r64(buf, shoff + shstr_i * 64 + 24) as usize;
    let s_sz = r64(buf, shoff + shstr_i * 64 + 32) as usize;
    let shstr = &buf[s_off..s_off + s_sz];
    (0..shnum).find_map(|i| {
        let o = shoff + i * 64;
        let n = r32(buf, o) as usize;
        let end = shstr[n..].iter().position(|&b| b == 0).unwrap_or(0);
        (std::str::from_utf8(&shstr[n..n + end]).ok() == Some(target))
            .then(|| (r64(buf, o + 16), r64(buf, o + 24), r64(buf, o + 32)))
    })
}

// ---------------------------------------------------------------------------
// Synthetic PE32+ & COFF BigObj Builders
// ---------------------------------------------------------------------------

fn pe_sec(name: [u8; 8], vsz: u32, rva: u32, rsz: u32, rptr: u32, ch: u32) -> [u8; 40] {
    let mut h = [0u8; 40];
    h[0..8].copy_from_slice(&name);
    w32(&mut h, 8, vsz);
    w32(&mut h, 12, rva);
    w32(&mut h, 16, rsz);
    w32(&mut h, 20, rptr);
    w32(&mut h, 36, ch);
    h
}

struct TestPeCfg<'a> {
    is_dll: bool,
    dll_chars: u16,
    text: &'a [u8],
    rdata: &'a [u8],
    guard_cf_flags: Option<u32>,
    exports: &'a [(&'a str, u32)],
    forwarders: &'a [(&'a str, &'a str)],
}

impl Default for TestPeCfg<'_> {
    fn default() -> Self {
        Self {
            is_dll: false,
            dll_chars: 0x0040,
            text: &[0x90; 0x100],
            rdata: &[],
            guard_cf_flags: None,
            exports: &[],
            forwarders: &[],
        }
    }
}

fn build_test_pe64(cfg: &TestPeCfg<'_>) -> Vec<u8> {
    let mut buf = vec![0u8; 0xC00];
    buf[0..2].copy_from_slice(b"MZ");
    w32(&mut buf, 0x3C, 0x80);
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    let (fh, oh) = (0x84, 0x98);
    w16(&mut buf, fh, pe::IMAGE_FILE_MACHINE_AMD64);
    w16(&mut buf, fh + 2, 3);
    w16(&mut buf, fh + 16, 240);
    let mut fc = pe::IMAGE_FILE_EXECUTABLE_IMAGE | pe::IMAGE_FILE_LARGE_ADDRESS_AWARE;
    if cfg.is_dll {
        fc |= pe::IMAGE_FILE_DLL;
    }
    w16(&mut buf, fh + 18, fc);
    w16(&mut buf, oh, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    w64(&mut buf, oh + 24, 0x0000_0001_4000_0000);
    w32(&mut buf, oh + 32, 0x1000);
    w32(&mut buf, oh + 36, 0x200);
    w32(&mut buf, oh + 56, 0x4000);
    w32(&mut buf, oh + 60, 0x400);
    w16(&mut buf, oh + 70, cfg.dll_chars);
    w32(&mut buf, oh + 108, 16);

    let set_dir = |b: &mut [u8], idx: usize, rva: u32, sz: u32| {
        w32(b, oh + 112 + idx * 8, rva);
        w32(b, oh + 112 + idx * 8 + 4, sz);
    };
    set_dir(&mut buf, pe::IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x3000, 12);
    if let Some(gf) = cfg.guard_cf_flags {
        set_dir(&mut buf, pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, 0x2100, 0x100);
        w32(&mut buf, 0x700, 0x100);
        w32(&mut buf, 0x700 + 144, gf);
    }
    if !cfg.exports.is_empty() || !cfg.forwarders.is_empty() {
        let total = cfg.exports.len() + cfg.forwarders.len();
        set_dir(&mut buf, pe::IMAGE_DIRECTORY_ENTRY_EXPORT, 0x2200, 0x200);
        let (bf, br) = (0x800usize, 0x2200u32);
        let (frel, nrel, orel) = (40, 40 + total * 4, 40 + total * 8);
        let mut srel = orel + total * 2;
        w32(&mut buf, bf + 20, total as u32);
        w32(&mut buf, bf + 24, total as u32);
        w32(&mut buf, bf + 28, br + frel as u32);
        w32(&mut buf, bf + 32, br + nrel as u32);
        w32(&mut buf, bf + 36, br + orel as u32);
        for (i, &(name, rva)) in cfg.exports.iter().enumerate() {
            w32(&mut buf, bf + frel + i * 4, rva);
            w32(&mut buf, bf + nrel + i * 4, br + srel as u32);
            w16(&mut buf, bf + orel + i * 2, i as u16);
            buf[bf + srel..bf + srel + name.len()].copy_from_slice(name.as_bytes());
            srel += name.len() + 1;
        }
        for (j, &(name, fwd)) in cfg.forwarders.iter().enumerate() {
            let i = cfg.exports.len() + j;
            let fwd_rva = br + srel as u32;
            buf[bf + srel..bf + srel + fwd.len()].copy_from_slice(fwd.as_bytes());
            srel += fwd.len() + 1;
            w32(&mut buf, bf + frel + i * 4, fwd_rva);
            w32(&mut buf, bf + nrel + i * 4, br + srel as u32);
            w16(&mut buf, bf + orel + i * 2, i as u16);
            buf[bf + srel..bf + srel + name.len()].copy_from_slice(name.as_bytes());
            srel += name.len() + 1;
        }
    }

    let st = oh + 240;
    buf[st..st + 40].copy_from_slice(&pe_sec(*b".text\0\0\0", cfg.text.len().max(0x100) as u32, 0x1000, 0x200, 0x400, 0x6000_0020));
    buf[st + 40..st + 80].copy_from_slice(&pe_sec(*b".rdata\0\0", 0x400, 0x2000, 0x400, 0x600, 0x4000_0040));
    buf[st + 80..st + 120].copy_from_slice(&pe_sec(*b".reloc\0\0", 12, 0x3000, 0x200, 0xA00, 0x4200_0040));
    buf[0x400..0x400 + cfg.text.len()].copy_from_slice(cfg.text);
    buf[0x600..0x600 + cfg.rdata.len()].copy_from_slice(cfg.rdata);
    w32(&mut buf, 0xA00, 0x1000);
    w32(&mut buf, 0xA04, 12);
    buf
}

fn build_coff_bigobj(func_name: &str, code: &[u8], reloc: Option<(u32, &str)>) -> Vec<u8> {
    let mut strtab = vec![0u8; 4];
    let add_str = |tbl: &mut Vec<u8>, s: &str| -> [u8; 8] {
        let mut f = [0u8; 8];
        if s.len() <= 8 {
            f[..s.len()].copy_from_slice(s.as_bytes());
        } else {
            let off = tbl.len() as u32;
            tbl.extend_from_slice(s.as_bytes());
            tbl.push(0);
            w32(&mut f, 4, off);
        }
        f
    };
    let data_off = 96u32;
    let reloc_off = data_off + code.len() as u32;
    let nrel: u16 = u16::from(reloc.is_some());
    let sym_off = reloc_off + (nrel as u32) * 10;
    let nsym: u32 = 1 + u32::from(reloc.is_some());

    let mut out = vec![0u8; 56];
    w16(&mut out, 0, pe::IMAGE_FILE_MACHINE_UNKNOWN);
    w16(&mut out, 2, 0xFFFF);
    w16(&mut out, 4, 2);
    w16(&mut out, 6, pe::IMAGE_FILE_MACHINE_AMD64);
    out[12..28].copy_from_slice(&pe::ANON_OBJECT_HEADER_BIGOBJ_CLASS_ID.0);
    w32(&mut out, 44, 1);
    w32(&mut out, 48, sym_off);
    w32(&mut out, 52, nsym);

    let mut sh = [0u8; 40];
    sh[0..5].copy_from_slice(b".text");
    w32(&mut sh, 16, code.len() as u32);
    w32(&mut sh, 20, data_off);
    w32(&mut sh, 24, if nrel > 0 { reloc_off } else { 0 });
    w16(&mut sh, 32, nrel);
    w32(&mut sh, 36, pe::IMAGE_SCN_CNT_CODE | pe::IMAGE_SCN_MEM_EXECUTE | pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_ALIGN_16BYTES);
    out.extend_from_slice(&sh);
    out.extend_from_slice(code);
    if let Some((roff, _)) = reloc {
        let mut r = [0u8; 10];
        w32(&mut r, 0, roff);
        w32(&mut r, 4, 1);
        w16(&mut r, 8, pe::IMAGE_REL_AMD64_REL32);
        out.extend_from_slice(&r);
    }
    let mut s0 = [0u8; 20];
    s0[0..8].copy_from_slice(&add_str(&mut strtab, func_name));
    w32(&mut s0, 12, 1);
    w16(&mut s0, 16, 0x20);
    s0[18] = pe::IMAGE_SYM_CLASS_EXTERNAL;
    out.extend_from_slice(&s0);
    if let Some((_, ext)) = reloc {
        let mut s1 = [0u8; 20];
        s1[0..8].copy_from_slice(&add_str(&mut strtab, ext));
        s1[18] = pe::IMAGE_SYM_CLASS_EXTERNAL;
        out.extend_from_slice(&s1);
    }
    let slen = strtab.len() as u32;
    w32(&mut strtab, 0, slen);
    out.extend_from_slice(&strtab);
    out
}

// ===========================================================================
// PART 1: ELF64 Hardening Tests
// ===========================================================================

#[test]
fn elf64_eh_frame_hdr_rebuild_sorted_and_in_place_unwind_guard() {
    let dir = temp_dir("elf64-eh-hdr");
    let (src, prep, work) = (dir.join("app.prev"), dir.join("app.prev.prepared"), dir.join("app"));
    let (same_o, diff_o) = (dir.join("same.o"), dir.join("diff.o"));

    let mut text = vec![0x90u8; 0x80];
    text[0..6].copy_from_slice(&[0xB8, 1, 0, 0, 0, 0xC3]);
    text[0x40..0x46].copy_from_slice(&[0xB8, 2, 0, 0, 0, 0xC3]);
    let base_cfa: &[u8] = &[0x41, 0x0E, 0x10];
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text: &text,
            text_syms: &[("func_a", 0, 16, elf::STB_GLOBAL), ("func_b", 0x40, 16, elf::STB_GLOBAL)],
            eh_fdes: &[(0, 16, base_cfa), (0x40, 16, base_cfa)],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let build_delta = |code: &[u8], cfa: &[u8]| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let tsec = obj.section_id(StandardSection::Text);
        obj.append_section_data(tsec, code, 16);
        let sym = add_def(&mut obj, b"func_a", tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
        let (eh, locs) = build_eh_frame_multi(&[(0, 16, cfa)]);
        let eh_sec = obj.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(eh_sec, &eh, 8);
        add_rel(&mut obj, eh_sec, locs[0].1 as u64, sym, 0, RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 });
        obj.write().unwrap()
    };

    // 1. Identical unwind -> in-place allowed.
    let code = [0xB8, 7, 0, 0, 0, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90];
    fs::write(&same_o, build_delta(&code, base_cfa)).unwrap();
    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[same_o.as_path()], &["func_a"]).unwrap() {
        PatchOutcome::Patched(rep) => {
            assert_eq!((rep.functions_patched_in_place, rep.functions_trampolined), (1, 0));
        }
        PatchOutcome::Fallback(why) => panic!("identical unwind failed: {why}"),
    }

    // 2. Changed unwind CFA -> routed via trampoline + live `PT_GNU_EH_FRAME` rebuild.
    fs::write(&diff_o, build_delta(&code, &[0x41, 0x0E, 0x20])).unwrap();
    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[diff_o.as_path()], &["func_a"]).unwrap() {
        PatchOutcome::Patched(rep) => {
            assert_eq!((rep.functions_patched_in_place, rep.functions_trampolined), (0, 1));
        }
        PatchOutcome::Fallback(why) => panic!("changed unwind failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let (wz_va, _, wz_sz) = find_elf_section(&patched, ".wz.patch").unwrap();
    let (h_off, h_va, h_sz) = find_elf_phdr(&patched, elf::PT_GNU_EH_FRAME).unwrap();
    assert!((wz_va..wz_va + wz_sz).contains(&h_va));
    let hdr = &patched[h_off as usize..(h_off + h_sz) as usize];
    assert_eq!(&hdr[0..4], &[1, 0x1B, 0x03, 0x3B]);
    let count = r32(hdr, 8) as usize;
    assert_eq!(count, 3);
    let locs: Vec<u64> = (0..count)
        .map(|i| (h_va as i64 + i32::from_le_bytes(hdr[12 + i * 8..16 + i * 8].try_into().unwrap()) as i64) as u64)
        .collect();
    assert!(locs.windows(2).all(|w| w[0] < w[1]), "not sorted: {locs:#x?}");
    assert!(locs.contains(&0x40_1000) && locs.contains(&0x40_1040));
    assert_eq!(read_elf_eh_frame_delta(&patched).unwrap().unwrap().fde_count, 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_local_text_jump_table_and_local_label_resolution() {
    let dir = temp_dir("elf64-local-text");
    let (src, prep, work, delta_o) = (dir.join("a.prev"), dir.join("a.prev.prepared"), dir.join("a"), dir.join("d.o"));
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[("dispatch_fn", 0, 32, elf::STB_GLOBAL)],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    let rsec = obj.section_id(StandardSection::ReadOnlyData);
    let (tsec_sym, rsec_sym) = (obj.section_symbol(tsec), obj.section_symbol(rsec));
    let mut code = vec![0x90u8; 24];
    code[0..7].copy_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
    code[23] = 0xC3;
    obj.append_section_data(tsec, &code, 16);
    add_def(&mut obj, b"dispatch_fn", tsec, 0, 24, SymbolKind::Text, SymbolScope::Dynamic, false);
    let arm1 = add_def(&mut obj, b".Larm1", tsec, 12, 0, SymbolKind::Label, SymbolScope::Compilation, false);
    add_rel(&mut obj, tsec, 3, rsec_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 });
    obj.append_section_data(rsec, &[0u8; 16], 8);
    add_rel(&mut obj, rsec, 0, tsec_sym, 12, RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 });
    add_rel(&mut obj, rsec, 8, arm1, 0, RelocationFlags::Elf { r_type: elf::R_X86_64_64 });
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["dispatch_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("LocalText failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let d = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
    let fn_va = (0x40_1000i64 + 5 + d as i64) as u64;
    let (data_va, data_off, _) = find_elf_section(&patched, ".wz.data").unwrap();
    let jtbl = &patched[data_off as usize..data_off as usize + 16];
    let pc32 = i32::from_le_bytes(jtbl[0..4].try_into().unwrap());
    assert_eq!((data_va as i64 + pc32 as i64) as u64, fn_va + 12);
    assert_eq!(r64(jtbl, 8), fn_va + 12);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_stb_weak_and_multi_object_sht_group_comdat_dedup() {
    let dir = temp_dir("elf64-comdat-weak");
    let (src, prep, work) = (dir.join("a.prev"), dir.join("a.prev.prepared"), dir.join("a"));
    let (o1p, o2p) = (dir.join("cgu1.o"), dir.join("cgu2.o"));

    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[
                ("comdat_fn", 0x00, 16, elf::STB_GLOBAL),
                ("weak_fn", 0x20, 16, elf::STB_GLOBAL),
                ("caller_fn", 0x40, 16, elf::STB_GLOBAL),
            ],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let mk = |imm: u8| {
        let mut c = vec![0x90u8; 18];
        c[0..6].copy_from_slice(&[0xB8, imm, 0, 0, 0, 0xC3]);
        c
    };
    let mut o1 = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let s1c = o1.add_section(vec![], b".text.comdat_fn".to_vec(), SectionKind::Text);
    o1.append_section_data(s1c, &mk(11), 16);
    let sym1c = add_def(&mut o1, b"comdat_fn", s1c, 0, 18, SymbolKind::Text, SymbolScope::Dynamic, false);
    o1.add_comdat(Comdat { kind: ComdatKind::Any, symbol: sym1c, sections: vec![s1c] });
    let s1w = o1.add_section(vec![], b".text.weak_fn".to_vec(), SectionKind::Text);
    o1.append_section_data(s1w, &mk(22), 16);
    add_def(&mut o1, b"weak_fn", s1w, 0, 18, SymbolKind::Text, SymbolScope::Dynamic, true);
    fs::write(&o1p, o1.write().unwrap()).unwrap();

    let mut o2 = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let s2c = o2.add_section(vec![], b".text.comdat_fn".to_vec(), SectionKind::Text);
    o2.append_section_data(s2c, &mk(99), 16);
    let sym2c = add_def(&mut o2, b"comdat_fn", s2c, 0, 18, SymbolKind::Text, SymbolScope::Dynamic, false);
    o2.add_comdat(Comdat { kind: ComdatKind::Any, symbol: sym2c, sections: vec![s2c] });
    let s2w = o2.add_section(vec![], b".text.weak_fn".to_vec(), SectionKind::Text);
    o2.append_section_data(s2w, &mk(77), 16);
    add_def(&mut o2, b"weak_fn", s2w, 0, 18, SymbolKind::Text, SymbolScope::Dynamic, false);
    let s2call = o2.add_section(vec![], b".text.caller_fn".to_vec(), SectionKind::Text);
    let mut cc = vec![0x90u8; 18];
    cc[0] = 0xE8;
    cc[5] = 0xC3;
    o2.append_section_data(s2call, &cc, 16);
    add_def(&mut o2, b"caller_fn", s2call, 0, 18, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut o2, s2call, 1, sym2c, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PLT32 });
    fs::write(&o2p, o2.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[o1p.as_path(), o2p.as_path()], &["comdat_fn", "weak_fn", "caller_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 3),
        PatchOutcome::Fallback(why) => panic!("ELF COMDAT/weak failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let follow = |off_in_text: usize| -> usize {
        let d = i32::from_le_bytes(patched[0x1000 + off_in_text + 1..0x1000 + off_in_text + 5].try_into().unwrap());
        let va = ((0x40_1000 + off_in_text as u64) as i64 + 5 + d as i64) as u64;
        (wz_off + (va - wz_va)) as usize
    };
    assert_eq!(patched[follow(0x00) + 1], 11);
    assert_eq!(patched[follow(0x20) + 1], 77);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_tlsgd_gd_to_le_and_tlsld_ld_to_le_with_variant2_alignment() {
    let dir = temp_dir("elf64-tls");
    let (src, prep, work, delta_o) = (dir.join("a.prev"), dir.join("a.prev.prepared"), dir.join("a"), dir.join("d.o"));
    // Variant II: p_vaddr = 0x40_3004 (misalign=4), memsz=16, align=16 -> tcb = align_up(20,16)-4 = 28 -> tpoff(8) = -20.
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[("tls_fn", 0, 16, elf::STB_GLOBAL)],
            tls: Some((0x40_3004, 0x10, 0x10, &[("tls_var", 8)])),
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let mut code = Vec::new();
    code.extend_from_slice(&[0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0x66, 0xFF, 0x15, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0x8D, 0x80, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xBA, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3]);

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &code, 16);
    add_def(&mut obj, b"tls_fn", tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let tls_sym = add_undef(&mut obj, b"tls_var", SymbolKind::Tls);
    let get_addr = add_undef(&mut obj, b"__tls_get_addr", SymbolKind::Text);
    for (off, sym, add, rtype) in [
        (4, tls_sym, -4, elf::R_X86_64_TLSGD),
        (12, get_addr, -4, elf::R_X86_64_PLT32),
        (20, tls_sym, -4, elf::R_X86_64_TLSGD),
        (27, get_addr, -4, elf::R_X86_64_GOTPCREL),
        (34, tls_sym, -4, elf::R_X86_64_TLSLD),
        (39, get_addr, -4, elf::R_X86_64_PLT32),
        (46, tls_sym, 0, elf::R_X86_64_DTPOFF32),
        (52, tls_sym, 0, elf::R_X86_64_DTPOFF64),
    ] {
        add_rel(&mut obj, tsec, off, sym, add, RelocationFlags::Elf { r_type: rtype });
    }
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["tls_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("TLS relaxation failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let d = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
    let out = &patched[(wz_off + ((0x40_1000i64 + 5 + d as i64) as u64 - wz_va)) as usize..];
    assert_eq!(&out[0..12], &[0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, 0x48, 0x8D, 0x80]);
    assert_eq!(i32::from_le_bytes(out[12..16].try_into().unwrap()), -20);
    assert_eq!(&out[16..27], &[0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, 0x48, 0x05]);
    assert_eq!(i32::from_le_bytes(out[27..31].try_into().unwrap()), -20);
    assert_eq!(&out[31..43], &[0x66, 0x66, 0x66, 0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0]);
    assert_eq!(i32::from_le_bytes(out[46..50].try_into().unwrap()), -20);
    assert_eq!(i64::from_le_bytes(out[52..60].try_into().unwrap()), -20);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_duplicate_static_ambiguity_fails_closed() {
    let dir = temp_dir("elf64-dup-static");
    let (src, prep, work, delta_o) = (dir.join("a.prev"), dir.join("a.prev.prepared"), dir.join("a"), dir.join("d.o"));
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[
                ("dup_local", 0x00, 16, elf::STB_LOCAL),
                ("dup_local", 0x20, 16, elf::STB_LOCAL),
                ("unique_fn", 0x40, 16, elf::STB_GLOBAL),
            ],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let syms = BaseBinarySymbols::open(&prep).unwrap();
    assert_eq!(syms.address_of("dup_local"), None);
    assert_eq!(syms.address_of("unique_fn"), Some(0x40_1040));

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &[0xB8, 1, 0, 0, 0, 0xC3], 16);
    add_def(&mut obj, b"dup_local", tsec, 0, 6, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&delta_o, obj.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["dup_local"]).unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("ambiguous")));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_gotpcrelx_call_jmp_cmp_relaxation_and_existing_got_preference() {
    let dir = temp_dir("elf64-gotpcrelx");
    let (src, prep, work, delta_o) = (dir.join("a.prev"), dir.join("a.prev.prepared"), dir.join("a"), dir.join("d.o"));
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[("driver_fn", 0, 16, elf::STB_GLOBAL), ("callee_fn", 0x40, 16, elf::STB_GLOBAL)],
            got_globals: &["got_ext"],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let code = [
        0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip+got_ext] (keep GOT)
        0x48, 0x3B, 0x05, 0, 0, 0, 0, // cmp rax, [rip+callee_fn] -> 48 81 F8 <imm32>
        0xFF, 0x15, 0, 0, 0, 0, // call *callee_fn@GOTPCREL -> 67 E8 <rel32>
        0xFF, 0x25, 0, 0, 0, 0, // jmp  *callee_fn@GOTPCREL -> E9 <rel32> 90
    ];
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &code, 16);
    add_def(&mut obj, b"driver_fn", tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let got_sym = add_undef(&mut obj, b"got_ext", SymbolKind::Data);
    let cal_sym = add_undef(&mut obj, b"callee_fn", SymbolKind::Text);
    add_rel(&mut obj, tsec, 3, got_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_REX_GOTPCRELX });
    add_rel(&mut obj, tsec, 10, cal_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_REX_GOTPCRELX });
    add_rel(&mut obj, tsec, 16, cal_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_GOTPCRELX });
    add_rel(&mut obj, tsec, 22, cal_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_GOTPCRELX });
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["driver_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("GOTPCRELX failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let d = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
    let fn_va = (0x40_1000i64 + 5 + d as i64) as u64;
    let out = &patched[(wz_off + (fn_va - wz_va)) as usize..];
    assert_eq!(out[1], 0x8B);
    assert_eq!((fn_va + 7) as i64 + i32::from_le_bytes(out[3..7].try_into().unwrap()) as i64, 0x40_2000);
    assert_eq!(&out[7..10], &[0x48, 0x81, 0xF8]);
    assert_eq!(r32(out, 10), 0x40_1040);
    assert_eq!(&out[14..16], &[0x67, 0xE8]);
    assert_eq!((fn_va + 20) as i64 + i32::from_le_bytes(out[16..20].try_into().unwrap()) as i64, 0x40_1040);
    assert_eq!(out[20], 0xE9);
    assert_eq!((fn_va + 25) as i64 + i32::from_le_bytes(out[21..25].try_into().unwrap()) as i64, 0x40_1040);
    assert_eq!(out[25], 0x90);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_dynamic_plt_sh_entsize_stride_and_shn_xindex_symtab_shndx() {
    let dir = temp_dir("elf64-plt-xindex");
    let (src, prep, work, delta_o) = (dir.join("a.prev"), dir.join("a.prev.prepared"), dir.join("a"), dir.join("d.o"));
    let raw = build_test_elf64(&TestElfCfg {
        text_syms: &[("xindex_fn", 0, 16, elf::STB_GLOBAL)],
        plt: Some((32, &["ext_plt_fn"])),
        use_xindex: true,
        ..Default::default()
    });
    fs::write(&src, &raw).unwrap();
    let syms = BaseBinarySymbols::from_bytes(raw).unwrap();
    assert_eq!(syms.address_of("xindex_fn"), Some(0x40_1000));
    assert!(syms.contains_extern("ext_plt_fn"));
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let mut code = vec![0x90u8; 18];
    code[0] = 0xE8;
    code[5] = 0xC3;
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &code, 16);
    add_def(&mut obj, b"xindex_fn", tsec, 0, 18, SymbolKind::Text, SymbolScope::Dynamic, false);
    let ext = add_undef(&mut obj, b"ext_plt_fn", SymbolKind::Text);
    add_rel(&mut obj, tsec, 1, ext, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PLT32 });
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["xindex_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("SHN_XINDEX/PLT32 stride failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let d = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
    let fn_va = (0x40_1000i64 + 5 + d as i64) as u64;
    let out = &patched[(wz_off + (fn_va - wz_va)) as usize..];
    // `.plt` at 0x40_1A00 with `sh_entsize = 32` -> PLT[1] == 0x40_1A20.
    assert_eq!((fn_va + 5) as i64 + i32::from_le_bytes(out[1..5].try_into().unwrap()) as i64, 0x40_1A20);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_pie_wide_trampoline_and_on_demand_slack_insertion() {
    let dir = temp_dir("elf64-pie-ondemand");
    let (pie_src, pie_prep, pie_work) = (dir.join("p.prev"), dir.join("p.prev.prepared"), dir.join("p"));
    let (od_work, blk_work, delta_o) = (dir.join("od"), dir.join("blk"), dir.join("d.o"));

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    let mut big = vec![0x90u8; 20];
    big[0..6].copy_from_slice(&[0xB8, 42, 0, 0, 0, 0xC3]);
    obj.append_section_data(tsec, &big, 16);
    add_def(&mut obj, b"target_fn", tsec, 0, 20, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    // A. PIE wide trampoline (`FF 25 <disp32>` -> `.wz.data` 8B slot + `R_X86_64_RELATIVE`).
    fs::write(
        &pie_src,
        build_test_elf64(&TestElfCfg {
            is_pie: true,
            text_syms: &[("target_fn", 0, 16, elf::STB_GLOBAL)],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&pie_src, &pie_prep, 0x4000, 0x2000).unwrap());
    fs::copy(&pie_prep, &pie_work).unwrap();
    match patch_elf_x86_64_with_options(&pie_work, &[delta_o.as_path()], &["target_fn"], ElfPatchOptions { wide_mode: true, ..Default::default() }).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("PIE wide trampoline failed: {why}"),
    }
    let pp = fs::read(&pie_work).unwrap();
    assert_eq!(&pp[0x1000..0x1002], &[0xFF, 0x25]);
    let slot_va = (0x1000i64 + 6 + i32::from_le_bytes(pp[0x1002..0x1006].try_into().unwrap()) as i64) as u64;
    let (dva, doff, dsz) = find_elf_section(&pp, ".wz.data").unwrap();
    let (pva, _, psz) = find_elf_section(&pp, ".wz.patch").unwrap();
    assert!((dva..dva + dsz).contains(&slot_va));
    assert!((pva..pva + psz).contains(&r64(&pp, (doff + (slot_va - dva)) as usize)));

    // B. On-demand ELF slack insertion (unprepared binary with PHDR slack).
    fs::write(
        &od_work,
        build_test_elf64(&TestElfCfg {
            phdr_slack: 256,
            text_syms: &[("target_fn", 0, 16, elf::STB_GLOBAL)],
            ..Default::default()
        }),
    )
    .unwrap();
    match patch_elf_x86_64_with_roots(&od_work, &[delta_o.as_path()], &["target_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("on-demand insertion failed: {why}"),
    }
    assert!(find_elf_section(&fs::read(&od_work).unwrap(), ".wz.patch").is_some());

    // C. Fail-closed when dynamic (`PT_INTERP`), no `PT_PHDR`, and zero PHDR slack.
    let blk = build_test_elf64(&TestElfCfg {
        pt_phdr: false,
        pt_interp: true,
        phdr_slack: 0,
        text_syms: &[("target_fn", 0, 16, elf::STB_GLOBAL)],
        ..Default::default()
    });
    fs::write(&blk_work, &blk).unwrap();
    let out = patch_elf_x86_64_with_roots(&blk_work, &[delta_o.as_path()], &["target_fn"]).unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains(".wz.patch")));
    assert_eq!(fs::read(&blk_work).unwrap(), blk);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn elf64_x86_64_multi_object_shared_private_helpers_scoped_per_object() {
    let dir = temp_dir("elf64-multi-priv");
    let (src, prep, work, o1p, o2p, dup_o2p) = (
        dir.join("m.prev"),
        dir.join("m.prev.prepared"),
        dir.join("m"),
        dir.join("crate_a.o"),
        dir.join("crate_b.o"),
        dir.join("dup_global.o"),
    );
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[
                ("root_a", 0x00, 16, elf::STB_GLOBAL),
                ("root_b", 0x20, 16, elf::STB_GLOBAL),
                ("shared_priv", 0x40, 8, elf::STB_LOCAL),
                ("shared_priv", 0x50, 8, elf::STB_LOCAL),
            ],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let build_obj = |root_name: &[u8], ret_val: u8| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let rsec = obj.add_section(vec![], [b".text.".as_slice(), root_name].concat(), SectionKind::Text);
        let mut rcode = vec![0x90u8; 20];
        rcode[0] = 0xE8;
        rcode[5] = 0xC3;
        obj.append_section_data(rsec, &rcode, 16);
        add_def(&mut obj, root_name, rsec, 0, rcode.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);

        let hsec = obj.add_section(vec![], b".text.shared_priv".to_vec(), SectionKind::Text);
        let hcode = [0xB8, ret_val, 0, 0, 0, 0xC3];
        obj.append_section_data(hsec, &hcode, 16);
        let hsym = add_def(&mut obj, b"shared_priv", hsec, 0, hcode.len() as u64, SymbolKind::Text, SymbolScope::Compilation, false);
        add_rel(&mut obj, rsec, 1, hsym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PLT32 });
        obj.write().unwrap()
    };

    fs::write(&o1p, build_obj(b"root_a", 11)).unwrap();
    fs::write(&o2p, build_obj(b"root_b", 22)).unwrap();
    fs::write(&dup_o2p, build_obj(b"root_a", 33)).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_x86_64_with_roots(&work, &[o1p.as_path(), o2p.as_path()], &["root_a", "root_b"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("x86-64 multi-object private helper patch failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let follow = |base_off: usize, base_va: u64| -> u64 {
        let d = i32::from_le_bytes(patched[base_off + 1..base_off + 5].try_into().unwrap());
        (base_va as i64 + 5 + d as i64) as u64
    };
    let ra_va = follow(0x1000, 0x40_1000);
    let rb_va = follow(0x1020, 0x40_1020);
    let call_a = follow((wz_off + (ra_va - wz_va)) as usize, ra_va);
    let call_b = follow((wz_off + (rb_va - wz_va)) as usize, rb_va);
    assert_ne!(call_a, call_b);
    assert_eq!(patched[(wz_off + (call_a - wz_va)) as usize + 1], 11);
    assert_eq!(patched[(wz_off + (call_b - wz_va)) as usize + 1], 22);

    fs::copy(&prep, &work).unwrap();
    let dup = patch_elf_x86_64_with_roots(&work, &[o1p.as_path(), dup_o2p.as_path()], &["root_a"]).unwrap();
    assert!(matches!(dup, PatchOutcome::Fallback(ref m) if m.contains("duplicate function definition `root_a`")), "got {dup:?}");
    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// PART 2: PE64 Hardening Tests
// ===========================================================================

#[test]
fn pe64_coff_bigobj_delta_patching() {
    let dir = temp_dir("pe64-bigobj");
    let (src, map, prep, work, big) = (
        dir.join("b.exe"),
        dir.join("b.map"),
        dir.join("b.prev.prepared"),
        dir.join("w.exe"),
        dir.join("delta_big.obj"),
    );
    fs::write(&src, build_test_pe64(&TestPeCfg::default())).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   main.obj\n\
         0001:00000020       helper_fn                  0000000140001020 f   main.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let mut code = vec![0x90u8; 40];
    code[0..5].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0xE8]);
    code[9..14].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    fs::write(&big, build_coff_bigobj("target_fn", &code, Some((5, "helper_fn")))).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_pe_amd64_with_roots(&work, &[big.as_path()], &["target_fn"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("BigObj patching failed: {why}"),
    }
    assert_eq!(fs::read(&work).unwrap()[0x400], 0xE9);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_guard_cf_fail_closed_returns_patch_error() {
    let dir = temp_dir("pe64-guardcf");
    let map = dir.join("b.map");
    let delta = dir.join("d.obj");
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   main.obj\n\
         0001:00000010       tail_fn                    0000000140001010 f   main.obj\n",
    )
    .unwrap();
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    let mut big = vec![0x90u8; 24];
    big[0..6].copy_from_slice(&[0xB8, 9, 0, 0, 0, 0xC3]);
    obj.append_section_data(tsec, &big, 16);
    add_def(&mut obj, b"target_fn", tsec, 0, 24, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&delta, obj.write().unwrap()).unwrap();

    // Active GuardCF -> Err(PatchError), binary untouched.
    let (s1, p1, w1) = (dir.join("c1.exe"), dir.join("c1.prev.prepared"), dir.join("w1.exe"));
    fs::write(
        &s1,
        build_test_pe64(&TestPeCfg {
            dll_chars: 0x0040 | pe::IMAGE_DLLCHARACTERISTICS_GUARD_CF,
            guard_cf_flags: Some(pe::IMAGE_GUARD_CF_INSTRUMENTED),
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&s1, &map, &p1).unwrap());
    fs::copy(&p1, &w1).unwrap();
    let before = fs::read(&w1).unwrap();
    let res = patch_pe_amd64_with_roots(&w1, &[delta.as_path()], &["target_fn"], &p1.with_extension("prepared.symidx"));
    assert!(matches!(res, Err(PatchError::Format(ref m)) if m.contains("GuardCF")));
    assert_eq!(fs::read(&w1).unwrap(), before);

    // Non-instrumented GuardFlags == 0 -> succeeds.
    let (s2, p2, w2) = (dir.join("c2.exe"), dir.join("c2.prev.prepared"), dir.join("w2.exe"));
    fs::write(
        &s2,
        build_test_pe64(&TestPeCfg {
            dll_chars: 0x0040 | pe::IMAGE_DLLCHARACTERISTICS_GUARD_CF,
            guard_cf_flags: Some(0),
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&s2, &map, &p2).unwrap());
    fs::copy(&p2, &w2).unwrap();
    match patch_pe_amd64_with_roots(&w2, &[delta.as_path()], &["target_fn"], &p2.with_extension("prepared.symidx")).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("non-instrumented GuardCF failed: {why}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_dll_and_export_address_table_indexing_skips_forwarders() {
    let dir = temp_dir("pe64-dll");
    let (src, prep, work, delta) = (
        dir.join("plugin.dll"),
        dir.join("plugin.prev.prepared"),
        dir.join("work.dll"),
        dir.join("d.obj"),
    );
    let dll = build_test_pe64(&TestPeCfg {
        is_dll: true,
        exports: &[("dll_api_a", 0x1000), ("dll_api_b", 0x1020)],
        forwarders: &[("forwarded_api", "KERNEL32.Sleep")],
        ..Default::default()
    });
    fs::write(&src, &dll).unwrap();
    let syms = BaseBinarySymbols::from_bytes(dll).unwrap();
    assert!(syms.is_dll());
    assert_eq!(syms.address_of("dll_api_a"), Some(0x0000_0001_4000_1000));
    assert_eq!(syms.slot_size_of("dll_api_a"), Some(0x20));
    assert_eq!(syms.address_of("dll_api_b"), Some(0x0000_0001_4000_1020));
    assert!(!syms.contains("forwarded_api"));

    // Prepare & patch DLL without any `.map` file.
    assert!(prepare_patchable_pe_base(&src, &dir.join("absent.map"), &prep).unwrap());
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    let mut body = vec![0x90u8; 40];
    body[0..6].copy_from_slice(&[0xB8, 77, 0, 0, 0, 0xC3]);
    obj.append_section_data(tsec, &body, 16);
    add_def(&mut obj, b"dll_api_a", tsec, 0, 40, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&delta, obj.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    match patch_pe_amd64_with_roots(&work, &[delta.as_path()], &["dll_api_a"], &prep.with_extension("prepared.symidx")).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("DLL export patching failed: {why}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_identical_rdata_redefinition_reused_and_mismatch_rejected() {
    let dir = temp_dir("pe64-rdata");
    let (src, map, prep, work) = (dir.join("b.exe"), dir.join("b.map"), dir.join("b.prev.prepared"), dir.join("w.exe"));
    let (same, diff) = (dir.join("same.obj"), dir.join("diff.obj"));
    let base_const = [0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44];
    fs::write(&src, build_test_pe64(&TestPeCfg { rdata: &base_const, ..Default::default() })).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       reader_fn                  0000000140001000 f   main.obj\n\
         0001:00000020       tail_fn                    0000000140001020 f   main.obj\n\
         0002:00000000       PROMOTED_CONST             0000000140002000     main.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let mk = |payload: &[u8]| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let tsec = obj.section_id(StandardSection::Text);
        let rsec = obj.section_id(StandardSection::ReadOnlyData);
        let mut code = vec![0x90u8; 40];
        code[0..8].copy_from_slice(&[0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3]);
        obj.append_section_data(tsec, &code, 16);
        add_def(&mut obj, b"reader_fn", tsec, 0, 40, SymbolKind::Text, SymbolScope::Dynamic, false);
        obj.append_section_data(rsec, payload, 8);
        let csym = add_def(&mut obj, b"PROMOTED_CONST", rsec, 0, payload.len() as u64, SymbolKind::Data, SymbolScope::Dynamic, false);
        add_rel(&mut obj, tsec, 3, csym, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_AMD64_REL32 });
        obj.write().unwrap()
    };

    fs::write(&same, mk(&base_const)).unwrap();
    fs::copy(&prep, &work).unwrap();
    match patch_pe_amd64_with_roots(&work, &[same.as_path()], &["reader_fn"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => {
            assert_eq!(rep.functions_trampolined, 1);
            assert_eq!(rep.patch_segment_bytes, 40); // `.rdata` reused, not duplicated in `.wzdat`
        }
        PatchOutcome::Fallback(why) => panic!("identical .rdata reuse failed: {why}"),
    }

    fs::write(&diff, mk(&[1, 2, 3, 4, 5, 6, 7, 8])).unwrap();
    fs::copy(&prep, &work).unwrap();
    let out = patch_pe_amd64_with_roots(&work, &[diff.as_path()], &["reader_fn"], &symidx).unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("exported .rdata symbol")));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_map_object_provenance_disambiguates_duplicate_locals() {
    let dir = temp_dir("pe64-prov");
    let (src, map, prep) = (dir.join("b.exe"), dir.join("b.map"), dir.join("b.prev.prepared"));
    let (wa, wb, wu) = (dir.join("wa.exe"), dir.join("wb.exe"), dir.join("wu.exe"));
    let (oa, ob, ou) = (dir.join("alpha.obj"), dir.join("beta.obj"), dir.join("unknown.obj"));
    fs::write(&src, build_test_pe64(&TestPeCfg::default())).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       dup_static                 0000000140001000 f   libfoo:alpha.obj\n\
         0001:00000020       dup_static                 0000000140001020 f   beta.obj\n\
         0001:00000040       tail_fn                    0000000140001040 f   main.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let syms = BaseBinarySymbols::open_with_symidx(&prep, Some(&symidx)).unwrap();
    assert_eq!(syms.address_of("dup_static"), None);
    assert_eq!(syms.address_of_with_provenance("dup_static", "libfoo:alpha.obj"), Some(0x0000_0001_4000_1000));
    assert_eq!(syms.address_of_with_provenance("dup_static", "C:\\build\\beta.obj"), Some(0x0000_0001_4000_1020));
    assert_eq!(syms.address_of_with_provenance("dup_static", "unknown.obj"), None);

    let mk = |imm: u8| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let tsec = obj.section_id(StandardSection::Text);
        obj.append_section_data(tsec, &[0xB8, imm, 0, 0, 0, 0xC3], 16);
        add_def(&mut obj, b"dup_static", tsec, 0, 6, SymbolKind::Text, SymbolScope::Compilation, false);
        obj.write().unwrap()
    };
    fs::write(&oa, mk(0x11)).unwrap();
    fs::write(&ob, mk(0x22)).unwrap();
    fs::write(&ou, mk(0x33)).unwrap();

    fs::copy(&prep, &wa).unwrap();
    match patch_pe_amd64_with_roots(&wa, &[oa.as_path()], &["dup_static"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_patched_in_place, 1),
        PatchOutcome::Fallback(why) => panic!("alpha provenance failed: {why}"),
    }
    let ba = fs::read(&wa).unwrap();
    assert_eq!((ba[0x401], ba[0x420]), (0x11, 0x90));

    fs::copy(&prep, &wb).unwrap();
    match patch_pe_amd64_with_roots(&wb, &[ob.as_path()], &["dup_static"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_patched_in_place, 1),
        PatchOutcome::Fallback(why) => panic!("beta provenance failed: {why}"),
    }
    let bb = fs::read(&wb).unwrap();
    assert_eq!((bb[0x400], bb[0x421]), (0x90, 0x22));

    fs::copy(&prep, &wu).unwrap();
    let out = patch_pe_amd64_with_roots(&wu, &[ou.as_path()], &["dup_static"], &symidx).unwrap();
    assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("ambiguous")));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pe64_require_unwind_and_align_gt_section_alignment_fail_closed() {
    let dir = temp_dir("pe64-unwind-align");
    let (src, map, prep, work) = (dir.join("b.exe"), dir.join("b.map"), dir.join("b.prev.prepared"), dir.join("w.exe"));
    fs::write(&src, build_test_pe64(&TestPeCfg::default())).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   main.obj\n\
         0001:00000020       tail_fn                    0000000140001020 f   main.obj\n",
    )
    .unwrap();
    assert!(prepare_patchable_pe_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");
    let req = PePatchOptions { require_unwind: true, ..PePatchOptions::default() };
    let nonleaf = [0x48, 0x83, 0xEC, 0x28, 0xB8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3];

    // 1. Non-leaf without `.pdata` rejected under `require_unwind: true`.
    let p1 = dir.join("nl_no_pdata.obj");
    let mut o1 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let t1 = o1.section_id(StandardSection::Text);
    o1.append_section_data(t1, &nonleaf, 16);
    add_def(&mut o1, b"target_fn", t1, 0, nonleaf.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&p1, o1.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    let out1 = patch_pe_amd64_with_options(&work, &[p1.as_path()], &["target_fn"], &symidx, req).unwrap();
    assert!(matches!(out1, PatchOutcome::Fallback(ref m) if m.contains("require_unwind")));

    // 2. Leaf without `.pdata` allowed under `require_unwind: true`.
    let p2 = dir.join("leaf.obj");
    let mut o2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let t2 = o2.section_id(StandardSection::Text);
    o2.append_section_data(t2, &[0xB8, 42, 0, 0, 0, 0xC3], 16);
    add_def(&mut o2, b"target_fn", t2, 0, 6, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&p2, o2.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    assert!(matches!(
        patch_pe_amd64_with_options(&work, &[p2.as_path()], &["target_fn"], &symidx, req).unwrap(),
        PatchOutcome::Patched(rep) if rep.functions_patched_in_place == 1
    ));

    // 2b. Leaf at non-zero `.text` offset after an earlier function with relocations
    // must not underflow `reloc_off - span.off_in_sec` under `require_unwind: true`.
    let p2b = dir.join("leaf_after_reloc.obj");
    let mut o2b = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let t2b = o2b.section_id(StandardSection::Text);
    let mut sec_bytes = vec![0xE8, 0, 0, 0, 0, 0xC3];
    sec_bytes.resize(16, 0xCC);
    sec_bytes.extend_from_slice(&[0xB8, 99, 0, 0, 0, 0xC3]);
    o2b.append_section_data(t2b, &sec_bytes, 16);
    add_def(&mut o2b, b"earlier_fn", t2b, 0, 6, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_def(&mut o2b, b"target_fn", t2b, 16, 6, SymbolKind::Text, SymbolScope::Dynamic, false);
    let ext_sym = o2b.add_symbol(Symbol {
        name: b"tail_fn".to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    let rel32 = RelocationFlags::Coff { typ: pe::IMAGE_REL_AMD64_REL32 };
    add_rel(&mut o2b, t2b, 1, ext_sym, 0, rel32);
    fs::write(&p2b, o2b.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    assert!(matches!(
        patch_pe_amd64_with_options(&work, &[p2b.as_path()], &["target_fn"], &symidx, req).unwrap(),
        PatchOutcome::Patched(rep) if rep.functions_patched_in_place == 1
    ));

    // 3. Non-leaf WITH `.pdata` + `.xdata` allowed under `require_unwind: true`.
    let p3 = dir.join("nl_pdata.obj");
    let mut o3 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let t3 = o3.section_id(StandardSection::Text);
    let x3 = o3.add_section(vec![], b".xdata".to_vec(), SectionKind::ReadOnlyData);
    let pd3 = o3.add_section(vec![], b".pdata".to_vec(), SectionKind::ReadOnlyData);
    o3.append_section_data(t3, &nonleaf, 16);
    let fsym = add_def(&mut o3, b"target_fn", t3, 0, nonleaf.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    o3.append_section_data(x3, &[0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00], 4);
    let xsym = o3.section_symbol(x3);
    let mut pdata = [0u8; 12];
    w32(&mut pdata, 4, nonleaf.len() as u32);
    o3.append_section_data(pd3, &pdata, 4);
    let nb = RelocationFlags::Coff { typ: pe::IMAGE_REL_AMD64_ADDR32NB };
    add_rel(&mut o3, pd3, 0, fsym, 0, nb);
    add_rel(&mut o3, pd3, 4, fsym, 0, nb);
    add_rel(&mut o3, pd3, 8, xsym, 0, nb);
    fs::write(&p3, o3.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    assert!(matches!(
        patch_pe_amd64_with_options(&work, &[p3.as_path()], &["target_fn"], &symidx, req).unwrap(),
        PatchOutcome::Patched(rep) if rep.functions_trampolined == 1
    ));

    // 4. `align > SectionAlignment` (`8192 > 4096`) fails closed.
    let p4 = dir.join("overalign.obj");
    let mut o4 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
    let t4 = o4.section_id(StandardSection::Text);
    o4.section_mut(t4).flags = SectionFlags::Coff {
        characteristics: pe::IMAGE_SCN_CNT_CODE | pe::IMAGE_SCN_MEM_EXECUTE | pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_ALIGN_8192BYTES,
    };
    o4.append_section_data(t4, &[0xB8, 1, 0, 0, 0, 0xC3], 8192);
    add_def(&mut o4, b"target_fn", t4, 0, 6, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&p4, o4.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    let out4 = patch_pe_amd64_with_roots(&work, &[p4.as_path()], &["target_fn"], &symidx).unwrap();
    assert!(matches!(out4, PatchOutcome::Fallback(ref m) if m.contains("SectionAlignment")));
    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// PART 3: `jit_patch_bundle` COFF/TLS Relocations + WJ1/WJ2 Compatibility
// ===========================================================================

#[test]
fn jit_patch_bundle_coff_tls_relocs_and_wj1_wj2_compat() {
    let all_new_kinds = [
        (JitRelocationKind::CoffRel32, 10u8, 4usize),
        (JitRelocationKind::CoffAddr32Nb, 11, 4),
        (JitRelocationKind::CoffSecRel, 12, 4),
        (JitRelocationKind::CoffSection, 13, 2),
        (JitRelocationKind::X86_64PcRel32, 14, 4),
        (JitRelocationKind::X86_64TlsLe, 15, 4),
        (JitRelocationKind::X86_64TlsIe, 16, 4),
        (JitRelocationKind::X86_64TlsGd, 17, 4),
        (JitRelocationKind::Arm64TlsLeHi12, 18, 4),
        (JitRelocationKind::Arm64TlsLeLo12, 19, 4),
        (JitRelocationKind::Arm64TlsIePage21, 20, 4),
        (JitRelocationKind::Arm64TlsIePageOff12, 21, 4),
        (JitRelocationKind::Arm64TlsGdPage21, 22, 4),
        (JitRelocationKind::Arm64TlsGdPageOff12, 23, 4),
        (JitRelocationKind::CoffArm64SecRelLow12A, 24, 4),
        (JitRelocationKind::CoffArm64SecRelHigh12A, 25, 4),
        (JitRelocationKind::CoffArm64SecRelLow12L, 26, 4),
        (JitRelocationKind::MachoSubtractor64, 27, 8),
    ];
    for (kind, code, width) in all_new_kinds {
        assert_eq!(kind.code(), code);
        assert_eq!(JitRelocationKind::from_code(code), Some(kind));
        assert_eq!(kind.byte_width(), width);
    }

    // 1. All-Absolute64 data relocs emit backward-compatible `WJ1\0`.
    let fn_code = vec![0x90u8; 160];
    let fn_relocs: Vec<JitFunctionRelocation<'_>> = all_new_kinds
        .iter()
        .enumerate()
        .map(|(i, &(kind, _, _))| JitFunctionRelocation {
            offset: (i as u32) * 8,
            kind,
            target: JitRelocationTarget::External("sym_ext"),
            addend: -(i as i64),
        })
        .collect();
    let wj1 = build_jit_patch_bundle(
        &[JitFunction {
            name: "f_all_relocs",
            exported: true,
            code: &fn_code,
            relocations: fn_relocs,
        }],
        &[JitData {
            alignment: 8,
            bytes: &[0u8; 16],
            relocations: vec![JitDataRelocation::absolute64(
                0,
                JitRelocationTarget::External("sym_ext"),
                8,
            )],
        }],
    );
    assert_eq!(&wj1[0..4], WJ1_MAGIC);
    let p1 = parse_jit_patch_bundle(&wj1).unwrap();
    assert_eq!(p1.functions[0].relocations.len(), all_new_kinds.len());
    for (i, &(kind, _, _)) in all_new_kinds.iter().enumerate() {
        assert_eq!(p1.functions[0].relocations[i].kind, kind);
    }
    assert_eq!(p1.datas[0].relocations[0].kind, JitRelocationKind::Absolute64);

    // 2. Non-Absolute64 data relocs emit `WJ2\0` with explicit per-reloc kinds.
    let wj2 = build_jit_patch_bundle(
        &[JitFunction {
            name: "f_typed",
            exported: true,
            code: &[0xC3],
            relocations: vec![],
        }],
        &[JitData {
            alignment: 8,
            bytes: &[0u8; 16],
            relocations: vec![
                JitDataRelocation {
                    offset: 0,
                    kind: JitRelocationKind::CoffAddr32Nb,
                    target: JitRelocationTarget::Function(0),
                    addend: 4,
                },
                JitDataRelocation {
                    offset: 4,
                    kind: JitRelocationKind::CoffSection,
                    target: JitRelocationTarget::Data(0),
                    addend: 0,
                },
                JitDataRelocation {
                    offset: 8,
                    kind: JitRelocationKind::MachoSubtractor64,
                    target: JitRelocationTarget::External("sym_ext"),
                    addend: -16,
                },
            ],
        }],
    );
    assert_eq!(&wj2[0..4], WJ2_MAGIC);
    let p2 = parse_jit_patch_bundle(&wj2).unwrap();
    assert_eq!(p2.datas[0].relocations.len(), 3);
    assert_eq!(p2.datas[0].relocations[0].kind, JitRelocationKind::CoffAddr32Nb);
    assert_eq!(p2.datas[0].relocations[0].target, ParsedRelocationTarget::Function(0));
    assert_eq!(p2.datas[0].relocations[1].kind, JitRelocationKind::CoffSection);
    assert_eq!(p2.datas[0].relocations[1].target, ParsedRelocationTarget::Data(0));
    assert_eq!(p2.datas[0].relocations[2].kind, JitRelocationKind::MachoSubtractor64);
    assert_eq!(p2.datas[0].relocations[2].addend, -16);

    // 3. Out-of-bounds typed data reloc rejected cleanly.
    let bad = build_jit_patch_bundle(
        &[JitFunction {
            name: "f_bad",
            exported: true,
            code: &[0xC3],
            relocations: vec![],
        }],
        &[JitData {
            alignment: 8,
            bytes: &[0u8; 16],
            relocations: vec![JitDataRelocation {
                offset: 12,
                kind: JitRelocationKind::MachoSubtractor64,
                target: JitRelocationTarget::Function(0),
                addend: 0,
            }],
        }],
    );
    assert!(parse_jit_patch_bundle(&bad).is_err());
}

#[test]
fn elf64_x86_64_demand_archive_pruning_base_cutoff_and_mutable_fail_closed() {
    use wz_patcher::DemandObject;
    use wz_patcher::x86_64_elf::patch_elf_x86_64_with_demand;

    let dir = temp_dir("elf64-demand-pull");
    let (src, prep, work, primary_o) = (
        dir.join("d.prev"),
        dir.join("d.prev.prepared"),
        dir.join("d"),
        dir.join("main.o"),
    );
    fs::write(
        &src,
        build_test_elf64(&TestElfCfg {
            text_syms: &[
                ("root_main", 0x00, 16, elf::STB_GLOBAL),
                ("live_base_fn", 0x20, 16, elf::STB_GLOBAL),
            ],
            ..Default::default()
        }),
    )
    .unwrap();
    assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    // Primary delta: `root_main` calls `dead_lib_fn` via PLT32.
    let mut main_obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let m_sec = main_obj.add_section(vec![], b".text.root_main".to_vec(), SectionKind::Text);
    let mut m_code = vec![0x90u8; 20];
    m_code[0] = 0xE8;
    m_code[5] = 0xC3;
    main_obj.append_section_data(m_sec, &m_code, 16);
    add_def(&mut main_obj, b"root_main", m_sec, 0, m_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let dead_u = add_undef(&mut main_obj, b"dead_lib_fn", SymbolKind::Text);
    add_rel(&mut main_obj, m_sec, 1, dead_u, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PLT32 });
    fs::write(&primary_o, main_obj.write().unwrap()).unwrap();

    // Demand `.rcgu.o`: `dead_lib_fn` calls `live_base_fn` (which touches `.bss.argv` in the
    // archive copy, stopped by base-symbol cutoff!), alongside unreachable `direct_mut_fn`.
    let mut dem = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let bss_sec = dem.add_section(vec![], b".bss.argv".to_vec(), SectionKind::UninitializedData);
    dem.append_section_bss(bss_sec, 8, 8);
    let bss_sym = add_def(&mut dem, b"argv", bss_sec, 0, 8, SymbolKind::Data, SymbolScope::Compilation, false);

    let data_sec = dem.add_section(vec![], b".data.mut_g".to_vec(), SectionKind::Data);
    dem.append_section_data(data_sec, &[1, 2, 3, 4], 4);
    let data_sym = add_def(&mut dem, b"mut_g", data_sec, 0, 4, SymbolKind::Data, SymbolScope::Compilation, false);

    let live_sec = dem.add_section(vec![], b".text.live_base_fn".to_vec(), SectionKind::Text);
    let live_code = [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
    dem.append_section_data(live_sec, &live_code, 16);
    let live_sym = add_def(&mut dem, b"live_base_fn", live_sec, 0, live_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut dem, live_sec, 3, bss_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 });

    let dead_sec = dem.add_section(vec![], b".text.dead_lib_fn".to_vec(), SectionKind::Text);
    let dead_code = [0xE8, 0, 0, 0, 0, 0xB8, 42, 0, 0, 0, 0xC3];
    dem.append_section_data(dead_sec, &dead_code, 16);
    add_def(&mut dem, b"dead_lib_fn", dead_sec, 0, dead_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut dem, dead_sec, 1, live_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PLT32 });

    let mut_sec = dem.add_section(vec![], b".text.direct_mut_fn".to_vec(), SectionKind::Text);
    dem.append_section_data(mut_sec, &[0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3], 16);
    add_def(&mut dem, b"direct_mut_fn", mut_sec, 0, 8, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut dem, mut_sec, 3, data_sym, -4, RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 });
    let dem_bytes = dem.write().unwrap();

    fs::copy(&prep, &work).unwrap();
    let d_req = [DemandObject { label: "libcore.rlib(cgu.o)", bytes: &dem_bytes, requested_syms: &["dead_lib_fn"] }];
    match patch_elf_x86_64_with_demand(
        &work, &[primary_o.as_path()], &d_req, &["root_main"], ElfPatchOptions::default(),
    ).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("x86-64 demand archive patch failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let follow = |off: usize, va: u64| (va as i64 + 5 + i32::from_le_bytes(patched[off + 1..off + 5].try_into().unwrap()) as i64) as u64;
    let main_va = follow(0x1000, 0x40_1000);
    let dead_va = follow((wz_off + (main_va - wz_va)) as usize, main_va);
    let call_target = follow((wz_off + (dead_va - wz_va)) as usize, dead_va);
    assert_eq!(call_target, 0x40_1020, "dead_lib_fn must call base live_base_fn");

    let work_bad = dir.join("d.bad");
    fs::copy(&prep, &work_bad).unwrap();
    let d_bad = [DemandObject { label: "libcore.rlib(cgu.o)", bytes: &dem_bytes, requested_syms: &["direct_mut_fn"] }];
    let bad = patch_elf_x86_64_with_demand(
        &work_bad, &[primary_o.as_path()], &d_bad, &["root_main"], ElfPatchOptions::default(),
    ).unwrap();
    assert!(matches!(bad, PatchOutcome::Fallback(ref m) if m.contains("mutable/TLS")), "got {bad:?}");

    let _ = fs::remove_dir_all(&dir);
}
