//! Milestone 10C integration tests for Linux AArch64 ELF64 (`aarch64_elf`),
//! Windows ARM64 PE32+ (`aarch64_pe`), and multi-arch `BaseBinarySymbols`.

use std::fs;
use std::path::PathBuf;

use object::write::{
    Comdat, Object, Relocation as WriteReloc, SectionId, StandardSection, Symbol, SymbolId,
    SymbolSection,
};
use object::{
    Architecture, BinaryFormat, ComdatKind, Endianness, RelocationFlags, SectionKind, SymbolFlags,
    SymbolKind, SymbolScope, elf, pe,
};
use wz_patcher::aarch64_elf::{
    ElfArm64PatchOptions, encode_aarch64_indirect_slot_trampoline, encode_aarch64_near_trampoline,
    encode_aarch64_wide_literal_trampoline, patch_elf_aarch64_into,
    patch_elf_aarch64_with_options, patch_elf_aarch64_with_roots,
    prepare_patchable_elf_aarch64_base_with_sizes, read_elf_aarch64_eh_frame_delta,
};
use wz_patcher::aarch64_pe::{
    PePatchOptions, encode_pe_arm64_trampoline, patch_pe_arm64, patch_pe_arm64_with_options,
    prepare_patchable_pe_arm64_base,
};
use wz_patcher::{
    BaseBinarySymbols, PatchError, PatchOutcome, prepared_base_matches_source,
    verify_patchable_symbols,
};
use wz_target::{Arch, ObjectFormat};

const ARM64_NOP: u32 = 0xD503_201F;
const ARM64_RET: u32 = 0xD65F_03C0;
const ARM64_BRK0: u32 = 0xD420_0000;
const ARM64_BTI_C: u32 = 0xD503_245F;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wz-m10c-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn w16(b: &mut [u8], o: usize, v: u16) { b[o..o + 2].copy_from_slice(&v.to_le_bytes()); }
fn w32(b: &mut [u8], o: usize, v: u32) { b[o..o + 4].copy_from_slice(&v.to_le_bytes()); }
fn w64(b: &mut [u8], o: usize, v: u64) { b[o..o + 8].copy_from_slice(&v.to_le_bytes()); }
fn r16(b: &[u8], o: usize) -> u16 { u16::from_le_bytes(b[o..o + 2].try_into().unwrap()) }
fn r32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn r64(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

fn words(ws: &[u32]) -> Vec<u8> {
    ws.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn movz_w0(imm: u16) -> u32 { 0x5280_0000u32 | ((imm as u32) << 5) }

fn encode_adrp_raw(rd: u32, pc: u64, target: u64) -> u32 {
    let pg = (((target & !0xFFF) as i64) - ((pc & !0xFFF) as i64)) >> 12;
    let imm21 = (pg as u32) & 0x001F_FFFF;
    0x9000_0000u32 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7_FFFF) << 5) | (rd & 31)
}

fn decode_adrp_page(pc: u64, insn: u32) -> u64 {
    let imm21 = (((insn >> 5) & 0x7_FFFF) << 2) | ((insn >> 29) & 0x3);
    (((pc & !0xFFF) as i64) + (((((imm21 as i32) << 11) >> 11) as i64) << 12)) as u64
}

fn decode_adr(pc: u64, insn: u32) -> u64 {
    let imm21 = (((insn >> 5) & 0x7_FFFF) << 2) | ((insn >> 29) & 0x3);
    ((pc as i64) + ((((imm21 as i32) << 11) >> 11) as i64)) as u64
}

fn decode_b26(pc: u64, insn: u32) -> u64 {
    let raw = insn & 0x03FF_FFFF;
    ((pc as i64) + ((((raw as i32) << 6) >> 6) as i64) * 4) as u64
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

fn add_rel(obj: &mut Object<'_>, sec: SectionId, offset: u64, symbol: SymbolId, addend: i64, flags: RelocationFlags) {
    obj.add_relocation(sec, WriteReloc { offset, symbol, addend, flags }).unwrap();
}

// ===========================================================================
// Synthetic AArch64 ELF64 Builder (4 KiB / 16 KiB / 64 KiB page sizes)
// ===========================================================================

fn enc_phdr(ty: u32, fl: u32, off: u64, va: u64, fsz: u64, msz: u64, align: u64) -> [u8; 56] {
    let mut b = [0u8; 56];
    w32(&mut b, 0, ty); w32(&mut b, 4, fl); w64(&mut b, 8, off); w64(&mut b, 16, va);
    w64(&mut b, 24, va); w64(&mut b, 32, fsz); w64(&mut b, 40, msz); w64(&mut b, 48, align);
    b
}

#[allow(clippy::too_many_arguments)]
fn enc_shdr(noff: u32, ty: u32, fl: u64, va: u64, off: u64, sz: u64, link: u32, info: u32, align: u64, ent: u64) -> [u8; 64] {
    let mut b = [0u8; 64];
    w32(&mut b, 0, noff); w32(&mut b, 4, ty); w64(&mut b, 8, fl); w64(&mut b, 16, va);
    w64(&mut b, 24, off); w64(&mut b, 32, sz); w32(&mut b, 40, link); w32(&mut b, 44, info);
    w64(&mut b, 48, align); w64(&mut b, 56, ent);
    b
}

fn enc_sym(noff: u32, bind: u8, ty: u8, shndx: u16, val: u64, sz: u64) -> [u8; 24] {
    let mut b = [0u8; 24];
    w32(&mut b, 0, noff); b[4] = (bind << 4) | (ty & 0x0F); w16(&mut b, 6, shndx);
    w64(&mut b, 8, val); w64(&mut b, 16, sz);
    b
}

fn enc_rela(off: u64, sym: u32, ty: u32, addend: i64) -> [u8; 24] {
    let mut b = [0u8; 24];
    w64(&mut b, 0, off); w64(&mut b, 8, ((sym as u64) << 32) | (ty as u64)); w64(&mut b, 16, addend as u64);
    b
}

type EhFdeLocs = Vec<(usize, usize, Option<usize>)>;

fn build_arm64_eh_frame(
    fdes: &[(i32, u32, Option<i32>, &[u8])],
    with_lsda: bool,
) -> (Vec<u8>, EhFdeLocs) {
    let mut cie = if with_lsda {
        vec![0, 0, 0, 0, 1, b'z', b'L', b'R', 0, 4, 0x78, 30, 2, 0x1B, 0x1B, 0x0C, 31, 0]
    } else {
        vec![0, 0, 0, 0, 1, b'z', b'R', 0, 4, 0x78, 30, 1, 0x1B, 0x0C, 31, 0]
    };
    while !(cie.len() + 4).is_multiple_of(8) { cie.push(0); }
    let mut out = Vec::new();
    out.extend_from_slice(&(cie.len() as u32).to_le_bytes());
    out.extend_from_slice(&cie);
    let mut locs = Vec::with_capacity(fdes.len());
    for &(pc_rel, range, lsda_rel, cfa) in fdes {
        let start = out.len();
        let mut body = Vec::new();
        body.extend_from_slice(&((start + 4) as u32).to_le_bytes());
        let pc_off = start + 4 + body.len();
        body.extend_from_slice(&pc_rel.to_le_bytes());
        body.extend_from_slice(&range.to_le_bytes());
        let lsda_off = if with_lsda {
            body.push(4);
            let lo = start + 4 + body.len();
            body.extend_from_slice(&lsda_rel.unwrap_or(0).to_le_bytes());
            Some(lo)
        } else {
            body.push(0);
            None
        };
        body.extend_from_slice(cfa);
        while !(body.len() + 4).is_multiple_of(8) { body.push(0); }
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        locs.push((start, pc_off, lsda_off));
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    (out, locs)
}

type Arm64TlsSpec<'a> = (u64, u64, u64, &'a [(&'a str, u64)]);

struct Arm64ElfCfg<'a> {
    is_pie: bool,
    page_size: u64,
    rw_memsz: u64,
    text: &'a [u8],
    text_syms: &'a [(&'a str, u64, u64, u8)],
    include_mapping_syms: bool,
    eh_fdes: &'a [(u64, u32, &'a [u8])],
    tls: Option<Arm64TlsSpec<'a>>,
    plt_imports: &'a [&'a str],
    plt_with_bti: bool,
    got_globals: &'a [&'a str],
}

impl Default for Arm64ElfCfg<'_> {
    fn default() -> Self {
        Self {
            is_pie: false, page_size: 4096, rw_memsz: 0, text: &[], text_syms: &[],
            include_mapping_syms: false, eh_fdes: &[], tls: None,
            plt_imports: &[], plt_with_bti: false, got_globals: &[],
        }
    }
}

struct BuiltArm64Elf {
    bytes: Vec<u8>,
    text_va: u64,
    text_off: usize,
    got_va: u64,
    plt_stub_vaddrs: Vec<u64>,
}

fn build_arm64_elf64(cfg: &Arm64ElfCfg<'_>) -> BuiltArm64Elf {
    let ps = cfg.page_size;
    let base: u64 = if cfg.is_pie { 0 } else { 0x40_0000 };
    let (text_off, text_va) = (ps as usize, base + ps);
    let (eh_off, eh_va) = (text_off + 0x400, text_va + 0x400);
    let (hdr_off, hdr_va) = (text_off + 0x800, text_va + 0x800);
    let (plt_off, plt_va) = (text_off + 0xA00, text_va + 0xA00);
    let (rw_off, got_va) = ((2 * ps) as usize, base + 2 * ps);
    let (rplt_off, rplt_va) = (rw_off + 0x400, got_va + 0x400);
    let (rdyn_off, rdyn_va) = (rw_off + 0x600, got_va + 0x600);
    let (dyn_off, dyn_va, tdata_off) = (rw_off + 0x800, got_va + 0x800, rw_off + 0xB00);

    let mut buf = vec![0u8; (3 * ps) as usize + 0x2000];
    let default_text = words(&[ARM64_NOP; 64]);
    let text_slice = if cfg.text.is_empty() { &default_text } else { cfg.text };
    buf[text_off..text_off + text_slice.len()].copy_from_slice(text_slice);

    let (mut eh_len, mut hdr_len) = (0usize, 0usize);
    if !cfg.eh_fdes.is_empty() {
        let ph: Vec<_> = cfg.eh_fdes.iter().map(|&(_, r, ops)| (0, r, None, ops)).collect();
        let (mut eh, locs) = build_arm64_eh_frame(&ph, false);
        let mut entries = Vec::new();
        for (i, &(fstart, pcoff, _)) in locs.iter().enumerate() {
            let fn_va = text_va + cfg.eh_fdes[i].0;
            eh[pcoff..pcoff + 4].copy_from_slice(&((fn_va as i64 - (eh_va + pcoff as u64) as i64) as i32).to_le_bytes());
            entries.push((fn_va, eh_va + fstart as u64));
        }
        entries.sort_unstable_by_key(|&(l, _)| l);
        eh_len = eh.len();
        buf[eh_off..eh_off + eh_len].copy_from_slice(&eh);
        let mut hdr = vec![1, 0x1B, 0x03, 0x3B];
        hdr.extend_from_slice(&((eh_va as i64 - (hdr_va + 4) as i64) as i32).to_le_bytes());
        hdr.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (l, f) in entries {
            hdr.extend_from_slice(&((l as i64 - hdr_va as i64) as i32).to_le_bytes());
            hdr.extend_from_slice(&((f as i64 - hdr_va as i64) as i32).to_le_bytes());
        }
        hdr_len = hdr.len();
        buf[hdr_off..hdr_off + hdr_len].copy_from_slice(&hdr);
    }

    let (mut dynstr, mut dynsym) = (vec![0u8], vec![0u8; 24]);
    let (mut rplt, mut rdyn, mut plt_bytes, mut plt_stub_vaddrs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let plt_ent: u64 = if cfg.plt_with_bti { 24 } else { 16 };
    let mut got_cur = 0u64;
    if !cfg.plt_imports.is_empty() {
        plt_bytes.extend_from_slice(&words(&[ARM64_NOP; 8])); // 32B PLT0
        for &imp in cfg.plt_imports {
            let noff = dynstr.len() as u32;
            dynstr.extend_from_slice(imp.as_bytes());
            dynstr.push(0);
            let sidx = (dynsym.len() / 24) as u32;
            dynsym.extend_from_slice(&enc_sym(noff, elf::STB_GLOBAL, elf::STT_FUNC, 0, 0, 0));
            let gva = got_va + got_cur;
            got_cur += 8;
            rplt.extend_from_slice(&enc_rela(gva, sidx, elf::R_AARCH64_JUMP_SLOT, 0));
            let stub_va = plt_va + plt_bytes.len() as u64;
            plt_stub_vaddrs.push(stub_va);
            let mut ws = Vec::new();
            let adrp_va = if cfg.plt_with_bti { ws.push(ARM64_BTI_C); stub_va + 4 } else { stub_va };
            let lo12 = (gva & 0xFFF) as u32;
            ws.extend_from_slice(&[
                encode_adrp_raw(16, adrp_va, gva),
                0xF940_0211u32 | ((lo12 >> 3) << 10),
                0x9100_0210u32 | (lo12 << 10),
                0xD61F_0220u32,
            ]);
            if cfg.plt_with_bti { ws.push(ARM64_NOP); }
            plt_bytes.extend_from_slice(&words(&ws));
        }
        buf[plt_off..plt_off + plt_bytes.len()].copy_from_slice(&plt_bytes);
        buf[rplt_off..rplt_off + rplt.len()].copy_from_slice(&rplt);
    }
    for &g in cfg.got_globals {
        let noff = dynstr.len() as u32;
        dynstr.extend_from_slice(g.as_bytes());
        dynstr.push(0);
        let sidx = (dynsym.len() / 24) as u32;
        dynsym.extend_from_slice(&enc_sym(noff, elf::STB_GLOBAL, elf::STT_OBJECT, 0, 0, 8));
        rdyn.extend_from_slice(&enc_rela(got_va + got_cur, sidx, elf::R_AARCH64_GLOB_DAT, 0));
        got_cur += 8;
    }
    if cfg.is_pie {
        rdyn.extend_from_slice(&enc_rela(got_va + 0x100, 0, elf::R_AARCH64_RELATIVE, text_va as i64));
    }
    buf[rdyn_off..rdyn_off + rdyn.len()].copy_from_slice(&rdyn);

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
            if tag == 0 { break; }
        }
        buf[dyn_off..dyn_off + dyn_bytes.len()].copy_from_slice(&dyn_bytes);
    }

    let (mut strtab, mut symtab) = (vec![0u8], vec![0u8; 24]);
    if cfg.include_mapping_syms {
        for (mname, moff) in [("$x", 0u64), ("$x.0", 0u64), ("$d.0", 8u64)] {
            let noff = strtab.len() as u32;
            strtab.extend_from_slice(mname.as_bytes());
            strtab.push(0);
            symtab.extend_from_slice(&enc_sym(noff, elf::STB_LOCAL, elf::STT_NOTYPE, 1, text_va + moff, 0));
        }
    }
    for &(name, off, sz, bind) in cfg.text_syms {
        let noff = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&enc_sym(noff, bind, elf::STT_FUNC, 1, text_va + off, sz));
    }
    if let Some((_, _, _, tsy)) = cfg.tls {
        for &(name, toff) in tsy {
            let noff = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            symtab.extend_from_slice(&enc_sym(noff, elf::STB_GLOBAL, elf::STT_TLS, 11, toff, 8));
        }
    }

    let mut cur = (3 * ps) as usize;
    let append = |buf: &mut Vec<u8>, cur: &mut usize, d: &[u8]| -> usize {
        *cur = (*cur + 7) & !7;
        let o = *cur;
        if buf.len() < o + d.len() { buf.resize(o + d.len(), 0); }
        buf[o..o + d.len()].copy_from_slice(d);
        *cur += d.len();
        o
    };
    let dynsym_off = append(&mut buf, &mut cur, &dynsym);
    let dynstr_off = append(&mut buf, &mut cur, &dynstr);
    let symtab_off = append(&mut buf, &mut cur, &symtab);
    let strtab_off = append(&mut buf, &mut cur, &strtab);

    let mut phdrs = vec![
        (elf::PT_PHDR, elf::PF_R, 64u64, base + 64, 0u64, 0u64, 8u64),
        (elf::PT_LOAD, elf::PF_R, 0, base, ps, ps, ps),
        (elf::PT_LOAD, elf::PF_R | elf::PF_X, ps, text_va, ps, ps, ps),
        (elf::PT_LOAD, elf::PF_R | elf::PF_W, 2 * ps, got_va, ps, cfg.rw_memsz.max(ps), ps),
    ];
    if hdr_len > 0 {
        phdrs.push((elf::PT_GNU_EH_FRAME, elf::PF_R, hdr_off as u64, hdr_va, hdr_len as u64, hdr_len as u64, 4));
    }
    if !dyn_bytes.is_empty() {
        phdrs.push((2, elf::PF_R | elf::PF_W, dyn_off as u64, dyn_va, dyn_bytes.len() as u64, dyn_bytes.len() as u64, 8));
    }
    if let Some((tva, tmsz, tal, _)) = cfg.tls {
        phdrs.push((7, elf::PF_R, tdata_off as u64, tva, tmsz.min(16), tmsz, tal));
    }
    let ph_bytes = (phdrs.len() * 56) as u64;
    phdrs[0].4 = ph_bytes;
    phdrs[0].5 = ph_bytes;
    for (i, &(ty, fl, off, va, fsz, msz, al)) in phdrs.iter().enumerate() {
        buf[64 + i * 56..64 + (i + 1) * 56].copy_from_slice(&enc_phdr(ty, fl, off, va, fsz, msz, al));
    }

    let (ax, aw, a) = ((elf::SHF_ALLOC | elf::SHF_EXECINSTR) as u64, (elf::SHF_ALLOC | elf::SHF_WRITE) as u64, elf::SHF_ALLOC as u64);
    let mut sh_defs = vec![
        ("", elf::SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0),
        (".text", elf::SHT_PROGBITS, ax, text_va, text_off as u64, text_slice.len() as u64, 0, 0, 16, 0),
        (".eh_frame", elf::SHT_PROGBITS, a, if eh_len > 0 { eh_va } else { 0 }, eh_off as u64, eh_len as u64, 0, 0, 8, 0),
        (".eh_frame_hdr", elf::SHT_PROGBITS, a, if hdr_len > 0 { hdr_va } else { 0 }, hdr_off as u64, hdr_len as u64, 0, 0, 4, 0),
        (".plt", elf::SHT_PROGBITS, ax, plt_va, plt_off as u64, plt_bytes.len() as u64, 0, 0, 16, plt_ent),
        (".got", elf::SHT_PROGBITS, aw, got_va, rw_off as u64, 0x200, 0, 0, 8, 8),
        (".dynsym", elf::SHT_DYNSYM, 0, 0, dynsym_off as u64, dynsym.len() as u64, 7, 1, 8, 24),
        (".dynstr", elf::SHT_STRTAB, 0, 0, dynstr_off as u64, dynstr.len() as u64, 0, 0, 1, 0),
        (".rela.plt", elf::SHT_RELA, a, rplt_va, rplt_off as u64, rplt.len() as u64, 6, 4, 8, 24),
        (".rela.dyn", elf::SHT_RELA, a, rdyn_va, rdyn_off as u64, rdyn.len() as u64, 6, 0, 8, 24),
        (".dynamic", elf::SHT_DYNAMIC, aw, dyn_va, dyn_off as u64, dyn_bytes.len() as u64, 7, 0, 8, 16),
        (".tdata", elf::SHT_PROGBITS, aw | (elf::SHF_TLS as u64), cfg.tls.map_or(0, |t| t.0), tdata_off as u64, cfg.tls.map_or(0, |t| t.1), 0, 0, cfg.tls.map_or(1, |t| t.2), 0),
        (".symtab", elf::SHT_SYMTAB, 0, 0, symtab_off as u64, symtab.len() as u64, 13, 1, 8, 24),
        (".strtab", elf::SHT_STRTAB, 0, 0, strtab_off as u64, strtab.len() as u64, 0, 0, 1, 0),
    ];
    let shstrndx = sh_defs.len();
    sh_defs.push((".shstrtab", elf::SHT_STRTAB, 0, 0, 0, 0, 0, 0, 1, 0));

    let mut shstrtab = vec![0u8];
    let mut noffs = Vec::with_capacity(sh_defs.len());
    for s in &sh_defs {
        if s.0.is_empty() { noffs.push(0); } else {
            noffs.push(shstrtab.len() as u32);
            shstrtab.extend_from_slice(s.0.as_bytes());
            shstrtab.push(0);
        }
    }
    let shstr_off = append(&mut buf, &mut cur, &shstrtab);
    sh_defs[shstrndx].4 = shstr_off as u64;
    sh_defs[shstrndx].5 = shstrtab.len() as u64;

    let shoff = (cur + 7) & !7;
    if buf.len() < shoff + sh_defs.len() * 64 { buf.resize(shoff + sh_defs.len() * 64, 0); }
    for (i, s) in sh_defs.iter().enumerate() {
        buf[shoff + i * 64..shoff + (i + 1) * 64].copy_from_slice(&enc_shdr(noffs[i], s.1, s.2, s.3, s.4, s.5, s.6, s.7, s.8, s.9));
    }

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = elf::ELFCLASS64; buf[5] = elf::ELFDATA2LSB; buf[6] = 1;
    w16(&mut buf, 16, if cfg.is_pie { elf::ET_DYN } else { elf::ET_EXEC });
    w16(&mut buf, 18, elf::EM_AARCH64); w32(&mut buf, 20, 1); w64(&mut buf, 24, text_va);
    w64(&mut buf, 32, 64); w64(&mut buf, 40, shoff as u64);
    w16(&mut buf, 52, 64); w16(&mut buf, 54, 56); w16(&mut buf, 56, phdrs.len() as u16);
    w16(&mut buf, 58, 64); w16(&mut buf, 60, sh_defs.len() as u16); w16(&mut buf, 62, shstrndx as u16);

    BuiltArm64Elf { bytes: buf, text_va, text_off, got_va, plt_stub_vaddrs }
}

fn find_elf_phdr(buf: &[u8], target: u32) -> Option<(u64, u64, u64)> {
    let (phoff, phnum) = (r64(buf, 32) as usize, r16(buf, 56) as usize);
    (0..phnum).find_map(|i| {
        let o = phoff + i * 56;
        (r32(buf, o) == target).then(|| (r64(buf, o + 8), r64(buf, o + 16), r64(buf, o + 32)))
    })
}

fn find_elf_section(buf: &[u8], target: &str) -> Option<(u64, u64, u64)> {
    let (shoff, shnum, shstr_i) = (r64(buf, 40) as usize, r16(buf, 60) as usize, r16(buf, 62) as usize);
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

fn elf_vaddr_to_off(buf: &[u8], vaddr: u64) -> Option<usize> {
    let (phoff, phnum) = (r64(buf, 32) as usize, r16(buf, 56) as usize);
    (0..phnum).find_map(|i| {
        let o = phoff + i * 56;
        let (ty, off, va, fsz) = (r32(buf, o), r64(buf, o + 8), r64(buf, o + 16), r64(buf, o + 32));
        (ty == elf::PT_LOAD && vaddr >= va && vaddr < va + fsz).then(|| (off + (vaddr - va)) as usize)
    })
}

// ===========================================================================
// Synthetic Windows ARM64 PE32+ (`0xAA64`) & COFF BigObj Builders
// ===========================================================================

fn pe_sec_hdr(name: [u8; 8], vsz: u32, rva: u32, rsz: u32, rptr: u32, ch: u32) -> [u8; 40] {
    let mut h = [0u8; 40];
    h[0..8].copy_from_slice(&name);
    w32(&mut h, 8, vsz); w32(&mut h, 12, rva); w32(&mut h, 16, rsz); w32(&mut h, 20, rptr); w32(&mut h, 36, ch);
    h
}

struct Arm64PeCfg<'a> {
    is_dll: bool,
    dll_chars: u16,
    text: &'a [u8],
    rdata: &'a [u8],
    base_pdata: &'a [(u32, u32)],
    guard_cf_flags: Option<u32>,
    exports: &'a [(&'a str, u32)],
    forwarders: &'a [(&'a str, &'a str)],
    imports: &'a [&'a str],
}

impl Default for Arm64PeCfg<'_> {
    fn default() -> Self {
        Self {
            is_dll: false, dll_chars: 0x0040, text: &[], rdata: &[], base_pdata: &[],
            guard_cf_flags: None, exports: &[], forwarders: &[], imports: &[],
        }
    }
}

struct BuiltArm64Pe {
    bytes: Vec<u8>,
    iat_rvas: Vec<u32>,
}

fn build_arm64_pe64(cfg: &Arm64PeCfg<'_>) -> BuiltArm64Pe {
    let has_idata = !cfg.imports.is_empty();
    let num_secs: u16 = if has_idata { 5 } else { 4 };
    let mut buf = vec![0u8; if has_idata { 0x1000 } else { 0xE00 }];
    buf[0..2].copy_from_slice(b"MZ");
    w32(&mut buf, 0x3C, 0x80);
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    let (fh, oh) = (0x84usize, 0x98usize);
    w16(&mut buf, fh, pe::IMAGE_FILE_MACHINE_ARM64);
    w16(&mut buf, fh + 2, num_secs);
    w16(&mut buf, fh + 16, 240);
    let mut fc = pe::IMAGE_FILE_EXECUTABLE_IMAGE | pe::IMAGE_FILE_LARGE_ADDRESS_AWARE;
    if cfg.is_dll { fc |= pe::IMAGE_FILE_DLL; }
    w16(&mut buf, fh + 18, fc);
    w16(&mut buf, oh, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    w64(&mut buf, oh + 24, 0x0000_0001_4000_0000);
    w32(&mut buf, oh + 32, 0x1000); w32(&mut buf, oh + 36, 0x200);
    w32(&mut buf, oh + 56, if has_idata { 0x6000 } else { 0x5000 });
    w32(&mut buf, oh + 60, 0x400); w16(&mut buf, oh + 70, cfg.dll_chars); w32(&mut buf, oh + 108, 16);

    let set_dir = |b: &mut [u8], idx: usize, rva: u32, sz: u32| {
        w32(b, oh + 112 + idx * 8, rva);
        w32(b, oh + 112 + idx * 8 + 4, sz);
    };
    set_dir(&mut buf, pe::IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x4000, 12);
    if !cfg.base_pdata.is_empty() {
        set_dir(&mut buf, pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION, 0x3000, (cfg.base_pdata.len() * 8) as u32);
        for (i, &(begin_rva, uw)) in cfg.base_pdata.iter().enumerate() {
            w32(&mut buf, 0xA00 + i * 8, begin_rva);
            w32(&mut buf, 0xA00 + i * 8 + 4, uw);
        }
    }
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
        w32(&mut buf, bf + 20, total as u32); w32(&mut buf, bf + 24, total as u32);
        w32(&mut buf, bf + 28, br + frel as u32); w32(&mut buf, bf + 32, br + nrel as u32);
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

    let mut iat_rvas = Vec::new();
    if has_idata {
        set_dir(&mut buf, pe::IMAGE_DIRECTORY_ENTRY_IMPORT, 0x5000, 40);
        let (base_f, base_rva) = (0xE00usize, 0x5000u32);
        w32(&mut buf, base_f, base_rva + 0x40);
        w32(&mut buf, base_f + 12, base_rva + 0xC0);
        w32(&mut buf, base_f + 16, base_rva + 0x80);
        buf[base_f + 0xC0..base_f + 0xCC].copy_from_slice(b"KERNEL32.dll");
        let mut hint_off = 0xD8usize;
        for (i, &imp_name) in cfg.imports.iter().enumerate() {
            let ibn_rva = base_rva + hint_off as u32;
            w64(&mut buf, base_f + 0x40 + i * 8, ibn_rva as u64);
            w64(&mut buf, base_f + 0x80 + i * 8, ibn_rva as u64);
            iat_rvas.push(base_rva + (0x80 + i * 8) as u32);
            buf[base_f + hint_off + 2..base_f + hint_off + 2 + imp_name.len()].copy_from_slice(imp_name.as_bytes());
            hint_off += (2 + imp_name.len() + 2) & !1;
        }
    }

    let default_text = words(&[ARM64_NOP; 64]);
    let text_slice = if cfg.text.is_empty() { &default_text } else { cfg.text };
    let st = oh + 240;
    buf[st..st + 40].copy_from_slice(&pe_sec_hdr(*b".text\0\0\0", text_slice.len().max(0x100) as u32, 0x1000, 0x200, 0x400, 0x6000_0020));
    buf[st + 40..st + 80].copy_from_slice(&pe_sec_hdr(*b".rdata\0\0", 0x400, 0x2000, 0x400, 0x600, 0x4000_0040));
    buf[st + 80..st + 120].copy_from_slice(&pe_sec_hdr(*b".pdata\0\0", (cfg.base_pdata.len() * 8).max(8) as u32, 0x3000, 0x200, 0xA00, 0x4000_0040));
    buf[st + 120..st + 160].copy_from_slice(&pe_sec_hdr(*b".reloc\0\0", 12, 0x4000, 0x200, 0xC00, 0x4200_0040));
    if has_idata {
        buf[st + 160..st + 200].copy_from_slice(&pe_sec_hdr(*b".idata\0\0", 0x200, 0x5000, 0x200, 0xE00, 0xC000_0040));
    }
    buf[0x400..0x400 + text_slice.len()].copy_from_slice(text_slice);
    buf[0x600..0x600 + cfg.rdata.len()].copy_from_slice(cfg.rdata);
    w32(&mut buf, 0xC00, 0x1000);
    w32(&mut buf, 0xC04, 12);
    BuiltArm64Pe { bytes: buf, iat_rvas }
}

fn find_pe_section(buf: &[u8], target: &str) -> Option<(u32, u32, u32, u32)> {
    let pe_off = r32(buf, 0x3C) as usize;
    let (nsecs, opt_sz) = (r16(buf, pe_off + 6) as usize, r16(buf, pe_off + 20) as usize);
    let sec_tbl = pe_off + 24 + opt_sz;
    (0..nsecs).find_map(|i| {
        let o = sec_tbl + i * 40;
        let end = buf[o..o + 8].iter().position(|&b| b == 0).unwrap_or(8);
        (std::str::from_utf8(&buf[o..o + end]).ok() == Some(target))
            .then(|| (r32(buf, o + 8), r32(buf, o + 12), r32(buf, o + 16), r32(buf, o + 20)))
    })
}

fn read_pe_data_dir(buf: &[u8], idx: usize) -> (u32, u32) {
    let dd = r32(buf, 0x3C) as usize + 24 + 112 + idx * 8;
    (r32(buf, dd), r32(buf, dd + 4))
}

fn parse_pe_dir64_relocs(buf: &[u8]) -> Vec<u32> {
    let (reloc_rva, reloc_sz) = read_pe_data_dir(buf, pe::IMAGE_DIRECTORY_ENTRY_BASERELOC);
    if reloc_rva == 0 || reloc_sz == 0 { return Vec::new(); }
    let pe_off = r32(buf, 0x3C) as usize;
    let (nsecs, opt_sz) = (r16(buf, pe_off + 6) as usize, r16(buf, pe_off + 20) as usize);
    let sec_tbl = pe_off + 24 + opt_sz;
    let start = (0..nsecs).find_map(|i| {
        let o = sec_tbl + i * 40;
        let (va, rsz, rptr) = (r32(buf, o + 12), r32(buf, o + 16), r32(buf, o + 20));
        (reloc_rva >= va && reloc_rva < va + rsz).then(|| (rptr + (reloc_rva - va)) as usize)
    }).expect("BASERELOC RVA mapped");
    let slice = &buf[start..start + reloc_sz as usize];
    let (mut out, mut pos) = (Vec::new(), 0usize);
    while pos + 8 <= slice.len() {
        let (page_rva, bsz) = (r32(slice, pos), r32(slice, pos + 4) as usize);
        if bsz < 8 || pos + bsz > slice.len() { break; }
        let mut e = pos + 8;
        while e + 2 <= pos + bsz {
            let raw = r16(slice, e);
            if (raw >> 12) == pe::IMAGE_REL_BASED_DIR64 { out.push(page_rva + (raw & 0x0FFF) as u32); }
            e += 2;
        }
        pos += bsz;
    }
    out
}

fn build_arm64_coff_bigobj(func_name: &str, code: &[u8], reloc: Option<(u32, &str)>) -> Vec<u8> {
    let mut strtab = vec![0u8; 4];
    let add_str = |tbl: &mut Vec<u8>, s: &str| -> [u8; 8] {
        let mut f = [0u8; 8];
        if s.len() <= 8 { f[..s.len()].copy_from_slice(s.as_bytes()); } else {
            let off = tbl.len() as u32;
            tbl.extend_from_slice(s.as_bytes());
            tbl.push(0);
            w32(&mut f, 4, off);
        }
        f
    };
    let data_off = 96u32;
    let reloc_off = data_off + code.len() as u32;
    let nrel = u16::from(reloc.is_some());
    let sym_off = reloc_off + (nrel as u32) * 10;
    let nsym = 1 + u32::from(reloc.is_some());
    let mut out = vec![0u8; 56];
    w16(&mut out, 0, pe::IMAGE_FILE_MACHINE_UNKNOWN);
    w16(&mut out, 2, 0xFFFF); w16(&mut out, 4, 2);
    w16(&mut out, 6, pe::IMAGE_FILE_MACHINE_ARM64);
    out[12..28].copy_from_slice(&pe::ANON_OBJECT_HEADER_BIGOBJ_CLASS_ID.0);
    w32(&mut out, 44, 1); w32(&mut out, 48, sym_off); w32(&mut out, 52, nsym);

    let mut sh = [0u8; 40];
    sh[0..5].copy_from_slice(b".text");
    w32(&mut sh, 16, code.len() as u32); w32(&mut sh, 20, data_off);
    w32(&mut sh, 24, if nrel > 0 { reloc_off } else { 0 }); w16(&mut sh, 32, nrel);
    w32(&mut sh, 36, pe::IMAGE_SCN_CNT_CODE | pe::IMAGE_SCN_MEM_EXECUTE | pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_ALIGN_4BYTES);
    out.extend_from_slice(&sh);
    out.extend_from_slice(code);
    if let Some((roff, _)) = reloc {
        let mut r = [0u8; 10];
        w32(&mut r, 0, roff); w32(&mut r, 4, 1); w16(&mut r, 8, pe::IMAGE_REL_ARM64_BRANCH26);
        out.extend_from_slice(&r);
    }
    let mut s0 = [0u8; 20];
    s0[0..8].copy_from_slice(&add_str(&mut strtab, func_name));
    w32(&mut s0, 12, 1); w16(&mut s0, 16, 0x20); s0[18] = pe::IMAGE_SYM_CLASS_EXTERNAL;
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
// PART 1: Linux AArch64 ELF64 (`aarch64_elf`) Tests
// ===========================================================================

#[test]
fn aarch64_elf_multi_page_sizes_4k_16k_64k_base_prep_and_patch() {
    let dir = temp_dir("elf-pages");
    let delta_o = dir.join("delta.o");
    let delta_code = words(&[movz_w0(42), ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET]);
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &delta_code, 4);
    add_def(&mut obj, b"target_fn", tsec, 0, delta_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    for page_size in [4096u64, 16384u64, 65536u64] {
        let (src, prep, work) = (
            dir.join(format!("app_{page_size}.prev")),
            dir.join(format!("app_{page_size}.prev.prepared")),
            dir.join(format!("app_{page_size}")),
        );
        let built = build_arm64_elf64(&Arm64ElfCfg {
            page_size,
            include_mapping_syms: true,
            text_syms: &[("target_fn", 0x00, 16, elf::STB_GLOBAL), ("other_fn", 0x10, 16, elf::STB_GLOBAL)],
            ..Default::default()
        });
        fs::write(&src, &built.bytes).unwrap();
        assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, page_size as usize, page_size as usize).unwrap());
        assert!(prepared_base_matches_source(&src, &prep));
        assert!(prep.with_extension("prepared.symidx").is_file());

        let prep_bytes = fs::read(&prep).unwrap();
        let (wz_va, wz_off, wz_sz) = find_elf_section(&prep_bytes, ".wz.patch").unwrap();
        let (wd_va, wd_off, wd_sz) = find_elf_section(&prep_bytes, ".wz.data").unwrap();
        assert!(wz_sz >= page_size && wd_sz >= page_size);
        assert_eq!(wz_off % page_size, wz_va % page_size);
        assert_eq!(wd_off % page_size, wd_va % page_size);
        assert_eq!(r32(&prep_bytes, wz_off as usize), ARM64_BRK0);

        let (phoff, phnum) = (r64(&prep_bytes, 32) as usize, r16(&prep_bytes, 56) as usize);
        let mut load_count = 0usize;
        for i in 0..phnum {
            let o = phoff + i * 56;
            if r32(&prep_bytes, o) == elf::PT_LOAD {
                load_count += 1;
                assert_eq!(r64(&prep_bytes, o + 8) % page_size, r64(&prep_bytes, o + 16) % page_size);
                assert_eq!(r64(&prep_bytes, o + 48), page_size);
            }
        }
        assert_eq!(load_count, 5);

        fs::copy(&prep, &work).unwrap();
        match patch_elf_aarch64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap() {
            PatchOutcome::Patched(rep) => assert_eq!((rep.functions_trampolined, rep.functions_patched_in_place), (1, 0)),
            PatchOutcome::Fallback(why) => panic!("page_size={page_size} patch failed: {why}"),
        }
        let patched = fs::read(&work).unwrap();
        let tramp = r32(&patched, built.text_off);
        assert_eq!(tramp & 0xFC00_0000, 0x1400_0000);
        let dest = decode_b26(built.text_va, tramp);
        assert!((wz_va..wz_va + wz_sz).contains(&dest));
        let dest_off = (wz_off + (dest - wz_va)) as usize;
        assert_eq!(&patched[dest_off..dest_off + delta_code.len()], delta_code.as_slice());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_in_place_leaf_near_and_wide_pie_trampolines() {
    let dir = temp_dir("elf-trampolines");

    let near = encode_aarch64_near_trampoline(0x40_1000, 0x40_2000).unwrap();
    assert_eq!(decode_b26(0x40_1000, r32(&near, 0)), 0x40_2000);
    assert!(encode_aarch64_near_trampoline(0x40_1000, 0x40_1000 + (128 << 20)).is_err());

    let lit = encode_aarch64_wide_literal_trampoline(0x0000_7FFF_1234_5678);
    assert_eq!((r32(&lit, 0), r32(&lit, 4), r64(&lit, 8)), (0x5800_0050, 0xD61F_0200, 0x0000_7FFF_1234_5678));

    let ind = encode_aarch64_indirect_slot_trampoline(0x1000, 0x5018).unwrap();
    assert_eq!(decode_adrp_page(0x1000, r32(&ind, 0)), 0x5000);
    assert_eq!((r32(&ind, 4), r32(&ind, 8)), (0xF940_0210 | ((0x18 >> 3) << 10), 0xD61F_0200));

    // In-place leaf patch (8B -> 16B slot, NOP tail padding) & unchanged skip.
    let (src, prep, work, leaf_o) = (dir.join("l.prev"), dir.join("l.prev.prepared"), dir.join("l"), dir.join("l.o"));
    let base_text = words(&[movz_w0(1), ARM64_RET, ARM64_NOP, ARM64_NOP, ARM64_RET, ARM64_NOP, ARM64_NOP, ARM64_NOP]);
    let built = build_arm64_elf64(&Arm64ElfCfg {
        text: &base_text,
        text_syms: &[("leaf_fn", 0x00, 16, elf::STB_GLOBAL), ("next_fn", 0x10, 16, elf::STB_GLOBAL)],
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &words(&[movz_w0(99), ARM64_RET]), 4);
    add_def(&mut obj, b"leaf_fn", tsec, 0, 8, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&leaf_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_aarch64_with_roots(&work, &[leaf_o.as_path()], &["leaf_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!((rep.functions_patched_in_place, rep.functions_trampolined), (1, 0)),
        PatchOutcome::Fallback(why) => panic!("leaf in-place failed: {why}"),
    }
    let after = fs::read(&work).unwrap();
    assert_eq!(
        (r32(&after, built.text_off), r32(&after, built.text_off + 4), r32(&after, built.text_off + 8), r32(&after, built.text_off + 12)),
        (movz_w0(99), ARM64_RET, ARM64_NOP, ARM64_NOP)
    );
    match patch_elf_aarch64_with_roots(&work, &[leaf_o.as_path()], &["leaf_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_unchanged, 1),
        PatchOutcome::Fallback(why) => panic!("unchanged leaf failed: {why}"),
    }

    // PIE wide trampoline (`wide_mode: true`): 12B `ADRP+LDR+BR` via `.wz.data` + `R_AARCH64_RELATIVE` in `DT_RELA`.
    let (psrc, pprep, pwork, wide_o) = (dir.join("p.prev"), dir.join("p.prev.prepared"), dir.join("p"), dir.join("w.o"));
    let pie_built = build_arm64_elf64(&Arm64ElfCfg {
        is_pie: true,
        text_syms: &[("wide_fn", 0x00, 16, elf::STB_GLOBAL)],
        ..Default::default()
    });
    fs::write(&psrc, &pie_built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&psrc, &pprep, 0x4000, 0x2000).unwrap());

    let big_code = words(&[movz_w0(7), ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET]);
    let mut wobj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let wtsec = wobj.section_id(StandardSection::Text);
    wobj.append_section_data(wtsec, &big_code, 4);
    add_def(&mut wobj, b"wide_fn", wtsec, 0, big_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&wide_o, wobj.write().unwrap()).unwrap();

    fs::copy(&pprep, &pwork).unwrap();
    match patch_elf_aarch64_with_options(&pwork, &[wide_o.as_path()], &["wide_fn"], ElfArm64PatchOptions { wide_mode: true, ..Default::default() }).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("PIE wide trampoline failed: {why}"),
    }
    let pp = fs::read(&pwork).unwrap();
    let (i0, i1, i2) = (r32(&pp, pie_built.text_off), r32(&pp, pie_built.text_off + 4), r32(&pp, pie_built.text_off + 8));
    assert_eq!((i0 & 0x9F00_001F, i1 & 0xFFC0_03FF, i2), (0x9000_0010, 0xF940_0210, 0xD61F_0200));
    let slot_va = decode_adrp_page(pie_built.text_va, i0) + ((((i1 >> 10) & 0xFFF) * 8) as u64);
    let (dva, doff, dsz) = find_elf_section(&pp, ".wz.data").unwrap();
    let (pva, _, psz) = find_elf_section(&pp, ".wz.patch").unwrap();
    assert!((dva..dva + dsz).contains(&slot_va));
    let target_va = r64(&pp, (doff + (slot_va - dva)) as usize);
    assert!((pva..pva + psz).contains(&target_va));

    let (dyn_off, _, dyn_sz) = find_elf_phdr(&pp, 2).unwrap();
    let (mut rela_va, mut rela_sz, mut dpos) = (0u64, 0u64, 0usize);
    while dpos + 16 <= dyn_sz as usize {
        let (tag, val) = (r64(&pp, dyn_off as usize + dpos), r64(&pp, dyn_off as usize + dpos + 8));
        if tag == 0 { break; }
        if tag == 7 { rela_va = val; } else if tag == 8 { rela_sz = val; }
        dpos += 16;
    }
    assert!(rela_va >= dva && rela_sz >= 48);
    let rela_off = elf_vaddr_to_off(&pp, rela_va).unwrap();
    let has_rel = (0..(rela_sz as usize / 24)).any(|k| {
        let o = rela_off + k * 24;
        r64(&pp, o) == slot_va && (r64(&pp, o + 8) as u32) == elf::R_AARCH64_RELATIVE && r64(&pp, o + 16) == target_va
    });
    assert!(has_rel, "expected R_AARCH64_RELATIVE for PIE wide trampoline slot");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_relocations_plt_bti_got_relax_and_data() {
    let dir = temp_dir("elf-relocs");
    let (src, prep, work, delta_o) = (dir.join("r.prev"), dir.join("r.prev.prepared"), dir.join("r"), dir.join("relocs.o"));
    let built = build_arm64_elf64(&Arm64ElfCfg {
        text_syms: &[("reloc_fn", 0x00, 16, elf::STB_GLOBAL), ("helper_fn", 0x20, 16, elf::STB_GLOBAL)],
        plt_imports: &["ext_bti_plt", "plt_sym_2"],
        plt_with_bti: true,
        got_globals: &["base_got_global"],
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let code = words(&[
        0x9400_0000, // 0:  BL ext_bti_plt (CALL26)
        0x1400_0000, // 4:  B helper_fn (JUMP26)
        0x9000_0000, // 8:  ADRP X0, .rodata
        0x9100_0000, // 12: ADD X0, X0, .rodata+3
        0x1000_0001, // 16: ADR X1, .rodata
        0x3940_0000, // 20: LDRB W0, [X0, .rodata+1]
        0x7940_0000, // 24: LDRH W0, [X0, .rodata+2]
        0xB940_0000, // 28: LDR W0,  [X0, .rodata+4]
        0xF940_0000, // 32: LDR X0,  [X0, .rodata+8]
        0x3DC0_0000, // 36: LDR Q0,  [X0, .rodata+16]
        0x9000_0002, // 40: ADRP X2, base_got_global
        0xF940_0042, // 44: LDR X2,  [X2, base_got_global]
        0x9000_0003, // 48: ADRP X3, helper_fn (relaxed direct!)
        0xF940_0063, // 52: LDR X3,  [X3, helper_fn] -> ADD X3, X3, #:lo12:helper_fn
        0x9000_0004, // 56: ADRP X4, plt_sym_2 (base GOT JUMP_SLOT)
        0xF940_0084, // 60: LDR X4,  [X4, plt_sym_2]
        ARM64_RET,   // 64: RET
    ]);
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    let rsec = obj.section_id(StandardSection::ReadOnlyData);
    let dsec = obj.add_section(vec![], b".data.rel.ro".to_vec(), SectionKind::ReadOnlyDataWithRel);
    obj.append_section_data(tsec, &code, 4);
    obj.append_section_data(rsec, &[0xAB; 32], 16);
    obj.append_section_data(dsec, &[0u8; 24], 8);
    add_def(&mut obj, b"reloc_fn", tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let rsec_sym = obj.section_symbol(rsec);
    let ext_bti = add_undef(&mut obj, b"ext_bti_plt", SymbolKind::Text);
    let plt_sym_2 = add_undef(&mut obj, b"plt_sym_2", SymbolKind::Text);
    let base_got = add_undef(&mut obj, b"base_got_global", SymbolKind::Data);
    let helper = add_undef(&mut obj, b"helper_fn", SymbolKind::Text);
    for (off, sym, add, r_type) in [
        (0u64, ext_bti, 0i64, elf::R_AARCH64_CALL26),
        (4, helper, 0, elf::R_AARCH64_JUMP26),
        (8, rsec_sym, 0, elf::R_AARCH64_ADR_PREL_PG_HI21),
        (12, rsec_sym, 3, elf::R_AARCH64_ADD_ABS_LO12_NC),
        (16, rsec_sym, 0, elf::R_AARCH64_ADR_PREL_LO21),
        (20, rsec_sym, 1, elf::R_AARCH64_LDST8_ABS_LO12_NC),
        (24, rsec_sym, 2, elf::R_AARCH64_LDST16_ABS_LO12_NC),
        (28, rsec_sym, 4, elf::R_AARCH64_LDST32_ABS_LO12_NC),
        (32, rsec_sym, 8, elf::R_AARCH64_LDST64_ABS_LO12_NC),
        (36, rsec_sym, 16, elf::R_AARCH64_LDST128_ABS_LO12_NC),
        (40, base_got, 0, elf::R_AARCH64_ADR_GOT_PAGE),
        (44, base_got, 0, elf::R_AARCH64_LD64_GOT_LO12_NC),
        (48, helper, 0, elf::R_AARCH64_ADR_GOT_PAGE),
        (52, helper, 0, elf::R_AARCH64_LD64_GOT_LO12_NC),
        (56, plt_sym_2, 0, elf::R_AARCH64_ADR_GOT_PAGE),
        (60, plt_sym_2, 0, elf::R_AARCH64_LD64_GOT_LO12_NC),
    ] {
        add_rel(&mut obj, tsec, off, sym, add, RelocationFlags::Elf { r_type });
    }
    add_rel(&mut obj, dsec, 0, helper, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ABS64 });
    add_rel(&mut obj, dsec, 8, helper, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ABS32 });
    add_rel(&mut obj, dsec, 12, helper, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
    add_rel(&mut obj, dsec, 16, helper, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL64 });
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_aarch64_with_roots(&work, &[delta_o.as_path()], &["reloc_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("AArch64 relocations failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, wz_sz) = find_elf_section(&patched, ".wz.patch").unwrap();
    let (wd_va, wd_off, wd_sz) = find_elf_section(&patched, ".wz.data").unwrap();
    let fn_va = decode_b26(built.text_va, r32(&patched, built.text_off));
    let foff = (wz_off + (fn_va - wz_va)) as usize;
    let helper_va = built.text_va + 0x20;

    assert_eq!(decode_b26(fn_va, r32(&patched, foff)), built.plt_stub_vaddrs[0]);
    assert_eq!(decode_b26(fn_va + 4, r32(&patched, foff + 4)), helper_va);
    let ro_va = decode_adr(fn_va + 16, r32(&patched, foff + 16));
    assert!((wz_va..wz_va + wz_sz).contains(&ro_va));
    assert_eq!(decode_adrp_page(fn_va + 8, r32(&patched, foff + 8)), ro_va & !0xFFF);
    assert_eq!((r32(&patched, foff + 12) >> 10) & 0xFFF, ((ro_va + 3) & 0xFFF) as u32);
    assert_eq!((r32(&patched, foff + 20) >> 10) & 0xFFF, ((ro_va + 1) & 0xFFF) as u32);
    assert_eq!((r32(&patched, foff + 24) >> 10) & 0xFFF, (((ro_va + 2) & 0xFFF) >> 1) as u32);
    assert_eq!((r32(&patched, foff + 28) >> 10) & 0xFFF, (((ro_va + 4) & 0xFFF) >> 2) as u32);
    assert_eq!((r32(&patched, foff + 32) >> 10) & 0xFFF, (((ro_va + 8) & 0xFFF) >> 3) as u32);
    assert_eq!((r32(&patched, foff + 36) >> 10) & 0xFFF, (((ro_va + 16) & 0xFFF) >> 4) as u32);
    let base_got_slot = built.got_va + 16;
    assert_eq!(decode_adrp_page(fn_va + 40, r32(&patched, foff + 40)), base_got_slot & !0xFFF);
    assert_eq!((r32(&patched, foff + 44) >> 10) & 0xFFF, ((base_got_slot & 0xFFF) >> 3) as u32);
    assert_eq!(decode_adrp_page(fn_va + 48, r32(&patched, foff + 48)), helper_va & !0xFFF);
    assert_eq!(r32(&patched, foff + 52), 0x9100_0000 | (((helper_va & 0xFFF) as u32) << 10) | (3 << 5) | 3);
    let sym4_slot = decode_adrp_page(fn_va + 56, r32(&patched, foff + 56))
        + ((((r32(&patched, foff + 60) >> 10) & 0xFFF) * 8) as u64);
    assert_eq!(sym4_slot, built.got_va + 8);

    let relro_va = wd_va;
    assert!(wd_sz >= 24);
    let relro_off = wd_off as usize;
    assert_eq!(r64(&patched, relro_off), helper_va);
    assert_eq!(r32(&patched, relro_off + 8), helper_va as u32);
    assert_eq!((relro_va + 12) as i64 + (r32(&patched, relro_off + 12) as i32) as i64, helper_va as i64);
    assert_eq!((relro_va + 16) as i64 + (r64(&patched, relro_off + 16) as i64), helper_va as i64);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_variant1_tls_tlsle_tlsie_and_tlsdesc_gd_to_le() {
    let dir = temp_dir("elf-tls");
    let (src, prep, work, delta_o) = (dir.join("t.prev"), dir.join("t.prev.prepared"), dir.join("t"), dir.join("tls.o"));
    // Variant I: TCB=16, p_align=32 -> block_off = align_up(16, 32) = 32 -> tpoff = 32 + 0x1_2340 = 0x1_2360.
    let built = build_arm64_elf64(&Arm64ElfCfg {
        text_syms: &[("tls_fn", 0x00, 16, elf::STB_GLOBAL)],
        tls: Some((0x40_2B00, 0x2_0000, 32, &[("tls_big", 0x1_2340)])),
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let code = words(&[
        0x9140_0000, 0x9100_0000, // TLSLE HI12 + LO12_NC
        0x9000_0005, 0xF940_00A5, // TLSIE -> MOVZ/MOVK X5
        0x9000_0000, 0xF940_0001, 0x9100_0000, 0xD63F_0020, // TLSDESC -> NOP; NOP; MOVZ/MOVK X0
        ARM64_RET,
    ]);
    let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    obj.append_section_data(tsec, &code, 4);
    add_def(&mut obj, b"tls_fn", tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let tls_sym = add_undef(&mut obj, b"tls_big", SymbolKind::Tls);
    for (off, r_type) in [
        (0u64, elf::R_AARCH64_TLSLE_ADD_TPREL_HI12),
        (4, elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC),
        (8, elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21),
        (12, elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC),
        (16, elf::R_AARCH64_TLSDESC_ADR_PAGE21),
        (20, elf::R_AARCH64_TLSDESC_LD64_LO12),
        (24, elf::R_AARCH64_TLSDESC_ADD_LO12),
        (28, elf::R_AARCH64_TLSDESC_CALL),
    ] {
        add_rel(&mut obj, tsec, off, tls_sym, 0, RelocationFlags::Elf { r_type });
    }
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_aarch64_with_roots(&work, &[delta_o.as_path()], &["tls_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("AArch64 TLS failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let foff = (wz_off + (decode_b26(built.text_va, r32(&patched, built.text_off)) - wz_va)) as usize;
    assert_eq!(r32(&patched, foff), 0x9140_0000 | (0x12 << 10));
    assert_eq!(r32(&patched, foff + 4), 0x9100_0000 | (0x360 << 10));
    assert_eq!(r32(&patched, foff + 8), 0xD2A0_0000 | (1 << 5) | 5);
    assert_eq!(r32(&patched, foff + 12), 0xF280_0000 | (0x2360 << 5) | 5);
    assert_eq!((r32(&patched, foff + 16), r32(&patched, foff + 20)), (ARM64_NOP, ARM64_NOP));
    assert_eq!(r32(&patched, foff + 24), 0xD2A0_0000 | (1 << 5));
    assert_eq!(r32(&patched, foff + 28), 0xF280_0000 | (0x2360 << 5));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_comdat_weak_dedup_and_live_eh_frame_hdr_with_lsda() {
    let dir = temp_dir("elf-comdat-eh");
    let (src, prep, work, o1p, o2p) = (
        dir.join("e.prev"), dir.join("e.prev.prepared"), dir.join("e"), dir.join("cgu1.o"), dir.join("cgu2.o"),
    );
    let base_cfa = &[0x41u8, 0x0E, 0x10];
    let built = build_arm64_elf64(&Arm64ElfCfg {
        text_syms: &[
            ("comdat_fn", 0x00, 16, elf::STB_GLOBAL),
            ("weak_fn", 0x20, 16, elf::STB_GLOBAL),
            ("eh_fn", 0x40, 16, elf::STB_GLOBAL),
        ],
        eh_fdes: &[(0x00, 16, base_cfa), (0x40, 16, base_cfa)],
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

    let mk = |imm: u16| words(&[movz_w0(imm), ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET]);
    let mut o1 = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let s1c = o1.add_section(vec![], b".text.comdat_fn".to_vec(), SectionKind::Text);
    o1.append_section_data(s1c, &mk(11), 4);
    let sym1c = add_def(&mut o1, b"comdat_fn", s1c, 0, 20, SymbolKind::Text, SymbolScope::Dynamic, false);
    o1.add_comdat(Comdat { kind: ComdatKind::Any, symbol: sym1c, sections: vec![s1c] });
    let s1w = o1.add_section(vec![], b".text.weak_fn".to_vec(), SectionKind::Text);
    o1.append_section_data(s1w, &mk(22), 4);
    add_def(&mut o1, b"weak_fn", s1w, 0, 20, SymbolKind::Text, SymbolScope::Dynamic, true);
    fs::write(&o1p, o1.write().unwrap()).unwrap();

    let mut o2 = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let s2c = o2.add_section(vec![], b".text.comdat_fn".to_vec(), SectionKind::Text);
    o2.append_section_data(s2c, &mk(99), 4);
    let sym2c = add_def(&mut o2, b"comdat_fn", s2c, 0, 20, SymbolKind::Text, SymbolScope::Dynamic, false);
    o2.add_comdat(Comdat { kind: ComdatKind::Any, symbol: sym2c, sections: vec![s2c] });
    let s2w = o2.add_section(vec![], b".text.weak_fn".to_vec(), SectionKind::Text);
    o2.append_section_data(s2w, &mk(77), 4);
    add_def(&mut o2, b"weak_fn", s2w, 0, 20, SymbolKind::Text, SymbolScope::Dynamic, false);

    let s2e = o2.add_section(vec![], b".text.eh_fn".to_vec(), SectionKind::Text);
    o2.append_section_data(s2e, &words(&[movz_w0(55), ARM64_RET]), 4);
    let sym2e = add_def(&mut o2, b"eh_fn", s2e, 0, 8, SymbolKind::Text, SymbolScope::Dynamic, false);
    let lsda = o2.add_section(vec![], b".gcc_except_table.eh_fn".to_vec(), SectionKind::ReadOnlyDataWithRel);
    o2.append_section_data(lsda, &[0xFF, 0xFF, 0x00, 0x00, 0x11, 0x22, 0x33, 0x44], 4);
    let lsda_sym = o2.section_symbol(lsda);
    let (eh_bytes, eh_locs) = build_arm64_eh_frame(&[(0, 8, Some(0), &[0x41, 0x0E, 0x20])], true);
    let eh_sec = o2.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
    o2.append_section_data(eh_sec, &eh_bytes, 8);
    add_rel(&mut o2, eh_sec, eh_locs[0].1 as u64, sym2e, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
    add_rel(&mut o2, eh_sec, eh_locs[0].2.unwrap() as u64, lsda_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
    fs::write(&o2p, o2.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_aarch64_with_roots(&work, &[o1p.as_path(), o2p.as_path()], &["comdat_fn", "weak_fn", "eh_fn"]).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!((rep.functions_trampolined, rep.functions_patched_in_place), (3, 0)),
        PatchOutcome::Fallback(why) => panic!("COMDAT/weak/eh_frame failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, wz_sz) = find_elf_section(&patched, ".wz.patch").unwrap();
    let follow = |off: usize| (wz_off + (decode_b26(built.text_va + off as u64, r32(&patched, built.text_off + off)) - wz_va)) as usize;
    assert_eq!((r32(&patched, follow(0x00)), r32(&patched, follow(0x20)), r32(&patched, follow(0x40))), (movz_w0(11), movz_w0(77), movz_w0(55)));

    let (h_off, h_va, h_sz) = find_elf_phdr(&patched, elf::PT_GNU_EH_FRAME).unwrap();
    assert!((wz_va..wz_va + wz_sz).contains(&h_va));
    let hdr = &patched[h_off as usize..(h_off + h_sz) as usize];
    assert_eq!(&hdr[0..4], &[1, 0x1B, 0x03, 0x3B]);
    let count = r32(hdr, 8) as usize;
    assert_eq!(count, 3);
    let locs: Vec<u64> = (0..count).map(|i| (h_va as i64 + (r32(hdr, 12 + i * 8) as i32) as i64) as u64).collect();
    assert!(locs.windows(2).all(|w| w[0] < w[1]), "unsorted .eh_frame_hdr: {locs:#x?}");
    assert_eq!(read_elf_aarch64_eh_frame_delta(&patched).unwrap().unwrap().fde_count, 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_dw_ref_comdat_eh_hdr_slack_and_long_branch_veneer() {
    let dir = temp_dir("elf-dw-ref-veneer");
    let (src, prep, work, o1p, o2p) = (
        dir.join("big.prev"),
        dir.join("big.prev.prepared"),
        dir.join("big"),
        dir.join("cgu1.o"),
        dir.join("cgu2.o"),
    );
    let base_cfa = &[0x41u8, 0x0E, 0x10];
    // 144 MiB RW BSS gap forces `.wz.patch` past ±128 MiB from `.text`, exercising
    // both wide entry trampolines and 12-byte `ADRP+ADD+BR` long-branch veneers.
    let built = build_arm64_elf64(&Arm64ElfCfg {
        is_pie: true,
        rw_memsz: 0x0900_0000,
        text_syms: &[
            ("fn_a", 0x00, 16, elf::STB_GLOBAL),
            ("fn_b", 0x20, 16, elf::STB_GLOBAL),
            ("far_callee", 0x40, 16, elf::STB_GLOBAL),
            ("rust_eh_personality", 0x60, 16, elf::STB_GLOBAL),
            ("dup_mono_helper", 0x80, 8, elf::STB_LOCAL),
            ("dup_mono_helper", 0x90, 8, elf::STB_LOCAL),
        ],
        eh_fdes: &[(0x00, 16, base_cfa), (0x20, 16, base_cfa)],
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    // Base `PT_GNU_EH_FRAME` is non-empty, so `.wz.patch` must grow above the requested 1 page.
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x1000, 0x4000).unwrap());
    let prep_bytes = fs::read(&prep).unwrap();
    let (wz_va, _, wz_sz) = find_elf_section(&prep_bytes, ".wz.patch").unwrap();
    assert!(wz_sz >= 0x2000, "expected .wz.patch to reserve space for PT_GNU_EH_FRAME, got {wz_sz:#x}");
    assert!(wz_va - built.text_va > (128 << 20), "expected >128 MiB gap, got {:#x}", wz_va - built.text_va);

    let build_dw_ref_obj = |fn_name: &[u8], calls_far: bool| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
        let tsec = obj.add_section(vec![], [b".text.".as_slice(), fn_name].concat(), SectionKind::Text);
        let code = if calls_far {
            words(&[0x9400_0000, 0x9400_0000, movz_w0(7), ARM64_RET, ARM64_NOP])
        } else {
            words(&[movz_w0(9), ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET])
        };
        obj.append_section_data(tsec, &code, 4);
        let fn_sym = add_def(&mut obj, fn_name, tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
        let mut helper_sym = None;
        if calls_far {
            let far_sym = add_undef(&mut obj, b"far_callee", SymbolKind::Text);
            add_rel(&mut obj, tsec, 0, far_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_CALL26 });
            let helper_sec = obj.add_section(vec![], b".text.dup_mono_helper".to_vec(), SectionKind::Text);
            obj.append_section_data(helper_sec, &words(&[movz_w0(3), ARM64_RET]), 4);
            let hsym = add_def(&mut obj, b"dup_mono_helper", helper_sec, 0, 8, SymbolKind::Text, SymbolScope::Compilation, false);
            add_rel(&mut obj, tsec, 4, hsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_CALL26 });
            helper_sym = Some(hsym);
        }
        let dw_sec = obj.add_section(vec![], b".data.DW.ref.rust_eh_personality".to_vec(), SectionKind::Data);
        obj.append_section_data(dw_sec, &[0u8; 8], 8);
        let pers_sym = add_undef(&mut obj, b"rust_eh_personality", SymbolKind::Text);
        add_rel(&mut obj, dw_sec, 0, pers_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ABS64 });
        let dw_sym = add_def(&mut obj, b"DW.ref.rust_eh_personality", dw_sec, 0, 8, SymbolKind::Data, SymbolScope::Dynamic, true);
        obj.add_comdat(Comdat { kind: ComdatKind::Any, symbol: dw_sym, sections: vec![dw_sec] });

        // CIE with `zPR` personality encoding `0x9B` (indirect pcrel sdata4) -> `DW.ref.rust_eh_personality`.
        let mut cie = vec![0, 0, 0, 0, 1, b'z', b'P', b'R', 0, 4, 0x78, 30, 6, 0x9B, 0, 0, 0, 0, 0x1B, 0x0C, 31, 0];
        let pers_rel_off = 4 + 14;
        while !(cie.len() + 4).is_multiple_of(8) { cie.push(0); }
        let mut eh = Vec::new();
        eh.extend_from_slice(&(cie.len() as u32).to_le_bytes());
        eh.extend_from_slice(&cie);
        let push_fde = |eh: &mut Vec<u8>, len: u32| -> usize {
            let fde_start = eh.len();
            let mut fde = Vec::new();
            fde.extend_from_slice(&((fde_start + 4) as u32).to_le_bytes());
            let pc_off = fde_start + 4 + fde.len();
            fde.extend_from_slice(&0i32.to_le_bytes());
            fde.extend_from_slice(&len.to_le_bytes());
            fde.push(0);
            fde.extend_from_slice(&[0x41, 0x0E, 0x20]);
            while !(fde.len() + 4).is_multiple_of(8) { fde.push(0); }
            eh.extend_from_slice(&(fde.len() as u32).to_le_bytes());
            eh.extend_from_slice(&fde);
            pc_off
        };
        let pc_rel_off = push_fde(&mut eh, code.len() as u32);
        let helper_pc_off = helper_sym.map(|_| push_fde(&mut eh, 8));
        eh.extend_from_slice(&0u32.to_le_bytes());

        let eh_sec = obj.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(eh_sec, &eh, 8);
        add_rel(&mut obj, eh_sec, pers_rel_off as u64, dw_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
        add_rel(&mut obj, eh_sec, pc_rel_off as u64, fn_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
        if let (Some(hsym), Some(h_off)) = (helper_sym, helper_pc_off) {
            add_rel(&mut obj, eh_sec, h_off as u64, hsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
        }
        obj.write().unwrap()
    };

    fs::write(&o1p, build_dw_ref_obj(b"fn_a", true)).unwrap();
    fs::write(&o2p, build_dw_ref_obj(b"fn_b", false)).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_elf_aarch64_with_options(
        &work,
        &[o1p.as_path(), o2p.as_path()],
        &["fn_a", "fn_b"],
        ElfArm64PatchOptions { require_unwind: true, ..ElfArm64PatchOptions::default() },
    )
    .unwrap()
    {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("DW.ref COMDAT + veneer patch failed: {why}"),
    }

    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let (wd_va, wd_off, _) = find_elf_section(&patched, ".wz.data").unwrap();
    // `.data.DW.ref.rust_eh_personality` sits at the start of `.wz.data` holding `rust_eh_personality`.
    assert_eq!(r64(&patched, wd_off as usize), built.text_va + 0x60);
    // `fn_a` entry uses a 12-byte ADRP+LDR+BR wide trampoline; follow it to `.wz.patch`,
    // then verify `BL` targets an in-range veneer that decodes to `far_callee` (`text_va + 0x40`).
    let (ti0, ti1) = (r32(&patched, built.text_off), r32(&patched, built.text_off + 4));
    let slot_va = decode_adrp_page(built.text_va, ti0) + ((((ti1 >> 10) & 0xFFF) * 8) as u64);
    let fn_a_va = r64(&patched, (wd_off + (slot_va - wd_va)) as usize);
    let fn_a_off = (wz_off + (fn_a_va - wz_va)) as usize;
    let bl_insn = r32(&patched, fn_a_off);
    assert_eq!(bl_insn & 0xFC00_0000, 0x9400_0000);
    let veneer_va = decode_b26(fn_a_va, bl_insn);
    let veneer_off = (wz_off + (veneer_va - wz_va)) as usize;
    let (vi0, vi1, vi2) = (r32(&patched, veneer_off), r32(&patched, veneer_off + 4), r32(&patched, veneer_off + 8));
    let veneer_target = decode_adrp_page(veneer_va, vi0) + (((vi1 >> 10) & 0xFFF) as u64);
    assert_eq!(veneer_target, built.text_va + 0x40);
    assert_eq!(vi2, 0xD61F_0200); // BR X16
    assert_eq!(read_elf_aarch64_eh_frame_delta(&patched).unwrap().unwrap().fde_count, 3);
    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// PART 2: Windows ARM64 PE32+ (`aarch64_pe`) Tests
// ===========================================================================

#[test]
fn aarch64_pe_base_prep_in_place_leaf_near_and_wide_trampolines() {
    let dir = temp_dir("pe-trampolines");

    let near = encode_pe_arm64_trampoline(0x1_4000_0000, 0x1000, 0x10_0000, 16, false).unwrap();
    assert_eq!((near.bytes.len(), near.dir64_reloc_rva), (4, None));
    assert_eq!(decode_b26(0x1000, r32(&near.bytes, 0)), 0x10_0000);

    let wide = encode_pe_arm64_trampoline(0x1_4000_0000, 0x1000, 0x1000 + (128 << 20), 16, false).unwrap();
    assert_eq!((wide.bytes.len(), wide.dir64_reloc_rva), (16, Some(0x1008)));
    assert_eq!((r32(&wide.bytes, 0), r32(&wide.bytes, 4)), (0x5800_0050, 0xD61F_0200));

    let (src, map, prep, work) = (dir.join("app.exe"), dir.join("app.map"), dir.join("app.prev.prepared"), dir.join("work.exe"));
    let base_text = words(&[movz_w0(1), ARM64_RET, ARM64_NOP, ARM64_NOP, movz_w0(2), ARM64_RET, ARM64_NOP, ARM64_NOP]);
    fs::write(&src, build_arm64_pe64(&Arm64PeCfg { text: &base_text, ..Default::default() }).bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       leaf_fn                    0000000140001000 f   main.obj\n\
         0001:00000010       grow_fn                    0000000140001010 f   main.obj\n\
         0001:00000020       tail_fn                    0000000140001020 f   main.obj\n",
    ).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&src, &map, &prep).unwrap());
    assert!(prepared_base_matches_source(&src, &prep));
    let symidx = prep.with_extension("prepared.symidx");
    let prep_bytes = fs::read(&prep).unwrap();
    let (_, wztxt_rva, _, wztxt_raw) = find_pe_section(&prep_bytes, ".wztxt").unwrap();
    let (_, wzdat_rva, wzdat_rsz, wzdat_raw) = find_pe_section(&prep_bytes, ".wzdat").unwrap();
    assert!(find_pe_section(&prep_bytes, ".wzrel").is_some() && find_pe_section(&prep_bytes, ".wzpda").is_some());
    assert_eq!(r32(&prep_bytes, wztxt_raw as usize), ARM64_BRK0);

    // In-place leaf patch + unchanged skip
    let leaf_o = dir.join("leaf.obj");
    let mut lo = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
    let lt = lo.section_id(StandardSection::Text);
    lo.append_section_data(lt, &words(&[movz_w0(88), ARM64_RET]), 4);
    add_def(&mut lo, b"leaf_fn", lt, 0, 8, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&leaf_o, lo.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    match patch_pe_arm64(&work, &[leaf_o.as_path()], &["leaf_fn"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!((rep.functions_patched_in_place, rep.functions_trampolined), (1, 0)),
        PatchOutcome::Fallback(why) => panic!("PE ARM64 leaf failed: {why}"),
    }
    let after = fs::read(&work).unwrap();
    assert_eq!((r32(&after, 0x400), r32(&after, 0x404), r32(&after, 0x408), r32(&after, 0x40C)), (movz_w0(88), ARM64_RET, ARM64_NOP, ARM64_NOP));
    match patch_pe_arm64(&work, &[leaf_o.as_path()], &["leaf_fn"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_unchanged, 1),
        PatchOutcome::Fallback(why) => panic!("PE ARM64 unchanged failed: {why}"),
    }

    // Near 4B trampoline & Wide 12B ADRP+LDR+BR via `.wzdat` + DIR64 in `.wzrel`
    let grow_o = dir.join("grow.obj");
    let big = words(&[movz_w0(55), ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET]);
    let mut go = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
    let gt = go.section_id(StandardSection::Text);
    go.append_section_data(gt, &big, 4);
    add_def(&mut go, b"grow_fn", gt, 0, big.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&grow_o, go.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_pe_arm64(&work, &[grow_o.as_path()], &["grow_fn"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("PE ARM64 near trampoline failed: {why}"),
    }
    assert_eq!(decode_b26(0x1010, r32(&fs::read(&work).unwrap(), 0x410)), wztxt_rva as u64);

    fs::copy(&prep, &work).unwrap();
    match patch_pe_arm64_with_options(&work, &[grow_o.as_path()], &["grow_fn"], &symidx, PePatchOptions { wide_trampolines: true, ..PePatchOptions::default() }).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("PE ARM64 wide trampoline failed: {why}"),
    }
    let wide_pe = fs::read(&work).unwrap();
    let (wi0, wi1, wi2) = (r32(&wide_pe, 0x410), r32(&wide_pe, 0x414), r32(&wide_pe, 0x418));
    assert_eq!((wi0 & 0x9F00_001F, wi1 & 0xFFC0_03FF, wi2), (0x9000_0010, 0xF940_0210, 0xD61F_0200));
    let slot_rva = (decode_adrp_page(0x1010, wi0) + ((((wi1 >> 10) & 0xFFF) * 8) as u64)) as u32;
    assert!((wzdat_rva..wzdat_rva + wzdat_rsz).contains(&slot_rva));
    assert_eq!(r64(&wide_pe, (wzdat_raw + (slot_rva - wzdat_rva)) as usize), 0x1_4000_0000 + wztxt_rva as u64);
    assert!(parse_pe_dir64_relocs(&wide_pe).contains(&slot_rva));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_pe_all_coff_relocations_and_iat() {
    let dir = temp_dir("pe-relocs");
    let (src, map, prep, work, delta_o) = (
        dir.join("r.exe"), dir.join("r.map"), dir.join("r.prev.prepared"), dir.join("w.exe"), dir.join("relocs.obj"),
    );
    let built = build_arm64_pe64(&Arm64PeCfg { imports: &["ExitProcess"], ..Default::default() });
    fs::write(&src, &built.bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       reloc_fn                   0000000140001000 f   main.obj\n\
         0001:00000020       helper_fn                  0000000140001020 f   main.obj\n",
    ).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let code = words(&[
        0x9400_0000, // 0:  BL helper_fn (BRANCH26)
        0x9000_0000, // 4:  ADRP X0, ro_c1 (PAGEBASE_REL21)
        0x9100_0000, // 8:  ADD X0, X0, ro_c1 (PAGEOFFSET_12A)
        0x3940_0000, // 12: LDRB (shift 0)
        0x7940_0000, // 16: LDRH (shift 1)
        0xB940_0000, // 20: LDR W (shift 2)
        0xF940_0000, // 24: LDR X (shift 3)
        0x3DC0_0000, // 28: LDR Q (shift 4)
        0x9000_0001, // 32: ADRP X1, __imp_ExitProcess
        0xF940_0021, // 36: LDR X1, [X1, __imp_ExitProcess]
        0x9100_0042, // 40: SECREL_HIGH12A
        0x9100_0042, // 44: SECREL_LOW12A
        0xF940_0042, // 48: SECREL_LOW12L
        ARM64_RET,   // 52: RET
    ]);
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
    let tsec = obj.section_id(StandardSection::Text);
    let rsec = obj.section_id(StandardSection::ReadOnlyData);
    obj.append_section_data(tsec, &code, 4);
    obj.append_section_data(rsec, &[0u8; 56], 16);
    add_def(&mut obj, b"reloc_fn", tsec, 0, code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let ro_c1 = add_def(&mut obj, b"ro_c1", rsec, 1, 1, SymbolKind::Data, SymbolScope::Compilation, false);
    let ro_c2 = add_def(&mut obj, b"ro_c2", rsec, 2, 2, SymbolKind::Data, SymbolScope::Compilation, false);
    let ro_c4 = add_def(&mut obj, b"ro_c4", rsec, 4, 4, SymbolKind::Data, SymbolScope::Compilation, false);
    let ro_c8 = add_def(&mut obj, b"ro_c8", rsec, 8, 8, SymbolKind::Data, SymbolScope::Compilation, false);
    let ro_c16 = add_def(&mut obj, b"ro_c16", rsec, 16, 16, SymbolKind::Data, SymbolScope::Compilation, false);
    let helper = add_undef(&mut obj, b"helper_fn", SymbolKind::Text);
    let imp_exit = add_undef(&mut obj, b"__imp_ExitProcess", SymbolKind::Data);
    for (off, sym, typ) in [
        (0u64, helper, pe::IMAGE_REL_ARM64_BRANCH26),
        (4, ro_c1, pe::IMAGE_REL_ARM64_PAGEBASE_REL21),
        (8, ro_c1, pe::IMAGE_REL_ARM64_PAGEOFFSET_12A),
        (12, ro_c1, pe::IMAGE_REL_ARM64_PAGEOFFSET_12L),
        (16, ro_c2, pe::IMAGE_REL_ARM64_PAGEOFFSET_12L),
        (20, ro_c4, pe::IMAGE_REL_ARM64_PAGEOFFSET_12L),
        (24, ro_c8, pe::IMAGE_REL_ARM64_PAGEOFFSET_12L),
        (28, ro_c16, pe::IMAGE_REL_ARM64_PAGEOFFSET_12L),
        (32, imp_exit, pe::IMAGE_REL_ARM64_PAGEBASE_REL21),
        (36, imp_exit, pe::IMAGE_REL_ARM64_PAGEOFFSET_12L),
        (40, helper, pe::IMAGE_REL_ARM64_SECREL_HIGH12A),
        (44, helper, pe::IMAGE_REL_ARM64_SECREL_LOW12A),
        (48, helper, pe::IMAGE_REL_ARM64_SECREL_LOW12L),
    ] {
        add_rel(&mut obj, tsec, off, sym, 0, RelocationFlags::Coff { typ });
    }
    add_rel(&mut obj, rsec, 32, helper, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_ADDR64 });
    add_rel(&mut obj, rsec, 40, helper, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_ADDR32NB });
    add_rel(&mut obj, rsec, 44, helper, -4, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_REL32 });
    add_rel(&mut obj, rsec, 48, helper, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_SECREL });
    add_rel(&mut obj, rsec, 52, helper, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_SECTION });
    fs::write(&delta_o, obj.write().unwrap()).unwrap();

    fs::copy(&prep, &work).unwrap();
    match patch_pe_arm64(&work, &[delta_o.as_path()], &["reloc_fn"], &symidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("PE ARM64 relocs failed: {why}"),
    }
    let pe_out = fs::read(&work).unwrap();
    let (_, wztxt_rva, _, wztxt_raw) = find_pe_section(&pe_out, ".wztxt").unwrap();
    let (_, wzdat_rva, _, wzdat_raw) = find_pe_section(&pe_out, ".wzdat").unwrap();
    let fn_rva = decode_b26(0x1000, r32(&pe_out, 0x400)) as u32;
    let foff = (wztxt_raw + (fn_rva - wztxt_rva)) as usize;
    let (ro_rva, ro_off) = (wzdat_rva, wzdat_raw as usize);

    assert_eq!(decode_b26(fn_rva as u64, r32(&pe_out, foff)), 0x1020);
    assert_eq!(decode_adrp_page((fn_rva + 4) as u64, r32(&pe_out, foff + 4)), (ro_rva & !0xFFF) as u64);
    assert_eq!((r32(&pe_out, foff + 8) >> 10) & 0xFFF, (ro_rva + 1) & 0xFFF);
    assert_eq!((r32(&pe_out, foff + 12) >> 10) & 0xFFF, (ro_rva + 1) & 0xFFF);
    assert_eq!((r32(&pe_out, foff + 16) >> 10) & 0xFFF, ((ro_rva + 2) & 0xFFF) >> 1);
    assert_eq!((r32(&pe_out, foff + 20) >> 10) & 0xFFF, ((ro_rva + 4) & 0xFFF) >> 2);
    assert_eq!((r32(&pe_out, foff + 24) >> 10) & 0xFFF, ((ro_rva + 8) & 0xFFF) >> 3);
    assert_eq!((r32(&pe_out, foff + 28) >> 10) & 0xFFF, ((ro_rva + 16) & 0xFFF) >> 4);

    let iat_rva = built.iat_rvas[0];
    assert_eq!(decode_adrp_page((fn_rva + 32) as u64, r32(&pe_out, foff + 32)), (iat_rva & !0xFFF) as u64);
    assert_eq!((r32(&pe_out, foff + 36) >> 10) & 0xFFF, (iat_rva & 0xFFF) >> 3);
    assert_eq!(r32(&pe_out, foff + 40), 0x9140_0042);
    assert_eq!((r32(&pe_out, foff + 44) >> 10) & 0xFFF, 0x20);
    assert_eq!((r32(&pe_out, foff + 48) >> 10) & 0xFFF, 0x20 >> 3);

    assert_eq!(r64(&pe_out, ro_off + 32), 0x0000_0001_4000_1020);
    assert!(parse_pe_dir64_relocs(&pe_out).contains(&(ro_rva + 32)));
    assert_eq!(r32(&pe_out, ro_off + 40), 0x1020);
    assert_eq!((ro_rva + 44 + 4) as i64 + (r32(&pe_out, ro_off + 44) as i32) as i64, 0x1020i64);
    assert_eq!((r32(&pe_out, ro_off + 48), r16(&pe_out, ro_off + 52)), (0x20, 1));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_pe_8byte_pdata_packed_xdata_sorted_merge_require_unwind_and_double_repatch() {
    let dir = temp_dir("pe-pdata");
    let (src, map, prep, work) = (dir.join("p.exe"), dir.join("p.map"), dir.join("p.prev.prepared"), dir.join("w.exe"));
    let packed_16b: u32 = 1 | (4 << 2);
    fs::write(&src, build_arm64_pe64(&Arm64PeCfg { base_pdata: &[(0x1000, packed_16b), (0x1020, packed_16b)], ..Default::default() }).bytes).unwrap();
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       fn_packed                  0000000140001000 f   main.obj\n\
         0001:00000020       fn_xdata                   0000000140001020 f   main.obj\n\
         0001:00000040       fn_missing_uw              0000000140001040 f   main.obj\n",
    ).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&src, &map, &prep).unwrap());
    let symidx = prep.with_extension("prepared.symidx");

    let build_unwind_delta = |imm: u16| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
        let t1 = obj.add_section(vec![], b".text$mn1".to_vec(), SectionKind::Text);
        let t2 = obj.add_section(vec![], b".text$mn2".to_vec(), SectionKind::Text);
        let psec = obj.add_section(vec![], b".pdata".to_vec(), SectionKind::ReadOnlyData);
        let xsec = obj.add_section(vec![], b".xdata".to_vec(), SectionKind::ReadOnlyData);
        let c1 = words(&[0xA9BF_7BFD, movz_w0(imm), ARM64_NOP, 0xA8C1_7BFD, ARM64_RET]);
        let c2 = words(&[0xA9BF_7BFD, movz_w0(imm + 1), ARM64_NOP, ARM64_NOP, 0xA8C1_7BFD, ARM64_RET]);
        obj.append_section_data(t1, &c1, 4);
        obj.append_section_data(t2, &c2, 4);
        let s1 = add_def(&mut obj, b"fn_packed", t1, 0, c1.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
        let s2 = add_def(&mut obj, b"fn_xdata", t2, 0, c2.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
        obj.append_section_data(xsec, &words(&[6u32 | (1 << 23), 0xE400_0000]), 4);
        let xsym = obj.section_symbol(xsec);
        let mut pdata = vec![0u8; 16];
        w32(&mut pdata, 4, 1 | (5 << 2));
        obj.append_section_data(psec, &pdata, 4);
        add_rel(&mut obj, psec, 0, s1, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_ADDR32NB });
        add_rel(&mut obj, psec, 8, s2, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_ADDR32NB });
        add_rel(&mut obj, psec, 12, xsym, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_ADDR32NB });
        obj.write().unwrap()
    };

    let (d1, d2) = (dir.join("d1.obj"), dir.join("d2.obj"));
    fs::write(&d1, build_unwind_delta(10)).unwrap();
    fs::write(&d2, build_unwind_delta(20)).unwrap();
    fs::copy(&prep, &work).unwrap();
    let strict = PePatchOptions { require_unwind: true, ..PePatchOptions::default() };

    let check_pdata = |pe_bytes: &[u8]| {
        let (exc_rva, exc_sz) = read_pe_data_dir(pe_bytes, pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION);
        let (_, wzpda_rva, _, wzpda_raw) = find_pe_section(pe_bytes, ".wzpda").unwrap();
        let (_, wzdat_rva, wzdat_rsz, _) = find_pe_section(pe_bytes, ".wzdat").unwrap();
        assert_eq!((exc_rva, exc_sz), (wzpda_rva, 32));
        let entries: Vec<(u32, u32)> = (0..4)
            .map(|i| (r32(pe_bytes, wzpda_raw as usize + i * 8), r32(pe_bytes, wzpda_raw as usize + i * 8 + 4)))
            .collect();
        assert!(entries.windows(2).all(|w| w[0].0 < w[1].0), "not strictly sorted: {entries:#x?}");
        assert_ne!(entries[2].1 & 3, 0);
        assert_eq!(entries[3].1 & 3, 0);
        assert!((wzdat_rva..wzdat_rva + wzdat_rsz).contains(&entries[3].1));
    };

    match patch_pe_arm64_with_options(&work, &[d1.as_path()], &["fn_packed", "fn_xdata"], &symidx, strict).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("ARM64 pdata/xdata patch 1 failed: {why}"),
    }
    check_pdata(&fs::read(&work).unwrap());

    // Sequential double re-patch on the ALREADY patched binary must reset `.wzpda`/`.wzrel` cleanly!
    match patch_pe_arm64_with_options(&work, &[d2.as_path()], &["fn_packed", "fn_xdata"], &symidx, strict).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("ARM64 double re-patch failed: {why}"),
    }
    check_pdata(&fs::read(&work).unwrap());

    // `require_unwind: true` fails closed on non-leaf ARM64 function lacking `.pdata`.
    let no_uw = dir.join("no_uw.obj");
    let mut nu = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
    let nt = nu.section_id(StandardSection::Text);
    nu.append_section_data(nt, &words(&[0xA9BF_7BFD, movz_w0(3), 0xA8C1_7BFD, ARM64_RET, ARM64_NOP]), 4);
    add_def(&mut nu, b"fn_missing_uw", nt, 0, 20, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&no_uw, nu.write().unwrap()).unwrap();
    fs::copy(&prep, &work).unwrap();
    let res = patch_pe_arm64_with_options(&work, &[no_uw.as_path()], &["fn_missing_uw"], &symidx, strict).unwrap();
    assert!(matches!(res, PatchOutcome::Fallback(ref m) if m.contains(".pdata")), "got {res:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_pe_bigobj_guard_cf_dll_exports_and_rdata_reuse() {
    let dir = temp_dir("pe-hardening");
    let map = dir.join("b.map");
    fs::write(
        &map,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       target_fn                  0000000140001000 f   main.obj\n\
         0001:00000020       helper_fn                  0000000140001020 f   main.obj\n\
         0002:00000000       PROMOTED_CONST             0000000140002000     main.obj\n",
    ).unwrap();

    let (bsrc, bprep, bwork, big) = (dir.join("big.exe"), dir.join("big.prev.prepared"), dir.join("big_w.exe"), dir.join("big.obj"));
    let base_const = [0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44];
    fs::write(&bsrc, build_arm64_pe64(&Arm64PeCfg { rdata: &base_const, ..Default::default() }).bytes).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&bsrc, &map, &bprep).unwrap());
    let bsymidx = bprep.with_extension("prepared.symidx");
    let big_code = words(&[0x9400_0000, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET]);
    fs::write(&big, build_arm64_coff_bigobj("target_fn", &big_code, Some((0, "helper_fn")))).unwrap();
    fs::copy(&bprep, &bwork).unwrap();
    match patch_pe_arm64(&bwork, &[big.as_path()], &["target_fn"], &bsymidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("ARM64 BigObj failed: {why}"),
    }

    // Identical `.rdata` reuse vs mismatch rejection.
    let mk_rdata = |payload: &[u8]| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
        let (tsec, rsec) = (obj.section_id(StandardSection::Text), obj.section_id(StandardSection::ReadOnlyData));
        let c = words(&[0x9000_0000, 0xF940_0000, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_NOP, ARM64_RET]);
        obj.append_section_data(tsec, &c, 4);
        add_def(&mut obj, b"target_fn", tsec, 0, c.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
        obj.append_section_data(rsec, payload, 8);
        let csym = add_def(&mut obj, b"PROMOTED_CONST", rsec, 0, payload.len() as u64, SymbolKind::Data, SymbolScope::Dynamic, false);
        add_rel(&mut obj, tsec, 0, csym, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_PAGEBASE_REL21 });
        add_rel(&mut obj, tsec, 4, csym, 0, RelocationFlags::Coff { typ: pe::IMAGE_REL_ARM64_PAGEOFFSET_12L });
        obj.write().unwrap()
    };
    let (same_o, diff_o) = (dir.join("same.obj"), dir.join("diff.obj"));
    fs::write(&same_o, mk_rdata(&base_const)).unwrap();
    fs::write(&diff_o, mk_rdata(&[1, 2, 3, 4, 5, 6, 7, 8])).unwrap();
    fs::copy(&bprep, &bwork).unwrap();
    match patch_pe_arm64(&bwork, &[same_o.as_path()], &["target_fn"], &bsymidx).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!((rep.functions_trampolined, rep.patch_segment_bytes), (1, 36)),
        PatchOutcome::Fallback(why) => panic!("identical .rdata reuse failed: {why}"),
    }
    fs::copy(&bprep, &bwork).unwrap();
    let diff_out = patch_pe_arm64(&bwork, &[diff_o.as_path()], &["target_fn"], &bsymidx).unwrap();
    assert!(matches!(diff_out, PatchOutcome::Fallback(ref m) if m.contains("exported .rdata symbol")));

    // GuardCF fail-closed.
    let (gsrc, gprep, gwork) = (dir.join("g.exe"), dir.join("g.prev.prepared"), dir.join("gw.exe"));
    fs::write(
        &gsrc,
        build_arm64_pe64(&Arm64PeCfg {
            dll_chars: 0x0040 | pe::IMAGE_DLLCHARACTERISTICS_GUARD_CF,
            guard_cf_flags: Some(pe::IMAGE_GUARD_CF_INSTRUMENTED),
            ..Default::default()
        }).bytes,
    ).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&gsrc, &map, &gprep).unwrap());
    fs::copy(&gprep, &gwork).unwrap();
    let before = fs::read(&gwork).unwrap();
    let gres = patch_pe_arm64(&gwork, &[big.as_path()], &["target_fn"], &gprep.with_extension("prepared.symidx"));
    assert!(matches!(gres, Err(PatchError::Format(ref m)) if m.contains("GuardCF")));
    assert_eq!(fs::read(&gwork).unwrap(), before);

    // `IMAGE_FILE_DLL` Export Address Table patching without `/MAP` (forwarders skipped).
    let (dsrc, dprep, dwork, dll_o) = (dir.join("m.dll"), dir.join("m.prev.prepared"), dir.join("mw.dll"), dir.join("d.obj"));
    fs::write(
        &dsrc,
        build_arm64_pe64(&Arm64PeCfg {
            is_dll: true,
            exports: &[("dll_api_a", 0x1000), ("dll_api_b", 0x1020)],
            forwarders: &[("fwd_api", "KERNEL32.Sleep")],
            ..Default::default()
        }).bytes,
    ).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&dsrc, &dir.join("absent.map"), &dprep).unwrap());
    let mut dobj = Object::new(BinaryFormat::Coff, Architecture::Aarch64, Endianness::Little);
    let dt = dobj.section_id(StandardSection::Text);
    dobj.append_section_data(dt, &big_code, 4);
    add_def(&mut dobj, b"dll_api_a", dt, 0, big_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&dll_o, dobj.write().unwrap()).unwrap();
    fs::copy(&dprep, &dwork).unwrap();
    match patch_pe_arm64(&dwork, &[dll_o.as_path()], &["dll_api_a"], &dprep.with_extension("prepared.symidx")).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("ARM64 DLL export patch failed: {why}"),
    }
    let _ = fs::remove_dir_all(&dir);
}

// ===========================================================================
// PART 3: Multi-Arch `BaseBinarySymbols` (`symbols.rs`) Tests
// ===========================================================================

#[test]
fn symbols_recognizes_arm64_pe_and_aarch64_elf_binaries() {
    let dir = temp_dir("symbols-arm64");

    // 1. Windows ARM64 PE32+ (`0xAA64`) EXE + DLL
    let (psrc, pmap, pprep) = (dir.join("a.exe"), dir.join("a.map"), dir.join("a.prev.prepared"));
    fs::write(&psrc, build_arm64_pe64(&Arm64PeCfg { imports: &["ExitProcess"], ..Default::default() }).bytes).unwrap();
    fs::write(
        &pmap,
        " Preferred load address is 0000000140000000\n\
         Address         Publics by Value              Rva+Base               Lib:Object\n\
         0001:00000000       arm64_pe_fn                0000000140001000 f   main.obj\n\
         0001:00000010       arm64_pe_tail              0000000140001010 f   main.obj\n",
    ).unwrap();
    assert!(prepare_patchable_pe_arm64_base(&psrc, &pmap, &pprep).unwrap());

    let pe_syms = BaseBinarySymbols::open(&pprep).unwrap();
    assert_eq!((pe_syms.format(), pe_syms.arch(), pe_syms.min_trampoline_bytes()), (ObjectFormat::Coff, Arch::AArch64, 4));
    assert!(pe_syms.has_slack_segment() && pe_syms.contains("arm64_pe_fn") && pe_syms.contains_extern("__imp_ExitProcess"));
    assert!(verify_patchable_symbols(&pe_syms, &["arm64_pe_fn"], &["__imp_ExitProcess"], 4).is_patchable());

    let dll_syms = BaseBinarySymbols::from_bytes(
        build_arm64_pe64(&Arm64PeCfg { is_dll: true, exports: &[("arm64_export", 0x1000)], ..Default::default() }).bytes,
    ).unwrap();
    assert_eq!((dll_syms.format(), dll_syms.arch(), dll_syms.is_dll()), (ObjectFormat::Coff, Arch::AArch64, true));
    assert_eq!(dll_syms.address_of("arm64_export"), Some(0x0000_0001_4000_1000));

    // 2. Linux AArch64 ELF64 (`EM_AARCH64`) with `$x`/`$d` mapping symbols, `.plt`, `.got`, and `WZELFSY1`
    let (esrc, eprep) = (dir.join("e.prev"), dir.join("e.prev.prepared"));
    let built_elf = build_arm64_elf64(&Arm64ElfCfg {
        page_size: 16384,
        include_mapping_syms: true,
        text_syms: &[("arm64_elf_fn", 0x00, 16, elf::STB_GLOBAL), ("arm64_elf_tail", 0x10, 16, elf::STB_GLOBAL)],
        plt_imports: &["puts"],
        plt_with_bti: true,
        got_globals: &["stderr"],
        ..Default::default()
    });
    fs::write(&esrc, &built_elf.bytes).unwrap();

    let unprep_elf = BaseBinarySymbols::open(&esrc).unwrap();
    assert_eq!((unprep_elf.format(), unprep_elf.arch(), unprep_elf.min_trampoline_bytes()), (ObjectFormat::Elf, Arch::AArch64, 4));
    assert!(!unprep_elf.has_slack_segment() && !unprep_elf.is_aliased_text("arm64_elf_fn"));
    assert_eq!(unprep_elf.slot_size_of("arm64_elf_fn"), Some(16));
    assert!(unprep_elf.contains_extern("puts") && unprep_elf.contains_extern("stderr"));

    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&esrc, &eprep, 16384, 16384).unwrap());
    let prep_elf = BaseBinarySymbols::open(&eprep).unwrap();
    assert_eq!((prep_elf.format(), prep_elf.arch(), prep_elf.has_slack_segment()), (ObjectFormat::Elf, Arch::AArch64, true));
    assert!(!prep_elf.is_aliased_text("arm64_elf_fn"));
    assert!(verify_patchable_symbols(&prep_elf, &["arm64_elf_fn"], &["puts", "stderr"], 4).is_patchable());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_multi_object_shared_private_helpers_and_mmap_parity() {
    let dir = temp_dir("elf-multi-priv");
    let (src, prep, work_inplace, work_mmap, o1p, o2p, dup_o2p) = (
        dir.join("m.prev"),
        dir.join("m.prev.prepared"),
        dir.join("m.inplace"),
        dir.join("m.mmap"),
        dir.join("crate_a.o"),
        dir.join("crate_b.o"),
        dir.join("dup_global.o"),
    );
    let base_cfa = &[0x41u8, 0x0E, 0x10];
    let built = build_arm64_elf64(&Arm64ElfCfg {
        is_pie: true,
        text_syms: &[
            ("root_a", 0x00, 16, elf::STB_GLOBAL),
            ("root_b", 0x20, 16, elf::STB_GLOBAL),
            ("shared_priv", 0x40, 8, elf::STB_LOCAL),
            ("shared_priv", 0x50, 8, elf::STB_LOCAL),
        ],
        eh_fdes: &[(0x00, 16, base_cfa), (0x20, 16, base_cfa)],
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x4000, 0x4000).unwrap());

    let build_crate_obj = |root_name: &[u8], priv_imm: u16| -> Vec<u8> {
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
        let rsec = obj.add_section(vec![], [b".text.".as_slice(), root_name].concat(), SectionKind::Text);
        // A named call and a section-relative tail jump must reach the same local helper.
        let rcode = words(&[0x9400_0000, 0x9000_0001, 0xF940_0021, 0x1400_0000, ARM64_NOP]);
        obj.append_section_data(rsec, &rcode, 4);
        let rsym = add_def(&mut obj, root_name, rsec, 0, rcode.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);

        let hsec = obj.add_section(vec![], b".text.shared_priv".to_vec(), SectionKind::Text);
        let hcode = words(&[movz_w0(priv_imm), ARM64_RET]);
        obj.append_section_data(hsec, &hcode, 4);
        let hsym = add_def(&mut obj, b"shared_priv", hsec, 0, hcode.len() as u64, SymbolKind::Text, SymbolScope::Compilation, false);

        add_rel(&mut obj, rsec, 0, hsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_CALL26 });
        add_rel(&mut obj, rsec, 4, hsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ADR_GOT_PAGE });
        add_rel(&mut obj, rsec, 8, hsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_LD64_GOT_LO12_NC });
        let helper_section = obj.section_symbol(hsec);
        add_rel(&mut obj, rsec, 12, helper_section, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_JUMP26 });

        let (eh_bytes, eh_locs) = build_arm64_eh_frame(
            &[(0, rcode.len() as u32, None, &[0x41, 0x0E, 0x20]), (0, hcode.len() as u32, None, &[0x41, 0x0E, 0x10])],
            false,
        );
        let eh_sec = obj.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(eh_sec, &eh_bytes, 8);
        add_rel(&mut obj, eh_sec, eh_locs[0].1 as u64, rsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
        add_rel(&mut obj, eh_sec, eh_locs[1].1 as u64, hsym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_PREL32 });
        obj.write().unwrap()
    };

    fs::write(&o1p, build_crate_obj(b"root_a", 11)).unwrap();
    fs::write(&o2p, build_crate_obj(b"root_b", 22)).unwrap();
    fs::write(&dup_o2p, build_crate_obj(b"root_a", 33)).unwrap();

    // 1. Patch into a fresh destination (mmap + copy_file_range + pwrite) AND in-place (Owned Vec),
    //    asserting 100% byte-for-byte parity between the two paths.
    let symidx = prep.with_extension("prepared.symidx");
    match patch_elf_aarch64_into(
        &prep,
        &work_mmap,
        &[o1p.as_path(), o2p.as_path()],
        &["root_a", "root_b"],
        Some(&symidx),
        ElfArm64PatchOptions { require_unwind: true, ..Default::default() },
    ).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("multi-object shared private helper patch failed: {why}"),
    }
    fs::copy(&prep, &work_inplace).unwrap();
    match patch_elf_aarch64_with_options(
        &work_inplace,
        &[o1p.as_path(), o2p.as_path()],
        &["root_a", "root_b"],
        ElfArm64PatchOptions { require_unwind: true, ..Default::default() },
    ).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
        PatchOutcome::Fallback(why) => panic!("in-place multi-object patch failed: {why}"),
    }
    let patched = fs::read(&work_mmap).unwrap();
    assert_eq!(patched, fs::read(&work_inplace).unwrap(), "mmap+pwrite output diverged from owned buffer");

    // 2. Verify `root_a` calls object 0's `shared_priv` (`movz w0, #11`) and `root_b` calls
    //    object 1's `shared_priv` (`movz w0, #22`) at distinct `.wz.patch` addresses.
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let root_a_va = decode_b26(built.text_va, r32(&patched, built.text_off));
    let root_b_va = decode_b26(built.text_va + 0x20, r32(&patched, built.text_off + 0x20));
    let call_a = decode_b26(root_a_va, r32(&patched, (wz_off + (root_a_va - wz_va)) as usize));
    let call_b = decode_b26(root_b_va, r32(&patched, (wz_off + (root_b_va - wz_va)) as usize));
    assert_ne!(call_a, call_b, "two objects' private helpers must get distinct addresses");
    for (root, helper) in [(root_a_va, call_a), (root_b_va, call_b)] {
        let pc = root + 12;
        let jump = r32(&patched, (wz_off + (pc - wz_va)) as usize);
        assert_eq!(jump >> 26, 0b000101);
        assert_eq!(decode_b26(pc, jump), helper);
    }
    assert_eq!(r32(&patched, (wz_off + (call_a - wz_va)) as usize), movz_w0(11));
    assert_eq!(r32(&patched, (wz_off + (call_b - wz_va)) as usize), movz_w0(22));

    // 3. Verify `.eh_frame_hdr` registers distinct FDEs for BOTH roots AND BOTH private helpers.
    let (h_off, h_va, h_sz) = find_elf_phdr(&patched, elf::PT_GNU_EH_FRAME).unwrap();
    let hdr = &patched[h_off as usize..(h_off + h_sz) as usize];
    let count = r32(hdr, 8) as usize;
    let locs: Vec<u64> = (0..count).map(|i| (h_va as i64 + (r32(hdr, 12 + i * 8) as i32) as i64) as u64).collect();
    for expected in [root_a_va, root_b_va, call_a, call_b] {
        assert!(locs.contains(&expected), "missing .eh_frame_hdr entry for {expected:#x} in {locs:#x?}");
    }

    // 4. Duplicate global/root definitions across objects still fail closed.
    let dup = patch_elf_aarch64_into(
        &prep,
        &dir.join("m.dup"),
        &[o1p.as_path(), dup_o2p.as_path()],
        &["root_a"],
        Some(&symidx),
        ElfArm64PatchOptions::default(),
    ).unwrap();
    assert!(matches!(dup, PatchOutcome::Fallback(ref m) if m.contains("duplicate function definition `root_a`")), "got {dup:?}");

    // Local functions cannot be treated as private when explicitly requested as
    // patch roots or when the caller supplies no root list.
    for roots in [&["root_a", "root_b", "shared_priv"][..], &[]] {
        fs::copy(&prep, &work_inplace).unwrap();
        let outcome = patch_elf_aarch64_with_roots(&work_inplace, &[&o1p, &o2p], roots).unwrap();
        assert!(matches!(outcome, PatchOutcome::Fallback(ref m) if m.contains("duplicate function definition `shared_priv`")), "got {outcome:?}");
        assert_eq!(fs::read(&work_inplace).unwrap(), fs::read(&prep).unwrap());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_elf_demand_archive_pruning_base_cutoff_and_mutable_fail_closed() {
    use wz_patcher::DemandObject;
    use wz_patcher::aarch64_elf::patch_elf_aarch64_into_with_demand;

    let dir = temp_dir("elf-demand-pull");
    let (src, prep, work, primary_o, override_o) = (
        dir.join("app.prev"),
        dir.join("app.prev.prepared"),
        dir.join("app"),
        dir.join("main.o"),
        dir.join("override.o"),
    );
    let built = build_arm64_elf64(&Arm64ElfCfg {
        is_pie: true,
        text_syms: &[
            ("root_main", 0x00, 16, elf::STB_GLOBAL),
            ("live_base_fn", 0x20, 16, elf::STB_GLOBAL),
        ],
        ..Default::default()
    });
    fs::write(&src, &built.bytes).unwrap();
    assert!(prepare_patchable_elf_aarch64_base_with_sizes(&src, &prep, 0x8000, 0x4000).unwrap());

    // Primary delta: `root_main` calls `dead_lib_fn` via both CALL26 and GOT load.
    let mut main_obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let m_sec = main_obj.add_section(vec![], b".text.root_main".to_vec(), SectionKind::Text);
    let m_code = words(&[0x9400_0000, 0x9000_0000, 0xF940_0000, ARM64_RET, ARM64_NOP]);
    main_obj.append_section_data(m_sec, &m_code, 4);
    add_def(&mut main_obj, b"root_main", m_sec, 0, m_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    let dead_u = add_undef(&mut main_obj, b"dead_lib_fn", SymbolKind::Text);
    add_rel(&mut main_obj, m_sec, 0, dead_u, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_CALL26 });
    add_rel(&mut main_obj, m_sec, 4, dead_u, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ADR_GOT_PAGE });
    add_rel(&mut main_obj, m_sec, 8, dead_u, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_LD64_GOT_LO12_NC });
    fs::write(&primary_o, main_obj.write().unwrap()).unwrap();

    // Demand `.rcgu.o` member containing:
    // - `dead_lib_fn`: calls `live_base_fn` (already in base `.text`!) + reads `.rodata.tag`
    // - `live_base_fn`: touches `.bss.argv_global` (must be skipped by base-symbol cutoff!)
    // - `direct_mut_fn`: touches `.data.mut_global` (ignored when pulling `dead_lib_fn`, fails closed if requested)
    let mut dem = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let ro_sec = dem.add_section(vec![], b".rodata.tag".to_vec(), SectionKind::ReadOnlyData);
    dem.append_section_data(ro_sec, b"1 MiB\0\0\0", 8);
    let ro_sym = dem.section_symbol(ro_sec);

    let bss_sec = dem.add_section(vec![], b".bss.argv_global".to_vec(), SectionKind::UninitializedData);
    dem.append_section_bss(bss_sec, 8, 8);
    let bss_sym = add_def(&mut dem, b"argv_global", bss_sec, 0, 8, SymbolKind::Data, SymbolScope::Compilation, false);

    let data_sec = dem.add_section(vec![], b".data.mut_global".to_vec(), SectionKind::Data);
    dem.append_section_data(data_sec, &[1, 2, 3, 4, 5, 6, 7, 8], 8);
    let data_sym = add_def(&mut dem, b"mut_global", data_sec, 0, 8, SymbolKind::Data, SymbolScope::Compilation, false);

    let live_sec = dem.add_section(vec![], b".text.live_base_fn".to_vec(), SectionKind::Text);
    let live_code = words(&[0x9000_0000, ARM64_RET]);
    dem.append_section_data(live_sec, &live_code, 4);
    let live_sym = add_def(&mut dem, b"live_base_fn", live_sec, 0, live_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut dem, live_sec, 0, bss_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ADR_PREL_PG_HI21 });

    let dead_sec = dem.add_section(vec![], b".text.dead_lib_fn".to_vec(), SectionKind::Text);
    let dead_code = words(&[0x9400_0000, 0x9000_0000, movz_w0(42), ARM64_RET]);
    dem.append_section_data(dead_sec, &dead_code, 4);
    add_def(&mut dem, b"dead_lib_fn", dead_sec, 0, dead_code.len() as u64, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut dem, dead_sec, 0, live_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_CALL26 });
    add_rel(&mut dem, dead_sec, 4, ro_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ADR_PREL_PG_HI21 });

    let mut_sec = dem.add_section(vec![], b".text.direct_mut_fn".to_vec(), SectionKind::Text);
    dem.append_section_data(mut_sec, &words(&[0x9000_0000, ARM64_RET]), 4);
    add_def(&mut dem, b"direct_mut_fn", mut_sec, 0, 8, SymbolKind::Text, SymbolScope::Dynamic, false);
    add_rel(&mut dem, mut_sec, 0, data_sym, 0, RelocationFlags::Elf { r_type: elf::R_AARCH64_ADR_PREL_PG_HI21 });
    let dem_bytes = dem.write().unwrap();

    // 1. Pulling `dead_lib_fn` succeeds: ignores unreachable `.data.mut_global`, stops BFS at
    //    base `live_base_fn` (avoiding `.bss.argv_global`), and calls base `live_base_fn` directly.
    let symidx = prep.with_extension("prepared.symidx");
    let d_req = [DemandObject { label: "libcore.rlib(cgu.o)", bytes: &dem_bytes, requested_syms: &["dead_lib_fn"] }];
    match patch_elf_aarch64_into_with_demand(
        &prep, &work, &[primary_o.as_path()], &d_req, &["root_main"], Some(&symidx), ElfArm64PatchOptions::default(),
    ).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("demand archive patch failed: {why}"),
    }
    let patched = fs::read(&work).unwrap();
    let (wz_va, wz_off, _) = find_elf_section(&patched, ".wz.patch").unwrap();
    let main_va = decode_b26(built.text_va, r32(&patched, built.text_off));
    let dead_va = decode_b26(main_va, r32(&patched, (wz_off + (main_va - wz_va)) as usize));
    let dead_file_off = (wz_off + (dead_va - wz_va)) as usize;
    assert_eq!(decode_b26(dead_va, r32(&patched, dead_file_off)), built.text_va + 0x20, "dead_lib_fn must call base live_base_fn");
    assert_eq!(r32(&patched, dead_file_off + 8), movz_w0(42));

    // 2. Requesting `direct_mut_fn` fails closed on reachable mutable `.data`.
    let d_bad = [DemandObject { label: "libcore.rlib(cgu.o)", bytes: &dem_bytes, requested_syms: &["direct_mut_fn"] }];
    let bad = patch_elf_aarch64_into_with_demand(
        &prep, &dir.join("app.bad"), &[primary_o.as_path()], &d_bad, &["root_main"], Some(&symidx), ElfArm64PatchOptions::default(),
    ).unwrap();
    assert!(matches!(bad, PatchOutcome::Fallback(ref m) if m.contains("mutable/TLS")), "got {bad:?}");

    // 3. Primary delta override of `dead_lib_fn` takes precedence over the demand member copy.
    let mut ov = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
    let ov_sec = ov.add_section(vec![], b".text.dead_lib_fn".to_vec(), SectionKind::Text);
    ov.append_section_data(ov_sec, &words(&[movz_w0(99), ARM64_RET]), 4);
    add_def(&mut ov, b"dead_lib_fn", ov_sec, 0, 8, SymbolKind::Text, SymbolScope::Dynamic, false);
    fs::write(&override_o, ov.write().unwrap()).unwrap();
    let work_ov = dir.join("app.ov");
    match patch_elf_aarch64_into_with_demand(
        &prep, &work_ov, &[override_o.as_path(), primary_o.as_path()], &d_req, &["root_main"], Some(&symidx), ElfArm64PatchOptions::default(),
    ).unwrap() {
        PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
        PatchOutcome::Fallback(why) => panic!("primary override with demand failed: {why}"),
    }
    let patched_ov = fs::read(&work_ov).unwrap();
    let (ov_va, ov_off, _) = find_elf_section(&patched_ov, ".wz.patch").unwrap();
    let ov_main = decode_b26(built.text_va, r32(&patched_ov, built.text_off));
    let ov_dead = decode_b26(ov_main, r32(&patched_ov, (ov_off + (ov_main - ov_va)) as usize));
    assert_eq!(r32(&patched_ov, (ov_off + (ov_dead - ov_va)) as usize), movz_w0(99));

    let _ = fs::remove_dir_all(&dir);
}
