//! Regression test suite for Wave 2B Defects #9–#12:
//! - Defect #9 (`rmeta_loader.rs`): zero panics on crafted/overflowing ELF64, Mach-O 64,
//!   and `ar` archive inputs (including the exact `e_shoff = u64::MAX - 10` reproducer).
//! - Defect #10 (`delta_compile.rs`): fail-closed `.wz-delta-abi.json` ABI/layout/signature/
//!   inline-body sidecar verification, external data symbol verification, slack-capacity
//!   overflow rejection, and active registered pipeline emitter dispatch.
//! - Defect #12 (`bin/whizzlerd_v2.rs`): `0700` socket parent dir + `0600` Unix socket,
//!   bounded request line reader rejecting >16 MiB newline-free floods without OOM,
//!   plain-text `ERROR ...\n` responses for malformed control commands / invalid JSON /
//!   unsupported `protocol_version`, §4.3 `PING` keep-alive semantics, and `incremental_dir`.
//!
//! (Defect #11 `CapturedStdio` panic-safe `Drop` and FD-leak prevention is tested directly
//! in `src/bin/whizzlerd_v2.rs` unit tests so internal `CapturedStdio` is exercised directly.)

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_middle;

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rustc_driver::{Callbacks, Compilation};
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;

use wz_ir::builder::ModuleBuilder;
use wz_ir::{CallingConv, DataSection, Module, verify_module};
use wz_patcher::BaseBinarySymbols;
use wz_target::{Abi, Arch, Os, TargetSpec};

use rustc_codegen_whizzler_v2::cx::WzModule;
use rustc_codegen_whizzler_v2::delta_compile::{
    DeltaAbiFingerprint, DeltaCompileReport, DeltaFallbackReason, MAX_INLINE_FANOUT,
    compute_crate_abi_fingerprint, delta_abi_sidecar_path, record_delta_abi_baseline,
    try_compile_delta, try_compile_delta_with_reason, verify_abi_fingerprint,
    verify_delta_module_against_symbols, verify_delta_wz_module_against_symbols,
    verify_emitted_delta_fits_slack,
};
#[cfg(unix)]
use rustc_codegen_whizzler_v2::delta_compile::invalidate_delta_abi_baseline;
use rustc_codegen_whizzler_v2::driver::{
    CodegenEmitter, EmitOptions, ModuleOptimizer, NoopOptimizer, WzCodegenBackend,
    WzIrObjectEmitter, register_pipeline, registered_pipeline,
};
use rustc_codegen_whizzler_v2::rmeta_loader::{
    extract_rlib_metadata_slice, find_ar_member, find_object_section,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_mir_reg_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Short per-test root directly under `/tmp` for Unix socket tests: macOS's default
/// `TMPDIR` (`/var/folders/...`) pushes socket paths past the 104-byte `sun_path` limit.
#[cfg(unix)]
fn short_socket_root(tag: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(format!("/tmp/wzd-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create short socket root");
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn target_x86_64_linux() -> TargetSpec {
    TargetSpec::from_parts(Arch::X86_64, Os::Linux, Abi::Gnu).unwrap()
}

fn build_ar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        let mut hdr = [b' '; 60];
        let nb = name.as_bytes();
        hdr[..nb.len().min(16)].copy_from_slice(&nb[..nb.len().min(16)]);
        let sz = format!("{}", data.len());
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58] = b'`';
        hdr[59] = b'\n';
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
    }
    out
}

fn resolve_nightly_sysroot() -> String {
    Command::new("rustup")
        .args(["run", "nightly-2026-11-13", "rustc", "--print", "sysroot"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .expect("resolve nightly-2026-11-13 sysroot")
}

// ===========================================================================
// Defect #9: `rmeta_loader.rs` zero-panic malformed ELF64 / Mach-O 64 / ar
// ===========================================================================

#[test]
fn rmeta_loader_exact_reproducer_elf64_e_shoff_u64_max_minus_10_inside_ar() {
    // Exact 64-byte crafted ELF64 with `e_shoff = u64::MAX - 10` wrapped inside an `ar` archive.
    let mut elf = vec![0u8; 64];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[40..48].copy_from_slice(&(u64::MAX - 10).to_le_bytes()); // e_shoff
    elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf[60..62].copy_from_slice(&2u16.to_le_bytes()); // e_shnum
    elf[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx

    assert!(
        find_object_section(&elf, ".rmeta").is_err(),
        "crafted ELF64 with e_shoff = u64::MAX - 10 must return Err, never panic"
    );

    let archive = build_ar_archive(&[("lib.rmeta", &elf)]);
    let res = extract_rlib_metadata_slice(Path::new("crafted_e_shoff.rlib"), &archive);
    assert!(
        res.is_err(),
        "crafted ELF64 inside ar archive must return Err, never panic"
    );
}

#[test]
fn rmeta_loader_rejects_malformed_elf64_overflows_without_panicking() {
    // Case 1: `e_shentsize = u16::MAX`, `e_shnum = u16::MAX`, huge `e_shoff`
    let mut elf1 = vec![0u8; 64];
    elf1[0..4].copy_from_slice(b"\x7fELF");
    elf1[4] = 2;
    elf1[5] = 1;
    elf1[40..48].copy_from_slice(&(u64::MAX - 100).to_le_bytes());
    elf1[58..60].copy_from_slice(&u16::MAX.to_le_bytes());
    elf1[60..62].copy_from_slice(&u16::MAX.to_le_bytes());
    elf1[62..64].copy_from_slice(&1u16.to_le_bytes());
    assert!(find_object_section(&elf1, ".rmeta").is_err());

    // Case 2: Valid ELF64 shstrtab header, but section `sh_offset = u64::MAX - 4`, `sh_size = u64::MAX`
    let shstrtab = b"\0.rmeta\0.shstrtab\0";
    let shoff = 128usize;
    let mut elf2 = vec![0u8; shoff + 3 * 64];
    elf2[0..4].copy_from_slice(b"\x7fELF");
    elf2[4] = 2;
    elf2[5] = 1;
    elf2[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    elf2[58..60].copy_from_slice(&64u16.to_le_bytes());
    elf2[60..62].copy_from_slice(&3u16.to_le_bytes());
    elf2[62..64].copy_from_slice(&2u16.to_le_bytes());
    elf2[64..64 + shstrtab.len()].copy_from_slice(shstrtab);

    // Section 1: `.rmeta` with overflowing `sh_offset` and `sh_size = u64::MAX`.
    let s1 = shoff + 64;
    elf2[s1..s1 + 4].copy_from_slice(&1u32.to_le_bytes()); // ".rmeta"
    elf2[s1 + 24..s1 + 32].copy_from_slice(&(u64::MAX - 4).to_le_bytes());
    elf2[s1 + 32..s1 + 40].copy_from_slice(&u64::MAX.to_le_bytes());

    // Section 2: valid `.shstrtab`
    let s2 = shoff + 128;
    elf2[s2..s2 + 4].copy_from_slice(&8u32.to_le_bytes());
    elf2[s2 + 24..s2 + 32].copy_from_slice(&64u64.to_le_bytes());
    elf2[s2 + 32..s2 + 40].copy_from_slice(&(shstrtab.len() as u64).to_le_bytes());

    assert!(find_object_section(&elf2, ".rmeta").is_err());

    // Case 3: `shstrtab` itself has `sh_offset = u64::MAX - 2`, `sh_size = u64::MAX`.
    let mut elf3 = elf2.clone();
    elf3[s2 + 24..s2 + 32].copy_from_slice(&(u64::MAX - 2).to_le_bytes());
    elf3[s2 + 32..s2 + 40].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(find_object_section(&elf3, ".rmeta").is_err());
}

#[test]
fn rmeta_loader_rejects_malformed_macho64_overflows_without_panicking() {
    // Case 1: `ncmds = u32::MAX` (must fail fast without looping or panicking)
    let mut m1 = vec![0u8; 32];
    m1[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    m1[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(find_object_section(&m1, ".rmeta").is_err());

    // Case 2: `cmdsize = u32::MAX`
    let mut m2 = vec![0u8; 40];
    m2[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    m2[16..20].copy_from_slice(&1u32.to_le_bytes());
    m2[32..36].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    m2[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(find_object_section(&m2, ".rmeta").is_err());

    // Case 3: `LC_SEGMENT_64` with `nsects = u32::MAX`
    let mut m3 = vec![0u8; 32 + 72];
    m3[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    m3[16..20].copy_from_slice(&1u32.to_le_bytes());
    m3[32..36].copy_from_slice(&0x19u32.to_le_bytes());
    m3[36..40].copy_from_slice(&72u32.to_le_bytes());
    m3[32 + 64..32 + 68].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(find_object_section(&m3, ".rmeta").is_err());

    // Case 4: `LC_SEGMENT_64` with matching `__rmeta` section whose `size = u64::MAX`, `file_off = u32::MAX`
    let mut m4 = vec![0u8; 32 + 72 + 80];
    m4[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    m4[16..20].copy_from_slice(&1u32.to_le_bytes());
    m4[32..36].copy_from_slice(&0x19u32.to_le_bytes());
    m4[36..40].copy_from_slice(&152u32.to_le_bytes());
    m4[32 + 64..32 + 68].copy_from_slice(&1u32.to_le_bytes());
    let sect = 32 + 72;
    m4[sect..sect + 7].copy_from_slice(b"__rmeta");
    m4[sect + 40..sect + 48].copy_from_slice(&u64::MAX.to_le_bytes());
    m4[sect + 48..sect + 52].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(find_object_section(&m4, ".rmeta").is_err());
}

#[test]
fn rmeta_loader_rejects_malformed_ar_archives_without_panicking() {
    // Huge decimal member size (`9999999999`)
    let mut ar1 = b"!<arch>\n".to_vec();
    let mut hdr = [b' '; 60];
    hdr[..9].copy_from_slice(b"lib.rmeta");
    hdr[48..58].copy_from_slice(b"9999999999");
    hdr[58] = b'`';
    hdr[59] = b'\n';
    ar1.extend_from_slice(&hdr);
    assert!(find_ar_member(&ar1, b"lib.rmeta").is_none());

    // BSD extended name length exceeding payload
    let mut ar2 = b"!<arch>\n".to_vec();
    let mut hdr2 = [b' '; 60];
    hdr2[..13].copy_from_slice(b"#1/9999999999");
    hdr2[48..49].copy_from_slice(b"4");
    hdr2[58] = b'`';
    hdr2[59] = b'\n';
    ar2.extend_from_slice(&hdr2);
    ar2.extend_from_slice(b"abcd");
    assert!(find_ar_member(&ar2, b"lib.rmeta").is_none());

    // GNU string table with out-of-bounds `/999999999` lookup
    let ar3 = build_ar_archive(&[("//", b"foo.o/\n"), ("/999999999", b"data")]);
    assert!(find_ar_member(&ar3, b"lib.rmeta").is_none());
}

// ===========================================================================
// Defect #10: `delta_compile.rs` extern_data, slack overflow, ABI sidecar,
//             fail-closed structural checks, and active pipeline emitter
// ===========================================================================

/// Builds a minimal valid ELF64 x86-64 image with a prepared `.wz.patch` slack segment
/// of `slack_size` bytes, text function `good_fn`, and rodata symbol `KNOWN_STATIC`.
fn build_minimal_prepared_elf64(slack_size: usize) -> Vec<u8> {
    let shstrtab = b"\0.text\0.rodata\0.wz.patch\0.symtab\0.strtab\0.shstrtab\0";
    let strtab = b"\0good_fn\0KNOWN_STATIC\0";

    let text_off: usize = 0x1000;
    let text_size: usize = 64;
    let rodata_off: usize = 0x1100;
    let rodata_size: usize = 16;
    let patch_off: usize = 0x2000;
    let symtab_off: usize = patch_off + slack_size;
    let symtab_size: usize = 3 * 24;
    let strtab_off: usize = symtab_off + symtab_size;
    let shstrtab_off: usize = strtab_off + strtab.len();
    let shoff: usize = (shstrtab_off + shstrtab.len() + 7) & !7;
    let total_len = shoff + 7 * 64;

    let mut buf = vec![0u8; total_len];

    // ELF64 header
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // 64-bit
    buf[5] = 1; // LE
    buf[6] = 1; // version
    buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&(text_off as u64).to_le_bytes()); // e_entry
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    buf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum
    buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    buf[60..62].copy_from_slice(&7u16.to_le_bytes()); // e_shnum
    buf[62..64].copy_from_slice(&6u16.to_le_bytes()); // e_shstrndx

    // Program header 0: PT_LOAD covering 0..0x2000 (RX)
    let p0 = 64;
    buf[p0..p0 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    buf[p0 + 4..p0 + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R|PF_X
    buf[p0 + 8..p0 + 16].copy_from_slice(&0u64.to_le_bytes());
    buf[p0 + 16..p0 + 24].copy_from_slice(&0u64.to_le_bytes());
    buf[p0 + 24..p0 + 32].copy_from_slice(&0u64.to_le_bytes());
    buf[p0 + 32..p0 + 40].copy_from_slice(&0x2000u64.to_le_bytes());
    buf[p0 + 40..p0 + 48].copy_from_slice(&0x2000u64.to_le_bytes());
    buf[p0 + 48..p0 + 56].copy_from_slice(&0x1000u64.to_le_bytes());

    // Program header 1: PT_LOAD for `.wz.patch`
    let p1 = 64 + 56;
    buf[p1..p1 + 4].copy_from_slice(&1u32.to_le_bytes());
    buf[p1 + 4..p1 + 8].copy_from_slice(&5u32.to_le_bytes());
    buf[p1 + 8..p1 + 16].copy_from_slice(&(patch_off as u64).to_le_bytes());
    buf[p1 + 16..p1 + 24].copy_from_slice(&(patch_off as u64).to_le_bytes());
    buf[p1 + 24..p1 + 32].copy_from_slice(&(patch_off as u64).to_le_bytes());
    buf[p1 + 32..p1 + 40].copy_from_slice(&(slack_size as u64).to_le_bytes());
    buf[p1 + 40..p1 + 48].copy_from_slice(&(slack_size as u64).to_le_bytes());
    buf[p1 + 48..p1 + 56].copy_from_slice(&0x1000u64.to_le_bytes());

    // `.text` body: NOPs + ret
    buf[text_off..text_off + text_size].fill(0x90);
    buf[text_off + 31] = 0xC3;
    // `.rodata`
    buf[rodata_off..rodata_off + 8].copy_from_slice(&42u64.to_le_bytes());
    // `.wz.patch` filled with int3
    buf[patch_off..patch_off + slack_size].fill(0xCC);

    // `.symtab` entries: [0]=null, [1]=good_fn, [2]=KNOWN_STATIC
    let sym1 = symtab_off + 24;
    buf[sym1..sym1 + 4].copy_from_slice(&1u32.to_le_bytes()); // "good_fn"
    buf[sym1 + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    buf[sym1 + 6..sym1 + 8].copy_from_slice(&1u16.to_le_bytes()); // .text
    buf[sym1 + 8..sym1 + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
    buf[sym1 + 16..sym1 + 24].copy_from_slice(&32u64.to_le_bytes());

    let sym2 = symtab_off + 48;
    buf[sym2..sym2 + 4].copy_from_slice(&9u32.to_le_bytes()); // "KNOWN_STATIC"
    buf[sym2 + 4] = (1 << 4) | 1; // STB_GLOBAL | STT_OBJECT
    buf[sym2 + 6..sym2 + 8].copy_from_slice(&2u16.to_le_bytes()); // .rodata
    buf[sym2 + 8..sym2 + 16].copy_from_slice(&(rodata_off as u64).to_le_bytes());
    buf[sym2 + 16..sym2 + 24].copy_from_slice(&8u64.to_le_bytes());

    buf[strtab_off..strtab_off + strtab.len()].copy_from_slice(strtab);
    buf[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(shstrtab);

    let write_shdr = |buf: &mut [u8],
                      idx: usize,
                      name: u32,
                      ty: u32,
                      flags: u64,
                      addr: u64,
                      off: usize,
                      size: usize,
                      link: u32,
                      info: u32,
                      align: u64,
                      entsize: u64| {
        let s = shoff + idx * 64;
        buf[s..s + 4].copy_from_slice(&name.to_le_bytes());
        buf[s + 4..s + 8].copy_from_slice(&ty.to_le_bytes());
        buf[s + 8..s + 16].copy_from_slice(&flags.to_le_bytes());
        buf[s + 16..s + 24].copy_from_slice(&addr.to_le_bytes());
        buf[s + 24..s + 32].copy_from_slice(&(off as u64).to_le_bytes());
        buf[s + 32..s + 40].copy_from_slice(&(size as u64).to_le_bytes());
        buf[s + 40..s + 44].copy_from_slice(&link.to_le_bytes());
        buf[s + 44..s + 48].copy_from_slice(&info.to_le_bytes());
        buf[s + 48..s + 56].copy_from_slice(&align.to_le_bytes());
        buf[s + 56..s + 64].copy_from_slice(&entsize.to_le_bytes());
    };

    // shstrtab offsets: "\0.text\0.rodata\0.wz.patch\0.symtab\0.strtab\0.shstrtab\0"
    // 1: .text, 7: .rodata, 15: .wz.patch, 25: .symtab, 33: .strtab, 41: .shstrtab
    write_shdr(
        &mut buf,
        1,
        1,
        1,
        6,
        text_off as u64,
        text_off,
        text_size,
        0,
        0,
        16,
        0,
    );
    write_shdr(
        &mut buf,
        2,
        7,
        1,
        2,
        rodata_off as u64,
        rodata_off,
        rodata_size,
        0,
        0,
        8,
        0,
    );
    write_shdr(
        &mut buf,
        3,
        15,
        1,
        6,
        patch_off as u64,
        patch_off,
        slack_size,
        0,
        0,
        16,
        0,
    );
    write_shdr(
        &mut buf,
        4,
        25,
        2,
        0,
        0,
        symtab_off,
        symtab_size,
        5,
        1,
        8,
        24,
    );
    write_shdr(
        &mut buf,
        5,
        33,
        3,
        0,
        0,
        strtab_off,
        strtab.len(),
        0,
        0,
        1,
        0,
    );
    write_shdr(
        &mut buf,
        6,
        41,
        3,
        0,
        0,
        shstrtab_off,
        shstrtab.len(),
        0,
        0,
        1,
        0,
    );

    buf
}

fn make_trivial_good_fn_module() -> Module {
    let mut mb = ModuleBuilder::new(target_x86_64_linux());
    let fid = mb.declare_function("good_fn", vec![], vec![], CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
        fb.finish();
    }
    let m = mb.finish();
    assert_eq!(verify_module(&m), Ok(()));
    m
}

#[test]
fn delta_compile_fails_closed_on_missing_extern_data_and_slack_overflow() {
    let elf_bytes = build_minimal_prepared_elf64(0x1000); // 4096-byte slack segment
    let base = BaseBinarySymbols::from_bytes(elf_bytes).expect("parse prepared ELF64");
    assert!(base.has_slack_segment());
    assert_eq!(base.slack_capacity(), 0x1000);
    assert!(base.contains("good_fn"));
    assert!(base.contains_extern("KNOWN_STATIC"));

    // 1. Missing external data symbol in `WzModule::extern_data` MUST fail closed!
    let mut ir_missing_data = make_trivial_good_fn_module();
    let missing_did = ir_missing_data.add_data_object(
        "MISSING_EXTERNAL_STATIC",
        8,
        DataSection::Data,
        Vec::new(),
    );
    let mut wz_missing =
        WzModule::from_ir("delta_missing_data".to_string(), ir_missing_data.clone());
    wz_missing.extern_data.insert(missing_did);

    match verify_delta_wz_module_against_symbols(&wz_missing, &base) {
        Err(DeltaFallbackReason::SymbolNotPatchable(rep)) => {
            assert!(
                rep.unresolved_externs
                    .contains(&"MISSING_EXTERNAL_STATIC".to_string()),
                "expected missing extern_data symbol in unresolved_externs, got {rep:?}"
            );
            assert!(!rep.is_patchable());
        }
        other => panic!("expected SymbolsNotPatchable for missing extern_data, got {other:?}"),
    }

    // Also verify the `&Module` entrypoint catches implicit external data declarations!
    match verify_delta_module_against_symbols(&ir_missing_data, &base) {
        Err(DeltaFallbackReason::SymbolNotPatchable(rep)) => {
            assert!(
                rep.unresolved_externs
                    .contains(&"MISSING_EXTERNAL_STATIC".to_string()),
                "expected implicit extern data in unresolved_externs, got {rep:?}"
            );
        }
        other => panic!("expected SymbolsNotPatchable for implicit extern data, got {other:?}"),
    }

    // 2. Present external data symbol (`KNOWN_STATIC`) passes cleanly!
    let mut ir_present_data = make_trivial_good_fn_module();
    let known_did =
        ir_present_data.add_data_object("KNOWN_STATIC", 8, DataSection::Rodata, Vec::new());
    let mut wz_present = WzModule::from_ir("delta_ok".to_string(), ir_present_data);
    wz_present.extern_data.insert(known_did);
    let ok_rep = verify_delta_wz_module_against_symbols(&wz_present, &base)
        .expect("known extern_data and small function should verify cleanly");
    assert!(ok_rep.is_patchable());

    // 3. Defined rodata exceeding `base.slack_capacity()` (8192B > 4096B) MUST fail closed!
    let mut ir_oversized = make_trivial_good_fn_module();
    ir_oversized.add_data_object("BIG_RODATA", 16, DataSection::Rodata, vec![0xAB; 8192]);
    let wz_oversized = WzModule::from_ir("delta_big".to_string(), ir_oversized.clone());

    match verify_delta_wz_module_against_symbols(&wz_oversized, &base) {
        Err(DeltaFallbackReason::SymbolNotPatchable(rep)) => {
            assert!(
                rep.unpatchable
                    .iter()
                    .any(|(_, reason)| reason.contains("exceeds slack capacity")),
                "expected slack overflow reason, got {rep:?}"
            );
            assert!(!rep.is_patchable());
        }
        other => panic!("expected SymbolsNotPatchable on slack overflow, got {other:?}"),
    }

    // 4. Emitted bytes exceeding slack capacity MUST also fail closed in `verify_emitted_delta_fits_slack`!
    let mut rep_after_emit = ok_rep.clone();
    let oversized_emitted = vec![0x90u8; 5000];
    match verify_emitted_delta_fits_slack(&oversized_emitted, &base, &mut rep_after_emit) {
        Err(DeltaFallbackReason::SymbolNotPatchable(rep)) => {
            assert!(
                rep.unpatchable
                    .iter()
                    .any(|(_, reason)| reason.contains("exceeds slack capacity")),
                "expected emitted slack overflow reason, got {rep:?}"
            );
        }
        other => panic!("expected SymbolsNotPatchable for oversized emitted bytes, got {other:?}"),
    }
}

/// Restores the process-wide pipeline to exactly what was registered before the test
/// swapped it (captured with `registered_pipeline()` when the guard is created).
/// Tests that call `register_pipeline` hold `PIPELINE_TEST_LOCK` and install this guard.
struct PipelineRestoreGuard {
    saved: Option<(Arc<dyn ModuleOptimizer>, Arc<dyn CodegenEmitter>)>,
}

impl PipelineRestoreGuard {
    fn save() -> Self {
        Self {
            saved: Some(registered_pipeline()),
        }
    }
}

impl Drop for PipelineRestoreGuard {
    fn drop(&mut self) {
        if let Some((optimizer, emitter)) = self.saved.take() {
            register_pipeline(optimizer, emitter);
        }
    }
}

/// Serializes tests that swap the process-wide pipeline via `register_pipeline`.
static PIPELINE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn pipeline_restore_guard_restores_the_exact_previous_pipeline() {
    let _lock = PIPELINE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let addr = |o: &Arc<dyn ModuleOptimizer>, e: &Arc<dyn CodegenEmitter>| {
        (Arc::as_ptr(o).cast::<()>(), Arc::as_ptr(e).cast::<()>())
    };
    let (o0, e0) = registered_pipeline();
    {
        let _restore = PipelineRestoreGuard::save();
        let (o1, e1): (Arc<dyn ModuleOptimizer>, Arc<dyn CodegenEmitter>) =
            (Arc::new(NoopOptimizer), Arc::new(WzIrObjectEmitter));
        register_pipeline(Arc::clone(&o1), Arc::clone(&e1));
        let (cur_o, cur_e) = registered_pipeline();
        assert_eq!(
            addr(&cur_o, &cur_e),
            addr(&o1, &e1),
            "getter must return the swapped pipeline"
        );
    }
    let (o2, e2) = registered_pipeline();
    assert_eq!(
        addr(&o2, &e2),
        addr(&o0, &e0),
        "guard must restore the exact previous pipeline"
    );
}

/// Everything the spy observed on its last `emit_wz_object` call.
#[derive(Default, Debug)]
struct SpyObservation {
    wz_object_calls: usize,
    ir_only_calls: usize,
    /// `(name, defined byte length)` of every data object listed in `WzModule::extern_data`.
    extern_data: Vec<(String, usize)>,
    /// Names of every data object in the module (extern or defined).
    all_data: Vec<String>,
}

/// Opt-in test emitter: records exactly what the delta path hands to the emitter and
/// either fails like the real "no machine-code backend" emitter or returns a stub object.
struct SpyEmitter {
    seen: Arc<std::sync::Mutex<SpyObservation>>,
    succeed: bool,
}

impl CodegenEmitter for SpyEmitter {
    fn name(&self) -> &'static str {
        "spy-delta-emitter"
    }

    fn emit_object(
        &self,
        _module: &Module,
        _target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        // The delta path must never use the IR-only entry point (it drops `extern_data`).
        self.seen.lock().unwrap().ir_only_calls += 1;
        Err("spy: IR-only emit_object must not be used by delta_compile".to_string())
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        _target: &TargetSpec,
        _opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        let mut seen = self.seen.lock().unwrap();
        seen.wz_object_calls += 1;
        seen.extern_data = module
            .ir
            .data_objects
            .iter()
            .filter(|d| module.extern_data.contains(&d.id))
            .map(|d| (d.name.clone(), d.bytes.len()))
            .collect();
        seen.all_data = module
            .ir
            .data_objects
            .iter()
            .map(|d| d.name.clone())
            .collect();
        if self.succeed {
            Ok(vec![0u8; 64])
        } else {
            Err("no machine-code backend registered (spy)".to_string())
        }
    }
}

/// Builds a minimal prepared ELF64 base (host architecture) whose `.text` defines every
/// name in `names` as a 32-byte global function, plus a `.wz.patch` slack section.
fn build_prepared_elf64_with_symbols(slack_size: usize, names: &[String]) -> Vec<u8> {
    let e_machine: u16 = if cfg!(target_arch = "aarch64") {
        183
    } else {
        62
    };
    let shstrtab = b"\0.text\0.wz.patch\0.symtab\0.strtab\0.shstrtab\0";
    let mut strtab = vec![0u8];
    let mut name_offs = Vec::with_capacity(names.len());
    for n in names {
        name_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(n.as_bytes());
        strtab.push(0);
    }

    let text_off: usize = 0x1000;
    let text_size: usize = (names.len().max(1)) * 32;
    let patch_off: usize = (text_off + text_size + 0xFFF) & !0xFFF;
    let symtab_off: usize = patch_off + slack_size;
    let symtab_size: usize = (names.len() + 1) * 24;
    let strtab_off: usize = symtab_off + symtab_size;
    let shstrtab_off: usize = strtab_off + strtab.len();
    let shoff: usize = (shstrtab_off + shstrtab.len() + 7) & !7;
    let mut buf = vec![0u8; shoff + 6 * 64];

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    buf[16..18].copy_from_slice(&3u16.to_le_bytes());
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[24..32].copy_from_slice(&(text_off as u64).to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes());
    buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes());
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&2u16.to_le_bytes());
    buf[58..60].copy_from_slice(&64u16.to_le_bytes());
    buf[60..62].copy_from_slice(&6u16.to_le_bytes());
    buf[62..64].copy_from_slice(&5u16.to_le_bytes());

    let phdr = |buf: &mut [u8], at: usize, off: usize, size: usize| {
        buf[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        buf[at + 4..at + 8].copy_from_slice(&5u32.to_le_bytes());
        for field in [8usize, 16, 24] {
            buf[at + field..at + field + 8].copy_from_slice(&(off as u64).to_le_bytes());
        }
        buf[at + 32..at + 40].copy_from_slice(&(size as u64).to_le_bytes());
        buf[at + 40..at + 48].copy_from_slice(&(size as u64).to_le_bytes());
        buf[at + 48..at + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    };
    phdr(&mut buf, 64, 0, patch_off);
    phdr(&mut buf, 64 + 56, patch_off, slack_size);

    for chunk in buf[text_off..text_off + text_size].chunks_mut(4) {
        chunk.copy_from_slice(&[0x1f, 0x20, 0x03, 0xd5]);
    }
    buf[patch_off..patch_off + slack_size].fill(0);

    for (i, &noff) in name_offs.iter().enumerate() {
        let sym = symtab_off + (i + 1) * 24;
        buf[sym..sym + 4].copy_from_slice(&noff.to_le_bytes());
        buf[sym + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        buf[sym + 6..sym + 8].copy_from_slice(&1u16.to_le_bytes()); // .text
        buf[sym + 8..sym + 16].copy_from_slice(&((text_off + i * 32) as u64).to_le_bytes());
        buf[sym + 16..sym + 24].copy_from_slice(&32u64.to_le_bytes());
    }
    buf[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
    buf[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(shstrtab);

    #[allow(clippy::too_many_arguments)]
    fn shdr(
        buf: &mut [u8],
        shoff: usize,
        idx: usize,
        name: u32,
        ty: u32,
        flags: u64,
        off: usize,
        size: usize,
        link: u32,
        info: u32,
        align: u64,
        entsize: u64,
    ) {
        let s = shoff + idx * 64;
        let addr = if flags & 2 != 0 { off as u64 } else { 0 };
        buf[s..s + 4].copy_from_slice(&name.to_le_bytes());
        buf[s + 4..s + 8].copy_from_slice(&ty.to_le_bytes());
        buf[s + 8..s + 16].copy_from_slice(&flags.to_le_bytes());
        buf[s + 16..s + 24].copy_from_slice(&addr.to_le_bytes());
        buf[s + 24..s + 32].copy_from_slice(&(off as u64).to_le_bytes());
        buf[s + 32..s + 40].copy_from_slice(&(size as u64).to_le_bytes());
        buf[s + 40..s + 44].copy_from_slice(&link.to_le_bytes());
        buf[s + 44..s + 48].copy_from_slice(&info.to_le_bytes());
        buf[s + 48..s + 56].copy_from_slice(&align.to_le_bytes());
        buf[s + 56..s + 64].copy_from_slice(&entsize.to_le_bytes());
    }
    // shstrtab offsets: 1 .text, 7 .wz.patch, 17 .symtab, 25 .strtab, 33 .shstrtab
    shdr(
        &mut buf, shoff, 1, 1, 1, 6, text_off, text_size, 0, 0, 16, 0,
    );
    shdr(
        &mut buf, shoff, 2, 7, 1, 6, patch_off, slack_size, 0, 0, 16, 0,
    );
    shdr(
        &mut buf,
        shoff,
        3,
        17,
        2,
        0,
        symtab_off,
        symtab_size,
        4,
        1,
        8,
        24,
    );
    shdr(
        &mut buf,
        shoff,
        4,
        25,
        3,
        0,
        strtab_off,
        strtab.len(),
        0,
        0,
        1,
        0,
    );
    shdr(
        &mut buf,
        shoff,
        5,
        33,
        3,
        0,
        shstrtab_off,
        shstrtab.len(),
        0,
        0,
        1,
        0,
    );
    buf
}

enum DeltaProbeMode {
    RecordBaseline(PathBuf),
    TryDelta {
        delta_dir: PathBuf,
        changed_files: Vec<PathBuf>,
        base_binary: Option<PathBuf>,
    },
    /// Exercises the public `Option`-returning `try_compile_delta` wrapper.
    TryDeltaLegacy {
        delta_dir: PathBuf,
        changed_files: Vec<PathBuf>,
        base_binary: Option<PathBuf>,
    },
}

struct DeltaProbeCallbacks {
    mode: DeltaProbeMode,
    /// Stand-in artifact a recorded baseline is bound to (probes stop after analysis,
    /// so rustc never rewrites it).
    artifact: PathBuf,
    recorded_fp: Option<DeltaAbiFingerprint>,
    current_fp: Option<DeltaAbiFingerprint>,
    delta_result: Option<Result<DeltaCompileReport, DeltaFallbackReason>>,
    legacy_result: Option<Result<Option<DeltaCompileReport>, String>>,
}

impl Callbacks for DeltaProbeCallbacks {
    fn config(&mut self, config: &mut interface::Config) {
        config.make_codegen_backend = Some(Box::new(|_sess| Box::new(WzCodegenBackend::new())));
    }

    fn after_analysis<'tcx>(
        &mut self,
        _compiler: &interface::Compiler,
        tcx: TyCtxt<'tcx>,
    ) -> Compilation {
        self.current_fp = Some(compute_crate_abi_fingerprint(tcx));
        match &self.mode {
            DeltaProbeMode::RecordBaseline(dir) => {
                let fp = record_delta_abi_baseline(tcx, dir, std::slice::from_ref(&self.artifact))
                    .expect("record delta ABI baseline");
                self.recorded_fp = Some(fp);
            }
            DeltaProbeMode::TryDelta {
                delta_dir,
                changed_files,
                base_binary,
            } => {
                self.delta_result = Some(try_compile_delta_with_reason(
                    tcx,
                    delta_dir,
                    changed_files,
                    base_binary.as_deref(),
                ));
            }
            DeltaProbeMode::TryDeltaLegacy {
                delta_dir,
                changed_files,
                base_binary,
            } => {
                self.legacy_result = Some(try_compile_delta(
                    tcx,
                    delta_dir,
                    changed_files,
                    base_binary.as_deref(),
                ));
            }
        }
        Compilation::Stop
    }
}

fn run_delta_probe(
    sysroot: &str,
    src_path: &Path,
    out_rlib: &Path,
    mode: DeltaProbeMode,
) -> DeltaProbeCallbacks {
    run_delta_probe_with_args(sysroot, src_path, out_rlib, &[], mode)
}

fn run_delta_probe_with_args(
    sysroot: &str,
    src_path: &Path,
    out_rlib: &Path,
    extra_args: &[&str],
    mode: DeltaProbeMode,
) -> DeltaProbeCallbacks {
    let mut args = vec![
        "rustc".to_string(),
        "--crate-type=lib".to_string(),
        "--crate-name=delta_probe_crate".to_string(),
        "--edition=2024".to_string(),
        "--sysroot".to_string(),
        sysroot.to_string(),
    ];
    args.extend(extra_args.iter().map(|a| a.to_string()));
    args.extend([
        src_path.to_str().unwrap().to_string(),
        "-o".to_string(),
        out_rlib.to_str().unwrap().to_string(),
    ]);
    if matches!(mode, DeltaProbeMode::RecordBaseline(_)) && !out_rlib.exists() {
        fs::write(out_rlib, b"stand-in baseline artifact").unwrap();
    }
    let mut cb = DeltaProbeCallbacks {
        mode,
        artifact: out_rlib.to_path_buf(),
        recorded_fp: None,
        current_fp: None,
        delta_result: None,
        legacy_result: None,
    };
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_driver::compiler_entrypoint(&args, &mut cb);
    });
    assert_eq!(
        status,
        std::process::ExitCode::SUCCESS,
        "rustc analysis probe failed for {}",
        src_path.display()
    );
    cb
}

/// Re-binds the baseline in `delta_dir` to its current artifacts plus `bases`. Probes
/// stop after analysis and never link, so this stands in for a full compile whose own
/// linked outputs include those bases (as a bin crate's output is its own base); it
/// never models binding a base the recording compile did not produce.
fn bind_baseline_to(delta_dir: &Path, bases: &[&Path]) {
    let mut fp = DeltaAbiFingerprint::load_from_dir(delta_dir).expect("baseline to rebind");
    let mut paths: Vec<PathBuf> = fp.artifacts.iter().map(|a| a.path.clone()).collect();
    paths.extend(bases.iter().map(|p| p.to_path_buf()));
    fp.bind_artifacts(&paths).unwrap();
    fp.save_to_dir(delta_dir).unwrap();
}

fn try_delta(
    sysroot: &str,
    src: &Path,
    rlib: &Path,
    dir: &Path,
    base: Option<&Path>,
) -> DeltaProbeCallbacks {
    run_delta_probe(
        sysroot,
        src,
        rlib,
        DeltaProbeMode::TryDelta {
            delta_dir: dir.to_path_buf(),
            changed_files: vec![src.to_path_buf()],
            base_binary: base.map(Path::to_path_buf),
        },
    )
}

#[test]
fn delta_compile_abi_sidecar_rejects_structural_changes_and_uses_active_pipeline() {
    let _pipeline_lock = PIPELINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard(unique_temp_dir("delta_abi"));
    let sysroot = resolve_nightly_sysroot();
    let src_path = tmp.0.join("lib.rs");
    let out_rlib = tmp.0.join("libdelta_probe.rlib");
    let delta_dir = tmp.0.join("delta");
    let empty_delta_dir = tmp.0.join("delta_no_baseline");

    let baseline_src = r#"
#[repr(C)]
pub struct LayoutBox {
    pub a: i32,
    pub b: i32,
}

#[inline]
pub fn inlined_helper(x: i64) -> i64 {
    x + 1
}

pub const MAGIC: i64 = 7;
pub static GLOBAL_VAL: i64 = 11;

pub fn generic_id<T>(x: T) -> T {
    x
}

#[unsafe(no_mangle)]
pub extern "C" fn target_fn(x: i64) -> i64 {
    inlined_helper(x) + MAGIC + GLOBAL_VAL
}
"#;
    fs::write(&src_path, baseline_src).unwrap();

    // 1. Without a `.wz-delta-abi.json` baseline sidecar, delta compile MUST fail closed!
    let cb_missing = try_delta(&sysroot, &src_path, &out_rlib, &empty_delta_dir, None);
    assert!(
        matches!(
            cb_missing.delta_result.unwrap(),
            Err(DeltaFallbackReason::BaselineUnavailable(_))
        ),
        "delta compile without baseline ABI sidecar must fail closed"
    );

    // 2. Persist baseline `.wz-delta-abi.json`.
    let cb_base = run_delta_probe(
        &sysroot,
        &src_path,
        &out_rlib,
        DeltaProbeMode::RecordBaseline(delta_dir.clone()),
    );
    let baseline_fp = cb_base.recorded_fp.expect("baseline fingerprint");
    assert!(
        delta_dir.join(".wz-delta-abi.json").is_file(),
        "expected .wz-delta-abi.json sidecar to be written"
    );

    // 3. Body-only edit to `target_fn` (with extra blank lines shifting spans!).
    let body_only_src = r#"
#[repr(C)]
pub struct LayoutBox {
    pub a: i32,
    pub b: i32,
}



#[inline]
pub fn inlined_helper(x: i64) -> i64 {
    x + 1
}

pub const MAGIC: i64 = 7;
pub static GLOBAL_VAL: i64 = 11;

pub fn generic_id<T>(x: T) -> T {
    x
}

#[unsafe(no_mangle)]
pub extern "C" fn target_fn(x: i64) -> i64 {
    inlined_helper(x) + MAGIC + GLOBAL_VAL + 100
}
"#;
    fs::write(&src_path, body_only_src).unwrap();

    let seen = Arc::new(std::sync::Mutex::new(SpyObservation::default()));
    let _restore = PipelineRestoreGuard::save();
    register_pipeline(
        Arc::new(NoopOptimizer),
        Arc::new(SpyEmitter {
            seen: Arc::clone(&seen),
            succeed: false,
        }),
    );
    let delta_obj = delta_dir.join("delta.o");

    // 3a. Defect #4: no base binary => §7.4 step 3 verification cannot run => fail closed,
    //     through both the structured API and the public `Option` wrapper the daemon uses.
    let cb_no_base = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, None);
    assert!(
        matches!(
            cb_no_base.delta_result.unwrap(),
            Err(DeltaFallbackReason::BaseBinaryMissing)
        ),
        "body-only delta without a base binary must fail closed"
    );
    let cb_no_base_legacy = run_delta_probe(
        &sysroot,
        &src_path,
        &out_rlib,
        DeltaProbeMode::TryDeltaLegacy {
            delta_dir: delta_dir.clone(),
            changed_files: vec![src_path.clone()],
            base_binary: None,
        },
    );
    assert!(
        matches!(cb_no_base_legacy.legacy_result, Some(Ok(None))),
        "try_compile_delta(base_binary = None) must report no delta hit"
    );
    assert_eq!(
        seen.lock().unwrap().wz_object_calls,
        0,
        "nothing may be emitted unverified"
    );
    assert!(
        !delta_obj.exists(),
        "no delta.o may be written without verification"
    );

    // 3b. A base binary missing the dirty symbol and its externs fails closed in
    //     `wz_patcher` verification; the report names exactly what the base must provide.
    let anchor_base = tmp.0.join("anchor_base.elf");
    fs::write(
        &anchor_base,
        build_prepared_elf64_with_symbols(0x4000, &["wz_anchor_only".to_string()]),
    )
    .unwrap();
    bind_baseline_to(&delta_dir, &[&anchor_base]);
    let cb_anchor = try_delta(
        &sysroot,
        &src_path,
        &out_rlib,
        &delta_dir,
        Some(&anchor_base),
    );
    let needed = match cb_anchor.delta_result.unwrap() {
        Err(DeltaFallbackReason::SymbolNotPatchable(rep)) => {
            assert!(rep.missing.contains(&"target_fn".to_string()), "{rep:?}");
            assert!(
                rep.unresolved_externs
                    .iter()
                    .any(|n| n.contains("GLOBAL_VAL")),
                "extern static must be an unresolved extern, not defined locally: {rep:?}"
            );
            rep.missing
                .iter()
                .chain(rep.unresolved_externs.iter())
                .chain(rep.present.iter())
                .cloned()
                .collect::<Vec<_>>()
        }
        other => panic!("expected SymbolNotPatchable against anchor-only base, got {other:?}"),
    };
    assert_eq!(seen.lock().unwrap().wz_object_calls, 0);

    // 3c. Verified base + emitter without a machine backend => fail closed (EmitFailed),
    //     never a hit. Defect #5: the emitter receives the full `WzModule`, with the extern
    //     static listed in `extern_data` as an undefined (zero-byte) import.
    let full_base = tmp.0.join("full_base.elf");
    fs::write(
        &full_base,
        build_prepared_elf64_with_symbols(0x4000, &needed),
    )
    .unwrap();
    bind_baseline_to(&delta_dir, &[&full_base]);
    let cb_emit_err = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    match cb_emit_err.delta_result.unwrap() {
        Err(DeltaFallbackReason::EmitFailed(msg)) => {
            assert!(msg.contains("no machine-code backend"), "{msg}");
        }
        other => panic!("emitter error must fail closed with EmitFailed, got {other:?}"),
    }
    assert!(
        !delta_obj.exists(),
        "failed emission must not write delta.o"
    );
    {
        let obs = seen.lock().unwrap();
        assert_eq!(
            obs.wz_object_calls, 1,
            "delta must dispatch through emit_wz_object"
        );
        assert_eq!(
            obs.ir_only_calls, 0,
            "delta must not use IR-only emit_object"
        );
        let global = obs
            .extern_data
            .iter()
            .find(|(n, _)| n.contains("GLOBAL_VAL"))
            .unwrap_or_else(|| panic!("GLOBAL_VAL missing from extern_data: {obs:?}"));
        assert_eq!(
            global.1, 0,
            "extern static must carry no local definition bytes"
        );
    }

    // 3d. Same verified base with a succeeding (opt-in test) emitter => verified delta hit.
    register_pipeline(
        Arc::new(NoopOptimizer),
        Arc::new(SpyEmitter {
            seen: Arc::clone(&seen),
            succeed: true,
        }),
    );
    let cb_hit = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    let body_report = cb_hit
        .delta_result
        .unwrap()
        .expect("body-only edit against a verified base should produce a delta hit");
    assert_eq!(body_report.dirty_symbols, vec!["target_fn".to_string()]);
    assert!(
        body_report
            .required_externs
            .iter()
            .any(|n| n.contains("GLOBAL_VAL")),
        "extern static must be reported as a required extern: {:?}",
        body_report.required_externs
    );
    assert!(
        body_report
            .verify_report
            .as_ref()
            .is_some_and(|r| r.is_patchable())
    );
    assert!(
        body_report
            .object_path
            .as_ref()
            .is_some_and(|p| p.is_file()),
        "delta.o must be emitted"
    );
    assert_eq!(seen.lock().unwrap().wz_object_calls, 2);

    // 3e. The IR-only trap-stub emitter registered globally must NEVER yield a delta hit:
    //     its objects hold no executable machine code, so the delta fails closed and no
    //     `delta.o` is written. The `delta.o` from 3d is still on disk here: the failed
    //     attempt itself must remove it, so a fallback never leaves a stale patch object.
    assert!(
        delta_obj.is_file(),
        "3d's delta.o must still exist before 3e"
    );
    register_pipeline(Arc::new(NoopOptimizer), Arc::new(WzIrObjectEmitter));
    let cb_trap = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    match cb_trap.delta_result.unwrap() {
        Err(DeltaFallbackReason::EmitFailed(msg)) => {
            assert!(
                msg.contains("does not produce executable machine code"),
                "{msg}"
            );
        }
        other => panic!("IR-only emitter must fail the delta closed, got {other:?}"),
    }
    assert!(
        !delta_obj.exists(),
        "a failed delta must remove the earlier delta.o and not write a trap-stub one"
    );
    let cb_trap_legacy = run_delta_probe(
        &sysroot,
        &src_path,
        &out_rlib,
        DeltaProbeMode::TryDeltaLegacy {
            delta_dir: delta_dir.clone(),
            changed_files: vec![src_path.clone()],
            base_binary: Some(full_base.clone()),
        },
    );
    assert!(
        matches!(cb_trap_legacy.legacy_result, Some(Ok(None))),
        "IR-only emitter must report no delta hit through try_compile_delta"
    );
    assert!(!delta_obj.exists());

    // 4. Struct layout change (`b: i32` -> `b: i64`) MUST fail closed with LayoutChanged!
    let layout_changed_src = baseline_src.replace("pub b: i32,", "pub b: i64,");
    fs::write(&src_path, &layout_changed_src).unwrap();
    let cb_layout = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    assert!(
        matches!(
            cb_layout.delta_result.unwrap(),
            Err(DeltaFallbackReason::LayoutChanged(_))
        ),
        "struct layout edit must fail closed"
    );
    assert!(
        matches!(
            verify_abi_fingerprint(&baseline_fp, cb_layout.current_fp.as_ref().unwrap()),
            Err(DeltaFallbackReason::LayoutChanged(_))
        ),
        "verify_abi_fingerprint must flag struct layout mismatch"
    );

    // 5. Function signature change (`x: i64 -> i64` to `x: i32 -> i32`) MUST fail closed!
    let sig_changed_src = baseline_src.replace(
        "pub extern \"C\" fn target_fn(x: i64) -> i64 {\n    inlined_helper(x) + MAGIC + GLOBAL_VAL\n}",
        "pub extern \"C\" fn target_fn(x: i32) -> i32 {\n    x + 1\n}",
    );
    fs::write(&src_path, &sig_changed_src).unwrap();
    let cb_sig = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    assert!(
        matches!(
            cb_sig.delta_result.unwrap(),
            Err(DeltaFallbackReason::SignatureChanged(_))
        ),
        "function signature change must fail closed"
    );
    assert!(matches!(
        verify_abi_fingerprint(&baseline_fp, cb_sig.current_fp.as_ref().unwrap()),
        Err(DeltaFallbackReason::SignatureChanged(_))
    ));

    // 6. `#[inline]` function body edit MUST fail closed!
    let inline_changed_src = baseline_src.replace("x + 1", "x + 2");
    fs::write(&src_path, &inline_changed_src).unwrap();
    let cb_inline = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    assert!(
        matches!(
            cb_inline.delta_result.unwrap(),
            Err(DeltaFallbackReason::SignatureChanged(_))
        ),
        "#[inline] function body edit must fail closed"
    );

    // 7. Introducing a closure inside `target_fn` MUST fail closed (new mono item)!
    let closure_added_src = baseline_src.replace(
        "inlined_helper(x) + MAGIC + GLOBAL_VAL",
        "let f = |v: i64| v + 3; f(inlined_helper(x)) + MAGIC + GLOBAL_VAL",
    );
    fs::write(&src_path, &closure_added_src).unwrap();
    let cb_closure = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&full_base));
    assert!(
        matches!(
            cb_closure.delta_result.unwrap(),
            Err(DeltaFallbackReason::NewMonoItem(_))
        ),
        "adding a closure must fail closed"
    );
}

/// Stale-baseline reproducer: baseline B1 is recorded for `struct S { a: u32 }`; `a`
/// becomes `u64` and a full build runs, but saving its baseline fails (read-only delta
/// dir). Reverting to `u32` plus a body edit must NOT verify against B1 (which would
/// patch a `u32`-layout body into the `u64` binary): the full build's pre-codegen
/// invalidation left no baseline, so the delta falls back with `BaselineUnavailable`.
#[cfg(unix)]
#[test]
fn failed_baseline_save_after_full_build_leaves_no_stale_baseline() {
    use std::os::unix::fs::PermissionsExt;

    let _pipeline_lock = PIPELINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard(unique_temp_dir("stale_abi"));
    let sysroot = resolve_nightly_sysroot();
    let src_path = tmp.0.join("lib.rs");
    let out_rlib = tmp.0.join("libdelta_probe.rlib");
    let delta_dir = tmp.0.join("delta");
    let sidecar = delta_abi_sidecar_path(&delta_dir);

    let src = |ty: &str, extra: &str| {
        format!(
            "pub struct S {{ pub a: {ty} }}\n\
             #[unsafe(no_mangle)]\n\
             pub extern \"C\" fn target_fn(s: &S) -> u64 {{ s.a as u64{extra} }}\n"
        )
    };

    // B1: full build of the `u32` layout.
    fs::write(&src_path, src("u32", "")).unwrap();
    run_delta_probe(
        &sysroot,
        &src_path,
        &out_rlib,
        DeltaProbeMode::RecordBaseline(delta_dir.clone()),
    );
    assert!(sidecar.is_file());

    let seen = Arc::new(std::sync::Mutex::new(SpyObservation::default()));
    let _restore = PipelineRestoreGuard::save();
    register_pipeline(
        Arc::new(NoopOptimizer),
        Arc::new(SpyEmitter {
            seen,
            succeed: true,
        }),
    );

    // Control: against B1, a `u32` body edit verifies and hits.
    fs::write(&src_path, src("u32", " + 7")).unwrap();
    let anchor_base = tmp.0.join("anchor.elf");
    fs::write(
        &anchor_base,
        build_prepared_elf64_with_symbols(0x4000, &["wz_anchor_only".to_string()]),
    )
    .unwrap();
    bind_baseline_to(&delta_dir, &[&anchor_base]);
    let needed = match try_delta(
        &sysroot,
        &src_path,
        &out_rlib,
        &delta_dir,
        Some(&anchor_base),
    )
    .delta_result
    .unwrap()
    {
        Err(DeltaFallbackReason::SymbolNotPatchable(rep)) => rep
            .missing
            .iter()
            .chain(rep.unresolved_externs.iter())
            .chain(rep.present.iter())
            .cloned()
            .collect::<Vec<_>>(),
        other => panic!("expected SymbolNotPatchable against anchor-only base, got {other:?}"),
    };
    let base = tmp.0.join("base.elf");
    fs::write(&base, build_prepared_elf64_with_symbols(0x4000, &needed)).unwrap();
    bind_baseline_to(&delta_dir, &[&base]);
    let control = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&base));
    assert!(
        matches!(control.delta_result, Some(Ok(_))),
        "control: a body-only edit against B1 must hit, got {:?}",
        control.delta_result
    );

    // Full build of the `u64` layout (its delta attempt fails closed first).
    fs::write(&src_path, src("u64", "")).unwrap();
    let full = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&base));
    assert!(matches!(
        full.delta_result,
        Some(Err(DeltaFallbackReason::LayoutChanged(_)))
    ));
    let mut fp_u64 = full.current_fp.expect("u64 fingerprint");
    fp_u64
        .bind_artifacts(std::slice::from_ref(&out_rlib))
        .unwrap();
    // The daemon's full-compile gate invalidates B1 before codegen starts...
    invalidate_delta_abi_baseline(&delta_dir).expect("invalidate B1 before codegen");
    // ...and the new baseline cannot be saved afterwards.
    fs::set_permissions(&delta_dir, fs::Permissions::from_mode(0o500)).unwrap();
    let save = fp_u64.save_to_dir(&delta_dir);
    fs::set_permissions(&delta_dir, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(save.is_err(), "save into a read-only delta dir must fail");
    assert!(
        !sidecar.exists(),
        "no (stale) baseline may survive a failed save"
    );

    // Revert to `u32` + body edit: must fall back, never verify against B1.
    fs::write(&src_path, src("u32", " + 9")).unwrap();
    let after = try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, Some(&base));
    assert!(
        matches!(
            after.delta_result,
            Some(Err(DeltaFallbackReason::BaselineUnavailable(_)))
        ),
        "delta after a failed baseline save must fall back with BaselineUnavailable, got {:?}",
        after.delta_result
    );
    assert!(
        !delta_dir.join("delta.o").exists(),
        "fallback must leave no delta.o"
    );
}

/// A baseline is bound to the bytes of the artifact it describes: changing the artifact
/// (same size, or not) retires it; an unbound fingerprint cannot be saved; and a
/// pre-identity (schema 2) sidecar is never trusted.
#[test]
fn baseline_is_retired_when_its_bound_artifact_changes() {
    let tmp = TempDirGuard(unique_temp_dir("abi_ident"));
    let sysroot = resolve_nightly_sysroot();
    let src_path = tmp.0.join("lib.rs");
    let out_rlib = tmp.0.join("libdelta_probe.rlib");
    let delta_dir = tmp.0.join("delta");
    fs::write(
        &src_path,
        "pub struct S { pub a: u32 }\npub fn f(s: &S) -> u64 { s.a as u64 }\n",
    )
    .unwrap();
    let cb = run_delta_probe(
        &sysroot,
        &src_path,
        &out_rlib,
        DeltaProbeMode::RecordBaseline(delta_dir.clone()),
    );
    let recorded = cb.recorded_fp.unwrap();
    assert_eq!(recorded.artifacts.len(), 1);

    let kind = || match try_delta(&sysroot, &src_path, &out_rlib, &delta_dir, None)
        .delta_result
        .unwrap()
    {
        Ok(_) => "hit".to_string(),
        Err(r) => r.kind().to_string(),
    };
    // Unchanged artifact: the baseline is trusted (no edit => no dirty functions).
    assert_eq!(kind(), "NoDirtyFunctions");

    let original = fs::read(&out_rlib).unwrap();
    let mut flipped = original.clone();
    flipped[0] ^= 0xff;
    fs::write(&out_rlib, &flipped).unwrap();
    assert_eq!(
        kind(),
        "BaselineUnavailable",
        "same-size rewrite must retire the baseline"
    );
    fs::write(&out_rlib, &original).unwrap();
    assert_eq!(
        kind(),
        "NoDirtyFunctions",
        "identical bytes are the same artifact"
    );
    let mut grown = original.clone();
    grown.push(0);
    fs::write(&out_rlib, &grown).unwrap();
    assert_eq!(
        kind(),
        "BaselineUnavailable",
        "a resized artifact must retire the baseline"
    );
    fs::remove_file(&out_rlib).unwrap();
    assert_eq!(
        kind(),
        "BaselineUnavailable",
        "a missing artifact must retire the baseline"
    );
    fs::write(&out_rlib, &original).unwrap();

    // Schema 2 (no identity) is rejected even with an otherwise valid body.
    let sidecar = delta_abi_sidecar_path(&delta_dir);
    let mut v: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&sidecar).unwrap()).unwrap();
    v["schema_version"] = serde_json::json!(2);
    v.as_object_mut().unwrap().remove("artifacts");
    fs::write(&sidecar, v.to_string()).unwrap();
    assert_eq!(kind(), "BaselineUnavailable");

    // A fingerprint with no bound artifact is never written.
    let mut unbound = recorded.clone();
    unbound.artifacts.clear();
    assert!(unbound.save_to_dir(&delta_dir).is_err());
    assert!(
        !sidecar.exists(),
        "a refused save must not leave the old sidecar behind"
    );
}

/// Writes `lib.rs` (with `helper`) and `other.rs` (with `n_callers` clean callers of it).
fn write_inline_fanout_crate(dir: &Path, helper_body: &str, n_callers: usize) -> PathBuf {
    let lib = dir.join("lib.rs");
    fs::write(
        &lib,
        format!("mod other;\npub use other::*;\n\npub fn helper(x: i64) -> i64 {{\n    {helper_body}\n}}\n"),
    )
    .unwrap();
    let mut other = String::new();
    for i in 0..n_callers {
        other.push_str(&format!(
            "pub fn caller_{i}(x: i64) -> i64 {{\n    crate::helper(x).wrapping_add({i})\n}}\n"
        ));
    }
    fs::write(dir.join("other.rs"), other).unwrap();
    lib
}

/// §7.4 rule 3 (inline visibility guard): a dirty body that the baseline MIR inliner
/// inlined into clean callers pulls those callers into the dirty set (<= 32) or the
/// delta fails closed with `InlineFanoutExceeded`.
#[test]
fn delta_compile_inline_fanout_guard_adds_bounded_callers_or_fails_closed() {
    // Runs with whatever pipeline is registered; serialize with tests that swap it.
    let _pipeline_lock = PIPELINE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard(unique_temp_dir("delta_inline"));
    let sysroot = resolve_nightly_sysroot();
    let out_rlib = tmp.0.join("libdelta_probe.rlib");
    let inline_args = ["-Zinline-mir=yes"];
    let anchor_base = tmp.0.join("anchor_base.elf");
    fs::write(
        &anchor_base,
        build_prepared_elf64_with_symbols(0x4000, &["wz_anchor_only".to_string()]),
    )
    .unwrap();

    for (n_callers, expect_fanout_failure) in [(1usize, false), (MAX_INLINE_FANOUT + 1, true)] {
        let crate_dir = tmp.0.join(format!("crate_{n_callers}"));
        fs::create_dir_all(&crate_dir).unwrap();
        let delta_dir = crate_dir.join("delta");
        let lib = write_inline_fanout_crate(&crate_dir, "x.wrapping_mul(3) ^ 5", n_callers);

        let cb_base = run_delta_probe_with_args(
            &sysroot,
            &lib,
            &out_rlib,
            &inline_args,
            DeltaProbeMode::RecordBaseline(delta_dir.clone()),
        );
        let fp = cb_base.recorded_fp.expect("baseline fingerprint");
        let (_, callers) = fp
            .inline_dependents
            .iter()
            .find(|(k, _)| k.starts_with("helper#"))
            .unwrap_or_else(|| {
                panic!(
                    "baseline must record helper's inline dependents: {:?}",
                    fp.inline_dependents
                )
            });
        assert_eq!(
            callers.len(),
            n_callers,
            "every caller inlines helper: {callers:?}"
        );
        bind_baseline_to(&delta_dir, &[&anchor_base]);

        // Body-only edit of `helper` in lib.rs; callers live in the unchanged other.rs.
        write_inline_fanout_crate(&crate_dir, "x.wrapping_mul(3) ^ 7", n_callers);
        let cb = run_delta_probe_with_args(
            &sysroot,
            &lib,
            &out_rlib,
            &inline_args,
            DeltaProbeMode::TryDelta {
                delta_dir: delta_dir.clone(),
                changed_files: vec![lib.clone()],
                base_binary: Some(anchor_base.clone()),
            },
        );
        match (cb.delta_result.unwrap(), expect_fanout_failure) {
            (Err(DeltaFallbackReason::InlineFanoutExceeded(msg)), true) => {
                assert!(msg.contains(&MAX_INLINE_FANOUT.to_string()), "{msg}");
            }
            // Anchor-only base: verification lists every dirty symbol as missing, which
            // exposes the expanded dirty set (helper + its clean inline dependent).
            (Err(DeltaFallbackReason::SymbolNotPatchable(rep)), false) => {
                assert!(rep.missing.iter().any(|m| m.contains("helper")), "{rep:?}");
                assert!(
                    rep.missing.iter().any(|m| m.contains("caller_0")),
                    "{rep:?}"
                );
                assert_eq!(rep.missing.len(), 2, "{rep:?}");
            }
            (other, fanout) => panic!("unexpected result (fanout={fanout}): {other:?}"),
        }
    }
}

// ===========================================================================
// Defect #12: `whizzlerd-v2` 0700/0600 socket, bounded line reader, §4.3 conformance
// ===========================================================================

fn read_be_frame<R: Read>(r: &mut R) -> std::io::Result<Option<(u8, Vec<u8>)>> {
    let mut hdr = [0u8; 5];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let tag = hdr[0];
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    assert!(len <= 67_108_864, "frame exceeded 64 MiB cap: {len}");
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    Ok(Some((tag, payload)))
}

#[cfg(unix)]
#[test]
fn whizzlerd_v2_security_and_protocol_v4_3_regressions() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    // Short `/tmp` root: the default macOS TMPDIR overflows the 104-byte `sun_path`.
    let tmp = TempDirGuard(short_socket_root("sec"));
    // Deliberately point at a non-existent parent directory so the daemon creates it `0700`.
    let sock_dir = tmp.0.join("private_sock_dir");
    let sock_path = sock_dir.join("whizzlerd-v2.sock");
    let token = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let sysroot = resolve_nightly_sysroot();

    let mut cmd = Command::new(&daemon_exe);
    cmd.args([
        "--socket",
        sock_path.to_str().unwrap(),
        "--auth-token",
        token,
        "--idle-secs",
        "30",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let lib_dir = Path::new(&sysroot).join("lib");
    if lib_dir.is_dir() {
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
        cmd.env("LD_LIBRARY_PATH", &lib_dir);
    }

    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));

    let deadline = Instant::now() + Duration::from_secs(5);
    while !sock_path.exists() {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for daemon socket"
        );
        std::thread::sleep(Duration::from_millis(15));
    }

    // (a) Socket parent directory MUST be 0700 and socket MUST be 0600.
    let dir_mode = fs::metadata(&sock_dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        dir_mode, 0o700,
        "socket parent dir must be 0700, got {dir_mode:o}"
    );
    let sock_mode = fs::symlink_metadata(&sock_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(sock_mode, 0o600, "socket must be 0600, got {sock_mode:o}");

    // (e) `PING` responds `READY\n` AND keeps the connection alive (multiple PINGs on 1 conn).
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        for _ in 0..3 {
            reader.get_mut().write_all(b"PING\n").unwrap();
            reader.get_mut().flush().unwrap();
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "PING must keep connection alive");
            assert_eq!(line, "READY\n");
        }
    }

    // (c) Malformed control commands & invalid JSON return plain text `ERROR ...\n` (NEVER `b'R'`).
    for bad_cmd in ["FOOBAR\n", "PING extra\n", "{not valid json\n"] {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        reader.get_mut().write_all(bad_cmd.as_bytes()).unwrap();
        reader.get_mut().flush().unwrap();
        let mut reply = Vec::new();
        reader.read_to_end(&mut reply).unwrap();
        let reply_str = String::from_utf8(reply).expect("ERROR reply must be valid UTF-8 text");
        assert!(
            reply_str.starts_with("ERROR ") && reply_str.ends_with('\n'),
            "expected plain-text `ERROR ...\\n` for `{bad_cmd:?}`, got `{reply_str:?}`"
        );
    }

    // (d) Unsupported `protocol_version` returns `ERROR unsupported protocol_version\n`.
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        let bad_ver = serde_json::json!({
            "protocol_version": 99,
            "args": ["rustc", "--version"]
        });
        reader
            .get_mut()
            .write_all(format!("{bad_ver}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();
        let mut reply = Vec::new();
        reader.read_to_end(&mut reply).unwrap();
        let reply_str = String::from_utf8(reply).expect("UTF-8 error line");
        assert_eq!(
            reply_str, "ERROR unsupported protocol_version\n",
            "unexpected reply for unsupported protocol_version"
        );
    }

    // (b) Oversized newline-free request line (> 16 MiB) is rejected cleanly without OOM.
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        // Stream > 16 MiB with zero newlines in a writer thread so read/write cannot deadlock.
        let writer_thread = std::thread::spawn(move || {
            let chunk = vec![b'X'; 256 * 1024];
            for _ in 0..70 {
                if s.write_all(&chunk).is_err() {
                    break;
                }
            }
            let _ = s.shutdown(std::net::Shutdown::Write);
        });

        let mut reply_str = String::new();
        reader.read_line(&mut reply_str).unwrap();
        let _ = writer_thread.join();
        assert_eq!(
            reply_str, "ERROR request line exceeds limit\n",
            "expected bounded-line rejection on >16 MiB flood"
        );
    }

    // (f) Valid §4.3 compile request with `protocol_version: 1` and `incremental_dir` works!
    {
        let src_path = tmp.0.join("inc_test.rs");
        let rlib_path = tmp.0.join("libinc_test.rlib");
        let inc_dir = tmp.0.join("inc_cache");
        fs::write(&src_path, "pub fn add1(x: i32) -> i32 { x + 1 }\n").unwrap();

        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        let req = serde_json::json!({
            "protocol_version": 1,
            "request_id": "req-inc-1",
            "codegen": "whizzler-v2",
            "crate_name": "inc_test",
            "cwd": tmp.0.to_str().unwrap(),
            "incremental_dir": inc_dir.to_str().unwrap(),
            "args": [
                "--crate-type=lib",
                "--crate-name=inc_test",
                "--edition=2024",
                "--sysroot",
                sysroot,
                src_path.to_str().unwrap(),
                "-o",
                rlib_path.to_str().unwrap(),
            ],
            // No machine-code backend exists yet: opt in to the IR-only skeleton emitter
            // (rlib-only) through the per-request environment.
            "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
        });
        reader
            .get_mut()
            .write_all(format!("{req}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();

        let mut terminal = None;
        let mut stderr_capture = Vec::new();
        while let Some((tag, payload)) = read_be_frame(&mut reader).unwrap() {
            match tag {
                b'O' => {}
                b'E' => stderr_capture.extend_from_slice(&payload),
                b'R' => {
                    terminal = Some(serde_json::from_slice::<serde_json::Value>(&payload).unwrap());
                    break;
                }
                other => panic!("unexpected frame tag 0x{other:02x}"),
            }
        }
        let r = terminal.expect("expected terminal R frame");
        assert_eq!(
            r["ok"].as_bool(),
            Some(true),
            "compile with protocol_version=1 & incremental_dir failed: {r}; stderr={}",
            String::from_utf8_lossy(&stderr_capture)
        );
        assert!(rlib_path.is_file(), "expected compiled rlib");
        assert!(
            inc_dir.is_dir(),
            "expected rustc to honor incremental_dir and populate {}",
            inc_dir.display()
        );
    }

    // (g) Clean SHUTDOWN exits 0 and removes socket.
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        reader.get_mut().write_all(b"SHUTDOWN\n").unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }

    let status = daemon.0.take().unwrap().wait().expect("wait daemon");
    assert!(
        status.success(),
        "daemon should exit 0 on SHUTDOWN, got {status}"
    );
    assert!(
        !sock_path.exists(),
        "socket should be removed after shutdown"
    );
}

/// Spawns `whizzlerd-v2` on `sock_path` with `extra_args` and waits for the socket.
#[cfg(unix)]
fn spawn_daemon(sock_path: &Path, extra_args: &[&str]) -> ChildGuard {
    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let sysroot = resolve_nightly_sysroot();
    let mut cmd = Command::new(&daemon_exe);
    cmd.arg("--socket")
        .arg(sock_path)
        .args(extra_args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let lib_dir = Path::new(&sysroot).join("lib");
    if lib_dir.is_dir() {
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
        cmd.env("LD_LIBRARY_PATH", &lib_dir);
    }
    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));
    let deadline = Instant::now() + Duration::from_secs(10);
    while !sock_path.exists() {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for daemon socket"
        );
        std::thread::sleep(Duration::from_millis(15));
    }
    daemon
}

/// Sends `lines` on a fresh connection and returns each reply line (or everything up
/// to EOF if the daemon closes the connection early).
#[cfg(unix)]
fn exchange(sock_path: &Path, lines: &[&str]) -> Vec<String> {
    use std::os::unix::net::UnixStream;
    let s = UnixStream::connect(sock_path).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut reader = BufReader::new(s);
    let mut replies = Vec::new();
    for l in lines {
        reader.get_mut().write_all(l.as_bytes()).unwrap();
        reader.get_mut().flush().unwrap();
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }
        let closed = line.starts_with("ERROR ");
        replies.push(line);
        if closed {
            break;
        }
    }
    replies
}

/// Defect #6: a silent (never-authenticating) connection must not block other clients,
/// and `--idle-secs` must still fire while that silent connection stays open.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_idle_connection_does_not_block_ping_and_idle_secs_still_fires() {
    use std::os::unix::net::UnixStream;

    let tmp = TempDirGuard(short_socket_root("idle"));
    let sock_path = tmp.0.join("d.sock");
    let token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "3"]);

    // A client that connects and never sends anything (held open for the whole test).
    let silent = UnixStream::connect(&sock_path).unwrap();
    std::thread::sleep(Duration::from_millis(200));

    // A second, authenticated client must be answered promptly despite the silent one.
    let t0 = Instant::now();
    let replies = exchange(
        &sock_path,
        &[&format!("AUTH {token}\n"), "PING\n", "PING\n"],
    );
    let elapsed = t0.elapsed();
    assert_eq!(replies, vec!["READY\n", "READY\n", "READY\n"]);
    assert!(
        elapsed < Duration::from_secs(1),
        "PING blocked behind a silent connection for {elapsed:?}"
    );

    // `--idle-secs 3` must fire (silent connection still open) well before the 30 s
    // per-connection read timeout would have closed it.
    let deadline = Instant::now() + Duration::from_secs(12);
    let status = loop {
        if let Some(st) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "--idle-secs did not fire while a silent connection was open"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "idle exit should be clean, got {status}");
    assert!(
        !sock_path.exists(),
        "socket should be removed after idle exit"
    );
    drop(silent);
    daemon.0.take();
}

/// Defect #11: without `--auth-token` the Unix daemon generates a per-instance token,
/// publishes it in a `0600` file next to the socket, and rejects any other token.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_generates_and_requires_token_without_auth_token_flag() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDirGuard(short_socket_root("tok"));
    let sock_path = tmp.0.join("d.sock");
    let token_path = tmp.0.join("d.sock.token");
    let mut daemon = spawn_daemon(&sock_path, &["--idle-secs", "30"]);

    let deadline = Instant::now() + Duration::from_secs(5);
    while !token_path.exists() {
        assert!(Instant::now() < deadline, "token file was not written");
        std::thread::sleep(Duration::from_millis(15));
    }
    let mode = fs::symlink_metadata(&token_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "token file must be 0600, got {mode:o}");
    let token = fs::read_to_string(&token_path).unwrap().trim().to_string();
    assert_eq!(token.len(), 64, "expected 256-bit hex token, got {token:?}");
    assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));

    // Wrong token is rejected and the connection closed.
    let wrong = exchange(&sock_path, &["AUTH deadbeefdeadbeef\n", "PING\n"]);
    assert_eq!(wrong, vec!["ERROR invalid auth token\n"]);
    // Commands without AUTH are rejected.
    let unauthed = exchange(&sock_path, &["PING\n"]);
    assert_eq!(unauthed, vec!["ERROR authentication required\n"]);
    // The published token works.
    let ok = exchange(
        &sock_path,
        &[&format!("AUTH {token}\n"), "PING\n", "SHUTDOWN\n"],
    );
    assert_eq!(ok, vec!["READY\n", "READY\n", "READY\n"]);

    let status = daemon.0.take().unwrap().wait().expect("wait daemon");
    assert!(
        status.success(),
        "daemon should exit 0 on SHUTDOWN, got {status}"
    );
    assert!(
        !sock_path.exists(),
        "socket should be removed after shutdown"
    );
    assert!(
        !token_path.exists(),
        "generated token file should be removed after shutdown"
    );
}

// ===========================================================================
// `prune_untouched` must never leak rewritten sources into a full compile, connection
// admission (AUTH deadline / eviction), and baseline-persistence warnings.
// ===========================================================================

/// Authenticates, sends one compile request and returns `(terminal reply, stderr bytes)`.
#[cfg(unix)]
fn daemon_compile(
    sock_path: &Path,
    token: &str,
    req: &serde_json::Value,
) -> (serde_json::Value, String) {
    use std::os::unix::net::UnixStream;
    let s = UnixStream::connect(sock_path).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let mut reader = BufReader::new(s);
    reader
        .get_mut()
        .write_all(format!("AUTH {token}\n").as_bytes())
        .unwrap();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line, "READY\n");
    reader
        .get_mut()
        .write_all(format!("{req}\n").as_bytes())
        .unwrap();
    reader.get_mut().flush().unwrap();
    let mut stderr = Vec::new();
    while let Some((tag, payload)) = read_be_frame(&mut reader).unwrap() {
        match tag {
            b'O' => {}
            b'E' => stderr.extend_from_slice(&payload),
            b'R' => {
                let r = serde_json::from_slice::<serde_json::Value>(&payload).unwrap();
                return (r, String::from_utf8_lossy(&stderr).into_owned());
            }
            other => panic!("unexpected frame tag 0x{other:02x}"),
        }
    }
    panic!("daemon closed the stream without a terminal R frame");
}

/// Reads every `*.wzir` text dump in `dir`, keyed by file name.
#[cfg(unix)]
fn read_ir_dumps(dir: &Path) -> std::collections::BTreeMap<String, String> {
    fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("IR dump dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "wzir"))
        .map(|e| {
            (
                e.file_name().to_string_lossy().into_owned(),
                fs::read_to_string(e.path()).unwrap(),
            )
        })
        .collect()
}

/// The single `.wz-delta-abi.json` written under `delta_base_dir/delta-*`.
#[cfg(unix)]
fn read_single_baseline(delta_base_dir: &Path) -> String {
    let dirs: Vec<PathBuf> = fs::read_dir(delta_base_dir)
        .unwrap_or_else(|e| panic!("delta base dir {}: {e}", delta_base_dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    assert_eq!(dirs.len(), 1, "expected exactly one delta dir: {dirs:?}");
    fs::read_to_string(dirs[0].join(".wz-delta-abi.json")).expect("ABI baseline sidecar")
}

/// Reproducer: `prune_untouched:true` + `changed_files:[src/lib.rs]` on a crate with
/// `mod helper;` whose delta path misses must still compile `helper` from its REAL
/// source: identical IR and an identical ABI baseline to a non-pruned compile, and no
/// rewritten source ever reaches rustc.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_prune_untouched_full_compile_uses_real_sources_and_baseline() {
    let tmp = TempDirGuard(short_socket_root("prn"));
    let sock_path = tmp.0.join("d.sock");
    let token = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
    let sysroot = resolve_nightly_sysroot();
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);

    let crate_dir = tmp.0.join("krate");
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    let lib_rs = crate_dir.join("src/lib.rs");
    fs::write(
        &lib_rs,
        "mod helper;\n\
         pub fn entry(x: i32) -> i32 { helper::compute(x) + helper::generic_twice(x) + helper::takes_impl(x) }\n",
    )
    .unwrap();
    fs::write(
        crate_dir.join("src/helper.rs"),
        "pub fn compute(x: i32) -> i32 {\n    let y = x.wrapping_mul(3);\n    y.wrapping_add(7)\n}\n\
         pub fn generic_twice<T: Copy + core::ops::Add<Output = T>>(x: T) -> T {\n    x + x\n}\n\
         pub fn takes_impl(x: impl Into<i32>) -> i32 {\n    x.into().wrapping_sub(1)\n}\n",
    )
    .unwrap();

    let run = |tag: &str, prune: bool| -> (std::collections::BTreeMap<String, String>, String) {
        let dump_dir = tmp.0.join(format!("ir_{tag}"));
        let delta_base = tmp.0.join(format!("delta_{tag}"));
        let req = serde_json::json!({
            "protocol_version": 1,
            "request_id": format!("prune-{tag}"),
            "codegen": "whizzler-v2",
            "crate_name": "prunecheck",
            "cwd": crate_dir.to_str().unwrap(),
            "args": [
                "--crate-type=lib",
                "--crate-name=prunecheck",
                "--edition=2024",
                "--sysroot",
                sysroot,
                "src/lib.rs",
                "-o",
                tmp.0.join(format!("libprunecheck_{tag}.rlib")).to_str().unwrap(),
            ],
            "changed_files": [lib_rs.to_str().unwrap()],
            "prune_untouched": prune,
            "delta_base_dir": delta_base.to_str().unwrap(),
            "env": {
                "WHIZZLER_V2_EMITTER": "ir-only",
                "WZ_MIR_DUMP_IR_DIR": dump_dir.to_str().unwrap(),
            },
        });
        let (r, stderr) = daemon_compile(&sock_path, token, &req);
        assert_eq!(r["ok"].as_bool(), Some(true), "{tag}: {r}; stderr={stderr}");
        assert_eq!(r["delta_hit"].as_bool(), Some(false), "{tag}: {r}");
        assert!(
            r.get("warning").is_none(),
            "{tag}: baseline must persist: {r}"
        );
        assert!(
            !stderr.contains("loop {}"),
            "{tag}: rustc must never see rewritten source: {stderr}"
        );
        (read_ir_dumps(&dump_dir), read_single_baseline(&delta_base))
    };

    // Cold cache, plain loader, then warm cache: all three must be identical.
    let (ir_pruned, base_pruned) = run("pruned", true);
    let (ir_plain, base_plain) = run("plain", false);
    let (ir_warm, base_warm) = run("warm", true);

    assert!(!ir_plain.is_empty(), "expected IR dumps");
    let all_ir: String = ir_pruned.values().cloned().collect();
    assert!(
        all_ir.contains("compute"),
        "helper::compute must be codegened: {all_ir}"
    );
    // `compute`'s real body multiplies; a stubbed `loop {}` body would not.
    assert!(
        all_ir.contains("mul"),
        "helper::compute body must be real, not a stub: {all_ir}"
    );
    assert_eq!(
        ir_pruned, ir_plain,
        "prune_untouched must not change any lowered IR"
    );
    assert_eq!(
        ir_warm, ir_plain,
        "cached sources must not change any lowered IR"
    );
    // Each run writes its own rlib, so only the bound artifact identities may differ.
    let abi_only = |raw: &str| {
        let mut v: serde_json::Value = serde_json::from_str(raw).unwrap();
        let arts = v
            .as_object_mut()
            .unwrap()
            .remove("artifacts")
            .expect("bound artifacts");
        assert_eq!(
            arts.as_array().map(Vec::len),
            Some(1),
            "baseline bound to its rlib: {arts}"
        );
        v
    };
    assert_eq!(
        abi_only(&base_pruned),
        abi_only(&base_plain),
        "ABI baseline must come from unpruned MIR"
    );
    assert_eq!(abi_only(&base_warm), abi_only(&base_plain));

    // Identical baselines also cover the generic / `impl Trait` bodies whose MIR the
    // rlib exports; additionally require `compute`'s body to be fingerprinted.
    let fp: serde_json::Value = serde_json::from_str(&base_pruned).unwrap();
    assert!(
        fp["body_hashes"]
            .as_object()
            .is_some_and(|m| m.keys().any(|k| k.contains("compute"))),
        "baseline must fingerprint helper::compute's body: {fp}"
    );

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    let status = daemon.0.take().unwrap().wait().unwrap();
    assert!(status.success());
}

/// A full compile whose ABI baseline cannot be written still succeeds, but the reply
/// carries a `warning` so the client knows the next delta will fall back.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_reports_unpersisted_abi_baseline_as_warning() {
    let tmp = TempDirGuard(short_socket_root("bwr"));
    let sock_path = tmp.0.join("d.sock");
    let token = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0";
    let sysroot = resolve_nightly_sysroot();
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);

    let src = tmp.0.join("w.rs");
    fs::write(&src, "pub fn f(x: i32) -> i32 { x + 1 }\n").unwrap();
    // `delta_base_dir` is a regular file, so the baseline directory cannot be created.
    let blocker = tmp.0.join("blocker");
    fs::write(&blocker, b"not a directory").unwrap();
    let req = serde_json::json!({
        "protocol_version": 1,
        "cwd": tmp.0.to_str().unwrap(),
        "args": [
            "--crate-type=lib", "--crate-name=w", "--edition=2024",
            "--sysroot", sysroot, src.to_str().unwrap(),
            "-o", tmp.0.join("libw.rlib").to_str().unwrap(),
        ],
        "changed_files": [src.to_str().unwrap()],
        "delta_base_dir": blocker.to_str().unwrap(),
        "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
    });
    let (r, stderr) = daemon_compile(&sock_path, token, &req);
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; stderr={stderr}");
    assert_eq!(r["delta_hit"].as_bool(), Some(false));
    let warning = r["warning"]
        .as_str()
        .unwrap_or_else(|| panic!("missing warning: {r}"));
    assert!(
        warning.contains("delta ABI baseline not persisted"),
        "{warning}"
    );

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// 70 idle unauthenticated connections must not lock out a legitimate client, and a
/// byte-trickling client is dropped once the total AUTH deadline (5 s) has elapsed.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_unauthenticated_connections_cannot_exhaust_slots() {
    use std::os::unix::net::UnixStream;

    let tmp = TempDirGuard(short_socket_root("exh"));
    let sock_path = tmp.0.join("d.sock");
    let token = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);

    // 70 idle connections (more than the 64-slot cap).
    let idle: Vec<UnixStream> = (0..70)
        .map(|_| UnixStream::connect(&sock_path).unwrap())
        .collect();
    std::thread::sleep(Duration::from_millis(300));

    let t0 = Instant::now();
    let replies = exchange(&sock_path, &[&format!("AUTH {token}\n"), "PING\n"]);
    assert_eq!(
        replies,
        vec!["READY\n", "READY\n"],
        "legitimate client locked out by idle unauthenticated connections"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "AUTH+PING took {:?}",
        t0.elapsed()
    );

    // An authenticated client keeps its slot even while more idle connections arrive.
    let s = UnixStream::connect(&sock_path).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut authed = BufReader::new(s);
    authed
        .get_mut()
        .write_all(format!("AUTH {token}\n").as_bytes())
        .unwrap();
    let mut line = String::new();
    authed.read_line(&mut line).unwrap();
    assert_eq!(line, "READY\n");
    let more_idle: Vec<UnixStream> = (0..70)
        .map(|_| UnixStream::connect(&sock_path).unwrap())
        .collect();
    std::thread::sleep(Duration::from_millis(300));
    authed.get_mut().write_all(b"PING\n").unwrap();
    line.clear();
    authed.read_line(&mut line).unwrap();
    assert_eq!(line, "READY\n", "authenticated client must not be evicted");

    drop(idle);
    drop(more_idle);

    // A byte-trickling client: one byte every 300 ms, never a newline. Each read is far
    // below the 30 s per-read timeout, so only a total deadline can drop it.
    let trickle = UnixStream::connect(&sock_path).unwrap();
    let trickle_start = Instant::now();
    let mut trickle_w = trickle.try_clone().unwrap();
    let trickler = std::thread::spawn(move || {
        while trickle_start.elapsed() < Duration::from_secs(20) {
            if trickle_w.write_all(b"A").is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    });
    let mut trickle_r = trickle;
    trickle_r
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    let mut buf = [0u8; 64];
    let n = trickle_r.read(&mut buf).unwrap_or(0);
    let dropped_after = trickle_start.elapsed();
    assert_eq!(
        n,
        0,
        "trickling client must be disconnected, got {:?}",
        &buf[..n]
    );
    assert!(
        dropped_after >= Duration::from_secs(4) && dropped_after < Duration::from_secs(9),
        "trickling client dropped after {dropped_after:?} (expected ~5 s AUTH deadline)"
    );
    let _ = trickler.join();

    let ok = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert_eq!(ok, vec!["READY\n", "READY\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// The daemon invalidates the previous ABI baseline BEFORE a full compile starts writing
/// artifacts (so a failed build or a failed save can never leave a stale baseline next to
/// rebuilt artifacts), and refuses the full compile with an explicit error when a stale
/// baseline cannot be removed, leaving the artifacts that baseline describes untouched.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_invalidates_abi_baseline_before_full_compile() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDirGuard(short_socket_root("inv"));
    let sock_path = tmp.0.join("d.sock");
    let token = "abcdefabcdef0123456789abcdefabcdef0123456789abcdefabcdef01234567";
    let sysroot = resolve_nightly_sysroot();
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);

    let src = tmp.0.join("s.rs");
    let delta_base = tmp.0.join("delta");
    let req = |out: &Path| {
        serde_json::json!({
            "protocol_version": 1,
            "cwd": tmp.0.to_str().unwrap(),
            "args": [
                "--crate-type=lib", "--crate-name=s", "--edition=2024",
                "--sysroot", &sysroot, src.to_str().unwrap(),
                "-o", out.to_str().unwrap(),
            ],
            "changed_files": [src.to_str().unwrap()],
            "delta_base_dir": delta_base.to_str().unwrap(),
            "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
        })
    };

    // 1. Full build of the `u32` layout records baseline B1.
    fs::write(
        &src,
        "pub struct S { pub a: u32 }\npub fn f(s: &S) -> u64 { s.a as u64 }\n",
    )
    .unwrap();
    let (r, stderr) = daemon_compile(&sock_path, token, &req(&tmp.0.join("libs1.rlib")));
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; stderr={stderr}");
    let b1 = read_single_baseline(&delta_base);
    let delta_dir = fs::read_dir(&delta_base)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let sidecar = delta_abi_sidecar_path(&delta_dir);

    // 2. `u64` layout while B1 cannot be removed: explicit error, no new artifact, and
    //    B1 (still describing the only artifacts on disk) is left as is.
    fs::write(
        &src,
        "pub struct S { pub a: u64 }\npub fn f(s: &S) -> u64 { s.a }\n",
    )
    .unwrap();
    fs::set_permissions(&delta_dir, fs::Permissions::from_mode(0o500)).unwrap();
    let refused_out = tmp.0.join("libs2.rlib");
    let (r, _) = daemon_compile(&sock_path, token, &req(&refused_out));
    fs::set_permissions(&delta_dir, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(r["ok"].as_bool(), Some(false), "{r}");
    assert_ne!(
        r["exit_code"].as_i64(),
        Some(0),
        "a refused compile must not report exit 0: {r}"
    );
    let err = r["error"]
        .as_str()
        .unwrap_or_else(|| panic!("missing error: {r}"));
    assert!(
        err.contains("failed to invalidate stale delta ABI sidecar"),
        "{err}"
    );
    assert!(
        !refused_out.exists(),
        "a refused full compile must not write artifacts"
    );
    assert_eq!(fs::read_to_string(&sidecar).unwrap(), b1);

    // 3. `u64` full compile whose output cannot be written: B1 must already be gone,
    //    because invalidation happens before codegen, not after a successful save.
    let blocker = tmp.0.join("blocker");
    fs::write(&blocker, b"not a directory").unwrap();
    let (r, stderr) = daemon_compile(&sock_path, token, &req(&blocker.join("libs3.rlib")));
    assert_eq!(
        r["ok"].as_bool(),
        Some(false),
        "output write must fail: {r}; stderr={stderr}"
    );
    assert!(
        !sidecar.exists(),
        "B1 must be invalidated before the full compile starts"
    );

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// SIGTERM / SIGINT take the graceful shutdown path: prompt exit 0 with the socket and
/// the generated token file removed. The token file is published atomically before the
/// socket appears, so it is readable (complete, `0600`) as soon as the socket exists.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_sigterm_and_sigint_remove_socket_and_token_file() {
    use std::os::unix::fs::PermissionsExt;

    for (tag, signum, compile_first) in [("sgt", libc::SIGTERM, false), ("sgi", libc::SIGINT, true)]
    {
        let tmp = TempDirGuard(short_socket_root(tag));
        let sock_path = tmp.0.join("d.sock");
        let token_path = tmp.0.join("d.sock.token");
        let mut daemon = spawn_daemon(&sock_path, &["--idle-secs", "120"]);

        // No polling: the token must already be complete once the socket exists.
        let token = fs::read_to_string(&token_path).expect("token published before socket");
        let token = token.trim().to_string();
        assert_eq!(token.len(), 64, "{token:?}");
        let mode = fs::symlink_metadata(&token_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        let leftovers: Vec<String> = fs::read_dir(&tmp.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temporary token files left behind: {leftovers:?}"
        );

        if compile_first {
            // A finished in-process rustc session must not have displaced the handlers.
            let src = tmp.0.join("k.rs");
            fs::write(&src, "pub fn k() -> i32 { 1 }\n").unwrap();
            let req = serde_json::json!({
                "protocol_version": 1,
                "cwd": tmp.0.to_str().unwrap(),
                "args": [
                    "--crate-type=lib", "--crate-name=k", "--edition=2024",
                    "--sysroot", resolve_nightly_sysroot(), src.to_str().unwrap(),
                    "-o", tmp.0.join("libk.rlib").to_str().unwrap(),
                ],
                "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
            });
            let (r, stderr) = daemon_compile(&sock_path, &token, &req);
            assert_eq!(r["ok"].as_bool(), Some(true), "{r}; stderr={stderr}");
        }

        let child = daemon.0.as_mut().unwrap();
        let pid = libc::pid_t::try_from(child.id()).unwrap();
        // SAFETY: `pid` is our own still-running child process.
        assert_eq!(unsafe { libc::kill(pid, signum) }, 0);
        let t0 = Instant::now();
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break st;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(5),
                "{tag}: daemon ignored signal {signum}"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(
            status.success(),
            "{tag}: graceful signal exit must be clean, got {status}"
        );
        assert!(
            !sock_path.exists(),
            "{tag}: socket must be removed on signal {signum}"
        );
        assert!(
            !token_path.exists(),
            "{tag}: token file must be removed on signal {signum}"
        );
        daemon.0.take();
    }
}

/// Builds a daemon compile request for crate `wzp` (`src` -> `out`), ir-only emitter.
#[cfg(unix)]
fn wzp_request(cwd: &Path, src: &Path, out: &Path, extra: serde_json::Value) -> serde_json::Value {
    let mut req = serde_json::json!({
        "protocol_version": 1,
        "cwd": cwd.to_str().unwrap(),
        "args": [
            "--crate-type=lib", "--crate-name=wzp", "--edition=2024",
            "--sysroot", resolve_nightly_sysroot(), src.to_str().unwrap(),
            "-o", out.to_str().unwrap(),
        ],
        "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
    });
    for (k, v) in extra.as_object().unwrap() {
        req[k] = v.clone();
    }
    req
}

#[cfg(unix)]
fn fallback_kind(r: &serde_json::Value) -> &str {
    r["delta_fallback"]["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("no delta_fallback: {r}"))
}

#[cfg(unix)]
const WZP_U32: &str = "pub struct S { pub a: u32 }\npub fn f(s: &S) -> u64 { s.a as u64 }\n";
#[cfg(unix)]
const WZP_U64: &str = "pub struct S { pub a: u64 }\npub fn f(s: &S) -> u64 { s.a }\n";
#[cfg(unix)]
const WZP_U32_EDIT: &str =
    "pub struct S { pub a: u32 }\npub fn f(s: &S) -> u64 { s.a as u64 + 1 }\n";

/// D1: the delta dir name depends on the request (`changed_files[0]`, else `cwd`). A
/// clean full build that names a different dir rewrites the rlib but never touches the
/// first dir's baseline; that baseline must still be retired (artifact identity).
#[cfg(unix)]
#[test]
fn whizzlerd_v2_baseline_in_other_delta_dir_is_retired_by_full_build() {
    let tmp = TempDirGuard(short_socket_root("d1"));
    let sock_path = tmp.0.join("d.sock");
    let token = "d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);
    let lib = tmp.0.join("lib.rs");
    let rlib = tmp.0.join("out/libwzp.rlib");
    fs::create_dir_all(rlib.parent().unwrap()).unwrap();
    let db = tmp.0.join("db");
    let delta = serde_json::json!({ "changed_files": [lib.to_str().unwrap()], "delta_base_dir": db.to_str().unwrap() });
    let clean = serde_json::json!({ "delta_base_dir": db.to_str().unwrap() });

    // R1: miss -> full compile -> baseline in db/delta-<lib.rs>.
    fs::write(&lib, WZP_U32).unwrap();
    let (r, e) = daemon_compile(
        &sock_path,
        token,
        &wzp_request(&tmp.0, &lib, &rlib, delta.clone()),
    );
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
    let first_dir = fs::read_dir(&db).unwrap().next().unwrap().unwrap().path();
    let b1 = fs::read_to_string(delta_abi_sidecar_path(&first_dir)).unwrap();

    // R2: layout change, clean full build (no changed files) -> a different delta dir.
    fs::write(&lib, WZP_U64).unwrap();
    let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, &rlib, clean));
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
    assert_eq!(
        fs::read_dir(&db).unwrap().count(),
        2,
        "R2 must use a different delta dir"
    );
    assert_eq!(
        fs::read_to_string(delta_abi_sidecar_path(&first_dir)).unwrap(),
        b1,
        "precondition: R2 never touched the first dir's baseline"
    );

    // R3: back to u32 + body edit: must NOT verify against B1.
    fs::write(&lib, WZP_U32_EDIT).unwrap();
    let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, &rlib, delta));
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
    assert_eq!(fallback_kind(&r), "BaselineUnavailable", "{r}");
    assert!(
        r["delta_fallback"]["detail"]
            .as_str()
            .unwrap()
            .contains("stale"),
        "{r}"
    );

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// D2: `changed_files` with only `hotpatch_base` (no delta dir, no `hotpatch_out`) asks
/// for no delta, but its full compile must still pass the full-compile gate; a later
/// direct hot-patch must never verify against the pre-rebuild baseline in the base dir.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_hotpatch_base_only_full_build_retires_base_dir_baseline() {
    let tmp = TempDirGuard(short_socket_root("d2"));
    let sock_path = tmp.0.join("d.sock");
    let token = "d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);
    let lib = tmp.0.join("lib.rs");
    let hb = tmp.0.join("hb");
    fs::create_dir_all(&hb).unwrap();
    let base = hb.join("libwzp.rlib");
    let out_obj = tmp.0.join("out/p.o");
    let sidecar = delta_abi_sidecar_path(&hb);

    // B1: full build with only `hotpatch_base` -> baseline in hb/.
    fs::write(&lib, WZP_U32).unwrap();
    let b1_req = serde_json::json!({ "hotpatch_base": base.to_str().unwrap() });
    let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, &base, b1_req));
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
    let b1 = fs::read_to_string(&sidecar).expect("B1 baseline in hb/");

    // B2: layout change, `changed_files` + same `hotpatch_base` (no delta requested).
    fs::write(&lib, WZP_U64).unwrap();
    let b2_req = serde_json::json!({
        "changed_files": [lib.to_str().unwrap()],
        "hotpatch_base": base.to_str().unwrap(),
    });
    let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, &base, b2_req));
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
    assert_ne!(
        fs::read_to_string(&sidecar).ok().as_deref(),
        Some(b1.as_str()),
        "B1 must not survive B2"
    );

    // B3: direct hot-patch, u32 + body edit: rejected at the baseline, never verified
    // against B1 and handed on to base-binary verification.
    fs::write(&lib, WZP_U32_EDIT).unwrap();
    let b3_req = serde_json::json!({
        "changed_files": [lib.to_str().unwrap()],
        "hotpatch_base": base.to_str().unwrap(),
        "hotpatch_out": out_obj.to_str().unwrap(),
    });
    let (r, e) = daemon_compile(
        &sock_path,
        token,
        &wzp_request(&tmp.0, &lib, &tmp.0.join("b3.rlib"), b3_req),
    );
    assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
    let kind = fallback_kind(&r);
    assert!(
        kind == "BaselineUnavailable" || kind == "LayoutChanged",
        "B3 must be rejected by the baseline check, got {r}"
    );

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// Reads at most 16 KiB per call with a short pause, so a multi-MiB response takes
/// long enough to write that an early daemon exit would cut it off.
#[cfg(unix)]
struct SlowReader(std::os::unix::net::UnixStream);

#[cfg(unix)]
impl Read for SlowReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        std::thread::sleep(Duration::from_millis(5));
        let n = buf.len().min(16 * 1024);
        self.0.read(&mut buf[..n])
    }
}

/// D3: a shutdown (SIGTERM, or `SHUTDOWN` from another client) that arrives while a
/// compile with ~2 MB of stderr is running must still deliver that client's complete
/// response (all `E` bytes and the terminal `R` frame) before the daemon exits.
#[cfg(unix)]
#[test]
fn whizzlerd_v2_shutdown_waits_for_inflight_response() {
    use std::os::unix::net::UnixStream;

    for (tag, via_signal) in [("d3s", true), ("d3c", false)] {
        let tmp = TempDirGuard(short_socket_root(tag));
        let sock_path = tmp.0.join("d.sock");
        let token = "d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3";
        let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);
        let lib = tmp.0.join("noisy.rs");
        let mut src = String::new();
        for i in 0..6000 {
            src.push_str(&format!("pub fn f{i}() {{ let unused_{i} = {i}; }}\n"));
        }
        fs::write(&lib, src).unwrap();
        let req = wzp_request(
            &tmp.0,
            &lib,
            &tmp.0.join("libwzp.rlib"),
            serde_json::json!({}),
        );

        let s = UnixStream::connect(&sock_path).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
        let mut w = s.try_clone().unwrap();
        let mut reader = BufReader::new(SlowReader(s));
        w.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        w.write_all(format!("{req}\n").as_bytes()).unwrap();

        std::thread::sleep(Duration::from_millis(100));
        if via_signal {
            let pid = libc::pid_t::try_from(daemon.0.as_ref().unwrap().id()).unwrap();
            // SAFETY: `pid` is our own still-running child process.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        } else {
            let ok = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
            assert_eq!(ok, vec!["READY\n", "READY\n"]);
        }

        let mut stderr_len = 0usize;
        let mut result = None;
        loop {
            match read_be_frame(&mut reader) {
                Ok(Some((b'E', p))) => stderr_len += p.len(),
                Ok(Some((b'O', _))) => {}
                Ok(Some((b'R', p))) => {
                    result = Some(serde_json::from_slice::<serde_json::Value>(&p).unwrap());
                    break;
                }
                Ok(Some((t, _))) => panic!("{tag}: unexpected frame 0x{t:02x}"),
                Ok(None) | Err(_) => break,
            }
        }
        let r = result.unwrap_or_else(|| {
            panic!("{tag}: response cut off after {stderr_len} stderr bytes (no R frame)")
        });
        assert_eq!(r["ok"].as_bool(), Some(true), "{tag}: {r}");
        assert!(
            stderr_len > 1_000_000,
            "{tag}: expected ~2 MB of warnings, got {stderr_len}"
        );

        let child = daemon.0.as_mut().unwrap();
        let t0 = Instant::now();
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break st;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "{tag}: daemon did not exit"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(status.success(), "{tag}: {status}");
        assert!(!sock_path.exists(), "{tag}: socket must be removed");
        daemon.0.take();
    }
}

/// N1: a baseline may only vouch for a base binary it was recorded for. X1 binds the
/// baseline to `outA`; X2 builds the new layout into `outB` (outA and the sidecar are
/// untouched); X3 asks for a delta against `outB` with the old layout: the unchanged
/// baseline must refuse that base. Same for the direct hot-patch sidecar (Y1-Y3).
#[cfg(unix)]
#[test]
fn whizzlerd_v2_baseline_refuses_a_base_binary_it_never_described() {
    let tmp = TempDirGuard(short_socket_root("n1"));
    let sock_path = tmp.0.join("d.sock");
    let token = "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);
    let lib = tmp.0.join("lib.rs");
    let rlib_a = tmp.0.join("outA/libwzp.rlib");
    let rlib_b = tmp.0.join("outB/libwzp.rlib");
    for d in ["outA", "outB", "outC", "po"] {
        fs::create_dir_all(tmp.0.join(d)).unwrap();
    }
    let compile = |src: &str, out: &Path, extra: serde_json::Value| {
        fs::write(&lib, src).unwrap();
        let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, out, extra));
        assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
        r
    };
    let assert_base_refused = |r: &serde_json::Value| {
        assert_eq!(fallback_kind(r), "BaselineUnavailable", "{r}");
        let detail = r["delta_fallback"]["detail"].as_str().unwrap();
        assert!(
            detail.contains("was not produced by the compile that recorded this baseline"),
            "{detail}"
        );
        assert!(
            detail.contains("outB"),
            "the refused base must be named: {detail}"
        );
    };

    // Resident delta mode (X1-X3).
    let db2 = tmp.0.join("db2");
    let lib_s = lib.to_str().unwrap();
    compile(
        WZP_U32,
        &rlib_a,
        serde_json::json!({
            "changed_files": [lib_s], "delta_base_dir": db2.to_str().unwrap(),
            "hotpatch_base": rlib_a.to_str().unwrap(),
        }),
    );
    compile(WZP_U64, &rlib_b, serde_json::json!({}));
    let r = compile(
        WZP_U32_EDIT,
        &tmp.0.join("outC/libwzp.rlib"),
        serde_json::json!({
            "changed_files": [lib_s], "delta_base_dir": db2.to_str().unwrap(),
            "hotpatch_base": rlib_b.to_str().unwrap(),
        }),
    );
    assert_base_refused(&r);

    // Direct hot-patch mode (Y1-Y3): the out-dir sidecar is preferred.
    let out_obj = tmp.0.join("po/p.o");
    compile(
        WZP_U32,
        &rlib_a,
        serde_json::json!({
            "hotpatch_base": rlib_a.to_str().unwrap(), "hotpatch_out": out_obj.to_str().unwrap(),
        }),
    );
    assert!(
        delta_abi_sidecar_path(&tmp.0.join("po")).is_file(),
        "Y1 baseline in po/"
    );
    compile(WZP_U64, &rlib_b, serde_json::json!({}));
    let r = compile(
        WZP_U32_EDIT,
        &tmp.0.join("outC/libwzp.rlib"),
        serde_json::json!({
            "changed_files": [lib_s],
            "hotpatch_base": rlib_b.to_str().unwrap(), "hotpatch_out": out_obj.to_str().unwrap(),
        }),
    );
    assert_base_refused(&r);

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// N2: a full compile given a `hotpatch_base` it did not build must not bind that base.
/// outB holds the new layout; the old layout is full-compiled into outA with
/// `hotpatch_base=outB`; an old-layout body-edit delta against outB must be refused at
/// the baseline (resident and direct hot-patch modes).
#[cfg(unix)]
#[test]
fn whizzlerd_v2_baseline_never_binds_a_hotpatch_base_it_did_not_build() {
    let tmp = TempDirGuard(short_socket_root("n2"));
    let sock_path = tmp.0.join("d.sock");
    let token = "b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);
    let lib = tmp.0.join("lib.rs");
    let lib_s = lib.to_str().unwrap().to_string();
    let rlib_a = tmp.0.join("outA/libwzp.rlib");
    let rlib_b = tmp.0.join("outB/libwzp.rlib");
    let rlib_c = tmp.0.join("outC/libwzp.rlib");
    for d in ["outA", "outB", "outC", "po"] {
        fs::create_dir_all(tmp.0.join(d)).unwrap();
    }
    let compile = |src: &str, out: &Path, extra: serde_json::Value| {
        fs::write(&lib, src).unwrap();
        let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, out, extra));
        assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
        r
    };
    let assert_unbound_base_refused = |r: &serde_json::Value| {
        assert_eq!(fallback_kind(r), "BaselineUnavailable", "{r}");
        let detail = r["delta_fallback"]["detail"].as_str().unwrap();
        assert!(
            detail.contains("was not produced by the compile that recorded this baseline"),
            "{detail}"
        );
        assert!(detail.contains("outB"), "{detail}");
    };
    let bound = |dir: &Path| -> Vec<PathBuf> {
        DeltaAbiFingerprint::load_from_dir(dir)
            .unwrap()
            .artifacts
            .into_iter()
            .map(|a| a.path)
            .collect()
    };

    // New layout in outB.
    compile(WZP_U64, &rlib_b, serde_json::json!({}));

    // Resident: old layout into outA, given hotpatch_base=outB (which it did not build).
    let db = tmp.0.join("db");
    let resident = serde_json::json!({
        "changed_files": [lib_s], "delta_base_dir": db.to_str().unwrap(),
        "hotpatch_base": rlib_b.to_str().unwrap(),
    });
    compile(WZP_U32, &rlib_a, resident.clone());
    let delta_dir = fs::read_dir(&db).unwrap().next().unwrap().unwrap().path();
    assert_eq!(
        bound(&delta_dir),
        vec![fs::canonicalize(&rlib_a).unwrap()],
        "only outA may be bound"
    );
    assert_unbound_base_refused(&compile(WZP_U32_EDIT, &rlib_c, resident));

    // Direct hot-patch: same, with the baseline in the hot-patch out dir.
    let out_obj = tmp.0.join("po/p.o");
    let direct = serde_json::json!({
        "hotpatch_base": rlib_b.to_str().unwrap(), "hotpatch_out": out_obj.to_str().unwrap(),
    });
    compile(WZP_U32, &rlib_a, direct.clone());
    assert_eq!(
        bound(&tmp.0.join("po")),
        vec![fs::canonicalize(&rlib_a).unwrap()]
    );
    let mut edit = direct;
    edit["changed_files"] = serde_json::json!([lib_s]);
    assert_unbound_base_refused(&compile(WZP_U32_EDIT, &rlib_c, edit));

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// A compile's own linked output IS a base its baseline vouches for (the bin-crate
/// case: the executable a bin crate links is its own hot-patch base). A body-only
/// delta against that output passes the baseline and ABI checks and stops only at
/// base-binary verification. (An rlib stands in for the executable: without a
/// machine-code emitter the daemon refuses to link executables, and an rlib is not a
/// patchable image, hence `BaseBinaryUnreadable`. The library-level sidecar test shows
/// a bound base reaching a verified delta hit.)
#[cfg(unix)]
#[test]
fn whizzlerd_v2_compile_own_output_is_accepted_as_base() {
    let tmp = TempDirGuard(short_socket_root("own"));
    let sock_path = tmp.0.join("d.sock");
    let token = "c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3";
    let mut daemon = spawn_daemon(&sock_path, &["--auth-token", token, "--idle-secs", "120"]);
    let lib = tmp.0.join("lib.rs");
    let lib_s = lib.to_str().unwrap().to_string();
    let own = tmp.0.join("out/libwzp.rlib");
    fs::create_dir_all(own.parent().unwrap()).unwrap();
    let compile = |src: &str, extra: serde_json::Value| {
        fs::write(&lib, src).unwrap();
        let (r, e) = daemon_compile(&sock_path, token, &wzp_request(&tmp.0, &lib, &own, extra));
        assert_eq!(r["ok"].as_bool(), Some(true), "{r}; {e}");
        r
    };
    let assert_accepted = |r: &serde_json::Value| {
        assert_eq!(
            fallback_kind(r),
            "BaseBinaryUnreadable",
            "own output must pass the baseline: {r}"
        );
    };

    let resident = serde_json::json!({
        "changed_files": [lib_s], "delta_base_dir": tmp.0.join("db").to_str().unwrap(),
        "hotpatch_base": own.to_str().unwrap(),
    });
    compile(WZP_U32, resident.clone());
    assert_accepted(&compile(WZP_U32_EDIT, resident));

    let direct = serde_json::json!({
        "hotpatch_base": own.to_str().unwrap(),
        "hotpatch_out": tmp.0.join("po/p.o").to_str().unwrap(),
    });
    compile(WZP_U32, direct.clone());
    let mut edit = direct;
    edit["changed_files"] = serde_json::json!([lib_s]);
    assert_accepted(&compile(WZP_U32_EDIT, edit));

    let _ = exchange(&sock_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
}

/// Windows loopback daemon regression: auto-generated 256-bit OS CSPRNG token published
/// atomically in `<endpoint>`, §4.3 protocol rejections, `PING` keep-alive, and clean
/// `--idle-secs` exit removing the endpoint file.
#[cfg(windows)]
#[test]
fn whizzlerd_v2_windows_generated_token_protocol_and_idle_exit() {
    use std::net::TcpStream;

    let tmp = TempDirGuard(unique_temp_dir("win_proto"));
    let endpoint_path = tmp.0.join("sub").join("whizzlerd-v2.endpoint");
    let sysroot = resolve_nightly_sysroot();

    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let mut cmd = Command::new(&daemon_exe);
    cmd.args([
        "--socket",
        endpoint_path.to_str().unwrap(),
        "--idle-secs",
        "2",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    let mut path_entries = vec![
        Path::new(&sysroot).join("bin"),
        Path::new(&sysroot).join("lib"),
    ];
    if let Some(existing) = std::env::var_os("PATH") {
        path_entries.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined) = std::env::join_paths(&path_entries) {
        cmd.env("PATH", joined);
    }

    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));

    let deadline = Instant::now() + Duration::from_secs(10);
    let (port, token) = loop {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        if let Ok(content) = fs::read_to_string(&endpoint_path) {
            let mut parts = content.split_whitespace();
            if let (Some(p), Some(t)) = (parts.next(), parts.next())
                && let Ok(port_num) = p.parse::<u16>()
            {
                break (port_num, t.to_string());
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for Windows endpoint file"
        );
        std::thread::sleep(Duration::from_millis(15));
    };
    assert!(port > 0);
    assert_eq!(token.len(), 64, "auto-generated token must be 64 hex chars");
    assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));

    // Malformed control command after AUTH -> plain-text `ERROR ...\n`.
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(format!("AUTH {token}\nBOGUS\n").as_bytes())
            .unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("ERROR "), "expected ERROR, got `{line}`");
    }

    // Unsupported protocol_version -> plain-text `ERROR ...\n`.
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(format!("AUTH {token}\n{{\"protocol_version\":99,\"args\":[]}}\n").as_bytes())
            .unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert!(line.contains("protocol_version"), "expected protocol error, got `{line}`");
    }

    // Wait for `--idle-secs 2` exit and verify endpoint cleanup.
    let exit_deadline = Instant::now() + Duration::from_secs(12);
    let status = loop {
        if let Some(st) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            break st;
        }
        assert!(Instant::now() < exit_deadline, "daemon did not idle-exit");
        std::thread::sleep(Duration::from_millis(50));
    };
    daemon.0.take();
    assert!(status.success(), "idle exit must return 0, got {status}");
    assert!(!endpoint_path.exists(), "endpoint file must be removed on idle exit");
}

/// Regression: `prewarm: true` with `--emit=dep-info,metadata,link` (both `--out-dir`
/// and explicit `--emit=<kind>=<path>`, plus `-C incremental=...` with
/// `strip_incremental: Some(false)`) must return `ok: true, exit_code: 0, delta_hit: false`
/// and leave pre-existing `.d`, `.rmeta`, and `.rlib` files byte-for-byte untouched
/// without creating any new output or incremental files.
#[test]
fn whizzlerd_v2_prewarm_does_not_overwrite_emitted_files() {
    fn snapshot_dir(dir: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
        let mut entries = std::collections::BTreeMap::new();
        for entry in fs::read_dir(dir).expect("read dir for snapshot") {
            let entry = entry.expect("dir entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = entry.path();
            assert!(
                path.is_file(),
                "unexpected non-file entry in output snapshot: {}",
                path.display()
            );
            entries.insert(name, fs::read(&path).expect("read snapshot file"));
        }
        entries
    }

    #[cfg(unix)]
    let tmp = TempDirGuard(short_socket_root("prw"));
    #[cfg(not(unix))]
    let tmp = TempDirGuard(unique_temp_dir("prewarm"));

    let endpoint_path = tmp.0.join("d.sock");
    let token = "99887766554433221100aabbccddeeff99887766554433221100aabbccddeeff";
    let sysroot = resolve_nightly_sysroot();

    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let mut cmd = Command::new(&daemon_exe);
    cmd.args([
        "--socket",
        endpoint_path.to_str().unwrap(),
        "--auth-token",
        token,
        "--idle-secs",
        "120",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        let lib_dir = Path::new(&sysroot).join("lib");
        if lib_dir.is_dir() {
            cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
            cmd.env("LD_LIBRARY_PATH", &lib_dir);
        }
    }
    #[cfg(windows)]
    {
        let mut path_entries = vec![
            Path::new(&sysroot).join("bin"),
            Path::new(&sysroot).join("lib"),
        ];
        if let Some(existing) = std::env::var_os("PATH") {
            path_entries.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(&path_entries) {
            cmd.env("PATH", joined);
        }
    }

    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));

    let deadline = Instant::now() + Duration::from_secs(10);
    #[cfg(windows)]
    let win_port: u16 = loop {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        if let Ok(content) = fs::read_to_string(&endpoint_path)
            && let Some(p) = content.split_whitespace().next()
            && let Ok(port_num) = p.parse::<u16>()
        {
            break port_num;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for daemon endpoint file"
        );
        std::thread::sleep(Duration::from_millis(15));
    };
    #[cfg(unix)]
    while !endpoint_path.exists() {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for daemon socket"
        );
        std::thread::sleep(Duration::from_millis(15));
    }

    let send_compile = |req: &serde_json::Value| -> (serde_json::Value, String) {
        #[cfg(unix)]
        let s = {
            use std::os::unix::net::UnixStream;
            let s = UnixStream::connect(&endpoint_path).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
            s
        };
        #[cfg(windows)]
        let s = {
            use std::net::TcpStream;
            let s = TcpStream::connect(("127.0.0.1", win_port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
            s
        };
        let mut reader = BufReader::new(s);
        reader
            .get_mut()
            .write_all(format!("AUTH {token}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        reader
            .get_mut()
            .write_all(format!("{req}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();

        let mut stderr = Vec::new();
        while let Some((tag, payload)) = read_be_frame(&mut reader).unwrap() {
            match tag {
                b'O' => {}
                b'E' => stderr.extend_from_slice(&payload),
                b'R' => {
                    let r = serde_json::from_slice::<serde_json::Value>(&payload).unwrap();
                    return (r, String::from_utf8_lossy(&stderr).into_owned());
                }
                other => panic!("unexpected frame tag 0x{other:02x}"),
            }
        }
        panic!("daemon closed the stream without a terminal R frame");
    };

    let [src_dir, out_dir, inc_dir] = ["src", "out", "inc"].map(|name| {
        let dir = tmp.0.join(name);
        fs::create_dir_all(&dir).expect("create test subdirectory");
        dir
    });
    let src_path = src_dir.join("lib.rs");
    fs::write(&src_path, "pub fn answer(x: i32) -> i32 { x + 42 }\n").unwrap();

    // Sentinel artifacts matching both `--out-dir` and explicit `--emit=...=<path>` forms.
    let sentinels: [(&str, &[u8]); 4] = [
        ("prewarmchk.d", b"SENTINEL-DEP-INFO-V1\n"),
        ("libprewarmchk.rmeta", b"SENTINEL-RMETA-BYTES-V1\x00\x01"),
        ("libprewarmchk.rlib", b"SENTINEL-RLIB-BYTES-V1\x02\x03"),
        ("prewarmchk.o", b"SENTINEL-OBJ-BYTES-V1\x04\x05"),
    ];
    for (file_name, contents) in sentinels {
        fs::write(out_dir.join(file_name), contents).expect("write sentinel artifact");
    }
    let [sentinel_d, sentinel_rmeta, sentinel_rlib] =
        ["prewarmchk.d", "libprewarmchk.rmeta", "libprewarmchk.rlib"].map(|n| out_dir.join(n));
    let before = snapshot_dir(&out_dir);

    // 1. Standard Cargo-style `--emit=dep-info,metadata,link --out-dir ...`
    let req1 = serde_json::json!({
        "protocol_version": 1,
        "cwd": tmp.0.to_str().unwrap(),
        "prewarm": true,
        "strip_incremental": false,
        "incremental_dir": inc_dir.to_str().unwrap(),
        "args": [
            "--crate-type=lib",
            "--crate-name=prewarmchk",
            "--edition=2024",
            "--emit=dep-info,metadata,link",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--sysroot",
            &sysroot,
            src_path.to_str().unwrap(),
        ],
        "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
    });
    let (r1, stderr1) = send_compile(&req1);
    assert_eq!(r1["ok"].as_bool(), Some(true), "req1: {r1}; stderr={stderr1}");
    assert_eq!(r1["exit_code"].as_i64(), Some(0), "req1: {r1}; stderr={stderr1}");
    assert_eq!(r1["delta_hit"].as_bool(), Some(false), "req1: {r1}");
    assert_eq!(
        snapshot_dir(&out_dir),
        before,
        "prewarm (--out-dir) must leave .d/.rmeta/.rlib/.o untouched and create no new files"
    );
    assert!(
        fs::read_dir(&inc_dir).unwrap().next().is_none(),
        "prewarm must override strip_incremental=false and never touch incremental_dir"
    );

    // 2. Explicit `--emit=dep-info=<p>,metadata=<p>,link=<p>` + `-C incremental=<dir>`
    let emit_arg = format!(
        "--emit=dep-info={},metadata={},link={}",
        sentinel_d.display(),
        sentinel_rmeta.display(),
        sentinel_rlib.display()
    );
    let req2 = serde_json::json!({
        "protocol_version": 1,
        "cwd": tmp.0.to_str().unwrap(),
        "prewarm": true,
        "strip_incremental": false,
        "args": [
            "--crate-type=lib",
            "--crate-name=prewarmchk",
            "--edition=2024",
            emit_arg,
            "-C",
            format!("incremental={}", inc_dir.display()),
            "--sysroot",
            &sysroot,
            src_path.to_str().unwrap(),
        ],
        "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
    });
    let (r2, stderr2) = send_compile(&req2);
    assert_eq!(r2["ok"].as_bool(), Some(true), "req2: {r2}; stderr={stderr2}");
    assert_eq!(r2["exit_code"].as_i64(), Some(0), "req2: {r2}; stderr={stderr2}");
    assert_eq!(r2["delta_hit"].as_bool(), Some(false), "req2: {r2}");
    assert_eq!(
        snapshot_dir(&out_dir),
        before,
        "prewarm (explicit --emit paths) must leave .d/.rmeta/.rlib/.o untouched"
    );
    assert!(
        fs::read_dir(&inc_dir).unwrap().next().is_none(),
        "prewarm must strip explicit -C incremental=... even when strip_incremental=false"
    );

    // Clean shutdown.
    #[cfg(unix)]
    {
        let ok = exchange(&endpoint_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
        assert_eq!(ok, vec!["READY\n", "READY\n"]);
    }
    #[cfg(windows)]
    {
        use std::net::TcpStream;
        let mut s = TcpStream::connect(("127.0.0.1", win_port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(format!("AUTH {token}\nSHUTDOWN\n").as_bytes())
            .unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
    assert!(!endpoint_path.exists());
}

/// End-to-end daemon regressions for Step 5 speculative pruning & delta soundness:
/// - Bug #1: outer attributes (`#[macro_use]`, `#[deprecated]`, `#[allow(dead_code)]`) on
///   out-of-line `mod` items fail closed; duplicate `#[path = "shared.rs"]` modules stay
///   keyed by `DefPath` rather than file path.
/// - Bug #2: untouched crate root / parent modules never receive file-wide `#![allow(...)]`,
///   so `-D warnings` errors in edited leaf modules still fail with exit code 1.
/// - Bug #3: speculative pruned delta hits never write into `-C incremental=...` even when
///   `strip_incremental: false`.
/// - Bug #4: human-format (non-JSON) warnings during speculative pruning trigger unpruned
///   retry rather than leaking or hiding diagnostics.
#[test]
fn whizzlerd_v2_speculative_pruning_soundness_regressions() {
    #[cfg(unix)]
    let tmp = TempDirGuard(short_socket_root("spreg"));
    #[cfg(not(unix))]
    let tmp = TempDirGuard(unique_temp_dir("spec_prune_reg"));

    let endpoint_path = tmp.0.join("d.sock");
    let token = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff";
    let sysroot = resolve_nightly_sysroot();

    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let mut cmd = Command::new(&daemon_exe);
    cmd.args([
        "--socket",
        endpoint_path.to_str().unwrap(),
        "--auth-token",
        token,
        "--idle-secs",
        "120",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        let lib_dir = Path::new(&sysroot).join("lib");
        if lib_dir.is_dir() {
            cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
            cmd.env("LD_LIBRARY_PATH", &lib_dir);
        }
    }
    #[cfg(windows)]
    {
        let mut path_entries = vec![
            Path::new(&sysroot).join("bin"),
            Path::new(&sysroot).join("lib"),
        ];
        if let Some(existing) = std::env::var_os("PATH") {
            path_entries.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(&path_entries) {
            cmd.env("PATH", joined);
        }
    }

    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));

    let deadline = Instant::now() + Duration::from_secs(10);
    #[cfg(windows)]
    let win_port: u16 = loop {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        if let Ok(content) = fs::read_to_string(&endpoint_path)
            && let Some(p) = content.split_whitespace().next()
            && let Ok(port_num) = p.parse::<u16>()
        {
            break port_num;
        }
        assert!(Instant::now() < deadline, "timed out waiting for daemon endpoint");
        std::thread::sleep(Duration::from_millis(15));
    };
    #[cfg(unix)]
    while !endpoint_path.exists() {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        assert!(Instant::now() < deadline, "timed out waiting for daemon socket");
        std::thread::sleep(Duration::from_millis(15));
    }

    let send_compile = |req: &serde_json::Value| -> (serde_json::Value, String) {
        #[cfg(unix)]
        let s = {
            use std::os::unix::net::UnixStream;
            let s = UnixStream::connect(&endpoint_path).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
            s
        };
        #[cfg(windows)]
        let s = {
            use std::net::TcpStream;
            let s = TcpStream::connect(("127.0.0.1", win_port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
            s
        };
        let mut reader = BufReader::new(s);
        reader
            .get_mut()
            .write_all(format!("AUTH {token}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        reader
            .get_mut()
            .write_all(format!("{req}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();

        let mut stderr = Vec::new();
        while let Some((tag, payload)) = read_be_frame(&mut reader).unwrap() {
            match tag {
                b'O' => {}
                b'E' => stderr.extend_from_slice(&payload),
                b'R' => {
                    let r = serde_json::from_slice::<serde_json::Value>(&payload).unwrap();
                    return (r, String::from_utf8_lossy(&stderr).into_owned());
                }
                other => panic!("unexpected frame tag 0x{other:02x}"),
            }
        }
        panic!("daemon closed stream without R frame");
    };

    // Helper to build a delta_rlib request for a crate directory.
    let make_req = |crate_dir: &Path,
                    root_rs: &Path,
                    rlib_out: &Path,
                    crate_name: &str,
                    extra_args: &[&str],
                    changed: &[&Path],
                    prune: bool,
                    inc_dir: Option<&Path>,
                    env: serde_json::Value| {
        let mut args = vec![
            "--crate-type=rlib".to_string(),
            format!("--crate-name={crate_name}"),
            "--edition=2024".to_string(),
            "--emit=link".to_string(),
            "-o".to_string(),
            rlib_out.to_str().unwrap().to_string(),
            "--sysroot".to_string(),
            sysroot.clone(),
        ];
        args.extend(extra_args.iter().map(|s| (*s).to_string()));
        args.push(root_rs.to_str().unwrap().to_string());
        let mut obj = serde_json::json!({
            "protocol_version": 1,
            "cwd": crate_dir.to_str().unwrap(),
            "args": args,
            "prune_untouched": prune,
            "delta_rlib": rlib_out.to_str().unwrap(),
            "changed_files": changed.iter().map(|p| p.to_str().unwrap()).collect::<Vec<_>>(),
            "env": env,
        });
        if let Some(inc) = inc_dir {
            obj["incremental_dir"] = serde_json::json!(inc.to_str().unwrap());
            obj["strip_incremental"] = serde_json::json!(false);
        }
        obj
    };

    // ---- Bug #1a: outer attrs on out-of-line `mod b;` must fail closed ----
    {
        let cdir = tmp.0.join("bug1a");
        let out_dir = cdir.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let lib_rs = cdir.join("lib.rs");
        let b_rs = cdir.join("b.rs");
        let rlib = out_dir.join("libbug1a.rlib");
        fs::write(&b_rs, "macro_rules! val { () => { 999 }; }\npub fn b_fn(x: i32) -> i32 { x + 1 }\n").unwrap();
        let lib_base = "macro_rules! val { () => { 111 }; }\nmod b;\npub fn get() -> i32 { val!() + b::b_fn(1) }\n";
        fs::write(&lib_rs, lib_base).unwrap();

        let (r0, e0) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug1a", &[], &[], false, None, serde_json::json!({}),
        ));
        assert_eq!(r0["ok"].as_bool(), Some(true), "bug1a base: {r0}; {e0}");

        for attr in ["#[macro_use]\n", "#[deprecated]\n", "#[allow(dead_code)]\n"] {
            fs::write(&lib_rs, lib_base).unwrap();
            let (rb, eb) = send_compile(&make_req(
                &cdir, &lib_rs, &rlib, "bug1a", &[], &[], false, None, serde_json::json!({}),
            ));
            assert_eq!(rb["ok"].as_bool(), Some(true), "bug1a re-base for {attr}: {rb}; {eb}");

            fs::write(
                &lib_rs,
                format!("macro_rules! val {{ () => {{ 111 }}; }}\n{attr}mod b;\npub fn get() -> i32 {{ val!() + b::b_fn(1) }}\n"),
            )
            .unwrap();
            let (r1, e1) = send_compile(&make_req(
                &cdir, &lib_rs, &rlib, "bug1a", &[], &[&lib_rs], true, None, serde_json::json!({}),
            ));
            assert_eq!(r1["ok"].as_bool(), Some(true), "bug1a edit {attr}: {r1}; {e1}");
            assert_eq!(
                r1["delta_hit"].as_bool(),
                Some(false),
                "adding `{}` on out-of-line `mod b;` must fail closed: {r1}; {e1}",
                attr.trim()
            );
        }
    }

    // ---- Bug #1b: duplicate `#[path = "shared.rs"]` modules stay isolated by DefPath ----
    {
        let cdir = tmp.0.join("bug1b");
        let out_dir = cdir.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let lib_rs = cdir.join("lib.rs");
        let shared_rs = cdir.join("shared.rs");
        let rlib = out_dir.join("libbug1b.rlib");
        fs::write(&shared_rs, "pub fn val(x: i32) -> i32 { x + 10 }\n").unwrap();
        let lib_base = "#[path = \"shared.rs\"]\npub mod a;\n#[path = \"shared.rs\"]\npub mod b;\npub fn sum(x: i32) -> i32 { a::val(x) + b::val(x) }\n";
        fs::write(&lib_rs, lib_base).unwrap();

        let (r0, e0) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug1b", &[], &[], false, None, serde_json::json!({}),
        ));
        assert_eq!(r0["ok"].as_bool(), Some(true), "bug1b base: {r0}; {e0}");

        // Adding inner attribute `#![allow(dead_code)]` to `shared.rs` must fail closed.
        fs::write(&shared_rs, "#![allow(dead_code)]\npub fn val(x: i32) -> i32 { x + 10 }\n").unwrap();
        let (r1, e1) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug1b", &[], &[&shared_rs], true, None, serde_json::json!({}),
        ));
        assert_eq!(r1["ok"].as_bool(), Some(true), "bug1b inner attr: {r1}; {e1}");
        assert_eq!(r1["delta_hit"].as_bool(), Some(false), "bug1b inner attr must fail closed: {r1}");

        // Adding `#[macro_use]` only on `mod b;` must fail closed.
        fs::write(&shared_rs, "pub fn val(x: i32) -> i32 { x + 10 }\n").unwrap();
        let (r2, e2) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug1b", &[], &[], false, None, serde_json::json!({}),
        ));
        assert_eq!(r2["ok"].as_bool(), Some(true), "bug1b re-base: {r2}; {e2}");
        fs::write(
            &lib_rs,
            "#[path = \"shared.rs\"]\npub mod a;\n#[macro_use]\n#[path = \"shared.rs\"]\npub mod b;\npub fn sum(x: i32) -> i32 { a::val(x) + b::val(x) }\n",
        )
        .unwrap();
        let (r3, e3) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug1b", &[], &[&lib_rs], true, None, serde_json::json!({}),
        ));
        assert_eq!(r3["ok"].as_bool(), Some(true), "bug1b mod b macro_use: {r3}; {e3}");
        assert_eq!(r3["delta_hit"].as_bool(), Some(false), "bug1b mod b macro_use must fail closed: {r3}");
    }

    // ---- Bug #2 & #3: parent/root never gets `#![allow(...)]`, and incremental stays clean ----
    {
        let cdir = tmp.0.join("bug23");
        let [parent_dir, out_dir, inc_dir] =
            ["parent", "out", "inc"].map(|name| cdir.join(name));
        for dir in [&parent_dir, &out_dir, &inc_dir] {
            fs::create_dir_all(dir).expect("mkdir");
        }
        let lib_rs = cdir.join("lib.rs");
        let leaf_rs = parent_dir.join("leaf.rs");
        let rlib = out_dir.join("libbug23.rlib");
        let fixtures = [
            (lib_rs.clone(), "pub mod parent;\npub fn root_fn(x: i32) -> i32 { x + 1 }\n"),
            (
                parent_dir.join("mod.rs"),
                "pub mod leaf;\npub mod leaf2;\npub fn p_fn(x: i32) -> i32 { leaf::l_fn(x) + leaf2::other(x) }\n",
            ),
            (leaf_rs.clone(), "pub fn l_fn(x: i32) -> i32 { x + 3 }\n"),
            (
                parent_dir.join("leaf2.rs"),
                "pub fn other(x: i32) -> i32 { x * 2 }\n",
            ),
        ];
        for (dst, text) in &fixtures {
            fs::write(dst, text).expect("write fixture");
        }

        let (r0, e0) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug23", &["-D", "warnings"], &[], false, None, serde_json::json!({}),
        ));
        assert_eq!(r0["ok"].as_bool(), Some(true), "bug23 base: {r0}; {e0}");

        // Bug #3: body-only edit on `leaf.rs` with `incremental_dir` + `strip_incremental: false`
        // hits speculative delta and leaves `inc_dir` completely empty.
        fs::write(&leaf_rs, "pub fn l_fn(x: i32) -> i32 { x + 4 }\n").unwrap();
        let (r1, e1) = send_compile(&make_req(
            &cdir,
            &lib_rs,
            &rlib,
            "bug23",
            &["-D", "warnings"],
            &[&leaf_rs],
            true,
            Some(&inc_dir),
            serde_json::json!({}),
        ));
        assert_eq!(r1["ok"].as_bool(), Some(true), "bug3 edit: {r1}; {e1}");
        assert_eq!(r1["delta_hit"].as_bool(), Some(true), "bug3 must hit delta: {r1}; {e1}");
        assert!(
            fs::read_dir(&inc_dir).unwrap().next().is_none(),
            "speculative pruned compile must never write to incremental_dir"
        );

        // Bug #2: editing `leaf.rs` to introduce `unused_variables` + `unreachable_code` under
        // `-D warnings` must fail with ok=false, exit_code=1.
        fs::write(
            &leaf_rs,
            "pub fn l_fn(_x: i32) -> i32 { let unused_var = 123; return 2; let _dead = 456; }\n",
        )
        .unwrap();
        let (r2, e2) = send_compile(&make_req(
            &cdir,
            &lib_rs,
            &rlib,
            "bug23",
            &["-D", "warnings"],
            &[&leaf_rs],
            true,
            None,
            serde_json::json!({}),
        ));
        assert_eq!(r2["ok"].as_bool(), Some(false), "bug2 must fail -D warnings: {r2}; {e2}");
        assert_eq!(r2["exit_code"].as_i64(), Some(1), "bug2 exit code: {r2}; {e2}");
        assert_eq!(r2["delta_hit"].as_bool(), Some(false), "bug2 delta_hit: {r2}; {e2}");
        assert!(
            e2.contains("unused_var") || e2.contains("unreachable"),
            "bug2 must preserve exact rustc diagnostics, got: {e2}"
        );

        // Bug #4: human-format (non-JSON) warning on speculative run triggers unpruned retry
        // and preserves the human-format warning verbatim.
        fs::write(&leaf_rs, "pub fn l_fn(x: i32) -> i32 { x + 5 }\n").unwrap();
        let (r3, e3) = send_compile(&make_req(
            &cdir, &lib_rs, &rlib, "bug23", &[], &[], false, None, serde_json::json!({}),
        ));
        assert_eq!(r3["ok"].as_bool(), Some(true), "bug4 re-base: {r3}; {e3}");

        fs::write(&leaf_rs, "pub fn l_fn(x: i32) -> i32 { let human_warn = 7; x + 6 }\n").unwrap();
        let (r4, e4) = send_compile(&make_req(
            &cdir,
            &lib_rs,
            &rlib,
            "bug23",
            &[],
            &[&leaf_rs],
            true,
            None,
            serde_json::json!({ "WHIZZLER_DELTA_TRACE": "1" }),
        ));
        assert_eq!(r4["ok"].as_bool(), Some(true), "bug4 edit: {r4}; {e4}");
        assert!(
            e4.contains("speculative pruned retry:") && e4.contains("diag=true"),
            "human-format warning must trigger speculative unpruned retry, got: {e4}"
        );
        assert!(
            e4.contains("human_warn"),
            "human-format warning must be preserved on stderr, got: {e4}"
        );
    }

    // Clean shutdown.
    #[cfg(unix)]
    {
        let ok = exchange(&endpoint_path, &[&format!("AUTH {token}\n"), "SHUTDOWN\n"]);
        assert_eq!(ok, vec!["READY\n", "READY\n"]);
    }
    #[cfg(windows)]
    {
        use std::net::TcpStream;
        let mut s = TcpStream::connect(("127.0.0.1", win_port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(format!("AUTH {token}\nSHUTDOWN\n").as_bytes())
            .unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }
    assert!(daemon.0.take().unwrap().wait().unwrap().success());
    assert!(!endpoint_path.exists());
}
