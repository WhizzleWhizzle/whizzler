//! Native Apple Silicon smoke test: functions built with the `Assembler`,
//! emitted as a Mach-O `.o` via `wz_obj`, linked with `cc` against a C
//! driver, executed, and checked.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::process::Command;

use wz_arm64::enc::*;
use wz_obj::{
    DataObject, DebugFormat, DefinedFunction, Linkage, ObjSymbolId, ObjectModule, ObjectOptions,
    SectionKind, SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, Visibility,
    write_object,
};
use wz_target::TargetSpec;

const X: Size = Size::X;
const W: Size = Size::W;

fn sym(id: u32, name: &str, kind: SymbolKind) -> SymbolDecl {
    SymbolDecl {
        id: ObjSymbolId(id),
        name: name.to_owned(),
        linkage: Linkage::Global,
        visibility: Visibility::Default,
        kind,
        weak_import: false,
        verbatim_name: false,
    }
}

fn function(id: u32, name: &str, asm: Assembler) -> DefinedFunction {
    let out = asm.finish().expect("assemble");
    DefinedFunction {
        symbol: sym(id, name, SymbolKind::Function),
        bytes: out.code.clone(),
        align: out.align,
        relocs: out.obj_relocs(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    }
}

/// `u64 wz_gcd(u64 a, u64 b)` — Euclid with `udiv` + `msub`.
fn gcd() -> Assembler {
    let mut a = Assembler::new();
    let (top, done) = (a.new_label(), a.new_label());
    a.bind(top);
    a.cbz(X, x(1), done);
    a.emit(A64Inst::DataProc2 { op: DataProc2Op::Udiv, size: X, rd: x(2), rn: x(0), rm: x(1) });
    a.emit(A64Inst::DataProc3 { op: DataProc3Op::Msub, size: X, rd: x(2), rn: x(2), rm: x(1), ra: x(0) });
    a.emit(A64Inst::mov(X, x(0), x(1)));
    a.emit(A64Inst::mov(X, x(1), x(2)));
    a.b(top);
    a.bind(done);
    a.emit(A64Inst::ret());
    a
}

/// `u64 wz_switch(u64 i)` — jump table over 5 cases, default 999.
fn switch() -> Assembler {
    let mut a = Assembler::new();
    let default = a.new_label();
    let cases: Vec<Label> = (0..5).map(|_| a.new_label()).collect();
    a.emit(A64Inst::cmp_imm(X, x(0), 5));
    a.b_cond(Cond::Hs, default);
    a.jump_table(x(0), Gpr::IP0, Gpr::IP1, &cases);
    let values = [11u64, 0x1234_5678_9abc_def0, u64::MAX - 5, 0x5555_5555_5555_5555, 0xffff_0000_ffff];
    for (l, v) in cases.iter().zip(values) {
        a.bind(*l);
        a.emit_all(&materialize_imm64(x(0), v, X));
        a.emit(A64Inst::ret());
    }
    a.bind(default);
    a.emit_all(&materialize_imm64(x(0), 999, X));
    a.emit(A64Inst::ret());
    a
}

/// `u64 wz_atomic_add(u64 delta)` — `ldaddal` on the global `wz_counter`,
/// returning the previous value.
fn atomic_add(counter: SymRef) -> Assembler {
    let mut a = Assembler::new();
    a.sym_addr(x(1), counter, 0, SymAccess::Direct);
    a.emit(A64Inst::AtomicRmw {
        op: AtomicOp::Add,
        size: MemSize::X,
        acquire: true,
        release: true,
        rs: x(0),
        rt: x(0),
        rn: x(1),
    });
    a.emit(A64Inst::ret());
    a
}

/// `u32 wz_cas32(u32 *p, u32 expected, u32 desired)` — returns the old value.
fn cas32() -> Assembler {
    let mut a = Assembler::new();
    a.emit(A64Inst::Cas { size: MemSize::W, acquire: true, release: true, rs: x(1), rt: x(2), rn: x(0) });
    a.emit(A64Inst::mov(W, x(0), x(1)));
    a.emit(A64Inst::ret());
    a
}

/// `void wz_vadd(const u32 *a, const u32 *b, u32 *out)` — NEON `add.4s` via
/// memory, plus a literal-pool vector constant added on top.
fn vadd() -> Assembler {
    let mut a = Assembler::new();
    a.emit(A64Inst::VecLdSt1 { load: true, arr: VArr::S4, rt: v(0), regs: 1, rn: x(0), post: None });
    a.emit(A64Inst::VecLdSt1 { load: true, arr: VArr::S4, rt: v(1), regs: 1, rn: x(1), post: None });
    a.emit(A64Inst::vec(VecBinOp::Add, VArr::S4, v(0), v(0), v(1)));
    // + {1000, 2000, 3000, 4000} from the literal pool.
    let k: u128 = 1000 | (2000 << 32) | (3000 << 64) | (4000 << 96);
    a.load_literal(PoolDst::Q(v(2)), k);
    a.emit(A64Inst::vec(VecBinOp::Add, VArr::S4, v(0), v(0), v(2)));
    a.emit(A64Inst::VecLdSt1 { load: false, arr: VArr::S4, rt: v(0), regs: 1, rn: x(2), post: None });
    a.emit(A64Inst::ret());
    a
}

/// `u64 wz_popcount(u64 x)` — `fmov d0, x0; cnt.8b; addv.8b; umov`.
fn popcount() -> Assembler {
    let mut a = Assembler::new();
    a.emit(A64Inst::FmovFromGpr { size: FpSize::D, int_size: X, rd: v(0), rn: x(0) });
    a.emit(A64Inst::vec_un(VecUnOp::Cnt, VArr::B8, v(0), v(0)));
    a.emit(A64Inst::VecAcross { op: VecAcrossOp::Addv, arr: VArr::B8, rd: v(0), rn: v(0) });
    a.emit(A64Inst::VecUmov { elem: ElemSize::B, rd: x(0), rn: v(0), index: 0 });
    a.emit(A64Inst::ret());
    a
}

/// `double wz_fma_pi(double x)` — `x * pi + 1.0` with a literal-pool `pi`
/// and an `fmov` immediate.
fn fma_pi() -> Assembler {
    let mut a = Assembler::new();
    a.load_literal(PoolDst::D(v(1)), u128::from(std::f64::consts::PI.to_bits()));
    a.emit(A64Inst::FpMovImm { size: FpSize::D, rd: v(2), imm8: fp_imm8_from_f64(1.0).unwrap() });
    a.emit(A64Inst::FpTernary { op: FpTernOp::Fmadd, size: FpSize::D, rd: v(0), rn: v(0), rm: v(1), ra: v(2) });
    a.emit(A64Inst::ret());
    a
}

/// `u64 wz_far(u64 x)` — relaxed `cbz`/`tbnz`/`b.cond` across > 1 MiB of
/// code, and a literal that must be placed in a forced island.
fn far() -> Assembler {
    let mut a = Assembler::new();
    let (zero, odd, big, tail) = (a.new_label(), a.new_label(), a.new_label(), a.new_label());
    a.load_literal(PoolDst::X(x(9)), 0x0123_4567_89ab_cdef);
    a.cbz(X, x(0), zero);
    a.tbnz(x(0), 0, odd);
    a.emit(A64Inst::cmp_imm(X, x(0), 100));
    a.b_cond(Cond::Hi, big);
    a.b(tail);
    for _ in 0..(300 * 1024) {
        a.emit(A64Inst::Nop);
    }
    a.bind(zero);
    a.emit(A64Inst::mov(X, x(0), x(9))); // literal value
    a.emit(A64Inst::ret());
    a.bind(odd);
    a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: X, rd: x(0), imm16: 1, shift: 0 });
    a.emit(A64Inst::ret());
    a.bind(big);
    a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: X, rd: x(0), imm16: 2, shift: 0 });
    a.emit(A64Inst::ret());
    a.bind(tail);
    a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: X, rd: x(0), imm16: 3, shift: 0 });
    a.emit(A64Inst::ret());
    a
}

#[test]
fn native_assembled_functions_link_and_run() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);
    let counter = SymRef(100);

    let far_out = far().finish().unwrap();
    assert!(far_out.relaxed_branches >= 3, "far() must exercise relaxation");
    // The only pool is a forced mid-function island (the function is
    // > 1 MiB, so an end-of-function pool would be out of `ldr` range).
    assert!(far_out.code.len() > 1 << 20);
    assert_eq!(far_out.pool_islands, 1);

    module.functions.push(function(1, "wz_gcd", gcd()));
    module.functions.push(function(2, "wz_switch", switch()));
    module.functions.push(function(3, "wz_atomic_add", atomic_add(counter)));
    module.functions.push(function(4, "wz_cas32", cas32()));
    module.functions.push(function(5, "wz_vadd", vadd()));
    module.functions.push(function(6, "wz_popcount", popcount()));
    module.functions.push(function(7, "wz_fma_pi", fma_pi()));
    module.functions.push(function(8, "wz_far", far()));
    module.data.push(DataObject {
        symbol: sym(counter.0, "wz_counter", SymbolKind::Data),
        section: SectionKind::Data,
        bytes: 40u64.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: true,
        comdat: None,
        section_override: None,
    });

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: false,
        fold_rodata: false,
        cold_section_split: false,
        emit_addrsig: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let obj = write_object(&target, &module, &opts).expect("Mach-O emission");

    let dir = std::env::temp_dir().join(format!("wz_arm64_native_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let obj_path = dir.join("asm.o");
    let c_path = dir.join("driver.c");
    let bin_path = dir.join("runner");
    fs::write(&obj_path, &obj).unwrap();
    fs::write(
        &c_path,
        r#"#include <stdint.h>
#include <stdio.h>

extern uint64_t wz_gcd(uint64_t, uint64_t);
extern uint64_t wz_switch(uint64_t);
extern uint64_t wz_atomic_add(uint64_t);
extern uint32_t wz_cas32(uint32_t *, uint32_t, uint32_t);
extern void wz_vadd(const uint32_t *, const uint32_t *, uint32_t *);
extern uint64_t wz_popcount(uint64_t);
extern double wz_fma_pi(double);
extern uint64_t wz_far(uint64_t);
extern uint64_t wz_counter;

int main(void) {
    int bad = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); bad = 1; } } while (0)
    CHECK(wz_gcd(1071, 462) == 21);
    CHECK(wz_gcd(17, 0) == 17);
    CHECK(wz_gcd(0x100000000ULL * 6, 0x100000000ULL * 4) == 0x200000000ULL);
    CHECK(wz_switch(0) == 11);
    CHECK(wz_switch(1) == 0x123456789abcdef0ULL);
    CHECK(wz_switch(2) == UINT64_MAX - 5);
    CHECK(wz_switch(3) == 0x5555555555555555ULL);
    CHECK(wz_switch(4) == 0xffff0000ffffULL);
    CHECK(wz_switch(5) == 999);
    CHECK(wz_switch(123456) == 999);
    CHECK(wz_atomic_add(2) == 40);
    CHECK(wz_atomic_add(5) == 42);
    CHECK(wz_counter == 47);
    uint32_t cell = 7;
    CHECK(wz_cas32(&cell, 7, 9) == 7 && cell == 9);
    CHECK(wz_cas32(&cell, 7, 1) == 9 && cell == 9);
    uint32_t a[4] = {1, 2, 3, 0xffffffffu}, b[4] = {10, 20, 30, 2}, o[4] = {0};
    wz_vadd(a, b, o);
    CHECK(o[0] == 1011 && o[1] == 2022 && o[2] == 3033 && o[3] == 4001);
    CHECK(wz_popcount(0) == 0);
    CHECK(wz_popcount(UINT64_MAX) == 64);
    CHECK(wz_popcount(0x8000000000000001ULL) == 2);
    CHECK(wz_fma_pi(2.0) == 2.0 * 3.141592653589793 + 1.0);
    CHECK(wz_far(0) == 0x0123456789abcdefULL);
    CHECK(wz_far(7) == 1);
    CHECK(wz_far(200) == 2);
    CHECK(wz_far(50) == 3);
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad;
}
"#,
    )
    .unwrap();

    let link = |sdkroot: Option<&str>| {
        let mut cmd = Command::new("cc");
        cmd.args(["-arch", "arm64"]).arg(&c_path).arg(&obj_path).arg("-o").arg(&bin_path);
        if let Some(sdk) = sdkroot {
            cmd.env("SDKROOT", sdk);
        }
        cmd.output().expect("invoke cc")
    };
    let mut out = link(None);
    if !out.status.success() {
        // Some hosts have a CommandLineTools SDK newer than the active
        // linker understands; retry against the active Xcode SDK.
        if let Ok(sdk) = Command::new("xcrun").args(["--sdk", "macosx", "--show-sdk-path"]).output()
            && sdk.status.success()
        {
            out = link(Some(String::from_utf8_lossy(&sdk.stdout).trim()));
        }
    }
    if !out.status.success() {
        let _ = fs::remove_dir_all(&dir);
        panic!(
            "link failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let run = Command::new(&bin_path).output().expect("run");
    let _ = fs::remove_dir_all(&dir);
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "runner failed ({:?}):\n{stdout}\n{}", run.status, String::from_utf8_lossy(&run.stderr));
    assert_eq!(stdout.trim(), "OK");
}

#[test]
fn inline_fill_dyn_matches_reference_across_all_edge_lengths() {
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_ir::{FunctionBuilder, FunctionMeta, Module, OptLevel, Signature, TypeId};
    use wz_target::CallingConv;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let mk_meta = || {
        let mut meta = FunctionMeta::new(target.features);
        meta.opt_level = OptLevel::Aggressive;
        meta
    };
    // 1. Constant 0xFF dynamic-length memset (inside a 1-iteration loop to exercise InlineFillDyn)
    let f_ff = m.define_function(
        "wz_fill_ff",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Aapcs64),
        Some(mk_meta()),
    );
    {
        let f = m.defined_func_mut(f_ff).unwrap();
        let entry = f.create_block();
        let loop_bb = f.create_block();
        let exit = f.create_block();
        let (p, n) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let c = b.const_int(TypeId::I8, 0xff);
        let cont = b.const_int(TypeId::I1, 0);
        b.jump(loop_bb);
        b.switch_to_block(loop_bb);
        b.memset(p, c, n, 1, false);
        b.branch(cont, loop_bb, exit);
        b.switch_to_block(exit);
        b.ret(&[]);
        b.finish();
    }
    // 2. Constant 0x00 dynamic-length memset (inside a 1-iteration loop)
    let f_zero = m.define_function(
        "wz_fill_zero",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Aapcs64),
        Some(mk_meta()),
    );
    {
        let f = m.defined_func_mut(f_zero).unwrap();
        let entry = f.create_block();
        let loop_bb = f.create_block();
        let exit = f.create_block();
        let (p, n) = (f.params[0], f.params[1]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let c = b.const_int(TypeId::I8, 0);
        let cont = b.const_int(TypeId::I1, 0);
        b.jump(loop_bb);
        b.switch_to_block(loop_bb);
        b.memset(p, c, n, 1, false);
        b.branch(cont, loop_bb, exit);
        b.switch_to_block(exit);
        b.ret(&[]);
        b.finish();
    }
    // 3. Dynamic byte + dynamic length memset (inside a 1-iteration loop)
    let f_dyn = m.define_function(
        "wz_fill_dyn",
        Signature::new(
            vec![TypeId::PTR, TypeId::I8, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        ),
        Some(mk_meta()),
    );
    {
        let f = m.defined_func_mut(f_dyn).unwrap();
        let entry = f.create_block();
        let loop_bb = f.create_block();
        let exit = f.create_block();
        let (p, byte, n) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let cont = b.const_int(TypeId::I1, 0);
        b.jump(loop_bb);
        b.switch_to_block(loop_bb);
        b.memset(p, byte, n, 1, false);
        b.branch(cont, loop_bb, exit);
        b.switch_to_block(exit);
        b.ret(&[]);
        b.finish();
    }

    wz_ir::verify_module(&m).unwrap();
    let func_syms = [SymRef(0), SymRef(1), SymRef(2)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 3,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&m, &ctx).expect("compile_module");
    let mut obj = ObjectModule::new(target);
    let names = ["wz_fill_ff", "wz_fill_zero", "wz_fill_dyn"];
    for (idx, cf) in compiled.functions.iter().enumerate() {
        obj.functions.push(DefinedFunction {
            symbol: sym(idx as u32, names[idx], SymbolKind::Function),
            bytes: cf.bytes.clone(),
            align: cf.align,
            relocs: cf.relocs.clone(),
            unwind: Some(UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_FRAMELESS,
                fallback_cfi: None,
                lsda: None,
                personality: None,
            }),
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    let obj_bytes = write_object(
        &target,
        &obj,
        &ObjectOptions {
            debug_format: DebugFormat::None,
            ..Default::default()
        },
    )
    .expect("write_object");

    let workdir = std::env::temp_dir().join(format!("wz_filldyn_check_{}", std::process::id()));
    let _ = fs::remove_dir_all(&workdir);
    fs::create_dir_all(&workdir).expect("mkdir");
    let (obj_f, src_f, exe_f) = (
        workdir.join("fill.o"),
        workdir.join("check.c"),
        workdir.join("check_bin"),
    );
    fs::write(&obj_f, obj_bytes).expect("write obj");
    fs::write(
        &src_f,
        r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void wz_fill_ff(uint8_t *p, uint64_t n);
extern void wz_fill_zero(uint8_t *p, uint64_t n);
extern void wz_fill_dyn(uint8_t *p, uint8_t v, uint64_t n);

static int verify_fill(uint8_t mode, uint8_t val, uint64_t n, uint64_t align_off) {
    uint8_t buf[1024];
    memset(buf, 0xA5, sizeof(buf));
    uint8_t *dst = buf + 32 + align_off;
    if (mode == 0) wz_fill_ff(dst, n);
    else if (mode == 1) wz_fill_zero(dst, n);
    else wz_fill_dyn(dst, val, n);
    for (size_t i = 0; i < 32 + align_off; i++)
        if (buf[i] != 0xA5) return 1;
    for (size_t i = 0; i < n; i++)
        if (dst[i] != val) return 2;
    for (size_t i = 32 + align_off + n; i < sizeof(buf); i++)
        if (buf[i] != 0xA5) return 3;
    return 0;
}

int main(void) {
    const uint64_t lens[] = {0,1,2,3,4,5,6,7,8,9,15,16,17,23,24,31,32,33,47,48,63,64,65,95,96,97,127,128,129,191,192,255,256,792};
    for (size_t i = 0; i < sizeof(lens)/sizeof(lens[0]); i++) {
        for (uint64_t off = 0; off < 3; off++) {
            if (verify_fill(0, 0xFF, lens[i], off)) return 1;
            if (verify_fill(1, 0x00, lens[i], off)) return 2;
            if (verify_fill(2, 0x5A, lens[i], off)) return 3;
        }
    }
    puts("OK");
    return 0;
}
"#,
    )
    .expect("write c");

    let cc_res = Command::new("cc")
        .args(["-arch", "arm64"])
        .arg(&src_f)
        .arg(&obj_f)
        .arg("-o")
        .arg(&exe_f)
        .output()
        .expect("cc");
    assert!(
        cc_res.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_res.stderr)
    );
    let exec_res = Command::new(&exe_f).output().expect("exec");
    let _ = fs::remove_dir_all(&workdir);
    assert!(exec_res.status.success(), "fill check binary failed");
    assert_eq!(String::from_utf8_lossy(&exec_res.stdout).trim(), "OK");
}

#[test]
fn inline_copy_dyn_matches_reference_across_all_edge_lengths() {
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_ir::{FunctionBuilder, FunctionMeta, Module, OptLevel, Signature, TypeId};
    use wz_target::CallingConv;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let mut meta = FunctionMeta::new(target.features);
    meta.opt_level = OptLevel::Aggressive;

    let f_copy = m.define_function(
        "wz_copy_dyn",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        ),
        Some(meta),
    );
    {
        let f = m.defined_func_mut(f_copy).unwrap();
        let bb = f.create_block();
        let (dst, src, len) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        b.memcpy(dst, src, len, 1, false);
        b.ret(&[]);
    }

    wz_ir::verify_module(&m).unwrap();
    let func_syms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&m, &ctx).expect("compile_module");
    let mut obj = ObjectModule::new(target);
    for h in &compiled.helper_externs {
        let mut s = sym(h.sym.0, &h.name, SymbolKind::Function);
        s.linkage = Linkage::External;
        obj.extern_symbols.push(s);
    }
    let cf = &compiled.functions[0];
    obj.functions.push(DefinedFunction {
        symbol: sym(0, "wz_copy_dyn", SymbolKind::Function),
        bytes: cf.bytes.clone(),
        align: cf.align,
        relocs: cf.relocs.clone(),
        unwind: Some(cf.unwind.clone()),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });
    for of in &compiled.outlined_functions {
        let mut s = sym(of.sym.0, &of.name, SymbolKind::Function);
        s.linkage = Linkage::Local;
        obj.functions.push(DefinedFunction {
            symbol: s,
            bytes: of.bytes.clone(),
            align: of.align,
            relocs: of.relocs.clone(),
            unwind: Some(of.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    let obj_bytes = write_object(
        &target,
        &obj,
        &ObjectOptions {
            debug_format: DebugFormat::None,
            ..Default::default()
        },
    )
    .expect("write_object");

    let workdir = std::env::temp_dir().join(format!("wz_copydyn_check_{}", std::process::id()));
    let _ = fs::remove_dir_all(&workdir);
    fs::create_dir_all(&workdir).expect("mkdir");
    let (obj_f, src_f, exe_f) = (
        workdir.join("copy.o"),
        workdir.join("check.c"),
        workdir.join("check_bin"),
    );
    fs::write(&obj_f, obj_bytes).expect("write obj");
    fs::write(
        &src_f,
        r#"#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void wz_copy_dyn(uint8_t *dst, const uint8_t *src, uint64_t n);

static int verify_copy(uint64_t n, uint64_t dst_off, uint64_t src_off) {
    uint8_t src_buf[256];
    uint8_t dst_buf[256];
    for (size_t i = 0; i < sizeof(src_buf); i++) src_buf[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    memset(dst_buf, 0xA5, sizeof(dst_buf));
    uint8_t *dst = dst_buf + 32 + dst_off;
    const uint8_t *src = src_buf + 16 + src_off;
    wz_copy_dyn(dst, src, n);
    for (size_t i = 0; i < 32 + dst_off; i++)
        if (dst_buf[i] != 0xA5) return 1;
    for (size_t i = 0; i < n; i++)
        if (dst[i] != src[i]) return 2;
    for (size_t i = 32 + dst_off + n; i < sizeof(dst_buf); i++)
        if (dst_buf[i] != 0xA5) return 3;
    return 0;
}

int main(void) {
    const uint64_t lens[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 64, 65, 100};
    for (size_t i = 0; i < sizeof(lens)/sizeof(lens[0]); i++) {
        for (uint64_t doff = 0; doff < 4; doff++) {
            for (uint64_t soff = 0; soff < 4; soff++) {
                if (verify_copy(lens[i], doff, soff)) {
                    fprintf(stderr, "FAIL len=%llu doff=%llu soff=%llu\n",
                            (unsigned long long)lens[i],
                            (unsigned long long)doff,
                            (unsigned long long)soff);
                    return 1;
                }
            }
        }
    }
    puts("OK");
    return 0;
}
"#,
    )
    .expect("write c");

    let cc_res = Command::new("cc")
        .args(["-arch", "arm64"])
        .arg(&src_f)
        .arg(&obj_f)
        .arg("-o")
        .arg(&exe_f)
        .output()
        .expect("cc");
    assert!(
        cc_res.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_res.stderr)
    );
    let exec_res = Command::new(&exe_f).output().expect("exec");
    let _ = fs::remove_dir_all(&workdir);
    assert!(
        exec_res.status.success(),
        "copy check binary failed: {}",
        String::from_utf8_lossy(&exec_res.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&exec_res.stdout).trim(), "OK");
}
