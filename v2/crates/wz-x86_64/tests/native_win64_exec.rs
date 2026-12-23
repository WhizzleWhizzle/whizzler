//! Native Windows x86-64 PE/COFF execution & parity tests for `wz-x86_64`.
//!
//! Compiles `wz-ir` modules (unoptimized and optimized via `wz-opt`) through
//! `wz-x86_64` -> `wz-obj` PE/COFF `.obj` -> MSVC `link.exe` -> native `.exe`,
//! executes them on the Windows x86-64 host across `x86-64-v1` (baseline SSE2)
//! and `x86-64-v3` (AVX2 + BMI1/BMI2 + FMA + LZCNT + POPCNT), and asserts
//! bit-for-bit parity against `wz_ir::Interpreter`.

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use object::Object;
use wz_ir::{
    CallingConv, DataSection, FCmpPred, FuncId, FunctionMeta, FuzzGenConfig, ICmpPred, InstFlags,
    InterpConfig, InterpStatus, InterpValue, Interpreter, Linkage, Module, ModuleBuilder, Opcode,
    RandomIrGenerator, Signature, TypeId, verify_module,
};
use wz_obj::{
    DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
    SectionKind, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
use wz_opt::{OptLevel, OptPipeline};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TestTier {
    V1Baseline,
    V3Avx2,
}

fn win64_target(tier: TestTier) -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    t.features = CpuFeatures::X86_64(match tier {
        TestTier::V1Baseline => X86_64Features::baseline(),
        TestTier::V3Avx2 => X86_64Features::x86_64_v3(),
    });
    t
}

fn temp_dir_for(tag: &str) -> PathBuf {
    let id = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wz_x86_64_native_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn map_linkage(l: Linkage) -> ObjLinkage {
    match l {
        Linkage::Internal | Linkage::Private => ObjLinkage::Local,
        Linkage::External => ObjLinkage::Global,
        Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::LinkOnceOdr => {
            ObjLinkage::Weak
        }
        Linkage::Common => ObjLinkage::Common,
        Linkage::AvailableExternally => ObjLinkage::Local,
    }
}

fn declare_local(
    mb: &mut ModuleBuilder,
    name: &str,
    params: Vec<TypeId>,
    returns: Vec<TypeId>,
) -> FuncId {
    let sig = Signature::new(params, returns, CallingConv::C);
    let mut meta = FunctionMeta::new(mb.module().target.features);
    meta.linkage = Linkage::Internal;
    mb.declare_function_with_meta(name, sig, meta)
}

fn compile_to_coff_obj(module: &Module) -> (CompiledModule, Vec<u8>) {
    if let Err(errs) = verify_module(module) {
        panic!(
            "wz-ir verification failed before x86-64 codegen: {errs:#?}\n{}",
            wz_ir::print_module(module)
        );
    }

    let mut next_sym: u32 = 1;
    let mut func_syms = Vec::with_capacity(module.func_index.len());
    for _ in 0..module.func_index.len() {
        func_syms.push(SymRef(next_sym));
        next_sym += 1;
    }
    let mut data_syms = Vec::with_capacity(module.data_objects.len());
    let mut extern_data = Vec::with_capacity(module.data_objects.len());
    for _ in 0..module.data_objects.len() {
        data_syms.push(SymRef(next_sym));
        extern_data.push(false);
        next_sym += 1;
    }

    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &extern_data,
        first_free_sym: next_sym,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        patchable_min_prefix: 0,
    };
    let compiled = compile_module(module, &ctx).unwrap_or_else(|e| {
        panic!(
            "wz-x86_64 compile_module failed: {e}\n{}",
            wz_ir::print_module(module)
        )
    });

    let mut obj_funcs = Vec::with_capacity(compiled.functions.len());
    for cf in &compiled.functions {
        let ir_f = module.defined_func(cf.func).expect("defined function");
        obj_funcs.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(func_syms[cf.func.index()].0),
                name: ir_f.name.clone(),
                linkage: map_linkage(ir_f.meta.linkage),
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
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
    }

    let mut obj_data = Vec::with_capacity(module.data_objects.len());
    for (idx, d) in module.data_objects.iter().enumerate() {
        let section = match d.section {
            DataSection::Rodata => SectionKind::Rodata,
            DataSection::Data => SectionKind::Data,
            DataSection::Bss => SectionKind::Bss,
            DataSection::Tls => SectionKind::TlsData,
        };
        obj_data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(data_syms[idx].0),
                name: d.name.clone(),
                linkage: map_linkage(d.linkage),
                visibility: ObjVisibility::Default,
                kind: if d.section == DataSection::Tls {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                },
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align.max(1),
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }

    let mut extern_symbols = Vec::new();
    for ext in &module.extern_funcs {
        extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(func_syms[ext.id.index()].0),
            name: ext.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
    }
    for helper in &compiled.helper_externs {
        extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(helper.sym.0),
            name: helper.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: if helper.name == "_tls_index" {
                SymbolKind::Data
            } else {
                SymbolKind::Function
            },
            weak_import: false,
            verbatim_name: false,
        });
    }

    let obj_mod = ObjectModule {
        target: module.target,
        options: ObjectOptions::default(),
        functions: obj_funcs,
        function_aliases: Vec::new(),
        data: obj_data,
        data_aliases: Vec::new(),
        extern_symbols,
        debug_info: None,
        personality: None,
        retained_symbols: Vec::new(),
        embedded_wzir: None,
    };
    let obj_bytes = wz_obj::write_object(&module.target, &obj_mod, &obj_mod.options)
        .expect("wz_obj::write_object COFF emission");
    (compiled, obj_bytes)
}

fn link_and_run_win64(tag: &str, obj_bytes: &[u8]) -> i32 {
    let dir = TempDirGuard(temp_dir_for(tag));
    let obj_path = dir.0.join("test.obj");
    let exe_path = dir.0.join("test.exe");
    std::fs::write(&obj_path, obj_bytes).expect("write .obj");

    let link_out = Command::new("link.exe")
        .arg("/NOLOGO")
        .arg("/SUBSYSTEM:CONSOLE")
        .arg("/INCREMENTAL:NO")
        .arg(format!("/OUT:{}", exe_path.display()))
        .arg(&obj_path)
        .arg("libcmt.lib")
        .arg("libvcruntime.lib")
        .arg("libucrt.lib")
        .arg("kernel32.lib")
        .output()
        .expect("invoke MSVC link.exe");
    assert!(
        link_out.status.success(),
        "MSVC link.exe failed for {tag}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&exe_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe_path.display()));
    run_out
        .status
        .code()
        .unwrap_or_else(|| panic!("{} terminated without exit code", exe_path.display()))
}

fn interp_call_i64(module: &Module, func: FuncId, args: &[InterpValue]) -> u64 {
    let mut interp = Interpreter::new(
        module,
        InterpConfig {
            step_fuel: 200_000,
            ..InterpConfig::default()
        },
    );
    match interp.run(func, args) {
        Ok(outcome) => match outcome.status {
            InterpStatus::Returned(vals) => match vals.first() {
                Some(InterpValue::Int { bits, .. }) => *bits as u64,
                other => panic!("expected Int return, got {other:?}"),
            },
            other => panic!("interpreter did not return normally: {other:?}"),
        },
        Err(e) => panic!("interpreter errored: {e:?}"),
    }
}

fn interp_call_i32(module: &Module, func: FuncId, args: &[InterpValue]) -> i32 {
    interp_call_i64(module, func, args) as i32
}

fn open_entry(fb: &mut wz_ir::FunctionBuilder<'_>) {
    let bb = fb.create_block();
    fb.switch_to_block(bb);
}

/// Builds a `main() -> i32` returning 0 if all `checks` are true, else 1-based failing index.
fn emit_check_chain(fb: &mut wz_ir::FunctionBuilder<'_>, checks: &[wz_ir::ValueId]) {
    let mut cur_bb = fb.current_block();
    for (idx, &ok) in checks.iter().enumerate() {
        let next_bb = fb.create_block();
        let fail_bb = fb.create_block();
        fb.switch_to_block(cur_bb);
        fb.branch(ok, next_bb, fail_bb);

        fb.switch_to_block(fail_bb);
        let code = fb.const_int(TypeId::I32, (idx + 1) as u128);
        fb.ret(&[code]);

        cur_bb = next_bb;
    }
    fb.switch_to_block(cur_bb);
    let zero = fb.const_int(TypeId::I32, 0);
    fb.ret(&[zero]);
}

#[test]
fn win64_scalar_abi_recursion_globals_and_opt() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        for opt in [false, true] {
            let target = win64_target(tier);
            let mut mb = ModuleBuilder::new(target);

            // Mutable global counter initialized to 100.
            let g_counter = mb.add_data(
                "wz_test_global",
                8,
                DataSection::Data,
                100i64.to_le_bytes().to_vec(),
            );

            // Recursive fib(n: i64) -> i64
            let fib_id = declare_local(&mut mb, "fib", vec![TypeId::I64], vec![TypeId::I64]);
            {
                let mut fb = mb.build_function(fib_id);
                open_entry(&mut fb);
                let n = fb.param(0);
                let two = fb.const_int(TypeId::I64, 2);
                let cond = fb.icmp(ICmpPred::Slt, n, two);
                let base_bb = fb.create_block();
                let rec_bb = fb.create_block();
                fb.branch(cond, base_bb, rec_bb);

                fb.switch_to_block(base_bb);
                fb.ret(&[n]);

                fb.switch_to_block(rec_bb);
                let one = fb.const_int(TypeId::I64, 1);
                let n1 = fb.sub(n, one);
                let n2 = fb.sub(n, two);
                let r1 = fb.call(fib_id, &[n1], TypeId::I64, None, None).unwrap();
                let r2 = fb.call(fib_id, &[n2], TypeId::I64, None, None).unwrap();
                let sum = fb.add(r1, r2);
                fb.ret(&[sum]);
                fb.finish();
            }

            // 8-argument mixed GPR + FP function exercising Win64 positional slots
            // (rcx, xmm1, r8, xmm3) AND stack arguments at [rsp+32..64].
            let mix8_id = declare_local(
                &mut mb,
                "mix8",
                vec![
                    TypeId::I64,
                    TypeId::F64,
                    TypeId::I64,
                    TypeId::F64,
                    TypeId::I64,
                    TypeId::F64,
                    TypeId::I64,
                    TypeId::I64,
                ],
                vec![TypeId::I64],
            );
            {
                let mut fb = mb.build_function(mix8_id);
                open_entry(&mut fb);
                let a0 = fb.param(0);
                let f1 = fb.param(1);
                let a2 = fb.param(2);
                let f3 = fb.param(3);
                let a4 = fb.param(4);
                let f5 = fb.param(5);
                let a6 = fb.param(6);
                let a7 = fb.param(7);

                let fsum1 = fb.binop(Opcode::FAdd, InstFlags::NONE, f1, f3);
                let fsum2 = fb.binop(Opcode::FAdd, InstFlags::NONE, fsum1, f5);
                let fi = fb.cast(Opcode::FPToSI, fsum2, TypeId::I64);

                let s1 = fb.add(a0, a2);
                let s2 = fb.add(s1, a4);
                let s3 = fb.add(s2, a6);
                let s4 = fb.add(s3, a7);
                let total = fb.add(s4, fi);
                fb.ret(&[total]);
                fb.finish();
            }

            // Indirect call helper + xmm6..xmm15 survival + bit ops + global memory.
            let helper_clobber = declare_local(
                &mut mb,
                "clobber_volatiles",
                vec![TypeId::F64],
                vec![TypeId::F64],
            );
            {
                let mut fb = mb.build_function(helper_clobber);
                open_entry(&mut fb);
                let x = fb.param(0);
                let c = fb.const_f64(2.5);
                let r = fb.binop(Opcode::FMul, InstFlags::NONE, x, c);
                fb.ret(&[r]);
                fb.finish();
            }

            let bit_and_xmm_id =
                declare_local(&mut mb, "bit_and_xmm", vec![TypeId::I64], vec![TypeId::I64]);
            {
                let mut fb = mb.build_function(bit_and_xmm_id);
                open_entry(&mut fb);
                let x = fb.param(0);
                let v0 = fb.const_f64(1.0);
                let v1 = fb.const_f64(2.0);
                let v2 = fb.const_f64(3.0);
                let v3 = fb.const_f64(4.0);
                let v4 = fb.const_f64(5.0);
                let v5 = fb.const_f64(6.0);
                let fp = fb.addr_of_func(helper_clobber);
                let sig = Signature::new(vec![TypeId::F64], vec![TypeId::F64], CallingConv::C);
                let cr = fb.indirect_call(fp, sig, &[v2], None, None).unwrap();
                let a = fb.binop(Opcode::FAdd, InstFlags::NONE, v0, v1);
                let b = fb.binop(Opcode::FAdd, InstFlags::NONE, v2, v3);
                let c = fb.binop(Opcode::FAdd, InstFlags::NONE, v4, v5);
                let d = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
                let e = fb.binop(Opcode::FAdd, InstFlags::NONE, d, c);
                let f = fb.binop(Opcode::FAdd, InstFlags::NONE, e, cr);
                let fi = fb.cast(Opcode::FPToSI, f, TypeId::I64);

                let pop = fb.unop(Opcode::Popcnt, InstFlags::NONE, x);
                let clz = fb.unop(Opcode::Clz, InstFlags::NONE, x);
                let ctz = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
                let bsw = fb.unop(Opcode::Bswap, InstFlags::NONE, x);
                let brv = fb.unop(Opcode::BitRev, InstFlags::NONE, x);
                let d3 = fb.const_int(TypeId::I64, 17);
                let q = fb.sdiv(x, d3);
                let r = fb.srem(x, d3);

                let gp = fb.addr_of_data(g_counter);
                let gv = fb.load(gp, TypeId::I64, 8);
                let gv2 = fb.add(gv, pop);
                fb.store(gp, gv2, 8);
                let gv3 = fb.load(gp, TypeId::I64, 8);

                let t1 = fb.add(pop, clz);
                let t2 = fb.add(t1, ctz);
                let t3 = fb.binop(Opcode::Xor, InstFlags::NONE, t2, bsw);
                let t4 = fb.binop(Opcode::Xor, InstFlags::NONE, t3, brv);
                let t5 = fb.add(t4, q);
                let t6 = fb.add(t5, r);
                let t7 = fb.add(t6, fi);
                let out = fb.add(t7, gv3);
                fb.ret(&[out]);
                fb.finish();
            }

            let probe_mod = mb.module().clone();
            let exp_fib = interp_call_i64(&probe_mod, fib_id, &[InterpValue::int(15, 64)]);
            assert_eq!(exp_fib, 610);
            let exp_mix8 = interp_call_i64(
                &probe_mod,
                mix8_id,
                &[
                    InterpValue::int(10, 64),
                    InterpValue::f64(1.25),
                    InterpValue::int(20, 64),
                    InterpValue::f64(2.5),
                    InterpValue::int(30, 64),
                    InterpValue::f64(3.25),
                    InterpValue::int(40, 64),
                    InterpValue::int(50, 64),
                ],
            );
            assert_eq!(exp_mix8, 157);
            let exp_bit = interp_call_i64(
                &probe_mod,
                bit_and_xmm_id,
                &[InterpValue::int(0x0123_4567_89AB_CDEFu64 as u128, 64)],
            );

            let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(main_id);
                open_entry(&mut fb);
                let c15 = fb.const_int(TypeId::I64, 15);
                let r_fib = fb.call(fib_id, &[c15], TypeId::I64, None, None).unwrap();
                let e_fib = fb.const_int(TypeId::I64, exp_fib as u128);
                let ok1 = fb.icmp(ICmpPred::Eq, r_fib, e_fib);

                let a0 = fb.const_int(TypeId::I64, 10);
                let f1 = fb.const_f64(1.25);
                let a2 = fb.const_int(TypeId::I64, 20);
                let f3 = fb.const_f64(2.5);
                let a4 = fb.const_int(TypeId::I64, 30);
                let f5 = fb.const_f64(3.25);
                let a6 = fb.const_int(TypeId::I64, 40);
                let a7 = fb.const_int(TypeId::I64, 50);
                let r_mix = fb
                    .call(mix8_id, &[a0, f1, a2, f3, a4, f5, a6, a7], TypeId::I64, None, None)
                    .unwrap();
                let e_mix = fb.const_int(TypeId::I64, exp_mix8 as u128);
                let ok2 = fb.icmp(ICmpPred::Eq, r_mix, e_mix);

                let bx = fb.const_int(TypeId::I64, 0x0123_4567_89AB_CDEFu64 as u128);
                let r_bit = fb
                    .call(bit_and_xmm_id, &[bx], TypeId::I64, None, None)
                    .unwrap();
                let e_bit = fb.const_int(TypeId::I64, exp_bit as u128);
                let ok3 = fb.icmp(ICmpPred::Eq, r_bit, e_bit);

                emit_check_chain(&mut fb, &[ok1, ok2, ok3]);
                fb.finish();
            }

            let mut module = mb.finish();
            assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
            if opt {
                let pipe = OptPipeline::for_level(OptLevel::Default, target);
                pipe.run_module(&mut module, None).expect("wz-opt O2");
            }
            let (_compiled, obj) = compile_to_coff_obj(&module);
            let exit = link_and_run_win64(&format!("scalar_{tier:?}_{opt}"), &obj);
            assert_eq!(
                exit, 0,
                "native Win64 execution failed (tier={tier:?}, opt={opt}, check={exit})"
            );
        }
    }
}

#[test]
fn win64_i128_addcarry_subborrow_and_no_setc_roundtrip() {
    let target = win64_target(TestTier::V3Avx2);
    let mut mb = ModuleBuilder::new(target);

    let carry_fn = declare_local(
        &mut mb,
        "carry_chain",
        vec![
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
        ],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(carry_fn);
        open_entry(&mut fb);
        let (a0, b0, a1, b1, a2, b2) = (
            fb.param(0),
            fb.param(1),
            fb.param(2),
            fb.param(3),
            fb.param(4),
            fb.param(5),
        );
        let zero_c = fb.const_int(TypeId::I1, 0);
        let p0 = fb.add_carry(a0, b0, zero_c);
        let s0 = fb.extract_result(p0, 0);
        let c0 = fb.extract_result(p0, 1);

        let p1 = fb.add_carry(a1, b1, c0);
        let s1 = fb.extract_result(p1, 0);
        let c1 = fb.extract_result(p1, 1);

        let p2 = fb.add_carry(a2, b2, c1);
        let s2 = fb.extract_result(p2, 0);
        let c2 = fb.extract_result(p2, 1);

        let c2_ext = fb.cast(Opcode::ZExt, c2, TypeId::I64);
        let h1 = fb.binop(Opcode::Xor, InstFlags::NONE, s0, s1);
        let h2 = fb.add(h1, s2);
        let h3 = fb.add(h2, c2_ext);
        fb.ret(&[h3]);
        fb.finish();
    }

    let i128_fn = declare_local(
        &mut mb,
        "i128_ops",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(i128_fn);
        open_entry(&mut fb);
        let (alo, ahi, blo, bhi) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let c64 = fb.const_int(TypeId::I128, 64);
        let alo128 = fb.cast(Opcode::ZExt, alo, TypeId::I128);
        let ahi128 = fb.cast(Opcode::ZExt, ahi, TypeId::I128);
        let ahi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, ahi128, c64);
        let a = fb.binop(Opcode::Or, InstFlags::NONE, alo128, ahi_sh);

        let blo128 = fb.cast(Opcode::ZExt, blo, TypeId::I128);
        let bhi128 = fb.cast(Opcode::ZExt, bhi, TypeId::I128);
        let bhi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, bhi128, c64);
        let b = fb.binop(Opcode::Or, InstFlags::NONE, blo128, bhi_sh);

        let sum = fb.add(a, b);
        let diff = fb.sub(a, b);
        let prod = fb.mul(sum, diff);
        let lo = fb.cast(Opcode::Trunc, prod, TypeId::I64);
        let hi_128 = fb.binop(Opcode::LShr, InstFlags::NONE, prod, c64);
        let hi = fb.cast(Opcode::Trunc, hi_128, TypeId::I64);

        let zc = fb.const_int(TypeId::I1, 0);
        let sb0 = fb.sub_borrow(alo, blo, zc);
        let d0 = fb.extract_result(sb0, 0);
        let br0 = fb.extract_result(sb0, 1);
        let sb1 = fb.sub_borrow(ahi, bhi, br0);
        let d1 = fb.extract_result(sb1, 0);
        let br1 = fb.extract_result(sb1, 1);
        let br1_ext = fb.cast(Opcode::ZExt, br1, TypeId::I64);

        let x1 = fb.binop(Opcode::Xor, InstFlags::NONE, lo, hi);
        let x2 = fb.add(x1, d0);
        let x3 = fb.binop(Opcode::Xor, InstFlags::NONE, x2, d1);
        let out = fb.add(x3, br1_ext);
        fb.ret(&[out]);
        fb.finish();
    }

    let probe = mb.module().clone();
    let exp_carry = interp_call_i64(
        &probe,
        carry_fn,
        &[
            InterpValue::int(u64::MAX as u128, 64),
            InterpValue::int(1, 64),
            InterpValue::int(u64::MAX as u128, 64),
            InterpValue::int(0, 64),
            InterpValue::int(0xFFFF_FFFF_FFFF_FFFEu64 as u128, 64),
            InterpValue::int(5, 64),
        ],
    );
    let exp_i128 = interp_call_i64(
        &probe,
        i128_fn,
        &[
            InterpValue::int(0xDEAD_BEEF_CAFE_BABEu64 as u128, 64),
            InterpValue::int(0x0000_0000_0000_0003u64 as u128, 64),
            InterpValue::int(0xFFFF_FFFF_FFFF_FF00u64 as u128, 64),
            InterpValue::int(0x0000_0000_0000_0005u64 as u128, 64),
        ],
    );

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let args_c = [
            fb.const_int(TypeId::I64, u64::MAX as u128),
            fb.const_int(TypeId::I64, 1),
            fb.const_int(TypeId::I64, u64::MAX as u128),
            fb.const_int(TypeId::I64, 0),
            fb.const_int(TypeId::I64, 0xFFFF_FFFF_FFFF_FFFEu64 as u128),
            fb.const_int(TypeId::I64, 5),
        ];
        let r_c = fb.call(carry_fn, &args_c, TypeId::I64, None, None).unwrap();
        let e_c = fb.const_int(TypeId::I64, exp_carry as u128);
        let ok1 = fb.icmp(ICmpPred::Eq, r_c, e_c);

        let args_128 = [
            fb.const_int(TypeId::I64, 0xDEAD_BEEF_CAFE_BABEu64 as u128),
            fb.const_int(TypeId::I64, 3),
            fb.const_int(TypeId::I64, 0xFFFF_FFFF_FFFF_FF00u64 as u128),
            fb.const_int(TypeId::I64, 5),
        ];
        let r_128 = fb
            .call(i128_fn, &args_128, TypeId::I64, None, None)
            .unwrap();
        let e_128 = fb.const_int(TypeId::I64, exp_i128 as u128);
        let ok2 = fb.icmp(ICmpPred::Eq, r_128, e_128);

        emit_check_chain(&mut fb, &[ok1, ok2]);
        fb.finish();
    }

    let module = mb.finish();
    assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
    let (compiled, obj) = compile_to_coff_obj(&module);

    let cf_carry = compiled
        .functions
        .iter()
        .find(|f| f.func == carry_fn)
        .expect("carry_chain compiled");
    let setc_count = cf_carry
        .bytes
        .windows(2)
        .filter(|w| *w == [0x0F, 0x92])
        .count();
    assert!(
        setc_count <= 1,
        "carry_chain should keep CF live across intermediate AddCarry without setc round-trips (found {setc_count} setc ops in {:02x?})",
        cf_carry.bytes
    );

    let exit = link_and_run_win64("i128_carry", &obj);
    assert_eq!(
        exit, 0,
        "i128/AddCarry native execution failed at check {exit}"
    );
}

#[test]
fn win64_bias_free_ieee754_fcmp_and_fp_ops() {
    let target = win64_target(TestTier::V1Baseline);
    let mut mb = ModuleBuilder::new(target);

    let pure_ogt = declare_local(
        &mut mb,
        "pure_ogt",
        vec![TypeId::F64, TypeId::F64],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(pure_ogt);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let c = fb.fcmp(FCmpPred::Ogt, a, b);
        let r = fb.cast(Opcode::ZExt, c, TypeId::I32);
        fb.ret(&[r]);
        fb.finish();
    }

    let all_preds = [
        FCmpPred::Oeq,
        FCmpPred::One,
        FCmpPred::Olt,
        FCmpPred::Ole,
        FCmpPred::Ogt,
        FCmpPred::Oge,
        FCmpPred::Ueq,
        FCmpPred::Une,
        FCmpPred::Ult,
        FCmpPred::Ule,
        FCmpPred::Ugt,
        FCmpPred::Uge,
        FCmpPred::Ord,
        FCmpPred::Uno,
    ];
    let fcmp_mask = declare_local(
        &mut mb,
        "fcmp_mask",
        vec![TypeId::F64, TypeId::F64],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(fcmp_mask);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let mut acc = fb.const_int(TypeId::I64, 0);
        for (bit, &pred) in all_preds.iter().enumerate() {
            let c = fb.fcmp(pred, a, b);
            let z = fb.cast(Opcode::ZExt, c, TypeId::I64);
            let sh = fb.const_int(TypeId::I64, bit as u128);
            let shifted = fb.binop(Opcode::Shl, InstFlags::NONE, z, sh);
            acc = fb.binop(Opcode::Or, InstFlags::NONE, acc, shifted);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    let pairs: [(f64, f64); 7] = [
        (1.0, 2.0),
        (2.0, 1.0),
        (3.5, 3.5),
        (-0.0, 0.0),
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::INFINITY, f64::NEG_INFINITY),
    ];

    let probe = mb.module().clone();
    let expected: Vec<u64> = pairs
        .iter()
        .map(|&(a, b)| {
            interp_call_i64(
                &probe,
                fcmp_mask,
                &[InterpValue::f64(a), InterpValue::f64(b)],
            )
        })
        .collect();

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let mut checks = Vec::new();
        for (&(a, b), &exp) in pairs.iter().zip(&expected) {
            let va = fb.const_float_bits(TypeId::F64, a.to_bits() as u128);
            let vb = fb.const_float_bits(TypeId::F64, b.to_bits() as u128);
            let got = fb
                .call(fcmp_mask, &[va, vb], TypeId::I64, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I64, exp as u128);
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }
        let vnan = fb.const_float_bits(TypeId::F64, f64::NAN.to_bits() as u128);
        let v1 = fb.const_f64(1.0);
        let v2 = fb.const_f64(2.0);
        let r0 = fb
            .call(pure_ogt, &[vnan, v1], TypeId::I32, None, None)
            .unwrap();
        let z32 = fb.const_int(TypeId::I32, 0);
        checks.push(fb.icmp(ICmpPred::Eq, r0, z32));
        let r1 = fb
            .call(pure_ogt, &[v2, v1], TypeId::I32, None, None)
            .unwrap();
        let o32 = fb.const_int(TypeId::I32, 1);
        checks.push(fb.icmp(ICmpPred::Eq, r1, o32));

        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
    let (compiled, obj) = compile_to_coff_obj(&module);

    let cf_ogt = compiled
        .functions
        .iter()
        .find(|f| f.func == pure_ogt)
        .expect("pure_ogt compiled");
    let has_parity_op = cf_ogt.bytes.windows(2).any(|w| {
        matches!(
            w,
            [0x0F, 0x8A] | [0x0F, 0x8B] | [0x0F, 0x9A] | [0x0F, 0x9B]
        )
    }) || cf_ogt.bytes.iter().any(|&b| b == 0x7A || b == 0x7B);
    assert!(
        !has_parity_op,
        "bias-free FCmp::Ogt must not emit parity checks: {:02x?}",
        cf_ogt.bytes
    );

    let exit = link_and_run_win64("fcmp_ieee754", &obj);
    assert_eq!(
        exit, 0,
        "IEEE-754 FCmp native execution failed at check {exit}"
    );
}

#[test]
fn win64_peeled_outlier_switch_jump_table() {
    let target = win64_target(TestTier::V1Baseline);
    let mut mb = ModuleBuilder::new(target);

    let sw_fn = declare_local(&mut mb, "dispatch_switch", vec![TypeId::I64], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(sw_fn);
        open_entry(&mut fb);
        let x = fb.param(0);
        let def_bb = fb.create_block();
        let mut cases = Vec::new();
        let mut case_bbs = Vec::new();
        for k in 0..12u64 {
            let bb = fb.create_block();
            cases.push((k as u128, bb));
            case_bbs.push((bb, (k * 100 + 7) as u128));
        }
        let outlier_bb = fb.create_block();
        cases.push((999_999u128, outlier_bb));
        case_bbs.push((outlier_bb, 424_242u128));

        fb.switch(x, def_bb, cases);

        for (bb, val) in case_bbs {
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I64, val);
            fb.ret(&[c]);
        }
        fb.switch_to_block(def_bb);
        let def_v = fb.const_int(TypeId::I64, 9999);
        fb.ret(&[def_v]);
        fb.finish();
    }

    let test_inputs: [i64; 7] = [0, 5, 11, 999_999, -1, 12, 123_456];
    let probe = mb.module().clone();
    let expected: Vec<u64> = test_inputs
        .iter()
        .map(|&v| interp_call_i64(&probe, sw_fn, &[InterpValue::int(v as u64 as u128, 64)]))
        .collect();

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let mut checks = Vec::new();
        for (&inp, &exp) in test_inputs.iter().zip(&expected) {
            let v = fb.const_int(TypeId::I64, inp as u64 as u128);
            let got = fb.call(sw_fn, &[v], TypeId::I64, None, None).unwrap();
            let ev = fb.const_int(TypeId::I64, exp as u128);
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }
        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
    let (_compiled, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("switch_jt", &obj);
    assert_eq!(exit, 0, "peeled-outlier jump table failed at check {exit}");
}

#[test]
fn win64_large_frame_chkstk_and_pdata_xdata() {
    let target = win64_target(TestTier::V1Baseline);
    let mut mb = ModuleBuilder::new(target);

    let big_fn = declare_local(&mut mb, "big_stack_frame", vec![TypeId::I64], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(big_fn);
        open_entry(&mut fb);
        let seed = fb.param(0);
        let slot = fb.create_slot(8192, 16);
        let base = fb.addr_of_slot(slot);

        let off0 = fb.const_int(TypeId::I64, 0);
        let off1 = fb.const_int(TypeId::I64, 4096);
        let off2 = fb.const_int(TypeId::I64, 8184);

        let p0 = fb.ptr_offset(base, off0);
        let p1 = fb.ptr_offset(base, off1);
        let p2 = fb.ptr_offset(base, off2);

        let k1 = fb.const_int(TypeId::I64, 111);
        let k2 = fb.const_int(TypeId::I64, 222);
        let v1 = fb.add(seed, k1);
        let v2 = fb.add(seed, k2);

        fb.store(p0, seed, 8);
        fb.store(p1, v1, 8);
        fb.store(p2, v2, 8);

        let l0 = fb.load(p0, TypeId::I64, 8);
        let l1 = fb.load(p1, TypeId::I64, 8);
        let l2 = fb.load(p2, TypeId::I64, 8);
        let s = fb.add(l0, l1);
        let total = fb.add(s, l2);
        fb.ret(&[total]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let s = fb.const_int(TypeId::I64, 1000);
        let r = fb.call(big_fn, &[s], TypeId::I64, None, None).unwrap();
        let exp = fb.const_int(TypeId::I64, 3333);
        let ok = fb.icmp(ICmpPred::Eq, r, exp);
        emit_check_chain(&mut fb, &[ok]);
        fb.finish();
    }

    let module = mb.finish();
    assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
    let (compiled, obj) = compile_to_coff_obj(&module);

    assert!(
        compiled
            .helper_externs
            .iter()
            .any(|h| h.name == "__chkstk"),
        "8192B Win64 frame must emit __chkstk helper extern"
    );
    let parsed = object::File::parse(&*obj).expect("parse COFF object");
    assert!(
        parsed.section_by_name(".pdata").is_some(),
        "COFF object missing .pdata"
    );
    assert!(
        parsed.section_by_name(".xdata").is_some(),
        "COFF object missing .xdata"
    );

    let exit = link_and_run_win64("chkstk_8k", &obj);
    assert_eq!(
        exit, 0,
        "__chkstk 8KB frame native execution failed (exit={exit})"
    );
}

#[test]
fn win64_simd_v128_v256_shuffles_popcnt_dot_and_reduce() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let simd128_fn =
            declare_local(&mut mb, "simd128_kernel", vec![TypeId::I32], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(simd128_fn);
            open_entry(&mut fb);
            let s = fb.param(0);
            let va_bytes: [u8; 16] = [
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            ];
            let vb_bytes: [u8; 16] = [
                16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
            ];
            let va = fb.const_vec(TypeId::V128_I8, &va_bytes);
            let vb = fb.const_vec(TypeId::V128_I8, &vb_bytes);

            let shuf_mask: [u8; 16] = [15, 0, 14, 1, 13, 2, 12, 3, 16, 31, 17, 30, 18, 29, 19, 28];
            let shuf = fb.vec_shuffle(va, vb, &shuf_mask);

            let pop = fb.vec_popcnt(shuf);
            let ones_b = fb.const_vec(TypeId::V128_I8, &[1u8; 16]);
            let acc_init = fb.vec_splat(s, TypeId::V128_I32);
            let udot = fb.vec_udot(Some(acc_init), pop, ones_b);
            let sdot = fb.vec_sdot(None, va, vb);
            let sum_v = fb.add(udot, sdot);
            let red_i32 = fb.vec_reduce(Opcode::VecReduceAdd, sum_v);
            let red_i64 = fb.cast(Opcode::SExt, red_i32, TypeId::I64);

            let msb_vec = fb.const_vec(
                TypeId::V128_I8,
                &[
                    0x80, 0x01, 0xFF, 0x00, 0x81, 0x7F, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0xFF,
                    0xFF, 0x00, 0x80,
                ],
            );
            let mm = fb.vec_movemask(msb_vec, TypeId::I32);
            let mm_i64 = fb.cast(Opcode::ZExt, mm, TypeId::I64);

            let out = fb.add(red_i64, mm_i64);
            fb.ret(&[out]);
            fb.finish();
        }

        let simd256_fn = if tier == TestTier::V3Avx2 {
            let fid = declare_local(&mut mb, "simd256_kernel", vec![], vec![TypeId::I64]);
            let mut fb = mb.build_function(fid);
            open_entry(&mut fb);
            let mut a256 = [0u8; 32];
            let mut b256 = [0u8; 32];
            for i in 0..32 {
                a256[i] = (i as u8).wrapping_mul(7).wrapping_add(1);
                b256[i] = (32 - i as u8).wrapping_mul(5);
            }
            let va = fb.const_vec(TypeId::V256_I8, &a256);
            let vb = fb.const_vec(TypeId::V256_I8, &b256);
            let mut mask32 = [0u8; 32];
            for (i, m) in mask32.iter_mut().enumerate() {
                *m = ((i * 11 + 5) % 64) as u8;
            }
            let sh = fb.vec_shuffle(va, vb, &mask32);
            let sum = fb.add(sh, va);
            let mm = fb.vec_movemask(sum, TypeId::I32);
            let out = fb.cast(Opcode::ZExt, mm, TypeId::I64);
            fb.ret(&[out]);
            fb.finish();
            Some(fid)
        } else {
            None
        };

        let probe = mb.module().clone();
        let exp128 = interp_call_i64(&probe, simd128_fn, &[InterpValue::int(7, 32)]);
        let exp256 = simd256_fn.map(|f| interp_call_i64(&probe, f, &[]));

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();
            let c7 = fb.const_int(TypeId::I32, 7);
            let r128 = fb
                .call(simd128_fn, &[c7], TypeId::I64, None, None)
                .unwrap();
            let e128 = fb.const_int(TypeId::I64, exp128 as u128);
            checks.push(fb.icmp(ICmpPred::Eq, r128, e128));

            if let (Some(f256), Some(e256)) = (simd256_fn, exp256) {
                let r256 = fb.call(f256, &[], TypeId::I64, None, None).unwrap();
                let ev = fb.const_int(TypeId::I64, e256 as u128);
                checks.push(fb.icmp(ICmpPred::Eq, r256, ev));
            }
            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_compiled, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("simd_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "SIMD native execution failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn win64_differential_fuzzed_native_exec_vs_interpreter() {
    let target = win64_target(TestTier::V3Avx2);
    let ir_gen = RandomIrGenerator::new(FuzzGenConfig {
        target,
        ops_per_block: 12,
        enable_simd: false,
        ..FuzzGenConfig::default()
    });
    let interp_cfg = InterpConfig {
        step_fuel: 50_000,
        ..InterpConfig::default()
    };
    let pipe = OptPipeline::for_level(OptLevel::Default, target);

    let mut tested = 0usize;
    let mut seed = 1u64;
    while tested < 24 && seed < 400 {
        let cur_seed = seed;
        seed += 1;
        let (mut m, entry) = ir_gen.generate(
            cur_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(13),
        );
        if verify_module(&m).is_err() {
            continue;
        }
        let Some(entry_fn) = m.defined_func(entry) else {
            continue;
        };
        if entry_fn.sig.returns.len() != 1 || entry_fn.sig.returns[0].int_bits().is_none() {
            continue;
        }
        let ret_ty = entry_fn.sig.returns[0];
        let param_tys = entry_fn.sig.params.clone();
        if param_tys.iter().any(|t| t.int_bits().is_none()) {
            continue;
        }
        let args: Vec<InterpValue> = param_tys
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                let b = ty.int_bits().unwrap();
                InterpValue::int(((cur_seed as u128) * 19 + (i as u128) * 7 + 3) & 0x7FFF, b)
            })
            .collect();

        let expected_bits = {
            let mut interp = Interpreter::new(&m, interp_cfg);
            match interp.run(entry, &args) {
                Ok(outcome) => match outcome.status {
                    InterpStatus::Returned(vals) => match vals.first() {
                        Some(InterpValue::Int { bits, .. }) => *bits,
                        _ => continue,
                    },
                    _ => continue,
                },
                Err(_) => continue,
            }
        };

        pipe.run_module(&mut m, None).expect("wz-opt O2 on fuzz module");
        let main_id = m.define_function(
            "main",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            None,
        );
        {
            let mut fb = wz_ir::FunctionBuilder::new(m.defined_func_mut(main_id).unwrap());
            open_entry(&mut fb);
            let mut call_args = Vec::with_capacity(args.len());
            for (i, &ty) in param_tys.iter().enumerate() {
                let b = match args[i] {
                    InterpValue::Int { bits, .. } => bits,
                    _ => unreachable!(),
                };
                call_args.push(fb.const_int(ty, b));
            }
            let got = fb.call(entry, &call_args, ret_ty, None, None).unwrap();
            let exp = fb.const_int(ret_ty, expected_bits);
            let ok = fb.icmp(ICmpPred::Eq, got, exp);
            emit_check_chain(&mut fb, &[ok]);
            fb.finish();
        }

        let (_compiled, obj) = compile_to_coff_obj(&m);
        let exit = link_and_run_win64(&format!("fuzz_{cur_seed}"), &obj);
        assert_eq!(
            exit,
            0,
            "fuzzed seed={cur_seed} mismatched interpreter natively!\n{}",
            wz_ir::print_module(&m)
        );
        tested += 1;
    }
    assert_eq!(
        tested, 24,
        "should execute 24 fuzzed optimized modules natively"
    );
}

#[test]
fn win64_audit_regressions_exec() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        // 1. SSE2 VecCmp (Ult/Uge), integer VecNeg (dst==src), VecSelect(MSB_SELECT),
        //    and VecInsertLane(F32/F64, dst==scalar).
        let simd_reg_fn = declare_local(
            &mut mb,
            "simd_regressions",
            vec![TypeId::V128_I32, TypeId::V128_I32],
            vec![TypeId::I64],
        );
        {
            let mut fb = mb.build_function(simd_reg_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);

            let ult = fb.icmp(ICmpPred::Ult, a, b);
            let uge = fb.icmp(ICmpPred::Uge, a, b);
            let mm_ult = fb.vec_movemask(ult, TypeId::I32);
            let mm_uge = fb.vec_movemask(uge, TypeId::I32);

            // Integer vector Neg where `a` dies (exercises `dst == src` on SSE2).
            let neg_a = fb.neg(a);
            let red_neg = fb.vec_reduce(Opcode::VecReduceAdd, neg_a);

            // MSB_SELECT with non-canonical mask bytes (`0x80` = true, `0x01` = false).
            let msb_mask = fb.const_vec(
                TypeId::V128_I8,
                &[
                    0x80, 0x01, 0x80, 0x7F, 0xFF, 0x00, 0x80, 0x01, 0x01, 0x80, 0x7F, 0x80, 0x00,
                    0x80, 0x01, 0xFF,
                ],
            );
            let tv = fb.const_vec(TypeId::V128_I8, &[0x55u8; 16]);
            let fv = fb.const_vec(TypeId::V128_I8, &[0xAAu8; 16]);
            let sel = fb.vec_select(msb_mask, tv, fv, true);
            let ones_b = fb.const_vec(TypeId::V128_I8, &[1u8; 16]);
            let sel_dot = fb.vec_udot(None, sel, ones_b);
            let sel_sum = fb.vec_reduce(Opcode::VecReduceAdd, sel_dot);

            let t1 = fb.add(mm_ult, mm_uge);
            let t2 = fb.add(t1, red_neg);
            let t3 = fb.add(t2, sel_sum);
            let out = fb.cast(Opcode::SExt, t3, TypeId::I64);
            fb.ret(&[out]);
            fb.finish();
        }

        // 2. PendingCarry: dead-sum AddCarry followed by EFLAGS-clobbering Add + ExtractResult(_, 1),
        //    plus duplicate ExtractResult(_, 1).
        let carry_edge_fn = declare_local(
            &mut mb,
            "carry_edge",
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
        );
        {
            let mut fb = mb.build_function(carry_edge_fn);
            open_entry(&mut fb);
            let (a, b, c, d) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let zc = fb.const_int(TypeId::I1, 0);
            // Dead-sum AddCarry: only carry (idx 1) is extracted, AFTER `c + d` clobbers EFLAGS!
            let p1 = fb.add_carry(a, b, zc);
            let noise = fb.add(c, d);
            let cf1 = fb.extract_result(p1, 1);

            // Duplicate ExtractResult(_, 1) before materialization!
            let p2 = fb.add_carry(a, b, zc);
            let cf2a = fb.extract_result(p2, 1);
            let cf2b = fb.extract_result(p2, 1);

            let z1 = fb.cast(Opcode::ZExt, cf1, TypeId::I64);
            let z2 = fb.cast(Opcode::ZExt, cf2a, TypeId::I64);
            let z3 = fb.cast(Opcode::ZExt, cf2b, TypeId::I64);
            let s1 = fb.add(z1, z2);
            let s2 = fb.add(s1, z3);
            let sh = fb.const_int(TypeId::I64, 8);
            let s3 = fb.binop(Opcode::Shl, InstFlags::NONE, s2, sh);
            let mask = fb.const_int(TypeId::I64, 0xFF);
            let lo = fb.binop(Opcode::And, InstFlags::NONE, noise, mask);
            let out = fb.binop(Opcode::Or, InstFlags::NONE, s3, lo);
            fb.ret(&[out]);
            fb.finish();
        }

        // 3. Exact IEEE-754 FMin/FMax (NaN & ±0.0) and FRound (ties away from zero).
        let fp_edge_fn = declare_local(
            &mut mb,
            "fp_ieee_edges",
            vec![TypeId::F64, TypeId::F64],
            vec![TypeId::I64],
        );
        {
            let mut fb = mb.build_function(fp_edge_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let mn = fb.binop(Opcode::FMin, InstFlags::NONE, a, b);
            let mx = fb.binop(Opcode::FMax, InstFlags::NONE, a, b);
            let bm = fb.cast(Opcode::Bitcast, mn, TypeId::I64);
            let bx = fb.cast(Opcode::Bitcast, mx, TypeId::I64);
            let h = fb.binop(Opcode::Xor, InstFlags::NONE, bm, bx);
            fb.ret(&[h]);
            fb.finish();
        }

        let fround_fn = declare_local(&mut mb, "fround_edge", vec![TypeId::F64], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(fround_fn);
            open_entry(&mut fb);
            let x = fb.param(0);
            let r = fb.unop(Opcode::FRound, InstFlags::NONE, x);
            let bits = fb.cast(Opcode::Bitcast, r, TypeId::I64);
            fb.ret(&[bits]);
            fb.finish();
        }

        // 4. AVX2-only tests: VecInsertLane F32, V256 stack-slot Store/Load (align=32, no #GP),
        //    and TailCall passing V256 to a scalar-returning callee (no vzeroupper wipe!).
        let v3_extra = if tier == TestTier::V3Avx2 {
            let sum_v256 = declare_local(
                &mut mb,
                "sum_v256_callee",
                vec![TypeId::V256_I32],
                vec![TypeId::I64],
            );
            {
                let mut fb = mb.build_function(sum_v256);
                open_entry(&mut fb);
                let v = fb.param(0);
                // Store & reload via 32B-aligned stack slot on 16B-aligned Win64 frame!
                let slot = fb.create_slot(32, 32);
                let sp = fb.addr_of_slot(slot);
                fb.store(sp, v, 32);
                let reloaded = fb.load(sp, TypeId::V256_I32, 32);
                let l0 = fb.vec_extract_lane(reloaded, 0);
                let l4 = fb.vec_extract_lane(reloaded, 4);
                let l7 = fb.vec_extract_lane(reloaded, 7);
                let s1 = fb.add(l0, l4);
                let s2 = fb.add(s1, l7);
                let out = fb.cast(Opcode::SExt, s2, TypeId::I64);
                fb.ret(&[out]);
                fb.finish();
            }

            let tail_v256 = declare_local(
                &mut mb,
                "tail_v256_caller",
                vec![TypeId::V256_I32],
                vec![TypeId::I64],
            );
            {
                let mut fb = mb.build_function(tail_v256);
                open_entry(&mut fb);
                let v = fb.param(0);
                let one = fb.const_int(TypeId::I32, 1);
                let ones = fb.vec_splat(one, TypeId::V256_I32);
                let bumped = fb.add(v, ones);
                fb.tail_call(sum_v256, &[bumped], None);
                fb.finish();
            }

            let ins_f32 = declare_local(
                &mut mb,
                "insert_f32_edge",
                vec![TypeId::V128_F32, TypeId::F32],
                vec![TypeId::I64],
            );
            {
                let mut fb = mb.build_function(ins_f32);
                open_entry(&mut fb);
                let v = fb.param(0);
                let s = fb.param(1);
                // Keep `v` live after insert so regalloc prefers `dst == s`!
                let ins = fb.vec_insert_lane(v, 2, s);
                let both = fb.binop(Opcode::FAdd, InstFlags::NONE, ins, v);
                let e2 = fb.vec_extract_lane(both, 2);
                let b32 = fb.cast(Opcode::Bitcast, e2, TypeId::I32);
                let out = fb.cast(Opcode::ZExt, b32, TypeId::I64);
                fb.ret(&[out]);
                fb.finish();
            }
            Some((tail_v256, ins_f32))
        } else {
            None
        };

        let probe = mb.module().clone();
        let va_bytes: [u8; 16] = [
            1, 0, 0, 0, 10, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 5, 0, 0, 0,
        ];
        let vb_bytes: [u8; 16] = [
            2, 0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0,
        ];
        let mut va_pad = [0u8; 64];
        let mut vb_pad = [0u8; 64];
        va_pad[..16].copy_from_slice(&va_bytes);
        vb_pad[..16].copy_from_slice(&vb_bytes);
        let exp_simd = interp_call_i64(
            &probe,
            simd_reg_fn,
            &[
                InterpValue::Vec {
                    bytes: va_pad,
                    width: wz_ir::VecWidth::V128,
                    lane: wz_ir::LaneType::I32,
                },
                InterpValue::Vec {
                    bytes: vb_pad,
                    width: wz_ir::VecWidth::V128,
                    lane: wz_ir::LaneType::I32,
                },
            ],
        );
        let exp_carry = interp_call_i64(
            &probe,
            carry_edge_fn,
            &[
                InterpValue::int(u64::MAX as u128, 64),
                InterpValue::int(1, 64),
                InterpValue::int(2, 64),
                InterpValue::int(3, 64),
            ],
        );
        let fp_cases: [(f64, f64); 4] = [
            (1.0, f64::NAN),
            (f64::NAN, 1.0),
            (-0.0, 0.0),
            (0.0, -0.0),
        ];
        let exp_fp: Vec<u64> = fp_cases
            .iter()
            .map(|&(a, b)| {
                interp_call_i64(
                    &probe,
                    fp_edge_fn,
                    &[InterpValue::f64(a), InterpValue::f64(b)],
                )
            })
            .collect();
        let fround_cases: [f64; 4] = [2.5, -2.5, 3.5, -3.5];
        let exp_fround: Vec<u64> = fround_cases
            .iter()
            .map(|&x| interp_call_i64(&probe, fround_fn, &[InterpValue::f64(x)]))
            .collect();

        let mut v256_bytes = [0u8; 32];
        for i in 0..8u32 {
            v256_bytes[i as usize * 4..i as usize * 4 + 4]
                .copy_from_slice(&(100 + i * 10).to_le_bytes());
        }
        let mut f32_bytes = [0u8; 16];
        for i in 0..4u32 {
            f32_bytes[i as usize * 4..i as usize * 4 + 4]
                .copy_from_slice(&((i + 1) as f32).to_le_bytes());
        }
        let exp_v3 = v3_extra.map(|(tail_fn, ins_fn)| {
            let mut v256_pad = [0u8; 64];
            v256_pad[..32].copy_from_slice(&v256_bytes);
            let e_tail = interp_call_i64(
                &probe,
                tail_fn,
                &[InterpValue::Vec {
                    bytes: v256_pad,
                    width: wz_ir::VecWidth::V256,
                    lane: wz_ir::LaneType::I32,
                }],
            );
            let mut f32_pad = [0u8; 64];
            f32_pad[..16].copy_from_slice(&f32_bytes);
            let e_ins = interp_call_i64(
                &probe,
                ins_fn,
                &[
                    InterpValue::Vec {
                        bytes: f32_pad,
                        width: wz_ir::VecWidth::V128,
                        lane: wz_ir::LaneType::F32,
                    },
                    InterpValue::f32(42.5),
                ],
            );
            (tail_fn, e_tail, ins_fn, e_ins)
        });

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            let cva = fb.const_vec(TypeId::V128_I32, &va_bytes);
            let cvb = fb.const_vec(TypeId::V128_I32, &vb_bytes);
            let got_s = fb
                .call(simd_reg_fn, &[cva, cvb], TypeId::I64, None, None)
                .unwrap();
            let es = fb.const_int(TypeId::I64, exp_simd as u128);
            checks.push(fb.icmp(ICmpPred::Eq, got_s, es));

            let cm = fb.const_int(TypeId::I64, u64::MAX as u128);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c3 = fb.const_int(TypeId::I64, 3);
            let got_c = fb
                .call(carry_edge_fn, &[cm, c1, c2, c3], TypeId::I64, None, None)
                .unwrap();
            let ec = fb.const_int(TypeId::I64, exp_carry as u128);
            checks.push(fb.icmp(ICmpPred::Eq, got_c, ec));

            for (&(a, b), &exp) in fp_cases.iter().zip(&exp_fp) {
                let va = fb.const_float_bits(TypeId::F64, a.to_bits() as u128);
                let vb = fb.const_float_bits(TypeId::F64, b.to_bits() as u128);
                let got = fb
                    .call(fp_edge_fn, &[va, vb], TypeId::I64, None, None)
                    .unwrap();
                let ev = fb.const_int(TypeId::I64, exp as u128);
                checks.push(fb.icmp(ICmpPred::Eq, got, ev));
            }

            for (&x, &exp) in fround_cases.iter().zip(&exp_fround) {
                let vx = fb.const_float_bits(TypeId::F64, x.to_bits() as u128);
                let got = fb.call(fround_fn, &[vx], TypeId::I64, None, None).unwrap();
                let ev = fb.const_int(TypeId::I64, exp as u128);
                checks.push(fb.icmp(ICmpPred::Eq, got, ev));
            }

            if let Some((tail_fn, e_tail, ins_fn, e_ins)) = exp_v3 {
                let cv256 = fb.const_vec(TypeId::V256_I32, &v256_bytes);
                let got_t = fb
                    .call(tail_fn, &[cv256], TypeId::I64, None, None)
                    .unwrap();
                let et = fb.const_int(TypeId::I64, e_tail as u128);
                checks.push(fb.icmp(ICmpPred::Eq, got_t, et));

                let cf32v = fb.const_vec(TypeId::V128_F32, &f32_bytes);
                let cf32s = fb.const_f32(42.5);
                let got_i = fb
                    .call(ins_fn, &[cf32v, cf32s], TypeId::I64, None, None)
                    .unwrap();
                let ei = fb.const_int(TypeId::I64, e_ins as u128);
                checks.push(fb.icmp(ICmpPred::Eq, got_i, ei));
            }

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_compiled, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("audit_reg_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "audit regression native test failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn win64_wave3_i128_shifts_rotates_mul_ovf_and_bitops() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        // Variable i128 shift/rotate helpers: (x_lo, x_hi, cnt: i128_lo_only) -> (lo, hi) folded
        // Pass x via i128 param directly and return i128 (exercises full i128 ABI too!).
        let shl_fn = declare_local(
            &mut mb,
            "i128_shl",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(shl_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::Shl, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        let lshr_fn = declare_local(
            &mut mb,
            "i128_lshr",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(lshr_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::LShr, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        let ashr_fn = declare_local(
            &mut mb,
            "i128_ashr",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(ashr_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::AShr, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        let rotl_fn = declare_local(
            &mut mb,
            "i128_rotl",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(rotl_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::Rotl, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        let rotr_fn = declare_local(
            &mut mb,
            "i128_rotr",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(rotr_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::Rotr, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        // Constant-count Rotl / Rotr test
        let const_rot_fn =
            declare_local(&mut mb, "i128_const_rot", vec![TypeId::I128], vec![TypeId::I128]);
        {
            let mut fb = mb.build_function(const_rot_fn);
            open_entry(&mut fb);
            let x = fb.param(0);
            let c13 = fb.const_int(TypeId::I128, 13);
            let c64 = fb.const_int(TypeId::I128, 64);
            let c77 = fb.const_int(TypeId::I128, 77);
            let r1 = fb.binop(Opcode::Rotl, InstFlags::NONE, x, c13);
            let r2 = fb.binop(Opcode::Rotr, InstFlags::NONE, r1, c64);
            let r3 = fb.binop(Opcode::Rotl, InstFlags::NONE, r2, c77);
            fb.ret(&[r3]);
            fb.finish();
        }

        // UMulOvf / SMulOvf helpers: write product to ptr, return i32 overflow flag (0/1).
        let umul_ovf_fn = declare_local(
            &mut mb,
            "i128_umul_ovf",
            vec![TypeId::I128, TypeId::I128, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(umul_ovf_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let out_p = fb.param(2);
            let pair = fb.int_overflow(Opcode::MulOverflow, false, a, b);
            let prod = fb.extract_result(pair, 0);
            let ovf = fb.extract_result(pair, 1);
            fb.store(out_p, prod, 16);
            let ovf32 = fb.cast(Opcode::ZExt, ovf, TypeId::I32);
            fb.ret(&[ovf32]);
            fb.finish();
        }
        let smul_ovf_fn = declare_local(
            &mut mb,
            "i128_smul_ovf",
            vec![TypeId::I128, TypeId::I128, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(smul_ovf_fn);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let out_p = fb.param(2);
            let pair = fb.int_overflow(Opcode::MulOverflow, true, a, b);
            let prod = fb.extract_result(pair, 0);
            let ovf = fb.extract_result(pair, 1);
            fb.store(out_p, prod, 16);
            let ovf32 = fb.cast(Opcode::ZExt, ovf, TypeId::I32);
            fb.ret(&[ovf32]);
            fb.finish();
        }

        // Clz, Ctz, Popcnt, Bswap, BitRev helpers
        let bitops_fn = declare_local(
            &mut mb,
            "i128_bitops",
            vec![TypeId::I128, TypeId::PTR],
            vec![TypeId::I64],
        );
        {
            let mut fb = mb.build_function(bitops_fn);
            open_entry(&mut fb);
            let x = fb.param(0);
            let out_p = fb.param(1);
            let clz = fb.unop(Opcode::Clz, InstFlags::NONE, x);
            let ctz = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
            let pop = fb.unop(Opcode::Popcnt, InstFlags::NONE, x);
            let bsw = fb.unop(Opcode::Bswap, InstFlags::NONE, x);
            let brev = fb.unop(Opcode::BitRev, InstFlags::NONE, x);
            let p16 = fb.const_int(TypeId::I64, 16);
            let out_p2 = fb.ptr_offset(out_p, p16);
            fb.store(out_p, bsw, 16);
            fb.store(out_p2, brev, 16);
            // Pack clz (bits 0..16), ctz (bits 16..32), popcnt (bits 32..48)
            let clz64 = fb.cast(Opcode::Trunc, clz, TypeId::I64);
            let ctz64 = fb.cast(Opcode::Trunc, ctz, TypeId::I64);
            let pop64 = fb.cast(Opcode::Trunc, pop, TypeId::I64);
            let s16 = fb.const_int(TypeId::I64, 16);
            let s32 = fb.const_int(TypeId::I64, 32);
            let ctz_sh = fb.binop(Opcode::Shl, InstFlags::NONE, ctz64, s16);
            let pop_sh = fb.binop(Opcode::Shl, InstFlags::NONE, pop64, s32);
            let t1 = fb.binop(Opcode::Or, InstFlags::NONE, clz64, ctz_sh);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, t1, pop_sh);
            fb.ret(&[packed]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();
            let slot_out = fb.create_slot(32, 16);
            let out_ptr = fb.addr_of_slot(slot_out);

            // 1. Variable shifts & rotates on positive and negative i128 across all edge counts.
            let sample_vals: [u128; 2] = [
                0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128,
                0x8000_0000_0000_0001_FFFF_0000_1234_5678u128,
            ];
            let shift_counts: [u32; 7] = [0, 1, 7, 63, 64, 65, 127];
            let rot_counts: [u32; 10] = [0, 1, 7, 63, 64, 65, 127, 128, 129, 255];
            for &x in &sample_vals {
                let vx = fb.const_int(TypeId::I128, x);
                for &c in &shift_counts {
                    let vc = fb.const_int(TypeId::I128, u128::from(c));

                    let g_shl = fb.call(shl_fn, &[vx, vc], TypeId::I128, None, None).unwrap();
                    let e_shl = fb.const_int(TypeId::I128, x.wrapping_shl(c));
                    checks.push(fb.icmp(ICmpPred::Eq, g_shl, e_shl));

                    let g_lshr = fb
                        .call(lshr_fn, &[vx, vc], TypeId::I128, None, None)
                        .unwrap();
                    let e_lshr = fb.const_int(TypeId::I128, x.wrapping_shr(c));
                    checks.push(fb.icmp(ICmpPred::Eq, g_lshr, e_lshr));

                    let g_ashr = fb
                        .call(ashr_fn, &[vx, vc], TypeId::I128, None, None)
                        .unwrap();
                    let e_ashr = fb.const_int(TypeId::I128, (x as i128).wrapping_shr(c) as u128);
                    checks.push(fb.icmp(ICmpPred::Eq, g_ashr, e_ashr));
                }
                for &c in &rot_counts {
                    let vc = fb.const_int(TypeId::I128, u128::from(c));
                    let eff = c & 127;

                    let g_rotl = fb
                        .call(rotl_fn, &[vx, vc], TypeId::I128, None, None)
                        .unwrap();
                    let e_rotl = fb.const_int(TypeId::I128, x.rotate_left(eff));
                    checks.push(fb.icmp(ICmpPred::Eq, g_rotl, e_rotl));

                    let g_rotr = fb
                        .call(rotr_fn, &[vx, vc], TypeId::I128, None, None)
                        .unwrap();
                    let e_rotr = fb.const_int(TypeId::I128, x.rotate_right(eff));
                    checks.push(fb.icmp(ICmpPred::Eq, g_rotr, e_rotr));
                }

                // Constant rotate chain
                let g_crot = fb
                    .call(const_rot_fn, &[vx], TypeId::I128, None, None)
                    .unwrap();
                let exp_crot = x.rotate_left(13).rotate_right(64).rotate_left(77);
                let e_crot = fb.const_int(TypeId::I128, exp_crot);
                checks.push(fb.icmp(ICmpPred::Eq, g_crot, e_crot));
            }

            // 2. UMulOvf edge cases
            let umul_cases: [(u128, u128); 9] = [
                (0, u128::MAX),
                (u128::MAX, 0),
                (u128::MAX, 1),
                (u128::MAX, 2),
                (1u128 << 64, 1u128 << 64),
                (u128::from(u64::MAX), (1u128 << 64) + 1),
                (u128::from(u64::MAX), (1u128 << 64) + 2),
                ((1u128 << 64) - 1, (1u128 << 64) - 1),
                (0x1_0000_0000_0000_0001u128, 0xFFFF_FFFF_FFFF_FFFFu128),
            ];
            for &(a, b) in &umul_cases {
                let (exp_p, exp_ovf) = a.overflowing_mul(b);
                let va = fb.const_int(TypeId::I128, a);
                let vb = fb.const_int(TypeId::I128, b);
                let got_ovf = fb
                    .call(umul_ovf_fn, &[va, vb, out_ptr], TypeId::I32, None, None)
                    .unwrap();
                let got_p = fb.load(out_ptr, TypeId::I128, 16);
                let eo = fb.const_int(TypeId::I32, u128::from(exp_ovf));
                let ep = fb.const_int(TypeId::I128, exp_p);
                checks.push(fb.icmp(ICmpPred::Eq, got_ovf, eo));
                checks.push(fb.icmp(ICmpPred::Eq, got_p, ep));
            }

            // 3. SMulOvf edge cases
            let smul_cases: [(i128, i128); 12] = [
                (i128::MIN, -1),
                (i128::MIN, 1),
                (i128::MIN, 0),
                (i128::MAX, 2),
                (i128::MAX, -1),
                (-1, -1),
                (1i128 << 63, 1i128 << 63),
                (-(1i128 << 63), 1i128 << 63),
                (-(1i128 << 64), 1i128 << 63), // == i128::MIN, no overflow!
                (1i128 << 64, 1i128 << 63),    // == +2^127, overflow!
                (-(1i128 << 64), -(1i128 << 63)),
                (-0x1234_5678_9ABC_DEF0_i128, 0x0FED_CBA9_8765_4321_i128),
            ];
            for &(a, b) in &smul_cases {
                let (exp_p, exp_ovf) = a.overflowing_mul(b);
                let va = fb.const_int(TypeId::I128, a as u128);
                let vb = fb.const_int(TypeId::I128, b as u128);
                let got_ovf = fb
                    .call(smul_ovf_fn, &[va, vb, out_ptr], TypeId::I32, None, None)
                    .unwrap();
                let got_p = fb.load(out_ptr, TypeId::I128, 16);
                let eo = fb.const_int(TypeId::I32, u128::from(exp_ovf));
                let ep = fb.const_int(TypeId::I128, exp_p as u128);
                checks.push(fb.icmp(ICmpPred::Eq, got_ovf, eo));
                checks.push(fb.icmp(ICmpPred::Eq, got_p, ep));
            }

            // 4. i128 Clz, Ctz, Popcnt, Bswap, BitRev
            let bit_cases: [u128; 7] = [
                0,
                1,
                1u128 << 63,
                1u128 << 64,
                1u128 << 127,
                u128::MAX,
                0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128,
            ];
            let c16 = fb.const_int(TypeId::I64, 16);
            let out_ptr2 = fb.ptr_offset(out_ptr, c16);
            for &x in &bit_cases {
                let vx = fb.const_int(TypeId::I128, x);
                let packed = fb
                    .call(bitops_fn, &[vx, out_ptr], TypeId::I64, None, None)
                    .unwrap();
                let got_bsw = fb.load(out_ptr, TypeId::I128, 16);
                let got_brev = fb.load(out_ptr2, TypeId::I128, 16);

                let exp_packed = u64::from(x.leading_zeros())
                    | (u64::from(x.trailing_zeros()) << 16)
                    | (u64::from(x.count_ones()) << 32);
                let ep = fb.const_int(TypeId::I64, u128::from(exp_packed));
                let eb = fb.const_int(TypeId::I128, x.swap_bytes());
                let er = fb.const_int(TypeId::I128, x.reverse_bits());
                checks.push(fb.icmp(ICmpPred::Eq, packed, ep));
                checks.push(fb.icmp(ICmpPred::Eq, got_bsw, eb));
                checks.push(fb.icmp(ICmpPred::Eq, got_brev, er));
            }

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_compiled, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("wave3_i128_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "wave3 i128 native test failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn win64_wave3_i128_atomics_and_coff_tls() {
    use wz_ir::AtomicOrder;
    use wz_obj::RelocKind;

    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let tls_a = mb.add_data(
            "wz_test_tls_a",
            8,
            DataSection::Tls,
            0x1122_3344_5566_7788u64.to_le_bytes().to_vec(),
        );
        let tls_b = mb.add_data(
            "wz_test_tls_b",
            8,
            DataSection::Tls,
            0xAABB_CCDD_1122_3344u64.to_le_bytes().to_vec(),
        );

        let atomic_helper = declare_local(
            &mut mb,
            "atomic_i128_ops",
            vec![TypeId::PTR, TypeId::I128, TypeId::I128, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(atomic_helper);
            open_entry(&mut fb);
            let p = fb.param(0);
            let v1 = fb.param(1);
            let v2 = fb.param(2);
            let out_p = fb.param(3);

            // Store v1 atomically, load it back, then cmpxchg (match -> v2), then cmpxchg (mismatch).
            fb.atomic_store(p, v1, 16, AtomicOrder::SeqCst);
            let loaded = fb.atomic_load(p, TypeId::I128, 16, AtomicOrder::SeqCst);
            let cmpx_ok = fb.atomic_cmpxchg(
                p,
                v1,
                v2,
                16,
                AtomicOrder::SeqCst,
                AtomicOrder::Acquire,
                false,
            );
            let old1 = fb.extract_result(cmpx_ok, 0);
            let ok1 = fb.extract_result(cmpx_ok, 1);

            let cmpx_fail = fb.atomic_cmpxchg(
                p,
                v1,
                v1,
                16,
                AtomicOrder::SeqCst,
                AtomicOrder::Acquire,
                false,
            );
            let old2 = fb.extract_result(cmpx_fail, 0);
            let ok2 = fb.extract_result(cmpx_fail, 1);

            let final_v = fb.atomic_load(p, TypeId::I128, 16, AtomicOrder::Acquire);

            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c48 = fb.const_int(TypeId::I64, 48);
            let p1 = fb.ptr_offset(out_p, c16);
            let p2 = fb.ptr_offset(out_p, c32);
            let p3 = fb.ptr_offset(out_p, c48);
            fb.store(out_p, loaded, 16);
            fb.store(p1, old1, 16);
            fb.store(p2, old2, 16);
            fb.store(p3, final_v, 16);

            let b1 = fb.cast(Opcode::ZExt, ok1, TypeId::I32);
            let b2 = fb.cast(Opcode::ZExt, ok2, TypeId::I32);
            let sh1 = fb.const_int(TypeId::I32, 1);
            let b2s = fb.binop(Opcode::Shl, InstFlags::NONE, b2, sh1);
            let flags = fb.binop(Opcode::Or, InstFlags::NONE, b1, b2s);
            fb.ret(&[flags]);
            fb.finish();
        }

        let tls_helper = declare_local(&mut mb, "tls_rw", vec![TypeId::I64], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(tls_helper);
            open_entry(&mut fb);
            let delta = fb.param(0);
            let pa = fb.addr_of_data(tls_a);
            let pb = fb.addr_of_data(tls_b);
            let a0 = fb.load(pa, TypeId::I64, 8);
            let b0 = fb.load(pb, TypeId::I64, 8);
            let a1 = fb.add(a0, delta);
            fb.store(pa, a1, 8);
            let a_reloaded = fb.load(pa, TypeId::I64, 8);
            let sum = fb.binop(Opcode::Xor, InstFlags::NONE, a_reloaded, b0);
            fb.ret(&[sum]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            // Exercise 128-bit atomics.
            let atom_slot = fb.create_slot(16, 16);
            let atom_ptr = fb.addr_of_slot(atom_slot);
            let out_slot = fb.create_slot(64, 16);
            let out_ptr = fb.addr_of_slot(out_slot);
            let v1_val: u128 = 0xDEAD_BEEF_CAFE_BABE_0123_4567_89AB_CDEFu128;
            let v2_val: u128 = 0xFEDC_BA98_7654_3210_1357_2468_ACE0_BDF1u128;
            let vv1 = fb.const_int(TypeId::I128, v1_val);
            let vv2 = fb.const_int(TypeId::I128, v2_val);
            let flags = fb
                .call(
                    atomic_helper,
                    &[atom_ptr, vv1, vv2, out_ptr],
                    TypeId::I32,
                    None,
                    None,
                )
                .unwrap();
            let c1 = fb.const_int(TypeId::I32, 1); // ok1 == 1, ok2 == 0 -> flags == 1
            checks.push(fb.icmp(ICmpPred::Eq, flags, c1));

            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c48 = fb.const_int(TypeId::I64, 48);
            let p1 = fb.ptr_offset(out_ptr, c16);
            let p2 = fb.ptr_offset(out_ptr, c32);
            let p3 = fb.ptr_offset(out_ptr, c48);
            let r_loaded = fb.load(out_ptr, TypeId::I128, 16);
            let r_old1 = fb.load(p1, TypeId::I128, 16);
            let r_old2 = fb.load(p2, TypeId::I128, 16);
            let r_final = fb.load(p3, TypeId::I128, 16);
            checks.push(fb.icmp(ICmpPred::Eq, r_loaded, vv1));
            checks.push(fb.icmp(ICmpPred::Eq, r_old1, vv1));
            checks.push(fb.icmp(ICmpPred::Eq, r_old2, vv2));
            checks.push(fb.icmp(ICmpPred::Eq, r_final, vv2));

            // Exercise Win64 PE/COFF TLS twice (verifying persistence across calls!).
            let d42 = fb.const_int(TypeId::I64, 42);
            let t1 = fb
                .call(tls_helper, &[d42], TypeId::I64, None, None)
                .unwrap();
            let exp1 = (0x1122_3344_5566_7788u64.wrapping_add(42)) ^ 0xAABB_CCDD_1122_3344u64;
            let et1 = fb.const_int(TypeId::I64, u128::from(exp1));
            checks.push(fb.icmp(ICmpPred::Eq, t1, et1));

            let d100 = fb.const_int(TypeId::I64, 100);
            let t2 = fb
                .call(tls_helper, &[d100], TypeId::I64, None, None)
                .unwrap();
            let exp2 = (0x1122_3344_5566_7788u64.wrapping_add(142)) ^ 0xAABB_CCDD_1122_3344u64;
            let et2 = fb.const_int(TypeId::I64, u128::from(exp2));
            checks.push(fb.icmp(ICmpPred::Eq, t2, et2));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        let (compiled, obj) = compile_to_coff_obj(&module);

        // Verify `_tls_index` external helper and `RelocKind::CoffSecRel` relocations were emitted!
        assert!(
            compiled
                .helper_externs
                .iter()
                .any(|h| h.name == "_tls_index"),
            "Win64 COFF TLS must declare `_tls_index` external helper"
        );
        let tls_cf = compiled
            .functions
            .iter()
            .find(|cf| cf.func == tls_helper)
            .expect("tls_helper compiled");
        let secrel_count = tls_cf
            .relocs
            .iter()
            .filter(|r| r.kind == RelocKind::CoffSecRel)
            .count();
        assert_eq!(
            secrel_count, 2,
            "tls_helper should emit 2 IMAGE_REL_AMD64_SECREL relocations"
        );

        let exit = link_and_run_win64(&format!("wave3_atomic_tls_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "wave3 i128 atomics + Win64 COFF TLS failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn win64_wave3_wide_vectors_baseline_and_insert_lane() {
    // Part A: Baseline SSE2 (NO SSE4.1, NO AVX, NO AVX2) executing V256, V512, and all V128 VecInsertLane types!
    {
        let target = win64_target(TestTier::V1Baseline);
        let mut mb = ModuleBuilder::new(target);

        // 1. V256_I8 mask32_valid style (proc-macro2 / quote / syn real-world repro!)
        let mask32_fn =
            declare_local(&mut mb, "mask32_valid", vec![TypeId::PTR], vec![TypeId::I32]);
        {
            let mut fb = mb.build_function(mask32_fn);
            open_entry(&mut fb);
            let p = fb.param(0);
            let v = fb.load(p, TypeId::V256_I8, 32);
            let z = fb.const_zero(TypeId::V256_I8);
            let ne = fb.icmp(ICmpPred::Ne, v, z);
            let mm = fb.vec_movemask(ne, TypeId::I32);
            fb.ret(&[mm]);
            fb.finish();
        }

        // 2. V512_I32 Load + Add + Store + VecMovemask (split 4x into V128!)
        let v512_fn = declare_local(
            &mut mb,
            "v512_add_and_mask",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(v512_fn);
            open_entry(&mut fb);
            let pa = fb.param(0);
            let pb = fb.param(1);
            let po = fb.param(2);
            let a = fb.load(pa, TypeId::V512_I32, 64);
            let b = fb.load(pb, TypeId::V512_I32, 64);
            let s = fb.add(a, b);
            fb.store(po, s, 64);
            let z = fb.const_zero(TypeId::V512_I32);
            let gt = fb.icmp(ICmpPred::Sgt, s, z);
            let mm = fb.vec_movemask(gt, TypeId::I32);
            fb.ret(&[mm]);
            fb.finish();
        }

        // 3. Baseline SSE2 V128 VecInsertLane across I8, I16, I32, I64, F32, F64!
        let sse2_ins_fn = declare_local(&mut mb, "sse2_insert_all", vec![], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(sse2_ins_fn);
            open_entry(&mut fb);

            // I8: insert into odd and even lanes in low & high halves
            let v8_0 = fb.const_zero(TypeId::V128_I8);
            let b_a5 = fb.const_int(TypeId::I8, 0xA5);
            let b_5a = fb.const_int(TypeId::I8, 0x5A);
            let v8_1 = fb.vec_insert_lane(v8_0, 0, b_a5);
            let v8_2 = fb.vec_insert_lane(v8_1, 15, b_5a);
            let x8_0 = fb.vec_extract_lane(v8_2, 0);
            let x8_15 = fb.vec_extract_lane(v8_2, 15);
            let e8_0 = fb.cast(Opcode::ZExt, x8_0, TypeId::I64);
            let e8_15 = fb.cast(Opcode::ZExt, x8_15, TypeId::I64);

            // I32: insert lanes 1 and 3
            let v32_0 = fb.const_zero(TypeId::V128_I32);
            let w1 = fb.const_int(TypeId::I32, 0x1234_5678);
            let w2 = fb.const_int(TypeId::I32, 0x9ABC_DEF0);
            let v32_1 = fb.vec_insert_lane(v32_0, 1, w1);
            let v32_2 = fb.vec_insert_lane(v32_1, 3, w2);
            let x32_1 = fb.vec_extract_lane(v32_2, 1);
            let x32_3 = fb.vec_extract_lane(v32_2, 3);
            let e32_1 = fb.cast(Opcode::ZExt, x32_1, TypeId::I64);
            let e32_3 = fb.cast(Opcode::ZExt, x32_3, TypeId::I64);

            // I64: insert lanes 0 and 1
            let v64_0 = fb.const_zero(TypeId::V128_I64);
            let q0 = fb.const_int(TypeId::I64, 0x1111_2222_3333_4444);
            let q1 = fb.const_int(TypeId::I64, 0x5555_6666_7777_8888);
            let v64_1 = fb.vec_insert_lane(v64_0, 0, q0);
            let v64_2 = fb.vec_insert_lane(v64_1, 1, q1);
            let e64_0 = fb.vec_extract_lane(v64_2, 0);
            let e64_1 = fb.vec_extract_lane(v64_2, 1);

            // F64: insert lanes 0 and 1
            let vf64_0 = fb.const_zero(TypeId::V128_F64);
            let fd0 = fb.const_f64(3.25);
            let fd1 = fb.const_f64(-7.5);
            let vf64_1 = fb.vec_insert_lane(vf64_0, 0, fd0);
            let vf64_2 = fb.vec_insert_lane(vf64_1, 1, fd1);
            let xf0 = fb.vec_extract_lane(vf64_2, 0);
            let xf1 = fb.vec_extract_lane(vf64_2, 1);
            let ef0 = fb.cast(Opcode::Bitcast, xf0, TypeId::I64);
            let ef1 = fb.cast(Opcode::Bitcast, xf1, TypeId::I64);

            let mut acc = fb.add(e8_0, e8_15);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, e32_1);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, e32_3);
            acc = fb.add(acc, e64_0);
            acc = fb.add(acc, e64_1);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, ef0);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, ef1);
            fb.ret(&[acc]);
            fb.finish();
        }

        let probe = mb.module().clone();
        let exp_sse2_ins = interp_call_i64(&probe, sse2_ins_fn, &[]);

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            // Check mask32_valid on 32-byte pattern (non-zero at lanes 0, 5, 15, 16, 23, 31)
            let s32 = fb.create_slot(32, 32);
            let p32 = fb.addr_of_slot(s32);
            let mut mask_bytes = [0u8; 32];
            for idx in [0usize, 5, 15, 16, 23, 31] {
                mask_bytes[idx] = 1;
            }
            let cv32 = fb.const_vec(TypeId::V256_I8, &mask_bytes);
            fb.store(p32, cv32, 32);
            let got_mm = fb
                .call(mask32_fn, &[p32], TypeId::I32, None, None)
                .unwrap();
            let exp_mm: u32 = (1 << 0) | (1 << 5) | (1 << 15) | (1 << 16) | (1 << 23) | (1 << 31);
            let emm = fb.const_int(TypeId::I32, u128::from(exp_mm));
            checks.push(fb.icmp(ICmpPred::Eq, got_mm, emm));

            // Check V512 add + movemask
            let sa = fb.create_slot(64, 64);
            let sb = fb.create_slot(64, 64);
            let so = fb.create_slot(64, 64);
            let pa = fb.addr_of_slot(sa);
            let pb = fb.addr_of_slot(sb);
            let po = fb.addr_of_slot(so);
            let mut ba = [0u8; 64];
            let mut bb = [0u8; 64];
            let mut exp_v512_mm = 0u32;
            for i in 0..16i32 {
                let av: i32 = i - 7;
                let bv: i32 = if i % 2 == 0 { 10 } else { -20 };
                ba[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&av.to_le_bytes());
                bb[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&bv.to_le_bytes());
                if av + bv > 0 {
                    exp_v512_mm |= 1u32 << (i as u32);
                }
            }
            let cva = fb.const_vec(TypeId::V512_I32, &ba);
            let cvb = fb.const_vec(TypeId::V512_I32, &bb);
            fb.store(pa, cva, 64);
            fb.store(pb, cvb, 64);
            let got_512_mm = fb
                .call(v512_fn, &[pa, pb, po], TypeId::I32, None, None)
                .unwrap();
            let e512_mm = fb.const_int(TypeId::I32, u128::from(exp_v512_mm));
            checks.push(fb.icmp(ICmpPred::Eq, got_512_mm, e512_mm));
            // Also spot-check lane 15 stored at offset 60: (8 + (-20)) == -12
            let c60 = fb.const_int(TypeId::I64, 60);
            let p_last = fb.ptr_offset(po, c60);
            let last_lane = fb.load(p_last, TypeId::I32, 4);
            let e_last = fb.const_int(TypeId::I32, (-12i32 as u32) as u128);
            checks.push(fb.icmp(ICmpPred::Eq, last_lane, e_last));

            // Check baseline SSE2 V128 VecInsertLane
            let got_ins = fb
                .call(sse2_ins_fn, &[], TypeId::I64, None, None)
                .unwrap();
            let eins = fb.const_int(TypeId::I64, u128::from(exp_sse2_ins));
            checks.push(fb.icmp(ICmpPred::Eq, got_ins, eins));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_compiled, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64("wave3_wide_vec_v1_baseline", &obj);
        assert_eq!(
            exit, 0,
            "wave3 baseline SSE2 wide-vec + insert_lane failed (check={exit})"
        );
    }

    // Part B: Native AVX2 V256 VecInsertLane (both low & high 128-bit halves across I8/I16/I32/I64/F32/F64).
    {
        let target = win64_target(TestTier::V3Avx2);
        let mut mb = ModuleBuilder::new(target);

        let avx2_ins_fn = declare_local(&mut mb, "avx2_v256_insert", vec![], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(avx2_ins_fn);
            open_entry(&mut fb);

            let v8 = fb.const_zero(TypeId::V256_I8);
            let s8_a = fb.const_int(TypeId::I8, 0x42);
            let s8_b = fb.const_int(TypeId::I8, 0x9E);
            let v8 = fb.vec_insert_lane(v8, 3, s8_a);
            let v8 = fb.vec_insert_lane(v8, 29, s8_b);
            let x8a = fb.vec_extract_lane(v8, 3);
            let x8b = fb.vec_extract_lane(v8, 29);
            let z8a = fb.cast(Opcode::ZExt, x8a, TypeId::I64);
            let z8b = fb.cast(Opcode::ZExt, x8b, TypeId::I64);
            let r8 = fb.add(z8a, z8b);

            let v16 = fb.const_zero(TypeId::V256_I16);
            let s16_a = fb.const_int(TypeId::I16, 0x1234);
            let s16_b = fb.const_int(TypeId::I16, 0xABCD);
            let v16 = fb.vec_insert_lane(v16, 2, s16_a);
            let v16 = fb.vec_insert_lane(v16, 13, s16_b);
            let x16a = fb.vec_extract_lane(v16, 2);
            let x16b = fb.vec_extract_lane(v16, 13);
            let z16a = fb.cast(Opcode::ZExt, x16a, TypeId::I64);
            let z16b = fb.cast(Opcode::ZExt, x16b, TypeId::I64);
            let r16 = fb.add(z16a, z16b);

            let v32 = fb.const_zero(TypeId::V256_I32);
            let s32_a = fb.const_int(TypeId::I32, 0x1122_3344);
            let s32_b = fb.const_int(TypeId::I32, 0x5566_7788);
            let v32 = fb.vec_insert_lane(v32, 1, s32_a);
            let v32 = fb.vec_insert_lane(v32, 6, s32_b);
            let x32a = fb.vec_extract_lane(v32, 1);
            let x32b = fb.vec_extract_lane(v32, 6);
            let z32a = fb.cast(Opcode::ZExt, x32a, TypeId::I64);
            let z32b = fb.cast(Opcode::ZExt, x32b, TypeId::I64);
            let r32 = fb.add(z32a, z32b);

            let v64 = fb.const_zero(TypeId::V256_I64);
            let s64_a = fb.const_int(TypeId::I64, 0x0102_0304_0506_0708);
            let s64_b = fb.const_int(TypeId::I64, 0xF0E0_D0C0_B0A0_9080);
            let v64 = fb.vec_insert_lane(v64, 0, s64_a);
            let v64 = fb.vec_insert_lane(v64, 3, s64_b);
            let x64a = fb.vec_extract_lane(v64, 0);
            let x64b = fb.vec_extract_lane(v64, 3);
            let r64 = fb.binop(Opcode::Xor, InstFlags::NONE, x64a, x64b);

            let vf32 = fb.const_zero(TypeId::V256_F32);
            let sf32_a = fb.const_f32(1.5);
            let sf32_b = fb.const_f32(-9.25);
            let vf32 = fb.vec_insert_lane(vf32, 2, sf32_a);
            let vf32 = fb.vec_insert_lane(vf32, 7, sf32_b);
            let xf32a = fb.vec_extract_lane(vf32, 2);
            let xf32b = fb.vec_extract_lane(vf32, 7);
            let bf32a = fb.cast(Opcode::Bitcast, xf32a, TypeId::I32);
            let bf32b = fb.cast(Opcode::Bitcast, xf32b, TypeId::I32);
            let zf32a = fb.cast(Opcode::ZExt, bf32a, TypeId::I64);
            let zf32b = fb.cast(Opcode::ZExt, bf32b, TypeId::I64);
            let rf32 = fb.add(zf32a, zf32b);

            let vf64 = fb.const_zero(TypeId::V256_F64);
            let sf64_a = fb.const_f64(42.125);
            let sf64_b = fb.const_f64(-13.75);
            let vf64 = fb.vec_insert_lane(vf64, 1, sf64_a);
            let vf64 = fb.vec_insert_lane(vf64, 2, sf64_b);
            let xf64a = fb.vec_extract_lane(vf64, 1);
            let xf64b = fb.vec_extract_lane(vf64, 2);
            let bf64a = fb.cast(Opcode::Bitcast, xf64a, TypeId::I64);
            let bf64b = fb.cast(Opcode::Bitcast, xf64b, TypeId::I64);
            let rf64 = fb.binop(Opcode::Xor, InstFlags::NONE, bf64a, bf64b);

            let mut acc = fb.add(r8, r16);
            acc = fb.add(acc, r32);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, r64);
            acc = fb.add(acc, rf32);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, rf64);
            fb.ret(&[acc]);
            fb.finish();
        }

        let probe = mb.module().clone();
        let exp_avx2 = interp_call_i64(&probe, avx2_ins_fn, &[]);

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let got = fb
                .call(avx2_ins_fn, &[], TypeId::I64, None, None)
                .unwrap();
            let exp = fb.const_int(TypeId::I64, u128::from(exp_avx2));
            let ok = fb.icmp(ICmpPred::Eq, got, exp);
            emit_check_chain(&mut fb, &[ok]);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_compiled, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64("wave3_v256_insert_v3_avx2", &obj);
        assert_eq!(
            exit, 0,
            "wave3 AVX2 V256 VecInsertLane failed (check={exit})"
        );
    }

    // Part C: Compile-verify native AVX-512F V512 VecExtractLane & VecInsertLane (all lane types).
    {
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v4());
        let mut mb = ModuleBuilder::new(target);

        let f512 = declare_local(&mut mb, "avx512_ins_ext", vec![], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(f512);
            open_entry(&mut fb);
            let v32 = fb.const_zero(TypeId::V512_I32);
            let s32 = fb.const_int(TypeId::I32, 0xCAFE_BABE);
            let v32 = fb.vec_insert_lane(v32, 13, s32);
            let x32 = fb.vec_extract_lane(v32, 13);
            let e32 = fb.cast(Opcode::ZExt, x32, TypeId::I64);

            let v64 = fb.const_zero(TypeId::V512_I64);
            let s64 = fb.const_int(TypeId::I64, 0xDEAD_BEEF_1234_5678);
            let v64 = fb.vec_insert_lane(v64, 7, s64);
            let e64 = fb.vec_extract_lane(v64, 7);

            let vf64 = fb.const_zero(TypeId::V512_F64);
            let sf64 = fb.const_f64(6.5);
            let vf64 = fb.vec_insert_lane(vf64, 5, sf64);
            let xf64 = fb.vec_extract_lane(vf64, 5);
            let ef64 = fb.cast(Opcode::Bitcast, xf64, TypeId::I64);

            let sum = fb.add(e32, e64);
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, sum, ef64);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        let (compiled, _obj) = compile_to_coff_obj(&module);
        assert_eq!(compiled.functions.len(), 1);
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

#[test]
fn win64_wave3_inline_asm_cpuid_multi_out_and_new_ops() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let pure_opts = AsmOptions {
            pure_asm: true,
            nomem: true,
            nostack: true,
            ..AsmOptions::default()
        };

        // 1. Direct 4-output `cpuid` with TypeId::TOKEN multi-output.
        let cpuid_direct = declare_local(
            &mut mb,
            "cpuid_direct",
            vec![TypeId::I32, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(cpuid_direct);
            open_entry(&mut fb);
            let leaf = fb.param(0);
            let out_p = fb.param(1);
            let tok = fb
                .inline_asm(
                    AsmData {
                        template: "cpuid".into(),
                        options: pure_opts,
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "eax".into(),
                                in_value: leaf,
                                out_ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "ebx".into(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "ecx".into(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "edx".into(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let eax = fb.extract_result(tok, 0);
            let ebx = fb.extract_result(tok, 1);
            let ecx = fb.extract_result(tok, 2);
            let edx = fb.extract_result(tok, 3);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(out_p, c4);
            let p2 = fb.ptr_offset(out_p, c8);
            fb.store(out_p, ebx, 4);
            fb.store(p1, ecx, 4);
            fb.store(p2, edx, 4);
            fb.ret(&[eax]);
            fb.finish();
        }

        // 2. chacha20-style `mov {0:r}, rbx; cpuid; xchg {0:r}, rbx` with TypeId::TOKEN multi-output!
        let cpuid_xchg = declare_local(
            &mut mb,
            "cpuid_xchg_rbx",
            vec![TypeId::I32, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(cpuid_xchg);
            open_entry(&mut fb);
            let leaf = fb.param(0);
            let out_p = fb.param(1);
            let tok = fb
                .inline_asm(
                    AsmData {
                        template: "mov {0:r}, rbx\ncpuid\nxchg {0:r}, rbx".into(),
                        options: pure_opts,
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "reg".into(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::InOut {
                                constraint: "eax".into(),
                                in_value: leaf,
                                out_ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "ecx".into(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "edx".into(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let ebx = fb.extract_result(tok, 0);
            let eax = fb.extract_result(tok, 1);
            let ecx = fb.extract_result(tok, 2);
            let edx = fb.extract_result(tok, 3);
            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(out_p, c4);
            let p2 = fb.ptr_offset(out_p, c8);
            fb.store(out_p, ebx, 4);
            fb.store(p1, ecx, 4);
            fb.store(p2, edx, 4);
            fb.ret(&[eax]);
            fb.finish();
        }

        // 3. push/pop, pause, mfence/lfence/sfence, rdtsc live execution.
        let misc_asm_fn =
            declare_local(&mut mb, "misc_asm", vec![TypeId::I64], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(misc_asm_fn);
            open_entry(&mut fb);
            let x = fb.param(0);
            let pushed_popped = fb
                .inline_asm(
                    AsmData {
                        template: "push {0}\npop {1}\npause\nmfence\nlfence\nsfence".into(),
                        options: AsmOptions::default(),
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: x,
                            },
                            AsmOperandKind::LateOut {
                                constraint: "reg".into(),
                                ty: TypeId::I64,
                            },
                        ],
                        clobbers: vec![],
                    },
                    TypeId::I64,
                )
                .unwrap();
            // Also verify rdtsc runs without faulting and returns a non-zero timestamp.
            let tsc_tok = fb
                .inline_asm(
                    AsmData {
                        template: "rdtsc".into(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            ..AsmOptions::default()
                        },
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "eax".into(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "edx".into(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let lo32 = fb.extract_result(tsc_tok, 0);
            let hi32 = fb.extract_result(tsc_tok, 1);
            let lo = fb.cast(Opcode::ZExt, lo32, TypeId::I64);
            let hi = fb.cast(Opcode::ZExt, hi32, TypeId::I64);
            let tsc = fb.binop(Opcode::Or, InstFlags::NONE, lo, hi);
            let zero = fb.const_int(TypeId::I64, 0);
            let tsc_nz = fb.icmp(ICmpPred::Ne, tsc, zero);
            let res = fb.select(tsc_nz, pushed_popped, zero);
            fb.ret(&[res]);
            fb.finish();
        }

        // 4. Non-executed compile+byte verification for `int 0x29` / `int $$0x29` / AT&T `int $0x29` / `int3` / `ud2` / `xgetbv`.
        let trap_asm_fn = declare_local(&mut mb, "trap_asm_bytes", vec![], vec![]);
        {
            let mut fb = mb.build_function(trap_asm_fn);
            open_entry(&mut fb);
            let c0 = fb.const_int(TypeId::I32, 0);
            fb.inline_asm(
                AsmData {
                    template: "int 0x29\nint $$0x29\nint3\nud2\nxgetbv".into(),
                    options: AsmOptions::default(),
                    operands: vec![AsmOperandKind::In {
                        constraint: "ecx".into(),
                        value: c0,
                    }],
                    clobbers: vec!["eax".into(), "edx".into()],
                },
                TypeId::VOID,
            );
            fb.inline_asm(
                AsmData {
                    template: "int $0x29\nint $$0x29".into(),
                    options: AsmOptions {
                        att_syntax: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![],
                    clobbers: vec![],
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            let s1 = fb.create_slot(16, 4);
            let s2 = fb.create_slot(16, 4);
            let p1 = fb.addr_of_slot(s1);
            let p2 = fb.addr_of_slot(s2);
            let leaf0 = fb.const_int(TypeId::I32, 0);

            let max_leaf1 = fb
                .call(cpuid_direct, &[leaf0, p1], TypeId::I32, None, None)
                .unwrap();
            let max_leaf2 = fb
                .call(cpuid_xchg, &[leaf0, p2], TypeId::I32, None, None)
                .unwrap();

            // Both cpuid methods must agree and return max_leaf >= 1 and non-zero vendor IDs!
            checks.push(fb.icmp(ICmpPred::Eq, max_leaf1, max_leaf2));
            let c1 = fb.const_int(TypeId::I32, 1);
            checks.push(fb.icmp(ICmpPred::Uge, max_leaf1, c1));

            let c4 = fb.const_int(TypeId::I64, 4);
            let c8 = fb.const_int(TypeId::I64, 8);
            let b1 = fb.load(p1, TypeId::I32, 4);
            let b2 = fb.load(p2, TypeId::I32, 4);
            let p1_4 = fb.ptr_offset(p1, c4);
            let p2_4 = fb.ptr_offset(p2, c4);
            let c1v = fb.load(p1_4, TypeId::I32, 4);
            let c2v = fb.load(p2_4, TypeId::I32, 4);
            let p1_8 = fb.ptr_offset(p1, c8);
            let p2_8 = fb.ptr_offset(p2, c8);
            let d1 = fb.load(p1_8, TypeId::I32, 4);
            let d2 = fb.load(p2_8, TypeId::I32, 4);
            checks.push(fb.icmp(ICmpPred::Eq, b1, b2));
            checks.push(fb.icmp(ICmpPred::Eq, c1v, c2v));
            checks.push(fb.icmp(ICmpPred::Eq, d1, d2));
            let z32 = fb.const_int(TypeId::I32, 0);
            checks.push(fb.icmp(ICmpPred::Ne, b1, z32));

            // push/pop + rdtsc + fences
            let magic = fb.const_int(TypeId::I64, 0x0123_4567_89AB_CDEF);
            let got_misc = fb
                .call(misc_asm_fn, &[magic], TypeId::I64, None, None)
                .unwrap();
            checks.push(fb.icmp(ICmpPred::Eq, got_misc, magic));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        let (compiled, obj) = compile_to_coff_obj(&module);

        // Verify `int 0x29; int $$0x29; int3; ud2; xgetbv` exact bytes in trap_asm_fn!
        let trap_cf = compiled
            .functions
            .iter()
            .find(|cf| cf.func == trap_asm_fn)
            .expect("trap_asm_fn compiled");
        let expected_seq: &[u8] = &[
            0xCD, 0x29, 0xCD, 0x29, 0xCC, 0x0F, 0x0B, 0x0F, 0x01, 0xD0, 0xCD, 0x29, 0xCD, 0x29,
        ];
        assert!(
            trap_cf
                .bytes
                .windows(expected_seq.len())
                .any(|w| w == expected_seq),
            "expected `{expected_seq:02X?}` in trap_asm_fn bytes `{:02X?}`",
            trap_cf.bytes
        );

        let exit = link_and_run_win64(&format!("wave3_inline_asm_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "wave3 inline asm native test failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn wave3_dead_v256_value_meta_and_unreachable_block_on_baseline_sse2() {
    let target = win64_target(TestTier::V1Baseline);
    let mut mb = ModuleBuilder::new(target);

    // 1. Dead V256 instructions that `wz-opt` DCE removes, leaving dead `ValueMeta(V256_I8)`
    //    entries in `func.values`, plus an unreachable block containing a `V256_I8` load!
    let dead_v256_fn = declare_local(
        &mut mb,
        "dead_v256_after_dce",
        vec![TypeId::PTR, TypeId::I32],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(dead_v256_fn);
        let entry = fb.create_block();
        let dead_bb = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.param(0);
        let x = fb.param(1);
        // Pure V256 chain with zero uses (eliminated by wz-opt DCE -> dead ValueMeta).
        let z = fb.const_zero(TypeId::V256_I8);
        let _dead_eq = fb.icmp(ICmpPred::Eq, z, z);
        let c7 = fb.const_int(TypeId::I32, 7);
        let out = fb.add(x, c7);
        fb.ret(&[out]);

        // Unreachable block touching V256_I8 (must not fail baseline SSE2 lowering!).
        fb.switch_to_block(dead_bb);
        let v_unreach = fb.load(p, TypeId::V256_I8, 32);
        let _mm_unreach = fb.vec_movemask(v_unreach, TypeId::I32);
        fb.unreachable();
        fb.finish();
    }

    // 2. Live `V256_I8` `mask32_valid` pattern on baseline SSE2 (legalized to 2×V128).
    let mask32_fn = declare_local(
        &mut mb,
        "mask32_valid",
        vec![TypeId::PTR],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(mask32_fn);
        open_entry(&mut fb);
        let p = fb.param(0);
        let v = fb.load(p, TypeId::V256_I8, 32);
        let zero = fb.const_zero(TypeId::V256_I8);
        let eq = fb.icmp(ICmpPred::Eq, v, zero);
        let mm = fb.vec_movemask(eq, TypeId::I32);
        fb.ret(&[mm]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let slot = fb.create_slot(32, 32);
        let ptr = fb.addr_of_slot(slot);
        let mut init = [1u8; 32];
        init[0] = 0;
        init[5] = 0;
        init[16] = 0;
        init[31] = 0;
        let cv = fb.const_vec(TypeId::V256_I8, &init);
        fb.store(ptr, cv, 32);

        let c35 = fb.const_int(TypeId::I32, 35);
        let r1 = fb
            .call(dead_v256_fn, &[ptr, c35], TypeId::I32, None, None)
            .unwrap();
        let c42 = fb.const_int(TypeId::I32, 42);
        let ok1 = fb.icmp(ICmpPred::Eq, r1, c42);

        let mm = fb
            .call(mask32_fn, &[ptr], TypeId::I32, None, None)
            .unwrap();
        let expected_mm = fb.const_int(
            TypeId::I32,
            u128::from((1u32 << 0) | (1u32 << 5) | (1u32 << 16) | (1u32 << 31)),
        );
        let ok2 = fb.icmp(ICmpPred::Eq, mm, expected_mm);

        emit_check_chain(&mut fb, &[ok1, ok2]);
        fb.finish();
    }

    let mut module = mb.finish();
    // Run `wz-opt` Default (O2) to leave unlinked dead `V256` `ValueMeta` entries in `dead_v256_after_dce`.
    let pipeline = OptPipeline::for_level(OptLevel::Default, target);
    pipeline.run_module(&mut module, None).expect("wz-opt O2");

    // Verify that `dead_v256_after_dce` still retains dead `V256_I8` `ValueMeta` entries
    // in `func.values` so this test genuinely exercises dead-ValueMeta skipping on baseline SSE2.
    let dead_fn = module.defined_func(dead_v256_fn).expect("dead_v256_fn");
    assert!(
        dead_fn
            .values
            .iter()
            .any(|vm| vm.ty == TypeId::V256_I8),
        "expected dead V256_I8 ValueMeta entries to remain in func.values after wz-opt"
    );

    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("wave3_dead_v256_baseline_sse2", &obj);
    assert_eq!(exit, 0, "dead/live V256 baseline SSE2 check failed: {exit}");
}

/// Helper: computes FNV-1a-like 64-bit checksum over `n_bytes` stored at `slot_ptr` in IR.
fn hash_slot_bytes_ir(
    fb: &mut wz_ir::FunctionBuilder<'_>,
    ptr: wz_ir::ValueId,
    n_bytes: u64,
    seed: wz_ir::ValueId,
) -> wz_ir::ValueId {
    let mut h = seed;
    let prime = fb.const_int(TypeId::I64, 0x1000_0000_01B3);
    for off in (0..n_bytes).step_by(8) {
        let c_off = fb.const_int(TypeId::I64, u128::from(off));
        let p = fb.ptr_offset(ptr, c_off);
        let w = fb.load(p, TypeId::I64, 8);
        h = fb.binop(Opcode::Xor, InstFlags::NONE, h, w);
        h = fb.mul(h, prime);
    }
    h
}

#[test]
fn wave3_vex_v256_saturating_shifts_and_mul_all_lanes_parity() {
    let target = win64_target(TestTier::V3Avx2);
    let mut mb = ModuleBuilder::new(target);

    let kernel = declare_local(&mut mb, "v256_arith_kernel", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(kernel);
        open_entry(&mut fb);
        let slot = fb.create_slot(32, 32);
        let ptr = fb.addr_of_slot(slot);
        let mut h = fb.const_int(TypeId::I64, 0xCBF2_9CE4_8422_2325);

        let mut mix_vec = |fb: &mut wz_ir::FunctionBuilder<'_>, v: wz_ir::ValueId| {
            fb.store(ptr, v, 32);
            h = hash_slot_bytes_ir(fb, ptr, 32, h);
        };

        // 1. V256_I8 saturating add/sub + shifts + mul
        let mut a8 = [0u8; 32];
        let mut b8 = [0u8; 32];
        let mut s8 = [0u8; 32];
        for i in 0..32usize {
            a8[i] = match i % 8 {
                0 => 0x7F, // 127
                1 => 0x80, // -128
                2 => 0xFF, // -1 / 255
                3 => 0x00,
                4 => 0x55,
                5 => 0xAA,
                6 => 0xC3,
                _ => (i as u8).wrapping_mul(17).wrapping_add(3),
            };
            b8[i] = match i % 6 {
                0 => 0x40,
                1 => 0x81,
                2 => 0x7F,
                3 => 0x01,
                4 => 0xF0,
                _ => (i as u8).wrapping_mul(13).wrapping_add(5),
            };
            s8[i] = (i % 8) as u8; // 0..=7
        }
        let va8 = fb.const_vec(TypeId::V256_I8, &a8);
        let vb8 = fb.const_vec(TypeId::V256_I8, &b8);
        let vs8 = fb.const_vec(TypeId::V256_I8, &s8);
        for op in [
            Opcode::VecAddSatS,
            Opcode::VecAddSatU,
            Opcode::VecSubSatS,
            Opcode::VecSubSatU,
            Opcode::Mul,
        ] {
            let r = fb.binop(op, InstFlags::NONE, va8, vb8);
            mix_vec(&mut fb, r);
        }
        for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
            let r = fb.binop(op, InstFlags::NONE, va8, vs8);
            mix_vec(&mut fb, r);
        }

        // 2. V256_I16 saturating add/sub + shifts + mul
        let mut a16 = [0u8; 32];
        let mut b16 = [0u8; 32];
        let mut s16 = [0u8; 32];
        for i in 0..16usize {
            let av: u16 = match i % 8 {
                0 => 0x7FFF,
                1 => 0x8000,
                2 => 0xFFFF,
                3 => 0x0000,
                4 => 0x5A5A,
                5 => 0xA5A5,
                6 => 0xC123,
                _ => 0x1234u16.wrapping_mul((i as u16) + 1),
            };
            let bv: u16 = match i % 5 {
                0 => 0x4000,
                1 => 0x8001,
                2 => 0x7FFF,
                3 => 0x0003,
                _ => 0xF123,
            };
            let sv: u16 = (i % 16) as u16; // 0..=15
            a16[i * 2..i * 2 + 2].copy_from_slice(&av.to_le_bytes());
            b16[i * 2..i * 2 + 2].copy_from_slice(&bv.to_le_bytes());
            s16[i * 2..i * 2 + 2].copy_from_slice(&sv.to_le_bytes());
        }
        let va16 = fb.const_vec(TypeId::V256_I16, &a16);
        let vb16 = fb.const_vec(TypeId::V256_I16, &b16);
        let vs16 = fb.const_vec(TypeId::V256_I16, &s16);
        for op in [
            Opcode::VecAddSatS,
            Opcode::VecAddSatU,
            Opcode::VecSubSatS,
            Opcode::VecSubSatU,
            Opcode::Mul,
        ] {
            let r = fb.binop(op, InstFlags::NONE, va16, vb16);
            mix_vec(&mut fb, r);
        }
        for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
            let r = fb.binop(op, InstFlags::NONE, va16, vs16);
            mix_vec(&mut fb, r);
        }

        // 3. V256_I32 shifts (AVX2 native vpsllvd/vpsrlvd/vpsravd) + mul
        let a32_vals: [u32; 8] = [
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            0x0000_0000,
            0xDEAD_BEEF,
            0x1234_5678,
            0x8765_4321,
            0xCAFE_BABE,
        ];
        let b32_vals: [u32; 8] = [3, 7, 11, 13, 17, 19, 23, 29];
        let s32_vals: [u32; 8] = [0, 1, 4, 7, 15, 16, 24, 31];
        let mut a32 = [0u8; 32];
        let mut b32 = [0u8; 32];
        let mut s32 = [0u8; 32];
        for i in 0..8usize {
            a32[i * 4..i * 4 + 4].copy_from_slice(&a32_vals[i].to_le_bytes());
            b32[i * 4..i * 4 + 4].copy_from_slice(&b32_vals[i].to_le_bytes());
            s32[i * 4..i * 4 + 4].copy_from_slice(&s32_vals[i].to_le_bytes());
        }
        let va32 = fb.const_vec(TypeId::V256_I32, &a32);
        let vb32 = fb.const_vec(TypeId::V256_I32, &b32);
        let vs32 = fb.const_vec(TypeId::V256_I32, &s32);
        for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
            let r = fb.binop(op, InstFlags::NONE, va32, vs32);
            mix_vec(&mut fb, r);
        }
        let m32 = fb.binop(Opcode::Mul, InstFlags::NONE, va32, vb32);
        mix_vec(&mut fb, m32);

        // 4. V256_I64 shifts (AVX2 native vpsllvq/vpsrlvq + bias AShr) + mul
        let a64_vals: [u64; 4] = [
            0x8000_0000_0000_0000,
            0xFFFF_FFFF_FFFF_FFFF,
            0x7FFF_FFFF_FFFF_FFFF,
            0x0123_4567_89AB_CDEF,
        ];
        let b64_vals: [u64; 4] = [
            0x1111_2222_3333_4445,
            0xDEAD_BEEF_CAFE_BABE,
            0x0000_0001_0000_0003,
            0xFFFF_FFFF_0000_0007,
        ];
        let s64_sets: [[u64; 4]; 3] = [
            [0, 1, 31, 63],
            [63, 32, 16, 0],
            [7, 45, 59, 33],
        ];
        let mut a64 = [0u8; 32];
        let mut b64 = [0u8; 32];
        for i in 0..4usize {
            a64[i * 8..i * 8 + 8].copy_from_slice(&a64_vals[i].to_le_bytes());
            b64[i * 8..i * 8 + 8].copy_from_slice(&b64_vals[i].to_le_bytes());
        }
        let va64 = fb.const_vec(TypeId::V256_I64, &a64);
        let vb64 = fb.const_vec(TypeId::V256_I64, &b64);
        for s_vals in s64_sets {
            let mut s64 = [0u8; 32];
            for i in 0..4usize {
                s64[i * 8..i * 8 + 8].copy_from_slice(&s_vals[i].to_le_bytes());
            }
            let vs64 = fb.const_vec(TypeId::V256_I64, &s64);
            for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
                let r = fb.binop(op, InstFlags::NONE, va64, vs64);
                mix_vec(&mut fb, r);
            }
        }
        let m64 = fb.binop(Opcode::Mul, InstFlags::NONE, va64, vb64);
        mix_vec(&mut fb, m64);

        fb.ret(&[h]);
        fb.finish();
    }

    // Compute expected checksum via `wz_ir::Interpreter` on the kernel before emitting `main`.
    let expected = interp_call_i64(mb.module(), kernel, &[]);

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let got = fb.call(kernel, &[], TypeId::I64, None, None).unwrap();
        let exp = fb.const_int(TypeId::I64, u128::from(expected));
        let ok = fb.icmp(ICmpPred::Eq, got, exp);
        emit_check_chain(&mut fb, &[ok]);
        fb.finish();
    }
    let module = mb.finish();

    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("wave3_vex_v256_arith_parity", &obj);
    assert_eq!(exit, 0, "VEX V256 sat/shift/mul parity failed: {exit}");
}

#[test]
fn wave3_sse2_v128_shifts_and_mul_all_lanes_parity() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let kernel = declare_local(&mut mb, "v128_arith_kernel", vec![], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(kernel);
            open_entry(&mut fb);
            let slot = fb.create_slot(16, 16);
            let ptr = fb.addr_of_slot(slot);
            let mut h = fb.const_int(TypeId::I64, 0xCBF2_9CE4_8422_2325);

            let mut mix_vec = |fb: &mut wz_ir::FunctionBuilder<'_>, v: wz_ir::ValueId| {
                fb.store(ptr, v, 16);
                h = hash_slot_bytes_ir(fb, ptr, 16, h);
            };

            // 1. V128_I8 saturating add/sub + shifts + mul
            let a8: [u8; 16] = [
                0x7F, 0x80, 0xFF, 0x00, 0x55, 0xAA, 0xC3, 0x3C, 0x81, 0x7E, 0xF0, 0x0F, 0x99, 0x66,
                0x12, 0xED,
            ];
            let b8: [u8; 16] = [
                3, 7, 255, 1, 13, 19, 128, 127, 5, 11, 200, 99, 42, 77, 17, 251,
            ];
            let s8: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0];
            let va8 = fb.const_vec(TypeId::V128_I8, &a8);
            let vb8 = fb.const_vec(TypeId::V128_I8, &b8);
            let vs8 = fb.const_vec(TypeId::V128_I8, &s8);
            for op in [
                Opcode::VecAddSatS,
                Opcode::VecAddSatU,
                Opcode::VecSubSatS,
                Opcode::VecSubSatU,
                Opcode::Mul,
            ] {
                let r = fb.binop(op, InstFlags::NONE, va8, vb8);
                mix_vec(&mut fb, r);
            }
            for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
                let r = fb.binop(op, InstFlags::NONE, va8, vs8);
                mix_vec(&mut fb, r);
            }

            // 2. V128_I16 saturating add/sub + shifts + mul
            let a16_vals: [u16; 8] = [
                0x7FFF, 0x8000, 0xFFFF, 0x0000, 0x5A5A, 0xA5A5, 0xC123, 0x1234,
            ];
            let b16_vals: [u16; 8] = [3, 7, 13, 257, 0x8001, 0x7FFF, 0xFFFF, 42];
            let s16_vals: [u16; 8] = [0, 1, 3, 7, 8, 12, 14, 15];
            let mut a16 = [0u8; 16];
            let mut b16 = [0u8; 16];
            let mut s16 = [0u8; 16];
            for i in 0..8usize {
                a16[i * 2..i * 2 + 2].copy_from_slice(&a16_vals[i].to_le_bytes());
                b16[i * 2..i * 2 + 2].copy_from_slice(&b16_vals[i].to_le_bytes());
                s16[i * 2..i * 2 + 2].copy_from_slice(&s16_vals[i].to_le_bytes());
            }
            let va16 = fb.const_vec(TypeId::V128_I16, &a16);
            let vb16 = fb.const_vec(TypeId::V128_I16, &b16);
            let vs16 = fb.const_vec(TypeId::V128_I16, &s16);
            for op in [
                Opcode::VecAddSatS,
                Opcode::VecAddSatU,
                Opcode::VecSubSatS,
                Opcode::VecSubSatU,
                Opcode::Mul,
            ] {
                let r = fb.binop(op, InstFlags::NONE, va16, vb16);
                mix_vec(&mut fb, r);
            }
            for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
                let r = fb.binop(op, InstFlags::NONE, va16, vs16);
                mix_vec(&mut fb, r);
            }

            // 3. V128_I32 shifts + mul (baseline SSE2 without SSE4.1 & VEX V128)
            let a32_vals: [u32; 4] = [0x8000_0000, 0xFFFF_FFFF, 0x7FFF_FFFF, 0xDEAD_BEEF];
            let b32_vals: [u32; 4] = [0x1234_5678, 0x9ABC_DEF1, 0x0001_0003, 0xFFFF_0007];
            let s32_sets: [[u32; 4]; 2] = [[0, 1, 15, 31], [31, 16, 7, 0]];
            let mut a32 = [0u8; 16];
            let mut b32 = [0u8; 16];
            for i in 0..4usize {
                a32[i * 4..i * 4 + 4].copy_from_slice(&a32_vals[i].to_le_bytes());
                b32[i * 4..i * 4 + 4].copy_from_slice(&b32_vals[i].to_le_bytes());
            }
            let va32 = fb.const_vec(TypeId::V128_I32, &a32);
            let vb32 = fb.const_vec(TypeId::V128_I32, &b32);
            for s_vals in s32_sets {
                let mut s32 = [0u8; 16];
                for i in 0..4usize {
                    s32[i * 4..i * 4 + 4].copy_from_slice(&s_vals[i].to_le_bytes());
                }
                let vs32 = fb.const_vec(TypeId::V128_I32, &s32);
                for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
                    let r = fb.binop(op, InstFlags::NONE, va32, vs32);
                    mix_vec(&mut fb, r);
                }
            }
            let m32 = fb.binop(Opcode::Mul, InstFlags::NONE, va32, vb32);
            mix_vec(&mut fb, m32);

            // 4. V128_I64 shifts + mul (baseline SSE2 without pcmpeqq & VEX V128)
            let a64_vals: [u64; 2] = [0x8000_0000_0000_0001, 0x7FFF_FFFF_DEAD_BEEF];
            let b64_vals: [u64; 2] = [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3211];
            let s64_sets: [[u64; 2]; 3] = [[0, 63], [32, 1], [17, 49]];
            let mut a64 = [0u8; 16];
            let mut b64 = [0u8; 16];
            for i in 0..2usize {
                a64[i * 8..i * 8 + 8].copy_from_slice(&a64_vals[i].to_le_bytes());
                b64[i * 8..i * 8 + 8].copy_from_slice(&b64_vals[i].to_le_bytes());
            }
            let va64 = fb.const_vec(TypeId::V128_I64, &a64);
            let vb64 = fb.const_vec(TypeId::V128_I64, &b64);
            for s_vals in s64_sets {
                let mut s64 = [0u8; 16];
                for i in 0..2usize {
                    s64[i * 8..i * 8 + 8].copy_from_slice(&s_vals[i].to_le_bytes());
                }
                let vs64 = fb.const_vec(TypeId::V128_I64, &s64);
                for op in [Opcode::Shl, Opcode::LShr, Opcode::AShr] {
                    let r = fb.binop(op, InstFlags::NONE, va64, vs64);
                    mix_vec(&mut fb, r);
                }
            }
            let m64 = fb.binop(Opcode::Mul, InstFlags::NONE, va64, vb64);
            mix_vec(&mut fb, m64);

            fb.ret(&[h]);
            fb.finish();
        }

        let expected = interp_call_i64(mb.module(), kernel, &[]);

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let got = fb.call(kernel, &[], TypeId::I64, None, None).unwrap();
            let exp = fb.const_int(TypeId::I64, u128::from(expected));
            let ok = fb.icmp(ICmpPred::Eq, got, exp);
            emit_check_chain(&mut fb, &[ok]);
            fb.finish();
        }
        let module = mb.finish();

        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("wave3_v128_arith_parity_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "V128 shift/sat/mul parity failed (tier={tier:?}, exit={exit})"
        );
    }
}

#[test]
fn wave3_inline_asm_x86_xmm_reg_block_comment_barrier() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        // Models `constant_time_eq::sse2::cmpeq_epi8`:
        // `asm!("/* {0} */", inout(xmm_reg) v, options(pure, nomem, nostack, preserves_flags))`
        // with rustc's `X86(xmm_reg)` constraint encoding.
        let ct_cmpeq = declare_local(
            &mut mb,
            "ct_cmpeq_epi8",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(ct_cmpeq);
            open_entry(&mut fb);
            let pa = fb.param(0);
            let pb = fb.param(1);
            let va = fb.load(pa, TypeId::V128_I8, 16);
            let vb = fb.load(pb, TypeId::V128_I8, 16);
            let eq = fb.icmp(ICmpPred::Eq, va, vb);
            let barriered = fb
                .inline_asm(
                    AsmData {
                        template: "/* {0} */".into(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                        operands: vec![AsmOperandKind::InOut {
                            constraint: "X86(xmm_reg)".into(),
                            in_value: eq,
                            out_ty: TypeId::V128_I8,
                        }],
                        clobbers: vec![],
                    },
                    TypeId::V128_I8,
                )
                .unwrap();
            // Also test multi-line block comment with `in("X86(xmm_reg)")` + `inout("X86(reg)")`.
            let mm = fb.vec_movemask(barriered, TypeId::I32);
            let mm_out = fb
                .inline_asm(
                    AsmData {
                        template: "/* keep {0}\n and {1} */".into(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "X86(xmm_reg)".into(),
                                value: barriered,
                            },
                            AsmOperandKind::InOut {
                                constraint: "X86(reg)".into(),
                                in_value: mm,
                                out_ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                    },
                    TypeId::I32,
                )
                .unwrap();
            fb.ret(&[mm_out]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let sa = fb.create_slot(16, 16);
            let sb = fb.create_slot(16, 16);
            let sc = fb.create_slot(16, 16);
            let pa = fb.addr_of_slot(sa);
            let pb = fb.addr_of_slot(sb);
            let pc = fb.addr_of_slot(sc);
            let bytes_a: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            let mut bytes_c = bytes_a;
            bytes_c[3] = 99;
            bytes_c[12] = 77;
            let va = fb.const_vec(TypeId::V128_I8, &bytes_a);
            let vc = fb.const_vec(TypeId::V128_I8, &bytes_c);
            fb.store(pa, va, 16);
            fb.store(pb, va, 16);
            fb.store(pc, vc, 16);

            let r_eq = fb
                .call(ct_cmpeq, &[pa, pb], TypeId::I32, None, None)
                .unwrap();
            let c_all = fb.const_int(TypeId::I32, 0xFFFF);
            let ok1 = fb.icmp(ICmpPred::Eq, r_eq, c_all);

            let r_ne = fb
                .call(ct_cmpeq, &[pa, pc], TypeId::I32, None, None)
                .unwrap();
            let c_exp = fb.const_int(
                TypeId::I32,
                u128::from(0xFFFFu32 & !(1u32 << 3) & !(1u32 << 12)),
            );
            let ok2 = fb.icmp(ICmpPred::Eq, r_ne, c_exp);

            emit_check_chain(&mut fb, &[ok1, ok2]);
            fb.finish();
        }

        let module = mb.finish();
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("wave3_xmm_barrier_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "X86(xmm_reg) /* {{0}} */ barrier test failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn wave3_i128_div_rem_live_win64() {
    let u_cases: &[(u128, u128)] = &[
        (0, 1),
        (0, u128::MAX),
        (0, (1u128 << 64) + 1),
        (u128::MAX, 1),
        (u128::MAX, 10),
        (u128::MAX, u128::from(u64::MAX)),
        (u128::MAX, (1u128 << 64) + 1),
        (u128::MAX, u128::MAX),
        (1u128 << 127, (1u128 << 65) + 3),
        (1u128 << 127, (1u128 << 127) + 1),
        (u128::MAX, (1u128 << 127) + 1),
        ((1u128 << 64) - 1, 1u128 << 64),
        (
            0xFEDC_BA98_7654_3210_0123_4567_89AB_CDEFu128,
            1_000_000_000u128,
        ),
        (
            0xFEDC_BA98_7654_3210_0123_4567_89AB_CDEFu128,
            0x0000_0001_0000_0000_0000_0000_0000_0003u128,
        ),
        (
            123_456_789_012_345_678_901_234_567_890u128,
            9_876_543_210_987_654_321u128,
        ),
    ];

    let s_cases: &[(i128, i128)] = &[
        (0, 1),
        (0, -7),
        (0, -((1i128 << 80) + 5)),
        (i128::MIN, 1),
        (i128::MIN, 2),
        (i128::MIN, -2),
        (i128::MIN, -7),
        (i128::MIN, i128::MIN),
        (i128::MIN, i128::MAX),
        (i128::MIN, (1i128 << 65) + 3),
        (i128::MIN, -((1i128 << 65) + 3)),
        (i128::MAX, 2),
        (i128::MAX, -2),
        (i128::MAX, i128::MIN),
        (i128::MAX, (1i128 << 64) + 7),
        (i128::MAX, -((1i128 << 64) + 7)),
        (
            -123_456_789_012_345_678_901_234_567_890i128,
            9_876_543_210_987_654_321i128,
        ),
        (
            123_456_789_012_345_678_901_234_567_890i128,
            -9_876_543_210_987_654_321i128,
        ),
        (
            -123_456_789_012_345_678_901_234_567_890i128,
            -9_876_543_210_987_654_321i128,
        ),
        (
            123_456_789_012_345_678_901_234_567_890i128,
            9_876_543_210_987_654_321i128,
        ),
        (
            -123_456_789_012_345_678_901_234_567_890i128,
            (1i128 << 70) + 99,
        ),
        (
            123_456_789_012_345_678_901_234_567_890i128,
            -((1i128 << 70) + 99),
        ),
        (
            -123_456_789_012_345_678_901_234_567_890i128,
            -((1i128 << 70) + 99),
        ),
        (-1, 2),
        (1, -2),
        (-1, -2),
    ];

    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let f_udiv = declare_local(
            &mut mb,
            "do_udiv128",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(f_udiv);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let q = fb.binop(Opcode::UDiv, InstFlags::NONE, a, b);
            fb.ret(&[q]);
            fb.finish();
        }
        let f_urem = declare_local(
            &mut mb,
            "do_urem128",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(f_urem);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::URem, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        let f_sdiv = declare_local(
            &mut mb,
            "do_sdiv128",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(f_sdiv);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let q = fb.binop(Opcode::SDiv, InstFlags::NONE, a, b);
            fb.ret(&[q]);
            fb.finish();
        }
        let f_srem = declare_local(
            &mut mb,
            "do_srem128",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(f_srem);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            let r = fb.binop(Opcode::SRem, InstFlags::NONE, a, b);
            fb.ret(&[r]);
            fb.finish();
        }
        // Also test aliased `x / x` and `x % x` plus live values across `DivRem128`.
        let f_self = declare_local(
            &mut mb,
            "do_self_divrem128",
            vec![TypeId::I128, TypeId::I64],
            vec![TypeId::I128],
        );
        {
            let mut fb = mb.build_function(f_self);
            open_entry(&mut fb);
            let x = fb.param(0);
            let tag = fb.param(1);
            let q = fb.binop(Opcode::UDiv, InstFlags::NONE, x, x);
            let r = fb.binop(Opcode::URem, InstFlags::NONE, x, x);
            let tag128 = fb.cast(Opcode::ZExt, tag, TypeId::I128);
            let s1 = fb.binop(Opcode::Add, InstFlags::NONE, q, r);
            let s2 = fb.binop(Opcode::Add, InstFlags::NONE, s1, tag128);
            fb.ret(&[s2]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            for &(n, d) in u_cases {
                let vn = fb.const_int(TypeId::I128, n);
                let vd = fb.const_int(TypeId::I128, d);
                let q = fb.call(f_udiv, &[vn, vd], TypeId::I128, None, None).unwrap();
                let r = fb.call(f_urem, &[vn, vd], TypeId::I128, None, None).unwrap();
                let exp_q = fb.const_int(TypeId::I128, n / d);
                let exp_r = fb.const_int(TypeId::I128, n % d);
                checks.push(fb.icmp(ICmpPred::Eq, q, exp_q));
                checks.push(fb.icmp(ICmpPred::Eq, r, exp_r));
            }
            for &(n, d) in s_cases {
                let vn = fb.const_int(TypeId::I128, n as u128);
                let vd = fb.const_int(TypeId::I128, d as u128);
                let q = fb.call(f_sdiv, &[vn, vd], TypeId::I128, None, None).unwrap();
                let r = fb.call(f_srem, &[vn, vd], TypeId::I128, None, None).unwrap();
                let exp_q = fb.const_int(TypeId::I128, (n / d) as u128);
                let exp_r = fb.const_int(TypeId::I128, (n % d) as u128);
                checks.push(fb.icmp(ICmpPred::Eq, q, exp_q));
                checks.push(fb.icmp(ICmpPred::Eq, r, exp_r));
            }
            let big = fb.const_int(TypeId::I128, (1u128 << 100) + 0x1234_5678_9ABC_DEF0u128);
            let tag = fb.const_int(TypeId::I64, 41);
            let sr = fb
                .call(f_self, &[big, tag], TypeId::I128, None, None)
                .unwrap();
            let exp_sr = fb.const_int(TypeId::I128, 42);
            checks.push(fb.icmp(ICmpPred::Eq, sr, exp_sr));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("wave3_i128_div_rem_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "i128 div/rem live Win64 execution failed (tier={tier:?}, failed check #{exit})"
        );
    }
}

#[test]
fn wave3_v256_vex_shuffles_live_win64() {
    let target = win64_target(TestTier::V3Avx2);
    let mut mb = ModuleBuilder::new(target);

    let kernel = declare_local(&mut mb, "v256_shuffles", vec![], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(kernel);
        open_entry(&mut fb);
        let slot = fb.create_slot(32, 32);
        let ptr = fb.addr_of_slot(slot);
        let mut h = fb.const_int(TypeId::I64, 0xCBF2_9CE4_8422_2325);

        let mut a_bytes = [0u8; 32];
        let mut b_bytes = [0u8; 32];
        for i in 0..32usize {
            a_bytes[i] = (i as u8).wrapping_mul(7).wrapping_add(3);
            b_bytes[i] = (i as u8).wrapping_mul(13).wrapping_add(0x81);
        }

        let mut mix_v256 = |fb: &mut wz_ir::FunctionBuilder<'_>, v: wz_ir::ValueId| {
            fb.store(ptr, v, 32);
            h = hash_slot_bytes_ir(fb, ptr, 32, h);
        };

        // 1. V256_I8: vpunpcklbw, vpunpckhbw, vpalignr
        let va8 = fb.const_vec(TypeId::V256_I8, &a_bytes);
        let vb8 = fb.const_vec(TypeId::V256_I8, &b_bytes);
        let unpck_lbw: [u8; 32] = [
            0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39,
            16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55,
        ];
        let unpck_hbw: [u8; 32] = [
            8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47,
            24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63,
        ];
        // vpalignr(a, b, 5): per 128-bit lane, bytes [b[5..16], a[0..5]]
        let mut alignr5 = [0u8; 32];
        for lane in 0..2usize {
            let lo = (lane * 16) as u8;
            for i in 0..16usize {
                let pos = i + 5;
                alignr5[lane * 16 + i] = if pos < 16 {
                    32 + lo + pos as u8
                } else {
                    lo + (pos - 16) as u8
                };
            }
        }
        for mask in [unpck_lbw, unpck_hbw, alignr5] {
            let r = fb.vec_shuffle(va8, vb8, &mask);
            mix_v256(&mut fb, r);
        }

        // 2. V256_I16: vpunpcklwd, vpunpckhwd, vpshuflw, vpshufhw, vpblendw
        let va16 = fb.const_vec(TypeId::V256_I16, &a_bytes);
        let vb16 = fb.const_vec(TypeId::V256_I16, &b_bytes);
        let unpck_lwd: [u8; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 8, 24, 9, 25, 10, 26, 11, 27];
        let unpck_hwd: [u8; 16] = [4, 20, 5, 21, 6, 22, 7, 23, 12, 28, 13, 29, 14, 30, 15, 31];
        let shuflw: [u8; 16] = [3, 2, 1, 0, 4, 5, 6, 7, 11, 10, 9, 8, 12, 13, 14, 15];
        let shufhw: [u8; 16] = [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12];
        let blendw: [u8; 16] = [0, 17, 2, 19, 20, 5, 22, 7, 8, 25, 10, 27, 28, 13, 30, 15];
        for mask in [unpck_lwd, unpck_hwd, shuflw, shufhw, blendw] {
            let r = fb.vec_shuffle(va16, vb16, &mask);
            mix_v256(&mut fb, r);
        }

        // 3. V256_I32: vpunpckldq, vpunpckhdq, vshufps, vmovsldup, vmovshdup
        let va32 = fb.const_vec(TypeId::V256_I32, &a_bytes);
        let vb32 = fb.const_vec(TypeId::V256_I32, &b_bytes);
        let unpck_ldq: [u8; 8] = [0, 8, 1, 9, 4, 12, 5, 13];
        let unpck_hdq: [u8; 8] = [2, 10, 3, 11, 6, 14, 7, 15];
        let shufps: [u8; 8] = [0, 2, 9, 11, 4, 6, 13, 15];
        let movsldup: [u8; 8] = [0, 0, 2, 2, 4, 4, 6, 6];
        let movshdup: [u8; 8] = [1, 1, 3, 3, 5, 5, 7, 7];
        for mask in [unpck_ldq, unpck_hdq, shufps, movsldup, movshdup] {
            let r = fb.vec_shuffle(va32, vb32, &mask);
            mix_v256(&mut fb, r);
        }

        // 4. V256_I64: vpunpcklqdq, vpunpckhqdq, vshufpd (non-uniform lanes!), vmovddup
        let va64 = fb.const_vec(TypeId::V256_I64, &a_bytes);
        let vb64 = fb.const_vec(TypeId::V256_I64, &b_bytes);
        let unpck_lqdq: [u8; 4] = [0, 4, 2, 6];
        let unpck_hqdq: [u8; 4] = [1, 5, 3, 7];
        let shufpd_mixed: [u8; 4] = [0, 5, 3, 6];
        let shufpd_rev: [u8; 4] = [1, 4, 2, 7];
        let movddup: [u8; 4] = [0, 0, 2, 2];
        for mask in [unpck_lqdq, unpck_hqdq, shufpd_mixed, shufpd_rev, movddup] {
            let r = fb.vec_shuffle(va64, vb64, &mask);
            mix_v256(&mut fb, r);
        }

        fb.ret(&[h]);
        fb.finish();
    }

    let expected = interp_call_i64(mb.module(), kernel, &[]);

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let got = fb.call(kernel, &[], TypeId::I64, None, None).unwrap();
        let exp = fb.const_int(TypeId::I64, u128::from(expected));
        let ok = fb.icmp(ICmpPred::Eq, got, exp);
        emit_check_chain(&mut fb, &[ok]);
        fb.finish();
    }

    let module = mb.finish();
    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("wave3_v256_vex_shuffles", &obj);
    assert_eq!(
        exit, 0,
        "V256 VEX shuffle parity test failed (exit={exit})"
    );
}

#[test]
fn wave3_inline_asm_pcmpeqb_and_fma3_live_win64() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    // Part A: SSE2 `pcmpeqb` + `pmovmskb` (`constant_time_eq` pattern, Intel & AT&T) on both V1 & V3.
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let ct_intel = declare_local(
            &mut mb,
            "ct_pcmpeqb_intel",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(ct_intel);
            open_entry(&mut fb);
            let pa = fb.param(0);
            let pb = fb.param(1);
            let va = fb.load(pa, TypeId::V128_I8, 16);
            let vb = fb.load(pb, TypeId::V128_I8, 16);
            let mask = fb
                .inline_asm(
                    AsmData {
                        template: "pcmpeqb {0}, {1}; pmovmskb {2}, {0}".into(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "X86(xmm_reg)".into(),
                                in_value: va,
                                out_ty: TypeId::V128_I8,
                            },
                            AsmOperandKind::In {
                                constraint: "X86(xmm_reg)".into(),
                                value: vb,
                            },
                            AsmOperandKind::LateOut {
                                constraint: "reg".into(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec![],
                    },
                    TypeId::TOKEN,
                )
                .unwrap();
            let mm = fb.extract_result(mask, 1);
            fb.ret(&[mm]);
            fb.finish();
        }

        let ct_att = declare_local(
            &mut mb,
            "ct_pcmpeqb_att",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
        );
        {
            let mut fb = mb.build_function(ct_att);
            open_entry(&mut fb);
            let pa = fb.param(0);
            let pb = fb.param(1);
            let mask = fb
                .inline_asm(
                    AsmData {
                        template: "movdqu ({0}), %xmm0; movdqu ({1}), %xmm1; pcmpeqb %xmm1, %xmm0; pmovmskb %xmm0, {2}".into(),
                        options: AsmOptions {
                            att_syntax: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: pa,
                            },
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: pb,
                            },
                            AsmOperandKind::LateOut {
                                constraint: "reg".into(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: vec!["xmm0".into(), "xmm1".into()],
                    },
                    TypeId::I32,
                )
                .unwrap();
            fb.ret(&[mask]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let sa = fb.create_slot(16, 16);
            let sb = fb.create_slot(16, 16);
            let pa = fb.addr_of_slot(sa);
            let pb = fb.addr_of_slot(sb);
            let bytes_a: [u8; 16] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160];
            let mut bytes_b = bytes_a;
            bytes_b[1] = 0;
            bytes_b[14] = 0;
            let va = fb.const_vec(TypeId::V128_I8, &bytes_a);
            let vb = fb.const_vec(TypeId::V128_I8, &bytes_b);
            fb.store(pa, va, 16);
            fb.store(pb, vb, 16);

            let r1 = fb.call(ct_intel, &[pa, pa], TypeId::I32, None, None).unwrap();
            let r2 = fb.call(ct_intel, &[pa, pb], TypeId::I32, None, None).unwrap();
            let r3 = fb.call(ct_att, &[pa, pa], TypeId::I32, None, None).unwrap();
            let r4 = fb.call(ct_att, &[pa, pb], TypeId::I32, None, None).unwrap();

            let exp_all = fb.const_int(TypeId::I32, 0xFFFF);
            let exp_diff = fb.const_int(TypeId::I32, u128::from(0xFFFFu32 & !(1 << 1) & !(1 << 14)));
            let c1 = fb.icmp(ICmpPred::Eq, r1, exp_all);
            let c2 = fb.icmp(ICmpPred::Eq, r2, exp_diff);
            let c3 = fb.icmp(ICmpPred::Eq, r3, exp_all);
            let c4 = fb.icmp(ICmpPred::Eq, r4, exp_diff);
            emit_check_chain(&mut fb, &[c1, c2, c3, c4]);
            fb.finish();
        }

        let module = mb.finish();
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("wave3_asm_pcmpeqb_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "inline asm pcmpeqb live Win64 test failed (tier={tier:?}, check={exit})"
        );
    }

    // Part B: FMA3 `vfmadd213sd ${0}, ${1}, ${2}` (`compiler_builtins` pattern, Intel & AT&T)
    // + `vfmsub213sd` + `vfnmadd213sd` + YMM `vpcmpeqb`/`vpmovmskb`.
    let target = win64_target(TestTier::V3Avx2);
    let mut mb = ModuleBuilder::new(target);

    let fma_intel = declare_local(
        &mut mb,
        "fma213sd_intel",
        vec![TypeId::F64, TypeId::F64, TypeId::F64],
        vec![TypeId::F64],
    );
    {
        let mut fb = mb.build_function(fma_intel);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let c = fb.param(2);
        let res = fb
            .inline_asm(
                AsmData {
                    template: "vfmadd213sd ${0}, ${1}, ${2}".into(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "X86(xmm_reg)".into(),
                            in_value: a,
                            out_ty: TypeId::F64,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(xmm_reg)".into(),
                            value: b,
                        },
                        AsmOperandKind::In {
                            constraint: "X86(xmm_reg)".into(),
                            value: c,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F64,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let fma_att = declare_local(
        &mut mb,
        "fma213sd_att",
        vec![TypeId::F64, TypeId::F64, TypeId::F64],
        vec![TypeId::F64],
    );
    {
        let mut fb = mb.build_function(fma_att);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let c = fb.param(2);
        // AT&T reverses operand order: `vfmadd213sd ${2}, ${1}, ${0}` -> dst=${0}, src1=${1}, src2=${2}.
        let res = fb
            .inline_asm(
                AsmData {
                    template: "vfmadd213sd ${2}, ${1}, ${0}".into(),
                    options: AsmOptions {
                        att_syntax: true,
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".into(),
                            in_value: a,
                            out_ty: TypeId::F64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: b,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: c,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F64,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let fmsub_fn = declare_local(
        &mut mb,
        "fmsub213sd_intel",
        vec![TypeId::F64, TypeId::F64, TypeId::F64],
        vec![TypeId::F64],
    );
    {
        let mut fb = mb.build_function(fmsub_fn);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let c = fb.param(2);
        let res = fb
            .inline_asm(
                AsmData {
                    template: "vfmsub213sd ${0}, ${1}, ${2}".into(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".into(),
                            in_value: a,
                            out_ty: TypeId::F64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: b,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: c,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F64,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let avx2_cmp = declare_local(
        &mut mb,
        "avx2_vpcmpeqb_asm",
        vec![TypeId::V256_I8, TypeId::V256_I8],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(avx2_cmp);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let tok = fb
            .inline_asm(
                AsmData {
                    template: "vpcmpeqb {0}, {1}, {2}; vpmovmskb {3}, {0}".into(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "ymm_reg".into(),
                            ty: TypeId::V256_I8,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".into(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".into(),
                            value: b,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "reg".into(),
                            ty: TypeId::I32,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let mm = fb.extract_result(tok, 1);
        fb.ret(&[mm]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);

        // Exact FMA rounding discriminator:
        //   a = b = 1.0 + 2^-27, c = -(1.0 + 2^-26)
        //   fused a*b + c = 2^-54 exactly (whereas unfused mul+add rounds a*b to 1+2^-26 -> 0.0!).
        let a_val = 1.0f64 + f64::from_bits(0x3E40_0000_0000_0000); // 1 + 2^-27
        let c_val = -(1.0f64 + f64::from_bits(0x3E50_0000_0000_0000)); // -(1 + 2^-26)
        let exp_fma = f64::from_bits(0x3C90_0000_0000_0000); // 2^-54
        let va = fb.const_f64(a_val);
        let vc = fb.const_f64(c_val);
        let vexp = fb.const_int(TypeId::I64, u128::from(exp_fma.to_bits()));

        let r_intel = fb.call(fma_intel, &[va, va, vc], TypeId::F64, None, None).unwrap();
        let r_intel_bits = fb.cast(Opcode::Bitcast, r_intel, TypeId::I64);
        let ok1 = fb.icmp(ICmpPred::Eq, r_intel_bits, vexp);

        let r_att = fb.call(fma_att, &[va, va, vc], TypeId::F64, None, None).unwrap();
        let r_att_bits = fb.cast(Opcode::Bitcast, r_att, TypeId::I64);
        let ok2 = fb.icmp(ICmpPred::Eq, r_att_bits, vexp);

        // Also test non-symmetric operands (3.0 * 7.0 - 5.0 == 16.0) to verify src1 vs src2 order.
        let v3 = fb.const_f64(3.0);
        let v7 = fb.const_f64(7.0);
        let v5 = fb.const_f64(5.0);
        let r_sub = fb.call(fmsub_fn, &[v3, v7, v5], TypeId::F64, None, None).unwrap();
        let r_sub_bits = fb.cast(Opcode::Bitcast, r_sub, TypeId::I64);
        let exp_16 = fb.const_int(TypeId::I64, u128::from(16.0f64.to_bits()));
        let ok3 = fb.icmp(ICmpPred::Eq, r_sub_bits, exp_16);

        // YMM 3-operand VEX `vpcmpeqb` + `vpmovmskb`.
        let mut ya_bytes = [0x5Au8; 32];
        let mut yb_bytes = ya_bytes;
        ya_bytes[0] = 0x11;
        yb_bytes[0] = 0x22;
        yb_bytes[31] = 0x33;
        let vya = fb.const_vec(TypeId::V256_I8, &ya_bytes);
        let vyb = fb.const_vec(TypeId::V256_I8, &yb_bytes);
        let r_ymm = fb.call(avx2_cmp, &[vya, vyb], TypeId::I32, None, None).unwrap();
        let exp_ymm = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFFEu32));
        let ok4 = fb.icmp(ICmpPred::Eq, r_ymm, exp_ymm);

        emit_check_chain(&mut fb, &[ok1, ok2, ok3, ok4]);
        fb.finish();
    }

    let module = mb.finish();
    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("wave3_asm_fma3_and_avx2", &obj);
    assert_eq!(
        exit, 0,
        "inline asm FMA3 / AVX2 live Win64 test failed (check={exit})"
    );
}

#[test]
fn wave3_inline_asm_unary_div_mul_inc_dec_bswap_live_win64() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    let target = win64_target(TestTier::V1Baseline);
    let mut mb = ModuleBuilder::new(target);

    // 1. Exact `compiler_builtins::int::specialized_div_rem::u128_div_rem` pattern:
    //    `div ${0}` with `in(reg) d`, `inout("rax") lo => q`, `inout("rdx") hi => r`.
    let udiv128_by_64 = declare_local(
        &mut mb,
        "asm_udiv128_by_64",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(udiv128_by_64);
        open_entry(&mut fb);
        let lo = fb.param(0);
        let hi = fb.param(1);
        let d = fb.param(2);
        let rem_out = fb.param(3);
        let tok = fb
            .inline_asm(
                AsmData {
                    template: "div ${0}".into(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: d,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rax".into(),
                            in_value: lo,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rdx".into(),
                            in_value: hi,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let q = fb.extract_result(tok, 0);
        let r = fb.extract_result(tok, 1);
        fb.store(rem_out, r, 8);
        fb.ret(&[q]);
        fb.finish();
    }

    // 2. AT&T syntax `divq ${0}` + memory operand `div qword ptr [${0}]`.
    let udiv_att_and_mem = declare_local(
        &mut mb,
        "asm_udiv_att_and_mem",
        vec![TypeId::I64, TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(udiv_att_and_mem);
        open_entry(&mut fb);
        let lo = fb.param(0);
        let hi = fb.param(1);
        let d_ptr = fb.param(2);
        let tok = fb
            .inline_asm(
                AsmData {
                    template: "divq (${0})".into(),
                    options: AsmOptions {
                        att_syntax: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: d_ptr,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rax".into(),
                            in_value: lo,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rdx".into(),
                            in_value: hi,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let q = fb.extract_result(tok, 0);
        let r = fb.extract_result(tok, 1);
        let sum = fb.add(q, r);
        fb.ret(&[sum]);
        fb.finish();
    }

    // 3. `idiv ${0}` (signed 128 / 64), `mul ${0}`, `imul ${0}`, `inc`/`dec` mem, `bswap`.
    let unary_ops_fn = declare_local(
        &mut mb,
        "asm_unary_mul_idiv_mem_bswap",
        vec![TypeId::I64, TypeId::I64, TypeId::PTR],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(unary_ops_fn);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let mem_ptr = fb.param(2);

        // Unsigned 64x64 -> 128 via `mul ${0}`.
        let mul_tok = fb
            .inline_asm(
                AsmData {
                    template: "mul ${0}".into(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: b,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rax".into(),
                            in_value: a,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "rdx".into(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let m_lo = fb.extract_result(mul_tok, 0);
        let m_hi = fb.extract_result(mul_tok, 1);

        // Signed 64x64 -> 128 via `imul ${0}`, then divide back by `b` via `idiv ${0}`.
        let imul_idiv_tok = fb
            .inline_asm(
                AsmData {
                    template: "imul ${0}; idiv ${0}".into(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: b,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rax".into(),
                            in_value: a,
                            out_ty: TypeId::I64,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "rdx".into(),
                            ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let idiv_q = fb.extract_result(imul_idiv_tok, 0);

        // Memory `inc qword ptr [{0}]`, `inc qword ptr [{0}]`, `dec qword ptr [{0}]` (+1 net) + `bswap {1}`.
        let swapped = fb
            .inline_asm(
                AsmData {
                    template:
                        "inc qword ptr [{0}]; inc qword ptr [{0}]; dec qword ptr [{0}]; bswap {1}"
                            .into(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: mem_ptr,
                        },
                        AsmOperandKind::InOut {
                            constraint: "reg".into(),
                            in_value: idiv_q,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::I64,
            )
            .unwrap();

        let x1 = fb.binop(Opcode::Xor, InstFlags::NONE, m_lo, m_hi);
        let x2 = fb.binop(Opcode::Xor, InstFlags::NONE, x1, swapped);
        fb.ret(&[x2]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);

        let rem_slot = fb.create_slot(8, 8);
        let rem_ptr = fb.addr_of_slot(rem_slot);
        let div_slot = fb.create_slot(8, 8);
        let div_ptr = fb.addr_of_slot(div_slot);
        let mem_slot = fb.create_slot(8, 8);
        let mem_ptr = fb.addr_of_slot(mem_slot);

        // (hi=5, lo=0x1234_5678_9ABC_DEF0) / 17
        let n128: u128 = (5u128 << 64) | 0x1234_5678_9ABC_DEF0u128;
        let d64: u64 = 17;
        let exp_q = (n128 / u128::from(d64)) as u64;
        let exp_r = (n128 % u128::from(d64)) as u64;

        let vlo = fb.const_int(TypeId::I64, u128::from(n128 as u64));
        let vhi = fb.const_int(TypeId::I64, u128::from((n128 >> 64) as u64));
        let vd = fb.const_int(TypeId::I64, u128::from(d64));
        fb.store(div_ptr, vd, 8);

        let q1 = fb
            .call(udiv128_by_64, &[vlo, vhi, vd, rem_ptr], TypeId::I64, None, None)
            .unwrap();
        let r1 = fb.load(rem_ptr, TypeId::I64, 8);
        let eq1 = fb.const_int(TypeId::I64, u128::from(exp_q));
        let er1 = fb.const_int(TypeId::I64, u128::from(exp_r));
        let ok1 = fb.icmp(ICmpPred::Eq, q1, eq1);
        let ok2 = fb.icmp(ICmpPred::Eq, r1, er1);

        let qr_sum = fb
            .call(udiv_att_and_mem, &[vlo, vhi, div_ptr], TypeId::I64, None, None)
            .unwrap();
        let exp_sum = fb.const_int(TypeId::I64, u128::from(exp_q.wrapping_add(exp_r)));
        let ok3 = fb.icmp(ICmpPred::Eq, qr_sum, exp_sum);

        let init_mem = fb.const_int(TypeId::I64, 99);
        fb.store(mem_ptr, init_mem, 8);
        let a_val: i64 = -0x0123_4567_89AB_CDEF;
        let b_val: i64 = -0x1122_3344_5566_7789;
        let prod = u128::from(a_val as u64) * u128::from(b_val as u64);
        let exp_unary = (prod as u64) ^ ((prod >> 64) as u64) ^ (a_val as u64).swap_bytes();
        let va = fb.const_int(TypeId::I64, u128::from(a_val as u64));
        let vb = fb.const_int(TypeId::I64, u128::from(b_val as u64));
        let ures = fb
            .call(unary_ops_fn, &[va, vb, mem_ptr], TypeId::I64, None, None)
            .unwrap();
        let exp_u = fb.const_int(TypeId::I64, u128::from(exp_unary));
        let ok4 = fb.icmp(ICmpPred::Eq, ures, exp_u);

        let mem_after = fb.load(mem_ptr, TypeId::I64, 8);
        let exp_mem = fb.const_int(TypeId::I64, 100);
        let ok5 = fb.icmp(ICmpPred::Eq, mem_after, exp_mem);

        emit_check_chain(&mut fb, &[ok1, ok2, ok3, ok4, ok5]);
        fb.finish();
    }

    let module = mb.finish();
    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("wave3_asm_unary_div_mul", &obj);
    assert_eq!(
        exit, 0,
        "inline asm 1-operand div/idiv/mul/imul/inc/dec/bswap live Win64 test failed (check={exit})"
    );
}

#[test]
fn wave3_fp_i128_conversions_bit_exact_live_win64() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let si_to_f64 = declare_local(&mut mb, "si128_to_f64", vec![TypeId::I128], vec![TypeId::F64]);
        let ui_to_f64 = declare_local(&mut mb, "ui128_to_f64", vec![TypeId::I128], vec![TypeId::F64]);
        let si_to_f32 = declare_local(&mut mb, "si128_to_f32", vec![TypeId::I128], vec![TypeId::F32]);
        let ui_to_f32 = declare_local(&mut mb, "ui128_to_f32", vec![TypeId::I128], vec![TypeId::F32]);
        let f64_to_si = declare_local(&mut mb, "f64_to_si128", vec![TypeId::F64], vec![TypeId::I128]);
        let f64_to_ui = declare_local(&mut mb, "f64_to_ui128", vec![TypeId::F64], vec![TypeId::I128]);
        let f64_to_si_sat =
            declare_local(&mut mb, "f64_to_si128_sat", vec![TypeId::F64], vec![TypeId::I128]);
        let f64_to_ui_sat =
            declare_local(&mut mb, "f64_to_ui128_sat", vec![TypeId::F64], vec![TypeId::I128]);
        let f32_to_si = declare_local(&mut mb, "f32_to_si128", vec![TypeId::F32], vec![TypeId::I128]);
        let f32_to_ui = declare_local(&mut mb, "f32_to_ui128", vec![TypeId::F32], vec![TypeId::I128]);
        let f32_to_si_sat =
            declare_local(&mut mb, "f32_to_si128_sat", vec![TypeId::F32], vec![TypeId::I128]);
        let f32_to_ui_sat =
            declare_local(&mut mb, "f32_to_ui128_sat", vec![TypeId::F32], vec![TypeId::I128]);

        for (fid, op, dst_ty) in [
            (si_to_f64, Opcode::SIToFP, TypeId::F64),
            (ui_to_f64, Opcode::UIToFP, TypeId::F64),
            (si_to_f32, Opcode::SIToFP, TypeId::F32),
            (ui_to_f32, Opcode::UIToFP, TypeId::F32),
            (f64_to_si, Opcode::FPToSI, TypeId::I128),
            (f64_to_ui, Opcode::FPToUI, TypeId::I128),
            (f64_to_si_sat, Opcode::FPToSISat, TypeId::I128),
            (f64_to_ui_sat, Opcode::FPToUISat, TypeId::I128),
            (f32_to_si, Opcode::FPToSI, TypeId::I128),
            (f32_to_ui, Opcode::FPToUI, TypeId::I128),
            (f32_to_si_sat, Opcode::FPToSISat, TypeId::I128),
            (f32_to_ui_sat, Opcode::FPToUISat, TypeId::I128),
        ] {
            let mut fb = mb.build_function(fid);
            open_entry(&mut fb);
            let x = fb.param(0);
            let y = fb.cast(op, x, dst_ty);
            fb.ret(&[y]);
            fb.finish();
        }

        // Edge-case integer values testing exact shift-left, shift < 64, shift == 64, shift > 64,
        // round-to-nearest-even ties (even/odd/sticky in hi & lo), sign carry, and f32 overflow.
        let int_cases_u: &[u128] = &[
            0,
            1,
            2,
            42,
            (1u128 << 23) - 1,
            1u128 << 23,
            (1u128 << 24) - 1,
            1u128 << 24,
            (1u128 << 24) + 1,
            (1u128 << 24) + 2,
            (1u128 << 24) + 3,
            (1u128 << 52) - 1,
            1u128 << 52,
            (1u128 << 53) - 1,
            1u128 << 53,
            (1u128 << 53) + 1,
            (1u128 << 53) + 2,
            (1u128 << 53) + 3,
            i64::MAX as u128,
            u64::MAX as u128,
            1u128 << 64,
            (1u128 << 64) + 1,
            (1u128 << 100) + 123456789,
            // Exact shift == 64 ties for f64 (exp = 116):
            (1u128 << 116) + (1u128 << 63),
            (1u128 << 116) + (1u128 << 64) + (1u128 << 63),
            (1u128 << 116) + (1u128 << 63) + 1,
            (1u128 << 116) + (1u128 << 63) - 1,
            // shift == 65 (k == 1) with sticky bit ONLY in `lo`:
            (1u128 << 117) + (1u128 << 64),
            (1u128 << 117) + (1u128 << 64) + 1,
            // f32 overflow boundary (`2^128 - 2^103` midpoint):
            u128::MAX - (1u128 << 103),
            u128::MAX - (1u128 << 103) + 1,
            (i128::MAX as u128),
            (i128::MIN as u128),
            u128::MAX - 1,
            u128::MAX,
        ];

        let int_cases_s: &[i128] = &[
            0,
            1,
            -1,
            -42,
            i64::MAX as i128,
            i64::MIN as i128,
            -(1i128 << 53) - 1,
            -(1i128 << 53) - 2,
            -(1i128 << 53) - 3,
            1i128 << 64,
            -(1i128 << 64),
            1i128 << 100,
            -(1i128 << 100),
            -((1i128 << 116) + (1i128 << 63)),
            -((1i128 << 116) + (1i128 << 64) + (1i128 << 63)),
            -((1i128 << 117) + (1i128 << 64) + 1),
            i128::MAX,
            i128::MIN + 1,
            i128::MIN,
        ];

        let f64_cases: &[f64] = &[
            0.0,
            -0.0,
            f64::MIN_POSITIVE / 2.0,
            -(f64::MIN_POSITIVE / 2.0),
            0.5,
            -0.5,
            0.999_999_999_999_999_9,
            -0.999_999_999_999_999_9,
            1.0,
            -1.0,
            42.75,
            -42.75,
            2.0f64.powi(52),
            -2.0f64.powi(52),
            2.0f64.powi(53) + 2.0,
            -(2.0f64.powi(53) + 2.0),
            2.0f64.powi(63),
            -2.0f64.powi(63),
            2.0f64.powi(64),
            -2.0f64.powi(64),
            2.0f64.powi(100) + 2.0f64.powi(50),
            -(2.0f64.powi(100) + 2.0f64.powi(50)),
            2.0f64.powi(116),
            -2.0f64.powi(116),
            2.0f64.powi(126) * 1.999_999_999_999_999_8,
            -(2.0f64.powi(126) * 1.999_999_999_999_999_8),
            2.0f64.powi(127),
            -2.0f64.powi(127),
            2.0f64.powi(127) * 1.5,
            -2.0f64.powi(127) * 1.5,
            2.0f64.powi(128),
            -2.0f64.powi(128),
            1e40,
            -1e40,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
        ];

        let f32_cases: &[f32] = &[
            0.0,
            -0.0,
            f32::MIN_POSITIVE / 2.0,
            -(f32::MIN_POSITIVE / 2.0),
            0.5,
            -0.5,
            0.999_999_94,
            -0.999_999_94,
            1.0,
            -1.0,
            42.75,
            -42.75,
            2.0f32.powi(23),
            -2.0f32.powi(23),
            2.0f32.powi(24) + 2.0,
            -(2.0f32.powi(24) + 2.0),
            2.0f32.powi(63),
            -2.0f32.powi(63),
            2.0f32.powi(64),
            -2.0f32.powi(64),
            2.0f32.powi(87),
            -2.0f32.powi(87),
            2.0f32.powi(100),
            -2.0f32.powi(100),
            2.0f32.powi(126) * 1.999_999_9,
            -(2.0f32.powi(126) * 1.999_999_9),
            2.0f32.powi(127),
            -2.0f32.powi(127),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            for &u in int_cases_u {
                let vu = fb.const_int(TypeId::I128, u);
                let g64 = fb.call(ui_to_f64, &[vu], TypeId::F64, None, None).unwrap();
                let g64_b = fb.cast(Opcode::Bitcast, g64, TypeId::I64);
                let e64 = fb.const_int(TypeId::I64, u128::from((u as f64).to_bits()));
                checks.push(fb.icmp(ICmpPred::Eq, g64_b, e64));

                let g32 = fb.call(ui_to_f32, &[vu], TypeId::F32, None, None).unwrap();
                let g32_b = fb.cast(Opcode::Bitcast, g32, TypeId::I32);
                let e32 = fb.const_int(TypeId::I32, u128::from((u as f32).to_bits()));
                checks.push(fb.icmp(ICmpPred::Eq, g32_b, e32));
            }

            for &s in int_cases_s {
                let vs = fb.const_int(TypeId::I128, s as u128);
                let g64 = fb.call(si_to_f64, &[vs], TypeId::F64, None, None).unwrap();
                let g64_b = fb.cast(Opcode::Bitcast, g64, TypeId::I64);
                let e64 = fb.const_int(TypeId::I64, u128::from((s as f64).to_bits()));
                checks.push(fb.icmp(ICmpPred::Eq, g64_b, e64));

                let g32 = fb.call(si_to_f32, &[vs], TypeId::F32, None, None).unwrap();
                let g32_b = fb.cast(Opcode::Bitcast, g32, TypeId::I32);
                let e32 = fb.const_int(TypeId::I32, u128::from((s as f32).to_bits()));
                checks.push(fb.icmp(ICmpPred::Eq, g32_b, e32));
            }

            for &x in f64_cases {
                let vx = fb.const_f64(x);
                let exp_s = fb.const_int(TypeId::I128, (x as i128) as u128);
                let exp_u = fb.const_int(TypeId::I128, x as u128);
                let gs = fb.call(f64_to_si, &[vx], TypeId::I128, None, None).unwrap();
                let gu = fb.call(f64_to_ui, &[vx], TypeId::I128, None, None).unwrap();
                let gss = fb.call(f64_to_si_sat, &[vx], TypeId::I128, None, None).unwrap();
                let gus = fb.call(f64_to_ui_sat, &[vx], TypeId::I128, None, None).unwrap();
                checks.push(fb.icmp(ICmpPred::Eq, gs, exp_s));
                checks.push(fb.icmp(ICmpPred::Eq, gu, exp_u));
                checks.push(fb.icmp(ICmpPred::Eq, gss, exp_s));
                checks.push(fb.icmp(ICmpPred::Eq, gus, exp_u));
            }

            for &x in f32_cases {
                let vx = fb.const_f32(x);
                let exp_s = fb.const_int(TypeId::I128, (x as i128) as u128);
                let exp_u = fb.const_int(TypeId::I128, x as u128);
                let gs = fb.call(f32_to_si, &[vx], TypeId::I128, None, None).unwrap();
                let gu = fb.call(f32_to_ui, &[vx], TypeId::I128, None, None).unwrap();
                let gss = fb.call(f32_to_si_sat, &[vx], TypeId::I128, None, None).unwrap();
                let gus = fb.call(f32_to_ui_sat, &[vx], TypeId::I128, None, None).unwrap();
                checks.push(fb.icmp(ICmpPred::Eq, gs, exp_s));
                checks.push(fb.icmp(ICmpPred::Eq, gu, exp_u));
                checks.push(fb.icmp(ICmpPred::Eq, gss, exp_s));
                checks.push(fb.icmp(ICmpPred::Eq, gus, exp_u));
            }

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("wave3_fp_i128_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "f32/f64 <-> i128/u128 bit-exact conversion failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn wave3_avx1_only_v256_load_call_ret_bitwise_fp_live_win64() {
    let avx1_only = X86_64Features {
        avx: true,
        xsave_xgetbv: true,
        ..X86_64Features::x86_64_v2()
    };
    assert!(avx1_only.supports_avx());
    assert!(!avx1_only.supports_avx2());

    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    target.features = CpuFeatures::X86_64(avx1_only);
    let mut mb = ModuleBuilder::new(target);

    // 1. Models `httparse` (`_mm256_lddqu_si256`): load `v32i8` from pointer and return directly.
    let f_lddqu = declare_local(&mut mb, "avx1_lddqu_si256", vec![TypeId::PTR], vec![TypeId::V256_I8]);
    {
        let mut fb = mb.build_function(f_lddqu);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let v = fb.load(ptr, TypeId::V256_I8, 1);
        fb.ret(&[v]);
        fb.finish();
    }

    // 2. AVX1 bitwise + ConstZero + Select + Call + Return on `v32i8` (zero AVX2 ops!).
    let f_bitwise = declare_local(
        &mut mb,
        "avx1_v256_bitwise_select",
        vec![TypeId::V256_I8, TypeId::V256_I8, TypeId::I1],
        vec![TypeId::V256_I8],
    );
    {
        let mut fb = mb.build_function(f_bitwise);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let sel_flag = fb.param(2);
        let x = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
        let o = fb.binop(Opcode::Or, InstFlags::NONE, x, a);
        let n = fb.unop(Opcode::Not, InstFlags::NONE, o);
        let z = fb.const_zero(TypeId::V256_I8);
        let r = fb.select(sel_flag, n, z);
        fb.ret(&[r]);
        fb.finish();
    }

    // 3. AVX1 V256 FP ops (`FAdd`, `FSqrt`, `FNeg`, `FAbs`) without AVX2.
    let f_fp256 = declare_local(
        &mut mb,
        "avx1_v256_fp",
        vec![TypeId::V256_F32, TypeId::V256_F32],
        vec![TypeId::V256_F32],
    );
    {
        let mut fb = mb.build_function(f_fp256);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let s = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
        let sq = fb.unop(Opcode::FSqrt, InstFlags::NONE, s);
        let ng = fb.unop(Opcode::FNeg, InstFlags::NONE, sq);
        let ab = fb.unop(Opcode::FAbs, InstFlags::NONE, ng);
        fb.ret(&[ab]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);

        let sa = fb.create_slot(32, 32);
        let sb = fb.create_slot(32, 32);
        let sout = fb.create_slot(32, 32);
        let pa = fb.addr_of_slot(sa);
        let pb = fb.addr_of_slot(sb);
        let pout = fb.addr_of_slot(sout);

        let mut bytes_a = [0u8; 32];
        let mut bytes_b = [0u8; 32];
        let mut bytes_exp = [0u8; 32];
        for i in 0..32usize {
            bytes_a[i] = (i as u8).wrapping_mul(7).wrapping_add(3);
            bytes_b[i] = (i as u8).wrapping_mul(11).wrapping_add(5);
            bytes_exp[i] = !((bytes_a[i] ^ bytes_b[i]) | bytes_a[i]);
        }
        let va = fb.const_vec(TypeId::V256_I8, &bytes_a);
        let vb = fb.const_vec(TypeId::V256_I8, &bytes_b);
        fb.store(pa, va, 32);
        fb.store(pb, vb, 32);

        let la = fb.call(f_lddqu, &[pa], TypeId::V256_I8, None, None).unwrap();
        let lb = fb.call(f_lddqu, &[pb], TypeId::V256_I8, None, None).unwrap();
        let c_true = fb.const_int(TypeId::I1, 1);
        let c_false = fb.const_int(TypeId::I1, 0);
        let res_t = fb
            .call(f_bitwise, &[la, lb, c_true], TypeId::V256_I8, None, None)
            .unwrap();
        let res_f = fb
            .call(f_bitwise, &[la, lb, c_false], TypeId::V256_I8, None, None)
            .unwrap();

        fb.store(pout, res_t, 32);
        let mut checks = Vec::new();
        for (i, &exp_byte) in bytes_exp.iter().enumerate() {
            let off = fb.const_int(TypeId::I64, i as u128);
            let elem_ptr = fb.ptr_offset(pout, off);
            let got = fb.load(elem_ptr, TypeId::I8, 1);
            let exp = fb.const_int(TypeId::I8, u128::from(exp_byte));
            checks.push(fb.icmp(ICmpPred::Eq, got, exp));
        }

        fb.store(pout, res_f, 32);
        let z0 = fb.load(pout, TypeId::I64, 8);
        let c0 = fb.const_int(TypeId::I64, 0);
        checks.push(fb.icmp(ICmpPred::Eq, z0, c0));

        // V256 f32: abs(-sqrt(a + b)) on `[4, 9, 16, 25, 36, 49, 64, 81]` -> `[2, 3, 4, 5, 6, 7, 8, 9]`.
        let mut fp_a = [0u8; 32];
        let mut fp_b = [0u8; 32];
        for i in 0..8usize {
            let root = (i + 2) as f32;
            let sq = root * root;
            fp_a[i * 4..i * 4 + 4].copy_from_slice(&(sq - 1.0).to_le_bytes());
            fp_b[i * 4..i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let vfa = fb.const_vec(TypeId::V256_F32, &fp_a);
        let vfb = fb.const_vec(TypeId::V256_F32, &fp_b);
        let vfr = fb.call(f_fp256, &[vfa, vfb], TypeId::V256_F32, None, None).unwrap();
        fb.store(pout, vfr, 32);
        for i in 0..8usize {
            let off = fb.const_int(TypeId::I64, (i * 4) as u128);
            let elem_ptr = fb.ptr_offset(pout, off);
            let got = fb.load(elem_ptr, TypeId::I32, 4);
            let exp = fb.const_int(TypeId::I32, u128::from(((i + 2) as f32).to_bits()));
            checks.push(fb.icmp(ICmpPred::Eq, got, exp));
        }

        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    for func in &module.functions {
        assert!(
            !wz_x86_64::vec_legalize::needs_legalization(func, avx1_only),
            "AVX1-only V256 function `{}` must not trigger vec_legalize",
            func.name
        );
    }

    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("wave3_avx1_only_v256", &obj);
    assert_eq!(
        exit, 0,
        "AVX1-only V256 live Win64 test failed (check={exit})"
    );
}

#[test]
fn win64_overaligned_slot_vec_fcmp_and_pshufb_vpshufb_live_exec() {
    let target = win64_target(TestTier::V3Avx2);
    let mut mb = ModuleBuilder::new(target);

    // 1. Over-aligned 64-byte stack slot returns `(ptr & 63)` (must be 0) and preserves stored value.
    let f_align = declare_local(&mut mb, "check_align64", vec![TypeId::I64], vec![TypeId::I64]);
    {
        let mut fb = mb.build_function(f_align);
        open_entry(&mut fb);
        let x = fb.param(0);
        let pad = fb.create_slot(8, 8);
        let aligned = fb.create_slot(64, 64);
        let p_pad = fb.addr_of_slot(pad);
        let p_al = fb.addr_of_slot(aligned);
        fb.store(p_pad, x, 8);
        fb.store(p_al, x, 64);
        let addr_int = fb.cast(Opcode::PtrToInt, p_al, TypeId::I64);
        let mask63 = fb.const_int(TypeId::I64, 63);
        let rem = fb.binop(Opcode::And, InstFlags::NONE, addr_int, mask63);
        let loaded = fb.load(p_al, TypeId::I64, 64);
        let out = fb.add(loaded, rem);
        fb.ret(&[out]);
        fb.finish();
    }

    // 2. Vector FP compare (`V128_F32` `FCmp` Olt and Une with NaN).
    let f_fcmp = declare_local(
        &mut mb,
        "check_vec_fcmp",
        vec![TypeId::V128_F32, TypeId::V128_F32],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(f_fcmp);
        open_entry(&mut fb);
        let a = fb.param(0);
        let b = fb.param(1);
        let olt = fb.fcmp(FCmpPred::Olt, a, b);
        let une = fb.fcmp(FCmpPred::Une, a, b);
        let olt_b = fb.cast(Opcode::Bitcast, olt, TypeId::V128_I8);
        let une_b = fb.cast(Opcode::Bitcast, une, TypeId::V128_I8);
        let m1 = fb.vec_movemask(olt_b, TypeId::I32);
        let m2 = fb.vec_movemask(une_b, TypeId::I32);
        let sh16 = fb.const_int(TypeId::I32, 16);
        let hi = fb.binop(Opcode::Shl, InstFlags::NONE, m2, sh16);
        let combined = fb.binop(Opcode::Or, InstFlags::NONE, m1, hi);
        fb.ret(&[combined]);
        fb.finish();
    }

    // 3. `pshufb` (128-bit) and `vpshufb` (256-bit in-lane) inline asm.
    let f_pshufb = declare_local(
        &mut mb,
        "check_pshufb",
        vec![TypeId::V128_I8, TypeId::V128_I8],
        vec![TypeId::V128_I8],
    );
    {
        let mut fb = mb.build_function(f_pshufb);
        open_entry(&mut fb);
        let tbl = fb.param(0);
        let idx = fb.param(1);
        let res = fb
            .inline_asm(
                wz_ir::AsmData {
                    template: "pshufb {0}, {1}".to_owned(),
                    operands: vec![
                        wz_ir::AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: tbl,
                            out_ty: TypeId::V128_I8,
                        },
                        wz_ir::AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: idx,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: wz_ir::AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..wz_ir::AsmOptions::default()
                    },
                },
                TypeId::V128_I8,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let f_vpshufb = declare_local(
        &mut mb,
        "check_vpshufb",
        vec![TypeId::V256_I8, TypeId::V256_I8],
        vec![TypeId::V256_I8],
    );
    {
        let mut fb = mb.build_function(f_vpshufb);
        open_entry(&mut fb);
        let tbl = fb.param(0);
        let idx = fb.param(1);
        let res = fb
            .inline_asm(
                wz_ir::AsmData {
                    template: "vpshufb {0}, {1}, {2}".to_owned(),
                    operands: vec![
                        wz_ir::AsmOperandKind::LateOut {
                            constraint: "ymm_reg".to_owned(),
                            ty: TypeId::V256_I8,
                        },
                        wz_ir::AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: tbl,
                        },
                        wz_ir::AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: idx,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: wz_ir::AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..wz_ir::AsmOptions::default()
                    },
                },
                TypeId::V256_I8,
            )
            .unwrap();
        fb.ret(&[res]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let mut checks = Vec::new();

        // Check 1: align64
        let c123 = fb.const_int(TypeId::I64, 123456);
        let r_al = fb.call(f_align, &[c123], TypeId::I64, None, None).unwrap();
        checks.push(fb.icmp(ICmpPred::Eq, r_al, c123));

        // Check 2: vec fcmp on [1.0, 2.0, NaN, 4.0] vs [2.0, 2.0, 1.0, 3.0]
        // Olt: [T, F, F, F] -> mask = 0x000F; Une: [T, F, T, T] -> mask = 0xFF0F
        let mut fa = [0u8; 16];
        let mut fb_bytes = [0u8; 16];
        let a_vals = [1.0f32, 2.0f32, f32::NAN, 4.0f32];
        let b_vals = [2.0f32, 2.0f32, 1.0f32, 3.0f32];
        for i in 0..4 {
            fa[i * 4..i * 4 + 4].copy_from_slice(&a_vals[i].to_le_bytes());
            fb_bytes[i * 4..i * 4 + 4].copy_from_slice(&b_vals[i].to_le_bytes());
        }
        let va = fb.const_vec(TypeId::V128_F32, &fa);
        let vb = fb.const_vec(TypeId::V128_F32, &fb_bytes);
        let r_fcmp = fb.call(f_fcmp, &[va, vb], TypeId::I32, None, None).unwrap();
        let exp_fcmp = fb.const_int(TypeId::I32, (0xFF0Fu128 << 16) | 0x000Fu128);
        checks.push(fb.icmp(ICmpPred::Eq, r_fcmp, exp_fcmp));

        // Check 3: pshufb (bit 7 zeroes; bits 4..6 ignored)
        let tbl16: [u8; 16] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25];
        let idx16: [u8; 16] = [15, 0x80, 0x10, 3, 0, 1, 2, 0xFF, 8, 9, 10, 11, 12, 13, 14, 7];
        let vt16 = fb.const_vec(TypeId::V128_I8, &tbl16);
        let vi16 = fb.const_vec(TypeId::V128_I8, &idx16);
        let r16 = fb.call(f_pshufb, &[vt16, vi16], TypeId::V128_I8, None, None).unwrap();
        let s16 = fb.create_slot(16, 16);
        let p16 = fb.addr_of_slot(s16);
        fb.store(p16, r16, 16);
        for (i, &ix) in idx16.iter().enumerate() {
            let exp_b = if (ix & 0x80) != 0 { 0 } else { tbl16[(ix & 0x0F) as usize] };
            let off = fb.const_int(TypeId::I64, i as u128);
            let ep = fb.ptr_offset(p16, off);
            let got = fb.load(ep, TypeId::I8, 1);
            let exp = fb.const_int(TypeId::I8, u128::from(exp_b));
            checks.push(fb.icmp(ICmpPred::Eq, got, exp));
        }

        // Check 4: vpshufb (in-lane 128-bit halves)
        let mut tbl32 = [0u8; 32];
        let mut idx32 = [0u8; 32];
        for i in 0..32 {
            tbl32[i] = (i as u8).wrapping_add(100);
            idx32[i] = if i % 5 == 0 { 0x80 } else { ((15 - (i % 16)) as u8) | 0x20 };
        }
        let vt32 = fb.const_vec(TypeId::V256_I8, &tbl32);
        let vi32 = fb.const_vec(TypeId::V256_I8, &idx32);
        let r32 = fb.call(f_vpshufb, &[vt32, vi32], TypeId::V256_I8, None, None).unwrap();
        let s32 = fb.create_slot(32, 32);
        let p32 = fb.addr_of_slot(s32);
        fb.store(p32, r32, 32);
        for (i, &ix) in idx32.iter().enumerate() {
            let base = if i < 16 { 0 } else { 16 };
            let exp_b = if (ix & 0x80) != 0 {
                0
            } else {
                tbl32[base + (ix & 0x0F) as usize]
            };
            let off = fb.const_int(TypeId::I64, i as u128);
            let ep = fb.ptr_offset(p32, off);
            let got = fb.load(ep, TypeId::I8, 1);
            let exp = fb.const_int(TypeId::I8, u128::from(exp_b));
            checks.push(fb.icmp(ICmpPred::Eq, got, exp));
        }

        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("step7_align64_vfcmp_pshufb", &obj);
    assert_eq!(
        exit, 0,
        "Step 7 align64 / vec FCmp / pshufb / vpshufb live test failed (check={exit})"
    );
}

#[test]
fn win64_wide_vec_reduce_all_lanes_ops_and_select_pair_parity() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let i8_16: [u8; 16] = [
            0x80, 0x7F, 0x00, 0x01, 0xFF, 0xFE, 0x42, 0x81, 0x10, 0x20, 0xA5, 0x5A, 0x33, 0xCC,
            0x07, 0xF0,
        ];
        let mut i8_32 = [0u8; 32];
        for i in 0..32 {
            i8_32[i] = i8_16[i % 16].wrapping_add((i as u8).wrapping_mul(13));
        }

        let int_ops = [
            Opcode::VecReduceAdd,
            Opcode::VecReduceAnd,
            Opcode::VecReduceOr,
            Opcode::VecReduceXor,
            Opcode::VecReduceMin,
            Opcode::VecReduceMax,
            Opcode::VecReduceUMin,
            Opcode::VecReduceUMax,
        ];
        let int_vecs: &[(TypeId, TypeId, &[u8])] = &[
            (TypeId::V128_I8, TypeId::I8, &i8_16),
            (TypeId::V128_I16, TypeId::I16, &i8_16),
            (TypeId::V128_I32, TypeId::I32, &i8_16),
            (TypeId::V128_I64, TypeId::I64, &i8_16),
            (TypeId::V256_I8, TypeId::I8, &i8_32),
            (TypeId::V256_I16, TypeId::I16, &i8_32),
            (TypeId::V256_I32, TypeId::I32, &i8_32),
            (TypeId::V256_I64, TypeId::I64, &i8_32),
        ];

        let mut f32_16 = [0u8; 16];
        for (i, v) in [-3.5f32, 2.25f32, f32::NAN, -0.0f32].iter().enumerate() {
            f32_16[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut f32_32 = [0u8; 32];
        for (i, v) in [
            -3.5f32, 2.25f32, 0.5f32, 11.0f32, -9.25f32, f32::NAN, 4.75f32, 1.0f32,
        ]
        .iter()
        .enumerate()
        {
            f32_32[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut f64_16 = [0u8; 16];
        for (i, v) in [-12.5f64, 7.25f64].iter().enumerate() {
            f64_16[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let mut f64_32 = [0u8; 32];
        for (i, v) in [-12.5f64, 7.25f64, f64::NAN, 19.5f64].iter().enumerate() {
            f64_32[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }

        let mut test_fns: Vec<(FuncId, TypeId)> = Vec::new();
        for (vi, &(vty, sty, bytes)) in int_vecs.iter().enumerate() {
            for (oi, &op) in int_ops.iter().enumerate() {
                let fid = declare_local(
                    &mut mb,
                    &format!("red_i_{vi}_{oi}"),
                    vec![],
                    vec![TypeId::I64],
                );
                let mut fb = mb.build_function(fid);
                open_entry(&mut fb);
                let v = fb.const_vec(vty, bytes);
                let r = fb.vec_reduce(op, v);
                let r64 = if sty == TypeId::I64 {
                    r
                } else {
                    fb.cast(Opcode::ZExt, r, TypeId::I64)
                };
                fb.ret(&[r64]);
                fb.finish();
                test_fns.push((fid, TypeId::I64));
            }
        }

        let fp_vecs: &[(TypeId, TypeId, &[u8])] = &[
            (TypeId::V128_F32, TypeId::I32, &f32_16),
            (TypeId::V256_F32, TypeId::I32, &f32_32),
            (TypeId::V128_F64, TypeId::I64, &f64_16),
            (TypeId::V256_F64, TypeId::I64, &f64_32),
        ];
        let fp_ops = [Opcode::VecReduceAdd, Opcode::VecReduceMin, Opcode::VecReduceMax];
        for (vi, &(vty, bits_ty, bytes)) in fp_vecs.iter().enumerate() {
            for (oi, &op) in fp_ops.iter().enumerate() {
                // Skip VecReduceAdd on vectors containing NaN (already covered by Min/Max NaN);
                // VecReduceAdd uses pair-wise order on AVX2 vs sequential order in Interpreter,
                // so test exact-power-of-two finite floats for VecReduceAdd!
                let mut clean_bytes = bytes.to_vec();
                if op == Opcode::VecReduceAdd {
                    if bits_ty == TypeId::I32 {
                        for chunk in clean_bytes.as_chunks_mut::<4>().0 {
                            let f = f32::from_le_bytes(*chunk);
                            if f.is_nan() {
                                *chunk = 0.25f32.to_le_bytes();
                            }
                        }
                    } else {
                        for chunk in clean_bytes.as_chunks_mut::<8>().0 {
                            let f = f64::from_le_bytes(*chunk);
                            if f.is_nan() {
                                *chunk = 0.25f64.to_le_bytes();
                            }
                        }
                    }
                }
                let fid = declare_local(
                    &mut mb,
                    &format!("red_f_{vi}_{oi}"),
                    vec![],
                    vec![TypeId::I64],
                );
                let mut fb = mb.build_function(fid);
                open_entry(&mut fb);
                let v = fb.const_vec(vty, &clean_bytes);
                let r = fb.vec_reduce(op, v);
                let bits = fb.cast(Opcode::Bitcast, r, bits_ty);
                let bits64 = if bits_ty == TypeId::I64 {
                    bits
                } else {
                    fb.cast(Opcode::ZExt, bits, TypeId::I64)
                };
                fb.ret(&[bits64]);
                fb.finish();
                test_fns.push((fid, TypeId::I64));
            }
        }

        // Also test `Opcode::Select` on `Pair(F64, I32)` and `Pair(I128, I1)` (time-0.3.47 regression).
        let pair_f64_i32 = TypeId::pair(TypeId::F64, TypeId::I32).unwrap();
        let f_mk_pair = declare_local(
            &mut mb,
            "mk_pair_sel",
            vec![TypeId::F64, TypeId::I32],
            vec![TypeId::F64, TypeId::I32],
        );
        {
            let mut fb = mb.build_function(f_mk_pair);
            open_entry(&mut fb);
            let a = fb.param(0);
            let b = fb.param(1);
            fb.ret(&[a, b]);
            fb.finish();
        }
        let f_sel_pair = declare_local(&mut mb, "check_select_pair", vec![TypeId::I1], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(f_sel_pair);
            open_entry(&mut fb);
            let cond = fb.param(0);
            let f1 = fb.const_f64(3.5);
            let f2 = fb.const_f64(-7.25);
            let i1 = fb.const_int(TypeId::I32, 111);
            let i2 = fb.const_int(TypeId::I32, 222);
            let p1 = fb.call(f_mk_pair, &[f1, i1], pair_f64_i32, None, None).unwrap();
            let p2 = fb.call(f_mk_pair, &[f2, i2], pair_f64_i32, None, None).unwrap();
            let sel = fb.select(cond, p1, p2);
            let out_f = fb.extract_result(sel, 0);
            let out_i = fb.extract_result(sel, 1);
            let fb_bits = fb.cast(Opcode::Bitcast, out_f, TypeId::I64);
            let iz = fb.cast(Opcode::ZExt, out_i, TypeId::I64);
            let mixed = fb.binop(Opcode::Xor, InstFlags::NONE, fb_bits, iz);
            fb.ret(&[mixed]);
            fb.finish();
        }

        let probe = mb.module().clone();
        let expected: Vec<u64> = test_fns
            .iter()
            .map(|&(fid, _)| interp_call_i64(&probe, fid, &[]))
            .collect();
        let exp_sel_t = interp_call_i64(&probe, f_sel_pair, &[InterpValue::int(1, 1)]);
        let exp_sel_f = interp_call_i64(&probe, f_sel_pair, &[InterpValue::int(0, 1)]);

        // Also test `Opcode::Switch` on `i128` (both low-only fast path and full 128-bit keys).
        let f_sw128 = declare_local(&mut mb, "switch_i128", vec![TypeId::I128], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(f_sw128);
            open_entry(&mut fb);
            let x = fb.param(0);
            let bb_0 = fb.create_block();
            let bb_big = fb.create_block();
            let bb_def = fb.create_block();
            let big_key = (0x1234_5678_9ABC_DEF0u128 << 64) | 0xFEDC_BA98_7654_3210u128;
            fb.switch(x, bb_def, vec![(5u128, bb_0), (big_key, bb_big)]);
            fb.switch_to_block(bb_0);
            let c10 = fb.const_int(TypeId::I64, 10);
            fb.ret(&[c10]);
            fb.switch_to_block(bb_big);
            let c20 = fb.const_int(TypeId::I64, 20);
            fb.ret(&[c20]);
            fb.switch_to_block(bb_def);
            let c30 = fb.const_int(TypeId::I64, 30);
            fb.ret(&[c30]);
            fb.finish();
        }
        let f_sw128_lo =
            declare_local(&mut mb, "switch_i128_lo", vec![TypeId::I128], vec![TypeId::I64]);
        {
            let mut fb = mb.build_function(f_sw128_lo);
            open_entry(&mut fb);
            let x = fb.param(0);
            let bb_hit = fb.create_block();
            let bb_def = fb.create_block();
            fb.switch(
                x,
                bb_def,
                vec![(0, bb_hit), (1, bb_hit), (2, bb_hit), (6, bb_hit)],
            );
            fb.switch_to_block(bb_hit);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c1]);
            fb.switch_to_block(bb_def);
            let c9 = fb.const_int(TypeId::I64, 9);
            fb.ret(&[c9]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();
            for (&(fid, _), &exp) in test_fns.iter().zip(&expected) {
                let got = fb.call(fid, &[], TypeId::I64, None, None).unwrap();
                let exp_v = fb.const_int(TypeId::I64, exp as u128);
                checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
            }
            let c1 = fb.const_int(TypeId::I1, 1);
            let c0 = fb.const_int(TypeId::I1, 0);
            let st = fb.call(f_sel_pair, &[c1], TypeId::I64, None, None).unwrap();
            let sf = fb.call(f_sel_pair, &[c0], TypeId::I64, None, None).unwrap();
            let et = fb.const_int(TypeId::I64, exp_sel_t as u128);
            let ef = fb.const_int(TypeId::I64, exp_sel_f as u128);
            checks.push(fb.icmp(ICmpPred::Eq, st, et));
            checks.push(fb.icmp(ICmpPred::Eq, sf, ef));

            let big_key = (0x1234_5678_9ABC_DEF0u128 << 64) | 0xFEDC_BA98_7654_3210u128;
            let k5 = fb.const_int(TypeId::I128, 5);
            let kbig = fb.const_int(TypeId::I128, big_key);
            let k_hi_mismatch = fb.const_int(TypeId::I128, (1u128 << 64) | 5u128);
            let r5 = fb.call(f_sw128, &[k5], TypeId::I64, None, None).unwrap();
            let rbig = fb.call(f_sw128, &[kbig], TypeId::I64, None, None).unwrap();
            let rdef = fb.call(f_sw128, &[k_hi_mismatch], TypeId::I64, None, None).unwrap();
            let e10 = fb.const_int(TypeId::I64, 10);
            let e20 = fb.const_int(TypeId::I64, 20);
            let e30 = fb.const_int(TypeId::I64, 30);
            checks.push(fb.icmp(ICmpPred::Eq, r5, e10));
            checks.push(fb.icmp(ICmpPred::Eq, rbig, e20));
            checks.push(fb.icmp(ICmpPred::Eq, rdef, e30));

            let k6 = fb.const_int(TypeId::I128, 6);
            let k6_hi = fb.const_int(TypeId::I128, (1u128 << 64) | 6u128);
            let rlo1 = fb.call(f_sw128_lo, &[k6], TypeId::I64, None, None).unwrap();
            let rlo9 = fb.call(f_sw128_lo, &[k6_hi], TypeId::I64, None, None).unwrap();
            let e1 = fb.const_int(TypeId::I64, 1);
            let e9 = fb.const_int(TypeId::I64, 9);
            checks.push(fb.icmp(ICmpPred::Eq, rlo1, e1));
            checks.push(fb.icmp(ICmpPred::Eq, rlo9, e9));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("vec_reduce_and_select_pair_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "VecReduce / Select(Pair) parity test failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn win64_v512_avx512_arith_cmp_reduce_movemask_splat_compile_verify() {
    let mut avx512f_only = X86_64Features::x86_64_v3();
    avx512f_only.avx512f = true;
    let avx512_full = X86_64Features::x86_64_v4();

    for (tag, feats, full_bw_dq) in [
        ("avx512f_only", avx512f_only, false),
        ("avx512_v4_full", avx512_full, true),
    ] {
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = CpuFeatures::X86_64(feats);
        let mut mb = ModuleBuilder::new(target);

        let fid = mb.declare_function(
            format!("v512_kernel_{tag}"),
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fid);
            open_entry(&mut fb);
            let pa = fb.param(0);
            let pb = fb.param(1);
            let pout = fb.param(2);

            let a32 = fb.load(pa, TypeId::V512_I32, 64);
            let b32 = fb.load(pb, TypeId::V512_I32, 64);
            let x32 = fb.binop(Opcode::Xor, InstFlags::NONE, a32, b32);
            let o32 = fb.binop(Opcode::Or, InstFlags::NONE, x32, b32);
            let n32 = fb.binop(Opcode::And, InstFlags::NONE, o32, a32);
            let s32 = fb.add(n32, b32);
            let d32 = fb.sub(s32, a32);
            let m32 = fb.mul(d32, b32);
            let cmp32 = fb.icmp(ICmpPred::Slt, m32, a32);
            let mm32 = fb.vec_movemask(cmp32, TypeId::I32);
            let red32 = fb.vec_reduce(Opcode::VecReduceAdd, m32);

            let a64 = fb.load(pa, TypeId::V512_I64, 64);
            let b64 = fb.load(pb, TypeId::V512_I64, 64);
            let mul64 = fb.mul(a64, b64);
            let sat_au32 = fb.binop(Opcode::VecAddSatU, InstFlags::NONE, a32, b32);
            let sat_su32 = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, sat_au32, b32);
            let sat_as32 = fb.binop(Opcode::VecAddSatS, InstFlags::NONE, sat_su32, a32);
            let sat_ss32 = fb.binop(Opcode::VecSubSatS, InstFlags::NONE, sat_as32, b32);
            let sat_au64 = fb.binop(Opcode::VecAddSatU, InstFlags::NONE, a64, b64);
            let sat_su64 = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, sat_au64, b64);
            let sat_as64 = fb.binop(Opcode::VecAddSatS, InstFlags::NONE, sat_su64, a64);
            let sat_ss64 = fb.binop(Opcode::VecSubSatS, InstFlags::NONE, sat_as64, b64);
            let sat_mix = fb.binop(Opcode::Xor, InstFlags::NONE, mul64, sat_ss64);
            let sat_r32 = fb.vec_reduce(Opcode::VecReduceXor, sat_ss32);
            let red64 = fb.vec_reduce(Opcode::VecReduceXor, sat_mix);
            let splat64 = fb.vec_splat(red64, TypeId::V512_I64);
            let xor64 = fb.binop(Opcode::Xor, InstFlags::NONE, mul64, splat64);
            fb.store(pout, xor64, 64);

            let af32 = fb.load(pa, TypeId::V512_F32, 64);
            let bf32 = fb.load(pb, TypeId::V512_F32, 64);
            let cf32 = fb.binop(Opcode::FAdd, InstFlags::NONE, af32, bf32);
            let fma32 = fb.fma(af32, bf32, cf32);
            let sq32 = fb.unop(Opcode::FSqrt, InstFlags::NONE, fma32);
            let fcmp32 = fb.fcmp(FCmpPred::Olt, sq32, cf32);
            let fmm32 = fb.vec_movemask(fcmp32, TypeId::I32);

            let mut acc = fb.cast(Opcode::ZExt, mm32, TypeId::I64);
            let r32_64 = fb.cast(Opcode::SExt, red32, TypeId::I64);
            acc = fb.add(acc, r32_64);
            let sat_r32_64 = fb.cast(Opcode::ZExt, sat_r32, TypeId::I64);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, sat_r32_64);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, red64);
            let fmm64 = fb.cast(Opcode::ZExt, fmm32, TypeId::I64);
            acc = fb.add(acc, fmm64);

            if full_bw_dq {
                let a8 = fb.load(pa, TypeId::V512_I8, 64);
                let b8 = fb.load(pb, TypeId::V512_I8, 64);
                let s8 = fb.add(a8, b8);
                let m8 = fb.mul(s8, b8);
                let mm8 = fb.vec_movemask(m8, TypeId::I64);
                let red8 = fb.vec_reduce(Opcode::VecReduceUMax, m8);
                let red8_64 = fb.cast(Opcode::ZExt, red8, TypeId::I64);
                acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, mm8);
                acc = fb.add(acc, red8_64);
            } else {
                // Even on pure AVX-512F without BW, V512 bitwise ops on I8/I16 must work!
                let a8 = fb.load(pa, TypeId::V512_I8, 64);
                let b8 = fb.load(pb, TypeId::V512_I8, 64);
                let x8 = fb.binop(Opcode::Xor, InstFlags::NONE, a8, b8);
                let mm8 = fb.vec_movemask(x8, TypeId::I64);
                acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, mm8);
            }

            fb.ret(&[acc]);
            fb.finish();
        }

        let module = mb.finish();
        let (compiled, coff) = compile_to_coff_obj(&module);
        assert!(
            !compiled.functions[0].bytes.is_empty() && !coff.is_empty(),
            "V512 {tag} must compile and emit valid COFF object"
        );
    }
}

#[test]
fn win64_vec_sat_i32_i64_sse2_sse41_avx2_parity() {
    #[derive(Copy, Clone, Debug)]
    enum SatTier {
        Sse2,
        Sse41,
        Avx2,
    }
    let mut tiers = vec![SatTier::Sse2];
    if std::arch::is_x86_feature_detected!("sse4.1") {
        tiers.push(SatTier::Sse41);
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        tiers.push(SatTier::Avx2);
    }

    for tier in tiers {
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = CpuFeatures::X86_64(match tier {
            SatTier::Sse2 => X86_64Features::baseline(),
            SatTier::Sse41 => {
                let mut f = X86_64Features::baseline();
                f.sse41 = true;
                f
            }
            SatTier::Avx2 => X86_64Features::x86_64_v3(),
        });
        let mut mb = ModuleBuilder::new(target);

        let edges32: [u32; 6] = [0, 1, 100, i32::MAX as u32, i32::MIN as u32, u32::MAX];
        let mut i32_pairs = Vec::with_capacity(edges32.len() * edges32.len());
        for a in edges32 {
            for b in edges32 {
                i32_pairs.push((a, b));
            }
        }
        let edges64: [u64; 6] = [
            0,
            1,
            0x0000_0001_0000_0000,
            i64::MAX as u64,
            i64::MIN as u64,
            u64::MAX,
        ];
        let mut i64_pairs = Vec::with_capacity(edges64.len() * edges64.len());
        for a in edges64 {
            for b in edges64 {
                i64_pairs.push((a, b));
            }
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            let widths: &[bool] = if matches!(tier, SatTier::Avx2) {
                &[false, true]
            } else {
                &[false]
            };

            for &wide in widths {
                let (ty32, n32) = if wide {
                    (TypeId::V256_I32, 8usize)
                } else {
                    (TypeId::V128_I32, 4usize)
                };
                for chunk in i32_pairs.chunks(n32) {
                    let mut ab = [0u8; 64];
                    let mut bb = [0u8; 64];
                    for (i, &(a, b)) in chunk.iter().enumerate() {
                        ab[i * 4..i * 4 + 4].copy_from_slice(&a.to_le_bytes());
                        bb[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
                    }
                    let bytes = n32 * 4;
                    let va = fb.const_vec(ty32, &ab[..bytes]);
                    let vb = fb.const_vec(ty32, &bb[..bytes]);
                    for op in [
                        Opcode::VecAddSatU,
                        Opcode::VecSubSatU,
                        Opcode::VecAddSatS,
                        Opcode::VecSubSatS,
                    ] {
                        let res = fb.binop(op, InstFlags::NONE, va, vb);
                        for (i, &(a, b)) in chunk.iter().enumerate() {
                            let expected = match op {
                                Opcode::VecAddSatU => a.saturating_add(b),
                                Opcode::VecSubSatU => a.saturating_sub(b),
                                Opcode::VecAddSatS => (a as i32).saturating_add(b as i32) as u32,
                                Opcode::VecSubSatS => (a as i32).saturating_sub(b as i32) as u32,
                                _ => unreachable!(),
                            };
                            let lane = fb.vec_extract_lane(res, i as u8);
                            let exp_v = fb.const_int(TypeId::I32, u128::from(expected));
                            checks.push(fb.icmp(ICmpPred::Eq, lane, exp_v));
                        }
                    }
                }

                let (ty64, n64) = if wide {
                    (TypeId::V256_I64, 4usize)
                } else {
                    (TypeId::V128_I64, 2usize)
                };
                for chunk in i64_pairs.chunks(n64) {
                    let mut ab = [0u8; 64];
                    let mut bb = [0u8; 64];
                    for (i, &(a, b)) in chunk.iter().enumerate() {
                        ab[i * 8..i * 8 + 8].copy_from_slice(&a.to_le_bytes());
                        bb[i * 8..i * 8 + 8].copy_from_slice(&b.to_le_bytes());
                    }
                    let bytes = n64 * 8;
                    let va = fb.const_vec(ty64, &ab[..bytes]);
                    let vb = fb.const_vec(ty64, &bb[..bytes]);
                    for op in [
                        Opcode::VecAddSatU,
                        Opcode::VecSubSatU,
                        Opcode::VecAddSatS,
                        Opcode::VecSubSatS,
                    ] {
                        let res = fb.binop(op, InstFlags::NONE, va, vb);
                        for (i, &(a, b)) in chunk.iter().enumerate() {
                            let expected = match op {
                                Opcode::VecAddSatU => a.saturating_add(b),
                                Opcode::VecSubSatU => a.saturating_sub(b),
                                Opcode::VecAddSatS => (a as i64).saturating_add(b as i64) as u64,
                                Opcode::VecSubSatS => (a as i64).saturating_sub(b as i64) as u64,
                                _ => unreachable!(),
                            };
                            let lane = fb.vec_extract_lane(res, i as u8);
                            let exp_v = fb.const_int(TypeId::I64, u128::from(expected));
                            checks.push(fb.icmp(ICmpPred::Eq, lane, exp_v));
                        }
                    }
                }
            }

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        assert_eq!(interp_call_i32(&module, main_id, &[]), 0);
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("vec_sat_i32_i64_{tier:?}"), &obj);
        assert_eq!(
            exit, 0,
            "VecSat I32/I64 parity test failed (tier={tier:?}, check={exit})"
        );
    }
}

#[test]
fn sse2_shuffles_minmax_sad_popcnt_not_and_v3_probe_execute_with_parity() {
    let run_ssse3 = std::arch::is_x86_feature_detected!("ssse3");
    let run_avx2 = std::arch::is_x86_feature_detected!("avx2");

    let mut tiers: Vec<(&str, X86_64Features, bool)> =
        vec![("sse2", X86_64Features::baseline(), false)];
    if run_ssse3 {
        let mut f = X86_64Features::baseline();
        f.sse3 = true;
        f.ssse3 = true;
        tiers.push(("ssse3", f, false));
    }
    if run_avx2 {
        tiers.push(("v3", X86_64Features::x86_64_v3(), true));
    }

    for (tag, feats, wide_ok) in tiers {
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = CpuFeatures::X86_64(feats);
        let mut mb = ModuleBuilder::new(target);

        // Internal `__wz_x86_64_v3_probe` intercepted by `wz-x86_64::compile_module`.
        let mut probe_meta = FunctionMeta::new(CpuFeatures::X86_64(X86_64Features::baseline()));
        probe_meta.linkage = Linkage::Internal;
        probe_meta.calling_conv = CallingConv::Win64;
        let probe_id = mb.declare_function_with_meta(
            "__wz_x86_64_v3_probe",
            Signature {
                params: vec![],
                returns: vec![TypeId::I32],
                calling_conv: CallingConv::Win64,
                variadic: false,
                param_attrs: vec![],
                ret_attrs: vec![],
            },
            probe_meta,
        );
        {
            let mut fb = mb.build_function(probe_id);
            open_entry(&mut fb);
            let one = fb.const_int(TypeId::I32, 1);
            fb.ret(&[one]);
            fb.finish();
        }

        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
        {
            let mut fb = mb.build_function(main_id);
            open_entry(&mut fb);
            let mut checks = Vec::new();

            let bytes_a: [u8; 16] = [
                0x00, 0x01, 0x12, 0x33, 0x55, 0x7E, 0x7F, 0x80, 0x81, 0xAA, 0xBC, 0xCD, 0xDE, 0xEE,
                0xFE, 0xFF,
            ];
            let bytes_b: [u8; 16] = [
                0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D,
                0x1E, 0x0F,
            ];
            let va8 = fb.const_vec(TypeId::V128_I8, &bytes_a);
            let vb8 = fb.const_vec(TypeId::V128_I8, &bytes_b);

            // 1. Cross-vector byte slides `concat(a, b)[k..k+16]`.
            for k in [1u8, 3, 4, 7, 15] {
                let mut mask = [0u8; 16];
                for (i, slot) in mask.iter_mut().enumerate() {
                    *slot = k + i as u8;
                }
                let res = fb.vec_shuffle(va8, vb8, &mask);
                for (i, &m) in mask.iter().enumerate() {
                    let exp = if m < 16 {
                        bytes_a[m as usize]
                    } else {
                        bytes_b[(m - 16) as usize]
                    };
                    let got = fb.vec_extract_lane(res, i as u8);
                    let exp_v = fb.const_int(TypeId::I8, u128::from(exp));
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }
            }

            // 2. Non-zero-lane broadcasts for I8, I16, I32, I64.
            for lane in [0u8, 1, 7, 8, 15] {
                let mask = [lane; 16];
                let res = fb.vec_shuffle(va8, va8, &mask);
                let exp_v = fb.const_int(TypeId::I8, u128::from(bytes_a[lane as usize]));
                for i in [0u8, 5, 11, 15] {
                    let got = fb.vec_extract_lane(res, i);
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }
            }
            let va16 = fb.cast(Opcode::Bitcast, va8, TypeId::V128_I16);
            for lane in [0u8, 3, 4, 7] {
                let mask = [lane; 8];
                let res = fb.vec_shuffle(va16, va16, &mask);
                let off = lane as usize * 2;
                let exp = u16::from_le_bytes([bytes_a[off], bytes_a[off + 1]]);
                let exp_v = fb.const_int(TypeId::I16, u128::from(exp));
                for i in [0u8, 3, 7] {
                    let got = fb.vec_extract_lane(res, i);
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }
            }
            let va32 = fb.cast(Opcode::Bitcast, va8, TypeId::V128_I32);
            for lane in [0u8, 1, 2, 3] {
                let mask = [lane; 4];
                let res = fb.vec_shuffle(va32, va32, &mask);
                let off = lane as usize * 4;
                let exp = u32::from_le_bytes([
                    bytes_a[off],
                    bytes_a[off + 1],
                    bytes_a[off + 2],
                    bytes_a[off + 3],
                ]);
                let exp_v = fb.const_int(TypeId::I32, u128::from(exp));
                for i in [0u8, 2, 3] {
                    let got = fb.vec_extract_lane(res, i);
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }
            }
            let va64 = fb.cast(Opcode::Bitcast, va8, TypeId::V128_I64);
            for lane in [0u8, 1] {
                let mask = [lane; 2];
                let res = fb.vec_shuffle(va64, va64, &mask);
                let off = lane as usize * 8;
                let exp = u64::from_le_bytes(bytes_a[off..off + 8].try_into().unwrap());
                let exp_v = fb.const_int(TypeId::I64, u128::from(exp));
                for i in [0u8, 1] {
                    let got = fb.vec_extract_lane(res, i);
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }
            }

            // 3. `ICmp + VecSelect` -> `pmin`/`pmax` fusion (I8, I16, I32 signed & unsigned).
            for pred in [ICmpPred::Ult, ICmpPred::Ugt, ICmpPred::Slt, ICmpPred::Sgt] {
                let cond8 = fb.icmp(pred, va8, vb8);
                let sel8 = fb.vec_select(cond8, va8, vb8, true);
                for i in 0..16usize {
                    let a = bytes_a[i];
                    let b = bytes_b[i];
                    let take_a = match pred {
                        ICmpPred::Ult => a < b,
                        ICmpPred::Ugt => a > b,
                        ICmpPred::Slt => (a as i8) < (b as i8),
                        ICmpPred::Sgt => (a as i8) > (b as i8),
                        _ => unreachable!(),
                    };
                    let got = fb.vec_extract_lane(sel8, i as u8);
                    let exp_v = fb.const_int(TypeId::I8, u128::from(if take_a { a } else { b }));
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }

                let vb16 = fb.cast(Opcode::Bitcast, vb8, TypeId::V128_I16);
                let cond16 = fb.icmp(pred, va16, vb16);
                let sel16 = fb.vec_select(cond16, va16, vb16, true);
                for i in 0..8usize {
                    let a = u16::from_le_bytes([bytes_a[i * 2], bytes_a[i * 2 + 1]]);
                    let b = u16::from_le_bytes([bytes_b[i * 2], bytes_b[i * 2 + 1]]);
                    let take_a = match pred {
                        ICmpPred::Ult => a < b,
                        ICmpPred::Ugt => a > b,
                        ICmpPred::Slt => (a as i16) < (b as i16),
                        ICmpPred::Sgt => (a as i16) > (b as i16),
                        _ => unreachable!(),
                    };
                    let got = fb.vec_extract_lane(sel16, i as u8);
                    let exp_v = fb.const_int(TypeId::I16, u128::from(if take_a { a } else { b }));
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }

                let vb32 = fb.cast(Opcode::Bitcast, vb8, TypeId::V128_I32);
                let cond32 = fb.icmp(pred, va32, vb32);
                let sel32 = fb.vec_select(cond32, va32, vb32, true);
                for i in 0..4usize {
                    let a = u32::from_le_bytes(bytes_a[i * 4..i * 4 + 4].try_into().unwrap());
                    let b = u32::from_le_bytes(bytes_b[i * 4..i * 4 + 4].try_into().unwrap());
                    let take_a = match pred {
                        ICmpPred::Ult => a < b,
                        ICmpPred::Ugt => a > b,
                        ICmpPred::Slt => (a as i32) < (b as i32),
                        ICmpPred::Sgt => (a as i32) > (b as i32),
                        _ => unreachable!(),
                    };
                    let got = fb.vec_extract_lane(sel32, i as u8);
                    let exp_v = fb.const_int(TypeId::I32, u128::from(if take_a { a } else { b }));
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp_v));
                }
            }

            // 4. `VecSadZero` (1-op and 2-op accumulate) on V128 and V256.
            let sad0 = fb.vec_sad_zero(None, va8);
            let sad1 = fb.vec_sad_zero(Some(sad0), vb8);
            let lo_exp: u64 = bytes_a[..8].iter().chain(&bytes_b[..8]).map(|&b| u64::from(b)).sum();
            let hi_exp: u64 = bytes_a[8..].iter().chain(&bytes_b[8..]).map(|&b| u64::from(b)).sum();
            let g0 = fb.vec_extract_lane(sad1, 0);
            let g1 = fb.vec_extract_lane(sad1, 1);
            let e0 = fb.const_int(TypeId::I64, u128::from(lo_exp));
            let e1 = fb.const_int(TypeId::I64, u128::from(hi_exp));
            checks.push(fb.icmp(ICmpPred::Eq, g0, e0));
            checks.push(fb.icmp(ICmpPred::Eq, g1, e1));

            // 5. `VecPopcnt` and `Not` (`pcmpeqd + pxor`) on V128.
            let pop8 = fb.vec_popcnt(va8);
            let not8 = fb.unop(Opcode::Not, InstFlags::NONE, va8);
            for (i, &b) in bytes_a.iter().enumerate() {
                let gp = fb.vec_extract_lane(pop8, i as u8);
                let ep = fb.const_int(TypeId::I8, u128::from(b.count_ones()));
                checks.push(fb.icmp(ICmpPred::Eq, gp, ep));
                let gn = fb.vec_extract_lane(not8, i as u8);
                let en = fb.const_int(TypeId::I8, u128::from(!b));
                checks.push(fb.icmp(ICmpPred::Eq, gn, en));
            }

            // 6. Wide AVX2 `V256_I8` `VecSadZero` + `VecPopcnt` + `Not`.
            if wide_ok {
                let mut wide = [0u8; 32];
                wide[..16].copy_from_slice(&bytes_a);
                wide[16..].copy_from_slice(&bytes_b);
                let vw = fb.const_vec(TypeId::V256_I8, &wide);
                let wsad = fb.vec_sad_zero(None, vw);
                let wpop = fb.vec_popcnt(vw);
                let wnot = fb.unop(Opcode::Not, InstFlags::NONE, vw);
                for q in 0..4usize {
                    let s: u64 = wide[q * 8..q * 8 + 8].iter().map(|&b| u64::from(b)).sum();
                    let got = fb.vec_extract_lane(wsad, q as u8);
                    let exp = fb.const_int(TypeId::I64, u128::from(s));
                    checks.push(fb.icmp(ICmpPred::Eq, got, exp));
                }
                for (i, &b) in wide.iter().enumerate() {
                    let gp = fb.vec_extract_lane(wpop, i as u8);
                    let ep = fb.const_int(TypeId::I8, u128::from(b.count_ones()));
                    checks.push(fb.icmp(ICmpPred::Eq, gp, ep));
                    let gn = fb.vec_extract_lane(wnot, i as u8);
                    let en = fb.const_int(TypeId::I8, u128::from(!b));
                    checks.push(fb.icmp(ICmpPred::Eq, gn, en));
                }
            }

            // 7. Live `__wz_x86_64_v3_probe` (native check returns 3 on v3-capable host, 2 on sse3+ssse3+sse4.1, else 1).
            let probe_res = fb.call(probe_id, &[], TypeId::I32, None, None).unwrap();
            let expect_v2 = std::arch::is_x86_feature_detected!("sse3")
                && std::arch::is_x86_feature_detected!("ssse3")
                && std::arch::is_x86_feature_detected!("sse4.1");
            let expect_v3 = expect_v2
                && std::arch::is_x86_feature_detected!("sse4.2")
                && std::arch::is_x86_feature_detected!("popcnt")
                && std::arch::is_x86_feature_detected!("avx")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
                && std::arch::is_x86_feature_detected!("lzcnt")
                && std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("fma");
            let exp_probe = fb.const_int(
                TypeId::I32,
                if expect_v3 {
                    3
                } else if expect_v2 {
                    2
                } else {
                    1
                },
            );
            checks.push(fb.icmp(ICmpPred::Eq, probe_res, exp_probe));

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        // Verify IR validity (interpreter runs stub probe returning 1, so only check `main` native).
        verify_module(&module).expect("valid SIMD/probe module");
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("simd_step3_{tag}"), &obj);
        assert_eq!(
            exit, 0,
            "Step 3 SIMD/probe native test failed (tier={tag}, check={exit})"
        );
    }
}

#[test]
fn win64_inline_copy_and_memmove_all_lengths_0_to_65() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let tag = match tier {
            TestTier::V1Baseline => "v1",
            TestTier::V3Avx2 => "v3",
        };
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        // Helper: verify dst[0..len] == expected_byte(base + i) and guards remain 0xAA.
        let mut copy_const_fns: Vec<(usize, FuncId)> = Vec::new();
        let mut const_lens: Vec<usize> = (0..=65).collect();
        const_lens.extend_from_slice(&[66, 79, 80, 95, 112, 127, 128, 129, 160]);
        for &n in &const_lens {
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::Internal;
            meta.opt_level = OptLevel::Default;
            let fid = mb.declare_function_with_meta(
                format!("copy_const_{n}"),
                Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Win64),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let dst = fb.param(0);
            let src = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let len_v = fb.const_int(TypeId::I64, n as u128);
            fb.memcpy(dst, src, len_v, 1, false);
            fb.ret(&[]);
            fb.finish();
            copy_const_fns.push((n, fid));
        }

        let mut move_const_fns: Vec<(usize, FuncId)> = Vec::new();
        for n in 0..=65usize {
            let mut meta = FunctionMeta::new(target.features);
            meta.linkage = Linkage::Internal;
            meta.opt_level = OptLevel::Default;
            let fid = mb.declare_function_with_meta(
                format!("move_const_{n}"),
                Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Win64),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let dst = fb.param(0);
            let src = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let len_v = fb.const_int(TypeId::I64, n as u128);
            fb.memmove(dst, src, len_v, 1, false);
            fb.ret(&[]);
            fb.finish();
            move_const_fns.push((n, fid));
        }

        // Dynamic memcpy (`InlineCopyDyn`: <= 64 inline fast path, > 64 fallback to call memcpy).
        let mut dyn_meta = FunctionMeta::new(target.features);
        dyn_meta.linkage = Linkage::Internal;
        dyn_meta.opt_level = OptLevel::Default;
        let copy_dyn_fn = mb.declare_function_with_meta(
            "copy_dyn",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Win64,
            ),
            dyn_meta,
        );
        {
            let mut fb = mb.build_function(copy_dyn_fn);
            let dst = fb.param(0);
            let src = fb.param(1);
            let len = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.memcpy(dst, src, len, 1, false);
            fb.ret(&[]);
            fb.finish();
        }

        // Also check structural VCode: constant Memcpy(24) uses InlineCopy (no CallDirect)
        // and dynamic Memcpy emits InlineCopyDyn.
        let main_fn = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_fn);
            let src_slot = fb.create_slot(256, 16);
            let dst_slot = fb.create_slot(256, 16);
            let ov_slot = fb.create_slot(256, 16);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let src_p = fb.addr_of_slot(src_slot);
            let dst_p = fb.addr_of_slot(dst_slot);
            let ov_p = fb.addr_of_slot(ov_slot);
            let c_aa = fb.const_int(TypeId::I8, 0xAA);
            let c_256 = fb.const_int(TypeId::I64, 256);
            let c_guard = fb.const_int(TypeId::I64, 16);
            let dst_inner = fb.ptr_offset(dst_p, c_guard);
            let mut checks = Vec::new();

            // Populate src_slot[i] = (i * 37 + 13) as u8.
            for i in 0..200u64 {
                let off = fb.const_int(TypeId::I64, u128::from(i));
                let p = fb.ptr_offset(src_p, off);
                let v = fb.const_int(TypeId::I8, u128::from(((i * 37 + 13) & 0xFF) as u8));
                fb.store(p, v, 1);
            }

            let verify_copy = |fb: &mut wz_ir::FunctionBuilder<'_>,
                               checks: &mut Vec<wz_ir::ValueId>,
                               n: usize| {
                // Check guard byte before and after copied range.
                let gm1 = fb.const_int(TypeId::I64, 15);
                let gp1 = fb.ptr_offset(dst_p, gm1);
                let gv1 = fb.load(gp1, TypeId::I8, 1);
                checks.push(fb.icmp(ICmpPred::Eq, gv1, c_aa));
                let gn = fb.const_int(TypeId::I64, (16 + n) as u128);
                let gp2 = fb.ptr_offset(dst_p, gn);
                let gv2 = fb.load(gp2, TypeId::I8, 1);
                checks.push(fb.icmp(ICmpPred::Eq, gv2, c_aa));
                // Check first, middle, and last byte (plus full check for n <= 65).
                if n > 0 {
                    for idx in [0usize, n / 2, n - 1] {
                        let oi = fb.const_int(TypeId::I64, idx as u128);
                        let p = fb.ptr_offset(dst_inner, oi);
                        let got = fb.load(p, TypeId::I8, 1);
                        let exp = fb.const_int(
                            TypeId::I8,
                            u128::from(((idx as u64 * 37 + 13) & 0xFF) as u8),
                        );
                        checks.push(fb.icmp(ICmpPred::Eq, got, exp));
                    }
                }
            };

            // 1. Constant-length Memcpy for 0..=65 plus 66..=160.
            for (n, fid) in copy_const_fns {
                fb.memset(dst_p, c_aa, c_256, 1, false);
                fb.call(fid, &[dst_inner, src_p], TypeId::VOID, None, None);
                verify_copy(&mut fb, &mut checks, n);
            }

            // 2. Dynamic-length Memcpy for 0..=65 plus fallback sizes 96, 128, 193.
            let mut dyn_lens: Vec<usize> = (0..=65).collect();
            dyn_lens.extend_from_slice(&[96, 128, 193]);
            for n in dyn_lens {
                fb.memset(dst_p, c_aa, c_256, 1, false);
                let nv = fb.const_int(TypeId::I64, n as u128);
                fb.call(copy_dyn_fn, &[dst_inner, src_p, nv], TypeId::VOID, None, None);
                verify_copy(&mut fb, &mut checks, n);
            }

            // 3. Constant-length overlap-safe Memmove (forward + backward overlap + self-copy).
            for (n, fid) in move_const_fns {
                for &shift in &[0usize, 1, 7, 15, 16, 31] {
                    // Forward overlap: dst = ov + 16 + shift, src = ov + 16.
                    fb.memset(ov_p, c_aa, c_256, 1, false);
                    let ov_base = fb.ptr_offset(ov_p, c_guard);
                    let nv = fb.const_int(TypeId::I64, n as u128);
                    fb.memcpy(ov_base, src_p, nv, 1, false);
                    let sh_v = fb.const_int(TypeId::I64, shift as u128);
                    let ov_fwd = fb.ptr_offset(ov_base, sh_v);
                    fb.call(fid, &[ov_fwd, ov_base], TypeId::VOID, None, None);
                    if n > 0 {
                        for idx in [0usize, n / 2, n - 1] {
                            let oi = fb.const_int(TypeId::I64, idx as u128);
                            let p = fb.ptr_offset(ov_fwd, oi);
                            let got = fb.load(p, TypeId::I8, 1);
                            let exp = fb.const_int(
                                TypeId::I8,
                                u128::from(((idx as u64 * 37 + 13) & 0xFF) as u8),
                            );
                            checks.push(fb.icmp(ICmpPred::Eq, got, exp));
                        }
                    }

                    // Backward overlap: dst = ov + 16, src = ov + 16 + shift.
                    if shift > 0 {
                        fb.memset(ov_p, c_aa, c_256, 1, false);
                        fb.memcpy(ov_fwd, src_p, nv, 1, false);
                        fb.call(fid, &[ov_base, ov_fwd], TypeId::VOID, None, None);
                        if n > 0 {
                            for idx in [0usize, n / 2, n - 1] {
                                let oi = fb.const_int(TypeId::I64, idx as u128);
                                let p = fb.ptr_offset(ov_base, oi);
                                let got = fb.load(p, TypeId::I8, 1);
                                let exp = fb.const_int(
                                    TypeId::I8,
                                    u128::from(((idx as u64 * 37 + 13) & 0xFF) as u8),
                                );
                                checks.push(fb.icmp(ICmpPred::Eq, got, exp));
                            }
                        }
                    }
                }
            }

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).expect("valid memcpy/memmove module");
        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("inline_copy_memmove_{tag}"), &obj);
        assert_eq!(
            exit, 0,
            "inline copy/memmove native test failed (tier={tag}, check={exit})"
        );
    }
}

#[test]
fn win64_direct_movss_movsd_fp_load_store() {
    for tier in [TestTier::V1Baseline, TestTier::V3Avx2] {
        let tag = match tier {
            TestTier::V1Baseline => "v1",
            TestTier::V3Avx2 => "v3",
        };
        let target = win64_target(tier);
        let mut mb = ModuleBuilder::new(target);

        let fp_roundtrip_f32 = mb.declare_function(
            "fp_rt_f32",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fp_roundtrip_f32);
            let src = fb.param(0);
            let dst = fb.param(1);
            let idx = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c4 = fb.const_int(TypeId::I64, 4);
            let off = fb.mul(idx, c4);
            let sp = fb.ptr_offset(src, off);
            let dp = fb.ptr_offset(dst, off);
            let v = fb.load(sp, TypeId::F32, 1);
            fb.store(dp, v, 1);
            fb.ret(&[]);
            fb.finish();
        }

        let fp_roundtrip_f64 = mb.declare_function(
            "fp_rt_f64",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(fp_roundtrip_f64);
            let src = fb.param(0);
            let dst = fb.param(1);
            let idx = fb.param(2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let off = fb.mul(idx, c8);
            let sp = fb.ptr_offset(src, off);
            let dp = fb.ptr_offset(dst, off);
            let v = fb.load(sp, TypeId::F64, 1);
            fb.store(dp, v, 1);
            fb.ret(&[]);
            fb.finish();
        }

        let main_fn = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_fn);
            let buf_a = fb.create_slot(64, 16);
            let buf_b = fb.create_slot(64, 16);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let pa = fb.addr_of_slot(buf_a);
            let pb = fb.addr_of_slot(buf_b);
            let mut checks = Vec::new();

            // Use intentionally unaligned offsets (+1 for f32, +3 for f64).
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let pa_f32 = fb.ptr_offset(pa, c1);
            let pb_f32 = fb.ptr_offset(pb, c1);
            let f32_bits: [u32; 3] = [0x8000_0000, 0x7FC1_2345, 0xFFC0_BEEF];
            for (i, &bits) in f32_bits.iter().enumerate() {
                let idx = fb.const_int(TypeId::I64, i as u128);
                let c4 = fb.const_int(TypeId::I64, 4);
                let off = fb.mul(idx, c4);
                let sp = fb.ptr_offset(pa_f32, off);
                let dp = fb.ptr_offset(pb_f32, off);
                let bv = fb.const_int(TypeId::I32, u128::from(bits));
                fb.store(sp, bv, 1);
                fb.call(fp_roundtrip_f32, &[pa_f32, pb_f32, idx], TypeId::VOID, None, None);
                let got = fb.load(dp, TypeId::I32, 1);
                checks.push(fb.icmp(ICmpPred::Eq, got, bv));
            }

            let pa_f64 = fb.ptr_offset(pa, c3);
            let pb_f64 = fb.ptr_offset(pb, c3);
            let f64_bits: [u64; 3] = [
                0x8000_0000_0000_0000,
                0x7FF8_0000_0000_1234,
                0xFFF1_2345_6789_ABCD,
            ];
            for (i, &bits) in f64_bits.iter().enumerate() {
                let idx = fb.const_int(TypeId::I64, i as u128);
                let c8 = fb.const_int(TypeId::I64, 8);
                let off = fb.mul(idx, c8);
                let sp = fb.ptr_offset(pa_f64, off);
                let dp = fb.ptr_offset(pb_f64, off);
                let bv = fb.const_int(TypeId::I64, u128::from(bits));
                fb.store(sp, bv, 1);
                fb.call(fp_roundtrip_f64, &[pa_f64, pb_f64, idx], TypeId::VOID, None, None);
                let got = fb.load(dp, TypeId::I64, 1);
                checks.push(fb.icmp(ICmpPred::Eq, got, bv));
            }

            emit_check_chain(&mut fb, &checks);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).expect("valid fp load/store module");

        // Structural verification: zero ScalarCvt GPR<->XMM bounces in fp_rt_f32 / fp_rt_f64.
        let func_syms: Vec<SymRef> = (0..module.func_index.len() as u32).map(SymRef).collect();
        let mi = wz_x86_64::isel::ModuleInfo::new(&module, func_syms, vec![], vec![], 100);
        for fid in [fp_roundtrip_f32, fp_roundtrip_f64] {
            let lowered = wz_x86_64::isel::lower_function(&mi, module.defined_func(fid).unwrap())
                .expect("lower fp roundtrip");
            let has_gpr_bounce = lowered
                .vcode
                .insts
                .iter()
                .any(|inst| matches!(inst.kind, wz_x86_64::vcode::MKind::ScalarCvt { .. }));
            assert!(
                !has_gpr_bounce,
                "F32/F64 load/store must use direct movss/movsd without ScalarCvt bounce"
            );
        }

        let (_, obj) = compile_to_coff_obj(&module);
        let exit = link_and_run_win64(&format!("direct_movss_movsd_{tag}"), &obj);
        assert_eq!(
            exit, 0,
            "direct movss/movsd native test failed (tier={tag}, check={exit})"
        );
    }
}

#[test]
fn win64_inline_asm_hle_lock_mem_sqrt_and_fma_live() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    let target = win64_target(TestTier::V3Avx2);
    let mut mb = ModuleBuilder::new(target);

    // 1. parking_lot `elision_compare_exchange_acquire` pattern.
    let hle_cmpxchg = declare_local(
        &mut mb,
        "hle_cmpxchg",
        vec![TypeId::PTR, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(hle_cmpxchg);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let cur = fb.param(1);
        let new = fb.param(2);
        let prev = fb
            .inline_asm(
                AsmData {
                    template: "xacquire\nlock\ncmpxchg [{0}], {1}".into(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: ptr,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: new,
                        },
                        AsmOperandKind::InOut {
                            constraint: "rax".into(),
                            in_value: cur,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[prev]);
        fb.finish();
    }

    // 2. parking_lot `elision_fetch_sub_release` pattern.
    let hle_xadd = declare_local(
        &mut mb,
        "hle_xadd",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(hle_xadd);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        let neg_val = fb.param(1);
        let tok = fb
            .inline_asm(
                AsmData {
                    template: "xrelease\nlock\nxadd [{0}], {1}".into(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "reg".into(),
                            value: ptr,
                        },
                        AsmOperandKind::InOut {
                            constraint: "reg".into(),
                            in_value: neg_val,
                            out_ty: TypeId::I64,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::I64,
            )
            .unwrap();
        fb.ret(&[tok]);
        fb.finish();
    }

    // 3. event-listener `lock not qword ptr [{0}]` + lock neg/inc/dec/add/bts/btr/btc.
    let lock_ops = declare_local(&mut mb, "lock_mem_ops", vec![TypeId::PTR], vec![]);
    {
        let mut fb = mb.build_function(lock_ops);
        open_entry(&mut fb);
        let ptr = fb.param(0);
        fb.inline_asm(
            AsmData {
                template: "lock not qword ptr [{0}]".into(),
                options: AsmOptions {
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".into(),
                    value: ptr,
                }],
                clobbers: vec![],
            },
            TypeId::VOID,
        );
        fb.inline_asm(
            AsmData {
                template: "lock bts qword ptr [{0}], 1; lock btc qword ptr [{0}], 0; lock btr qword ptr [{0}], 2".into(),
                options: AsmOptions {
                    nostack: true,
                    ..AsmOptions::default()
                },
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".into(),
                    value: ptr,
                }],
                clobbers: vec![],
            },
            TypeId::VOID,
        );
        fb.inline_asm(
            AsmData {
                template: "lock inc qword ptr [{0}]; lock dec qword ptr [{0}]; lock neg qword ptr [{0}]".into(),
                options: AsmOptions {
                    nostack: true,
                    ..AsmOptions::default()
                },
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".into(),
                    value: ptr,
                }],
                clobbers: vec![],
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
    }

    // 4. libm `sqrtss` / `sqrtsd` / `vfmadd213ss` / `vfmadd213sd`.
    let asm_sqrtf = declare_local(&mut mb, "asm_sqrtf", vec![TypeId::F32], vec![TypeId::F32]);
    {
        let mut fb = mb.build_function(asm_sqrtf);
        open_entry(&mut fb);
        let x = fb.param(0);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "sqrtss {0}, {0}".into(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        pure_asm: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "xmm_reg".into(),
                        in_value: x,
                        out_ty: TypeId::F32,
                    }],
                    clobbers: vec![],
                },
                TypeId::F32,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    let asm_sqrtd = declare_local(&mut mb, "asm_sqrtd", vec![TypeId::F64], vec![TypeId::F64]);
    {
        let mut fb = mb.build_function(asm_sqrtd);
        open_entry(&mut fb);
        let x = fb.param(0);
        let out = fb
            .inline_asm(
                AsmData {
                    template: "sqrtsd {0}, {0}".into(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        pure_asm: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![AsmOperandKind::InOut {
                        constraint: "xmm_reg".into(),
                        in_value: x,
                        out_ty: TypeId::F64,
                    }],
                    clobbers: vec![],
                },
                TypeId::F64,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    let asm_fma_ss = declare_local(
        &mut mb,
        "asm_fma_ss",
        vec![TypeId::F32, TypeId::F32, TypeId::F32],
        vec![TypeId::F32],
    );
    {
        let mut fb = mb.build_function(asm_fma_ss);
        open_entry(&mut fb);
        let (x, y, z) = (fb.param(0), fb.param(1), fb.param(2));
        let out = fb
            .inline_asm(
                AsmData {
                    template: "vfmadd213ss {0}, {1}, {2}".into(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        pure_asm: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".into(),
                            in_value: x,
                            out_ty: TypeId::F32,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: y,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: z,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F32,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    let asm_fma_sd = declare_local(
        &mut mb,
        "asm_fma_sd",
        vec![TypeId::F64, TypeId::F64, TypeId::F64],
        vec![TypeId::F64],
    );
    {
        let mut fb = mb.build_function(asm_fma_sd);
        open_entry(&mut fb);
        let (x, y, z) = (fb.param(0), fb.param(1), fb.param(2));
        let out = fb
            .inline_asm(
                AsmData {
                    template: "vfmadd213sd {0}, {1}, {2}".into(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        pure_asm: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".into(),
                            in_value: x,
                            out_ty: TypeId::F64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: y,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: z,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F64,
            )
            .unwrap();
        fb.ret(&[out]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let slot = fb.create_slot(8, 8);
        let ptr = fb.addr_of_slot(slot);
        let mut checks = Vec::new();

        // HLE cmpxchg: match swaps 10 -> 42 and returns 10.
        let c10 = fb.const_int(TypeId::I64, 10);
        let c42 = fb.const_int(TypeId::I64, 42);
        let c99 = fb.const_int(TypeId::I64, 99);
        fb.store(ptr, c10, 8);
        let p1 = fb.call(hle_cmpxchg, &[ptr, c10, c42], TypeId::I64, None, None).unwrap();
        let v1 = fb.load(ptr, TypeId::I64, 8);
        checks.push(fb.icmp(ICmpPred::Eq, p1, c10));
        checks.push(fb.icmp(ICmpPred::Eq, v1, c42));

        // HLE cmpxchg: mismatch leaves 42 intact and returns 42.
        let p2 = fb.call(hle_cmpxchg, &[ptr, c10, c99], TypeId::I64, None, None).unwrap();
        let v2 = fb.load(ptr, TypeId::I64, 8);
        checks.push(fb.icmp(ICmpPred::Eq, p2, c42));
        checks.push(fb.icmp(ICmpPred::Eq, v2, c42));

        // HLE xadd: 42 + (-7) = 35, returns old value 42.
        let c_neg7 = fb.const_int(TypeId::I64, (-7i64) as u64 as u128);
        let c35 = fb.const_int(TypeId::I64, 35);
        let old = fb.call(hle_xadd, &[ptr, c_neg7], TypeId::I64, None, None).unwrap();
        let v3 = fb.load(ptr, TypeId::I64, 8);
        checks.push(fb.icmp(ICmpPred::Eq, old, c42));
        checks.push(fb.icmp(ICmpPred::Eq, v3, c35));

        // lock not -> !0x0B = 0xFFFF_FFFF_FFFF_FFF4 (-12); bts 1 -> -10;
        // btc 0 -> -9; btr 2 -> -13; inc -> -12; dec -> -13; neg -> 13.
        let c_init = fb.const_int(TypeId::I64, 0x0B);
        fb.store(ptr, c_init, 8);
        fb.call(lock_ops, &[ptr], TypeId::VOID, None, None);
        let v4 = fb.load(ptr, TypeId::I64, 8);
        let c_exp = fb.const_int(TypeId::I64, 13);
        checks.push(fb.icmp(ICmpPred::Eq, v4, c_exp));

        // sqrtss(9.0f32) == 3.0f32, sqrtsd(25.0f64) == 5.0f64.
        let f9 = fb.const_f32(9.0);
        let f3 = fb.const_f32(3.0);
        let sr_f = fb.call(asm_sqrtf, &[f9], TypeId::F32, None, None).unwrap();
        checks.push(fb.fcmp(FCmpPred::Oeq, sr_f, f3));

        let d25 = fb.const_f64(25.0);
        let d5 = fb.const_f64(5.0);
        let sr_d = fb.call(asm_sqrtd, &[d25], TypeId::F64, None, None).unwrap();
        checks.push(fb.fcmp(FCmpPred::Oeq, sr_d, d5));

        // vfmadd213ss(2, 3, 5) == 11, vfmadd213sd(4, 5, 6) == 26.
        let f2 = fb.const_f32(2.0);
        let f5 = fb.const_f32(5.0);
        let f11 = fb.const_f32(11.0);
        let fm_s = fb.call(asm_fma_ss, &[f2, f3, f5], TypeId::F32, None, None).unwrap();
        checks.push(fb.fcmp(FCmpPred::Oeq, fm_s, f11));

        let d4 = fb.const_f64(4.0);
        let d6 = fb.const_f64(6.0);
        let d26 = fb.const_f64(26.0);
        let fm_d = fb.call(asm_fma_sd, &[d4, d5, d6], TypeId::F64, None, None).unwrap();
        checks.push(fb.fcmp(FCmpPred::Oeq, fm_d, d26));

        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("valid inline asm HLE/lock/sqrt/fma module");
    let (_, obj) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("inline_asm_hle_lock_sqrt_fma", &obj);
    assert_eq!(exit, 0, "inline asm HLE/lock/sqrt/fma failed (check={exit})");
}

#[test]
fn win64_v512_i8_i16_cmp_and_fma4_compile_verify() {
    use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

    let avx512_full = X86_64Features::x86_64_v4();
    let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    target.features = CpuFeatures::X86_64(avx512_full);
    let mut mb = ModuleBuilder::new(target);

    // V512 I8 and I16 signed + unsigned comparisons (`evex_vpcmp{b,ub,w,uw}` + `evex_vpmovm2{b,w}`).
    let cmp_fn = declare_local(
        &mut mb,
        "v512_i8_i16_cmp",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(cmp_fn);
        open_entry(&mut fb);
        let pa = fb.param(0);
        let pb = fb.param(1);
        let a8 = fb.load(pa, TypeId::V512_I8, 64);
        let b8 = fb.load(pb, TypeId::V512_I8, 64);
        let eq8 = fb.icmp(ICmpPred::Eq, a8, b8);
        let slt8 = fb.icmp(ICmpPred::Slt, a8, b8);
        let ugt8 = fb.icmp(ICmpPred::Ugt, a8, b8);
        let x8 = fb.binop(Opcode::Xor, InstFlags::NONE, eq8, slt8);
        let x8 = fb.binop(Opcode::Xor, InstFlags::NONE, x8, ugt8);
        let z8 = fb.const_zero(TypeId::V512_I8);
        let ml8 = fb.vec_masked_load(pa, x8, z8, 1);
        fb.vec_masked_store(pb, x8, ml8, 1);
        let mm8 = fb.vec_movemask(ml8, TypeId::I64);

        let a16 = fb.load(pa, TypeId::V512_I16, 64);
        let b16 = fb.load(pb, TypeId::V512_I16, 64);
        let eq16 = fb.icmp(ICmpPred::Eq, a16, b16);
        let sge16 = fb.icmp(ICmpPred::Sge, a16, b16);
        let ule16 = fb.icmp(ICmpPred::Ule, a16, b16);
        let x16 = fb.binop(Opcode::Xor, InstFlags::NONE, eq16, sge16);
        let x16 = fb.binop(Opcode::Xor, InstFlags::NONE, x16, ule16);
        let z16 = fb.const_zero(TypeId::V512_I16);
        let ml16 = fb.vec_masked_load(pa, x16, z16, 2);
        fb.vec_masked_store(pb, x16, ml16, 2);
        let mm16 = fb.vec_movemask(ml16, TypeId::I64);

        let a32 = fb.load(pa, TypeId::V512_I32, 64);
        let b32 = fb.load(pb, TypeId::V512_I32, 64);
        let eq32 = fb.icmp(ICmpPred::Eq, a32, b32);
        let z32 = fb.const_zero(TypeId::V512_I32);
        let ml32 = fb.vec_masked_load(pa, eq32, z32, 4);
        fb.vec_masked_store(pb, eq32, ml32, 4);
        let mm32 = fb.vec_movemask(ml32, TypeId::I64);

        let res = fb.binop(Opcode::Xor, InstFlags::NONE, mm8, mm16);
        let res = fb.binop(Opcode::Xor, InstFlags::NONE, res, mm32);
        fb.ret(&[res]);
        fb.finish();
    }

    // FMA4 compile-only verification (`vfmaddss` / `vfmaddsd`).
    let fma4_fn = declare_local(
        &mut mb,
        "fma4_compile_only",
        vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F32, TypeId::F32, TypeId::F32],
        vec![TypeId::F64],
    );
    {
        let mut fb = mb.build_function(fma4_fn);
        open_entry(&mut fb);
        let (dx, dy, dz) = (fb.param(0), fb.param(1), fb.param(2));
        let (sx, sy, sz) = (fb.param(3), fb.param(4), fb.param(5));
        let sd_out = fb
            .inline_asm(
                AsmData {
                    template: "vfmaddsd {0}, {0}, {1}, {2}".into(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        pure_asm: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".into(),
                            in_value: dx,
                            out_ty: TypeId::F64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: dy,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: dz,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F64,
            )
            .unwrap();
        let _ss_out = fb
            .inline_asm(
                AsmData {
                    template: "vfmaddss {0}, {0}, {1}, {2}".into(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        pure_asm: true,
                        ..AsmOptions::default()
                    },
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".into(),
                            in_value: sx,
                            out_ty: TypeId::F32,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: sy,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".into(),
                            value: sz,
                        },
                    ],
                    clobbers: vec![],
                },
                TypeId::F32,
            )
            .unwrap();
        fb.ret(&[sd_out]);
        fb.finish();
    }

    let module = mb.finish();
    let (compiled, coff) = compile_to_coff_obj(&module);
    assert!(!coff.is_empty());
    // Confirm the V512 compare bytes actually contain EVEX `vpmovm2b` / `vpmovm2w` (`0x62 .. 0x28 ..`).
    let cmp_bytes = &compiled.functions[0].bytes;
    assert!(
        cmp_bytes.windows(5).any(|w| w[0] == 0x62 && (w[2] & 0x83) == 0x02 && w[4] == 0x28),
        "missing EVEX.F3.0F38.W0 vpmovm2b in emitted bytes"
    );
    assert!(
        cmp_bytes.windows(5).any(|w| w[0] == 0x62 && (w[2] & 0x83) == 0x82 && w[4] == 0x28),
        "missing EVEX.F3.0F38.W1 vpmovm2w in emitted bytes"
    );
    // Confirm FMA4 bytes contain `C4 .. 6B` (vfmaddsd) and `C4 .. 6A` (vfmaddss).
    let fma4_bytes = &compiled.functions[1].bytes;
    assert!(
        fma4_bytes.windows(4).any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x03 && w[3] == 0x6B),
        "missing FMA4 vfmaddsd opcode"
    );
    assert!(
        fma4_bytes.windows(4).any(|w| w[0] == 0xC4 && (w[1] & 0x1F) == 0x03 && w[3] == 0x6A),
        "missing FMA4 vfmaddss opcode"
    );
}

#[test]
fn win64_f16_simd_conversions_and_single_round_f64_live() {
    let mut mb = ModuleBuilder::new(win64_target(TestTier::V3Avx2));

    let fn_f16_to_f32_lane = declare_local(
        &mut mb,
        "f16_v128_lane_to_f32_bits",
        vec![TypeId::PTR, TypeId::I32],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(fn_f16_to_f32_lane);
        open_entry(&mut fb);
        let p = fb.param(0);
        let lane_idx = fb.param(1);
        let v = fb.load(p, TypeId::V128_F16, 16);
        let v_bits = fb.cast(Opcode::Bitcast, v, TypeId::V128_I16);
        let v_back = fb.cast(Opcode::Bitcast, v_bits, TypeId::V128_F16);
        let mut acc = fb.const_int(TypeId::I32, 0);
        for i in 0..8u8 {
            let h = fb.vec_extract_lane(v_back, i);
            let f = fb.cast(Opcode::FPExt, h, TypeId::F32);
            let b = fb.cast(Opcode::Bitcast, f, TypeId::I32);
            let ci = fb.const_int(TypeId::I32, u128::from(i));
            let hit = fb.icmp(ICmpPred::Eq, lane_idx, ci);
            acc = fb.select(hit, b, acc);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    let fn_f16_const_to_f64_bits = declare_local(
        &mut mb,
        "f16_const_to_f64_bits",
        vec![],
        vec![TypeId::I64],
    );
    {
        let mut fb = mb.build_function(fn_f16_const_to_f64_bits);
        open_entry(&mut fb);
        let h = fb.const_float_bits(TypeId::F16, 0x3C00);
        let d = fb.cast(Opcode::FPExt, h, TypeId::F64);
        let b = fb.cast(Opcode::Bitcast, d, TypeId::I64);
        fb.ret(&[b]);
        fb.finish();
    }

    let fn_f32_to_f16_bits = declare_local(
        &mut mb,
        "f32_to_f16_bits",
        vec![TypeId::I32],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(fn_f32_to_f16_bits);
        open_entry(&mut fb);
        let b = fb.param(0);
        let f = fb.cast(Opcode::Bitcast, b, TypeId::F32);
        let h = fb.cast(Opcode::FPTrunc, f, TypeId::F16);
        let v0 = fb.const_zero(TypeId::V128_F16);
        let v1 = fb.vec_insert_lane(v0, 3, h);
        let v_i16 = fb.cast(Opcode::Bitcast, v1, TypeId::V128_I16);
        let lane = fb.vec_extract_lane(v_i16, 3);
        let z = fb.cast(Opcode::ZExt, lane, TypeId::I32);
        fb.ret(&[z]);
        fb.finish();
    }

    let fn_f64_to_f16_bits = declare_local(
        &mut mb,
        "f64_to_f16_bits",
        vec![TypeId::I64],
        vec![TypeId::I32],
    );
    {
        let mut fb = mb.build_function(fn_f64_to_f16_bits);
        open_entry(&mut fb);
        let b = fb.param(0);
        let d = fb.cast(Opcode::Bitcast, b, TypeId::F64);
        let h = fb.cast(Opcode::FPTrunc, d, TypeId::F16);
        let h_bits = fb.cast(Opcode::Bitcast, h, TypeId::I16);
        let z = fb.cast(Opcode::ZExt, h_bits, TypeId::I32);
        fb.ret(&[z]);
        fb.finish();
    }

    let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(main_id);
        open_entry(&mut fb);
        let mut checks = Vec::new();

        let slot = fb.create_slot(16, 16);
        let ptr = fb.addr_of_slot(slot);
        let in_lanes: [u16; 8] = [
            0x0000, 0x8000, 0x3C00, 0xC000, 0x0001, 0x03FF, 0x7C00, 0x7E01,
        ];
        let mut bytes = [0u8; 16];
        for (i, h) in in_lanes.iter().enumerate() {
            bytes[i * 2..i * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
        let vc = fb.const_vec(TypeId::V128_I16, &bytes);
        fb.store(ptr, vc, 16);

        let exp_f32: [u32; 8] = [
            0x0000_0000,
            0x8000_0000,
            0x3F80_0000,
            0xC000_0000,
            0x3380_0000,
            0x387F_C000,
            0x7F80_0000,
            0x7FC0_2000,
        ];
        for (i, &exp) in exp_f32.iter().enumerate() {
            let ci = fb.const_int(TypeId::I32, i as u128);
            let got = fb
                .call(fn_f16_to_f32_lane, &[ptr, ci], TypeId::I32, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I32, u128::from(exp));
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }

        let got_d = fb
            .call(fn_f16_const_to_f64_bits, &[], TypeId::I64, None, None)
            .unwrap();
        let exp_d = fb.const_int(TypeId::I64, 1.0f64.to_bits() as u128);
        checks.push(fb.icmp(ICmpPred::Eq, got_d, exp_d));

        let f32_in: [f32; 8] = [
            0.0,
            -0.0,
            1.0,
            f32::from_bits(0x3300_0000),
            f32::from_bits(0x3300_0001),
            f32::from_bits(0x0080_0000),
            65520.0,
            f32::INFINITY,
        ];
        let f32_exp: [u16; 8] = [0x0000, 0x8000, 0x3C00, 0x0000, 0x0001, 0x0000, 0x7C00, 0x7C00];
        for (val, exp_h) in f32_in.into_iter().zip(f32_exp) {
            let arg = fb.const_int(TypeId::I32, u128::from(val.to_bits()));
            let got = fb
                .call(fn_f32_to_f16_bits, &[arg], TypeId::I32, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I32, u128::from(exp_h));
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }

        // Includes `1.0 + 2^-10 + 2^-11 - 2^-35 -> 0x3C01` (fails with double rounding).
        let f64_in: [f64; 5] = [
            1.0 + f64::from_bits(0x3F50_0000_0000_0000) + f64::from_bits(0x3F40_0000_0000_0000)
                - f64::from_bits(0x3DC0_0000_0000_0000),
            1.0 + f64::from_bits(0x3F50_0000_0000_0000) + f64::from_bits(0x3F40_0000_0000_0000),
            f64::from_bits((998u64 << 52) | (1u64 << 27)),
            1.0e-100,
            -(1.0 + f64::from_bits(0x3F50_0000_0000_0000) + f64::from_bits(0x3F40_0000_0000_0000)
                - f64::from_bits(0x3DC0_0000_0000_0000)),
        ];
        let f64_exp: [u16; 5] = [0x3C01, 0x3C02, 0x0001, 0x0000, 0xBC01];
        for (val, exp_h) in f64_in.into_iter().zip(f64_exp) {
            let arg = fb.const_int(TypeId::I64, u128::from(val.to_bits()));
            let got = fb
                .call(fn_f64_to_f16_bits, &[arg], TypeId::I32, None, None)
                .unwrap();
            let ev = fb.const_int(TypeId::I32, u128::from(exp_h));
            checks.push(fb.icmp(ICmpPred::Eq, got, ev));
        }

        emit_check_chain(&mut fb, &checks);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).expect("pre-legalization f16 IR must verify");
    let (_compiled, coff) = compile_to_coff_obj(&module);
    let exit = link_and_run_win64("f16_simd_and_single_round_f64", &coff);
    assert_eq!(exit, 0, "f16 Win64 execution failed at check {exit}");
}
