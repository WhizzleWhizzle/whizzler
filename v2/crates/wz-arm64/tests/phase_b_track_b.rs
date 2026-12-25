//! Step 6 Track 6B verification suite for `wz-arm64`:
//! - 128-bit NEON SIMD (`v16i8`, `v8i16`, `v4i32`, `v2i64`, `v4f32`, `v2f64`),
//!   `DotProd` (`sdot`/`udot` vs baseline NEON fallback), `Movemask` (exact `addv`/`addp`
//!   + fast 4-bit-per-lane `shrn` nibble pattern), and `v8..v15` call clobbering
//! - Frameless leaf frames (`UNWIND_ARM64_MODE_FRAMELESS`, 0-inst prologue, small-local `sub/add sp`)
//! - Callee-saved shrink-wrapping + DWARF CFI (`RememberState`/`RestoreState`)
//! - Bottom-up DAG folding (`ubfx`/`sbfx`/`bfi`/`extr`, `ccmp`) & post-index writeback fusion
//!   (intra-block & cross-branch)
//! - `JitPatchBundle` emission + patchable entry roundtrip (`wz-patcher`)
//! - `-Os`/`-Oz` post-emission tail outlining (`__wz_epil_N` / `__wz_out_N`) on Mach-O & ELF64

use object::{Object, ObjectSymbol};
use wz_arm64::enc::SymRef;
use wz_arm64::{CompiledModule, ModuleCtx, compile_module, compile_module_to_jit_bundle};
use wz_ir::{
    DataReloc, DataRelocKind, DataSection, FCmpPred, FuncEntry, FunctionBuilder, FunctionMeta,
    GlobalRef,
    ICmpPred, InstFlags, Module, Opcode, Signature, TrapCode, TypeId, verify_module,
};
use wz_obj::{
    CfiOp, DataObject, DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule,
    ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind,
    UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_FRAMELESS, UNWIND_ARM64_MODE_MASK, UnwindRecord,
    Visibility as ObjVisibility, WinArm64UnwindData, write_object,
};
use wz_patcher::jit_patch_bundle::{
    JitRelocationKind, ParsedRelocationTarget, parse_jit_patch_bundle,
};
use wz_target::{Arm64Features, CallingConv, CpuFeatures, TargetSpec};

fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "AArch64 code must be 4-byte aligned");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn compile_mod(
    module: &Module,
    outline_size_opt: bool,
    patchable_min_prefix: usize,
) -> CompiledModule {
    verify_module(module).expect("test IR must verify");
    let nf = module.func_index.len() as u32;
    let nd = module.data_objects.len() as u32;
    let func_syms: Vec<SymRef> = (0..nf).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..nd).map(|i| SymRef(nf + i)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[],
        first_free_sym: nf + nd,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix,
        outline_size_opt,
    };
    compile_module(module, &ctx).expect("wz-arm64 compilation must succeed")
}

fn compile_and_write_obj(module: &Module, outline_size_opt: bool) -> (CompiledModule, Vec<u8>) {
    let compiled = compile_mod(module, outline_size_opt, 0);
    let nf = module.func_index.len() as u32;
    let nd = module.data_objects.len() as u32;
    let mut obj = ObjectModule::new(module.target);
    obj.options = ObjectOptions::default();

    for (idx, entry) in module.func_index.iter().enumerate() {
        if let FuncEntry::Extern(ei) = *entry {
            let ext = &module.extern_funcs[ei as usize];
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(idx as u32),
                name: ext.name.clone(),
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            });
        }
    }

    for cf in &compiled.functions {
        let f = module.defined_func(cf.func).expect("defined");
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(cf.func.index() as u32),
                name: f.name.clone(),
                linkage: ObjLinkage::Global,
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

    for of in &compiled.outlined_functions {
        obj.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(of.sym.0),
                name: of.name.clone(),
                linkage: ObjLinkage::Local,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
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

    for (idx, d) in module.data_objects.iter().enumerate() {
        let id = ObjSymbolId(nf + idx as u32);
        let relocs = d
            .relocs
            .iter()
            .map(|r| Relocation {
                offset: r.offset,
                symbol: ObjSymbolId(match r.target {
                    GlobalRef::Func(f) => f.index() as u32,
                    GlobalRef::Data(dd) => nf + dd.index() as u32,
                }),
                kind: RelocKind::Abs64,
                addend: r.addend,
            })
            .collect();
        obj.data.push(DataObject {
            symbol: SymbolDecl {
                id,
                name: d.name.clone(),
                linkage: ObjLinkage::Global,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: d.bytes.clone(),
            zero_fill_len: 0,
            align: d.align.max(1).next_power_of_two(),
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }

    for h in &compiled.helper_externs {
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(h.sym.0),
            name: h.name.clone(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        });
    }

    let _ = nd;
    let bytes = write_object(&module.target, &obj, &obj.options)
        .expect("wz-obj object serialization must succeed");
    (compiled, bytes)
}

fn darwin_meta(feats: Arm64Features) -> FunctionMeta {
    let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
    meta.calling_conv = CallingConv::AppleAapcs64;
    meta
}

// ---------------------------------------------------------------------------
// 1. 128-bit NEON SIMD across all 6 types + fail-closed V256/V512
// ---------------------------------------------------------------------------

#[test]
fn neon_v128_types_and_core_ops() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    // v16i8: splat, add, sub, mul, sat add/sub, bitwise, shift, icmp, select (bitwise + MSB),
    // popcnt, swizzle, reduce_add, reduce_max, extract, insert, load/store, const_vec.
    {
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::V128_I8, TypeId::I8],
            vec![TypeId::I8],
            cc,
        );
        let fid = m.define_function("neon_v16i8", sig, Some(darwin_meta(Arm64Features::apple_silicon())));
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.param(0);
        let a = b.param(1);
        let s = b.param(2);

        let loaded = b.load(p, TypeId::V128_I8, 16);
        let splat = b.vec_splat(s, TypeId::V128_I8);
        let cvec = b.const_vec(
            TypeId::V128_I8,
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        );
        let zvec = b.const_vec(TypeId::V128_I8, &[0u8; 16]);
        let sum = b.add(a, loaded);
        let diff = b.sub(sum, splat);
        let prod = b.mul(diff, cvec);
        let sat1 = b.binop(Opcode::VecAddSatS, InstFlags::NONE, prod, cvec);
        let sat2 = b.binop(Opcode::VecSubSatU, InstFlags::NONE, sat1, zvec);
        let pop = b.vec_popcnt(sat2);
        let swz = b.vec_swizzle(pop, cvec);
        let cmp = b.icmp(ICmpPred::Sgt, swz, splat);
        let sel1 = b.vec_select(cmp, swz, sat2, false);
        let sel2 = b.vec_select(sel1, sat1, splat, true);
        let ins = b.vec_insert_lane(sel2, 3, s);
        b.store(p, ins, 16);
        let r_add = b.vec_reduce(Opcode::VecReduceAdd, ins);
        let r_max = b.vec_reduce(Opcode::VecReduceMax, ins);
        let ext = b.vec_extract_lane(ins, 3);
        let t1 = b.add(r_add, r_max);
        let out = b.add(t1, ext);
        b.ret(&[out]);
    }

    // v8i16, v4i32, v2i64, v4f32, v2f64: arithmetic, shifts, compares, FMA, reductions, bitcast.
    {
        let sig = Signature::new(
            vec![
                TypeId::V128_I16,
                TypeId::V128_I32,
                TypeId::V128_I64,
                TypeId::V128_F32,
                TypeId::V128_F64,
            ],
            vec![TypeId::I64],
            cc,
        );
        let fid = m.define_function("neon_all_lanes", sig, Some(darwin_meta(Arm64Features::apple_silicon())));
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let v16 = b.param(0);
        let v32 = b.param(1);
        let v64 = b.param(2);
        let vf32 = b.param(3);
        let vf64 = b.param(4);

        // v8i16
        let k2 = b.const_int(TypeId::I16, 2);
        let sh2 = b.vec_splat(k2, TypeId::V128_I16);
        let v16_sh = b.binop(Opcode::AShr, InstFlags::NONE, v16, sh2);
        let v16_pop = b.vec_popcnt(v16_sh);
        let s16 = b.vec_reduce(Opcode::VecReduceUMax, v16_pop);

        // v4i32
        let v32_neg = b.neg(v32);
        let v32_not = b.unop(Opcode::Not, InstFlags::NONE, v32_neg);
        let s32 = b.vec_reduce(Opcode::VecReduceXor, v32_not);

        // v2i64 (including 64-bit lane mul + reduce_min)
        let v64_mul = b.mul(v64, v64);
        let v64_cmp = b.icmp(ICmpPred::Uge, v64_mul, v64);
        let v64_sel = b.vec_select(v64_cmp, v64_mul, v64, false);
        let s64 = b.vec_reduce(Opcode::VecReduceMin, v64_sel);

        // v4f32
        let f32_fma = b.fma(vf32, vf32, vf32);
        let f32_abs = b.unop(Opcode::FAbs, InstFlags::NONE, f32_fma);
        let f32_sq = b.unop(Opcode::FSqrt, InstFlags::NONE, f32_abs);
        let f32_cmp = b.fcmp(FCmpPred::Olt, f32_sq, vf32);
        let f32_as_i32 = b.cast(Opcode::Bitcast, f32_sq, TypeId::V128_I32);
        let f32_sel = b.vec_select(f32_cmp, f32_as_i32, v32, false);
        let sf32 = b.vec_reduce(Opcode::VecReduceAdd, f32_sel);

        // v2f64
        let f64_div = b.binop(Opcode::FDiv, InstFlags::NONE, vf64, vf64);
        let f64_neg = b.unop(Opcode::FNeg, InstFlags::NONE, vf64);
        let f64_min = b.binop(Opcode::FMin, InstFlags::NONE, f64_div, f64_neg);
        let f64_red = b.vec_reduce(Opcode::VecReduceAdd, f64_min);
        let sf64_bits = b.cast(Opcode::Bitcast, f64_red, TypeId::I64);

        let e16 = b.cast(Opcode::ZExt, s16, TypeId::I64);
        let e32 = b.cast(Opcode::ZExt, s32, TypeId::I64);
        let ef32 = b.cast(Opcode::ZExt, sf32, TypeId::I64);
        let sum1 = b.add(e16, e32);
        let sum2 = b.add(s64, ef32);
        let sum3 = b.add(sum1, sum2);
        let out = b.add(sum3, sf64_bits);
        b.ret(&[out]);
    }

    let (compiled, obj_bytes) = compile_and_write_obj(&m, false);
    assert_eq!(compiled.functions.len(), 2);
    let parsed = object::File::parse(&*obj_bytes).expect("Mach-O must parse");
    assert!(parsed.symbols().any(|s| s.name() == Ok("_neon_v16i8")));
    assert!(parsed.symbols().any(|s| s.name() == Ok("_neon_all_lanes")));

    // Verify V256 / V512 lower cleanly across multiple 128-bit NEON chunks,
    // and V128_F16 compiles cleanly via 128-bit Q-register ABI.
    for wide_ty in [TypeId::V256_I32, TypeId::V256_I8, TypeId::V512_I8] {
        let mut wide_m = Module::new(target);
        let sig = Signature::new(vec![wide_ty], vec![wide_ty], cc);
        let fid = wide_m.define_function("wide_add", sig, Some(darwin_meta(Arm64Features::apple_silicon())));
        let mut b = FunctionBuilder::new(wide_m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.param(0);
        let s = b.add(p, p);
        b.ret(&[s]);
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
        let compiled = compile_module(&wide_m, &ctx).expect("V256/V512 must compile via multi-chunk NEON");
        assert!(!compiled.functions[0].bytes.is_empty());
    }
    {
        let mut fp16_m = Module::new(target);
        let sig = Signature::new(vec![TypeId::V128_F16], vec![TypeId::V128_F16], cc);
        let fid = fp16_m.define_function("pass_fp16", sig, Some(darwin_meta(Arm64Features::apple_silicon())));
        let mut b = FunctionBuilder::new(fp16_m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.param(0);
        b.ret(&[p]);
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
        let compiled = compile_module(&fp16_m, &ctx).expect("V128_F16 must compile via Q-register ABI");
        assert!(!compiled.functions[0].bytes.is_empty());
    }
}

// ---------------------------------------------------------------------------
// 2. Shuffles: zip1, ext, general 1-reg tbl & 2-reg tbl (consecutive pair)
// ---------------------------------------------------------------------------

#[test]
fn neon_shuffles_zip_ext_and_tbl2() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    let sig = Signature::new(
        vec![TypeId::V128_I32, TypeId::V128_I32],
        vec![TypeId::V128_I32],
        cc,
    );
    let fid = m.define_function("shuffles", sig, Some(darwin_meta(Arm64Features::apple_silicon())));
    let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
    let bb = b.create_block();
    b.switch_to_block(bb);
    let x = b.param(0);
    let y = b.param(1);

    // zip1: [0, 4, 1, 5]
    let z1 = b.vec_shuffle(x, y, &[0, 4, 1, 5]);
    // ext: [1, 2, 3, 4]
    let ex = b.vec_shuffle(z1, y, &[1, 2, 3, 4]);
    // general 2-reg tbl: [7, 0, 5, 2]
    let t2 = b.vec_shuffle(ex, y, &[7, 0, 5, 2]);
    b.ret(&[t2]);

    let compiled = compile_mod(&m, false, 0);
    let ws = words(&compiled.functions[0].bytes);

    // `zip1 vd.4s, vn.4s, vm.4s`: 0x4E80_3800 mask 0xFFE0_FC00
    assert!(
        ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E80_3800),
        "expected zip1.4s in {ws:#x?}"
    );
    // `ext vd.16b, vn.16b, vm.16b, #4`: 0x6E00_2000 mask 0xFFE0_FC00
    assert!(
        ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6E00_2000),
        "expected ext.16b #4 in {ws:#x?}"
    );
    // `tbl vd.16b, {vn.16b, vn+1.16b}, vm.16b`: Q=1, len=0b01 (2 regs), op=0 -> 0x4E00_2000 mask 0xFFE0_FC00
    assert!(
        ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E00_2000),
        "expected 2-reg tbl in {ws:#x?}"
    );
}

// ---------------------------------------------------------------------------
// 3. DotProd: native `sdot`/`udot` vs baseline ARMv8.0 NEON fallback
// ---------------------------------------------------------------------------

#[test]
fn neon_dotprod_native_vs_baseline_fallback() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = CallingConv::Aapcs64;

    let build = |dotprod: bool| -> Vec<u32> {
        let mut feats = Arm64Features::baseline();
        feats.dotprod = dotprod;
        let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
        meta.calling_conv = cc;

        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::V128_I32, TypeId::V128_I8, TypeId::V128_I8],
            vec![TypeId::V128_I32],
            cc,
        );
        let fid = m.define_function("dots", sig, Some(meta));
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let acc = b.param(0);
        let a = b.param(1);
        let c = b.param(2);
        let d1 = b.vec_sdot(Some(acc), a, c);
        let d2 = b.vec_udot(None, a, c);
        let out = b.add(d1, d2);
        b.ret(&[out]);

        let compiled = compile_mod(&m, false, 0);
        words(&compiled.functions[0].bytes)
    };

    let native_ws = build(true);
    // `sdot vd.4s, vn.16b, vm.16b`: Q=1, U=0 -> 0x4E80_9400 (mask 0xFFE0_FC00)
    // `udot vd.4s, vn.16b, vm.16b`: Q=1, U=1 -> 0x6E80_9400 (mask 0xFFE0_FC00)
    assert!(
        native_ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E80_9400),
        "expected native sdot.4s in {native_ws:#x?}"
    );
    assert!(
        native_ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6E80_9400),
        "expected native udot.4s in {native_ws:#x?}"
    );

    let fallback_ws = build(false);
    assert!(
        !fallback_ws
            .iter()
            .any(|&w| (w & 0xDFE0_FC00) == 0x4E80_9400),
        "baseline ARMv8.0 fallback must not emit sdot/udot"
    );
    // Baseline fallback must use widening `sxtl`/`uxtl` (`sshll`/`ushll #0`) and `addp.4s`.
    // `addp vd.4s, vn.4s, vm.4s`: Q=1, U=0, size=10, opcode=10111 -> 0x4EA0_BC00 (mask 0xFFE0_FC00)
    assert!(
        fallback_ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4EA0_BC00),
        "expected addp.4s in baseline DotProd fallback: {fallback_ws:#x?}"
    );
}

// ---------------------------------------------------------------------------
// 4. Movemask: exact (`addv`/`addp`) AND fast 4-bit-per-lane `shrn` nibble pattern
// ---------------------------------------------------------------------------

#[test]
fn neon_movemask_exact_and_shrn_fast_path() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;

    // 4a. Exact movemasks across v16i8, v8i16, v4i32, v2i64.
    {
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![
                TypeId::V128_I8,
                TypeId::V128_I16,
                TypeId::V128_I32,
                TypeId::V128_I64,
            ],
            vec![TypeId::I64],
            cc,
        );
        let fid = m.define_function("movemask_exact", sig, Some(darwin_meta(Arm64Features::apple_silicon())));
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let m8 = b.vec_movemask(b.param(0), TypeId::I32);
        let m16 = b.vec_movemask(b.param(1), TypeId::I32);
        let m32 = b.vec_movemask(b.param(2), TypeId::I32);
        let m64 = b.vec_movemask(b.param(3), TypeId::I64);
        let s0 = b.add(m8, m16);
        let s1 = b.add(s0, m32);
        let s1_64 = b.cast(Opcode::ZExt, s1, TypeId::I64);
        let out = b.add(s1_64, m64);
        b.ret(&[out]);

        let compiled = compile_mod(&m, false, 0);
        let ws = words(&compiled.functions[0].bytes);
        // `addp.16b`: 0x4E20_BC00 (mask 0xFFE0_FC00)
        assert!(
            ws.iter().filter(|&&w| (w & 0xFFE0_FC00) == 0x4E20_BC00).count() >= 3,
            "expected 3x addp.16b for exact v16i8 movemask"
        );
        // `addv.8h`: 0x4E71_B800 (mask 0xFFFF_FC00)
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4E71_B800),
            "expected addv.8h for exact v8i16 movemask"
        );
        // `addv.4s`: 0x4EB1_B800 (mask 0xFFFF_FC00)
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4EB1_B800),
            "expected addv.4s for exact v4i32 movemask"
        );
    }

    // 4b. Fast `shrn` nibble pattern for `ICmp(Ne, VecMovemask(ICmp(Eq, v, needle)), 0)`
    //     and `Ctz(VecMovemask(ICmp(Eq, v, needle)))`.
    {
        let mut m = Module::new(target);

        let sig_nz = Signature::new(vec![TypeId::V128_I8, TypeId::V128_I8], vec![TypeId::I1], cc);
        let fid_nz = m.define_function("shrn_any_match", sig_nz, Some(darwin_meta(Arm64Features::apple_silicon())));
        {
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid_nz).unwrap());
            let bb = b.create_block();
            b.switch_to_block(bb);
            let cmp = b.icmp(ICmpPred::Eq, b.param(0), b.param(1));
            let mm = b.vec_movemask(cmp, TypeId::I32);
            let z = b.const_int(TypeId::I32, 0);
            let nz = b.icmp(ICmpPred::Ne, mm, z);
            b.ret(&[nz]);
        }

        let sig_ctz = Signature::new(vec![TypeId::V128_I8, TypeId::V128_I8], vec![TypeId::I32], cc);
        let fid_ctz = m.define_function("shrn_first_match", sig_ctz, Some(darwin_meta(Arm64Features::apple_silicon())));
        {
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid_ctz).unwrap());
            let bb = b.create_block();
            b.switch_to_block(bb);
            let cmp = b.icmp(ICmpPred::Eq, b.param(0), b.param(1));
            let mm = b.vec_movemask(cmp, TypeId::I32);
            let idx = b.unop(Opcode::Ctz, InstFlags::NONE, mm);
            b.ret(&[idx]);
        }

        let compiled = compile_mod(&m, false, 0);
        // `shrn vd.8b, vn.8h, #4`: Q=0, U=0, immhb=12 (0x0C), opcode=10000 -> 0x0F0C_8400 (mask 0xFFFF_FC00)
        for cf in &compiled.functions {
            let ws = words(&cf.bytes);
            assert!(
                ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x0F0C_8400),
                "expected `shrn vd.8b, vn.8h, #4` fast-path in {ws:#x?}"
            );
            assert!(
                !ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E20_BC00),
                "shrn fast-path must avoid addp.16b"
            );
        }
        // `shrn_first_match` must emit `rbit x`, `clz x`, and `lsr x, #2`.
        let ctz_ws = words(&compiled.functions[1].bytes);
        assert!(
            ctz_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0xDAC0_0000),
            "expected rbit x in shrn_first_match: {ctz_ws:#x?}"
        );
        assert!(
            ctz_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0xDAC0_1000),
            "expected clz x in shrn_first_match: {ctz_ws:#x?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. V128 call clobbering (`v8..=v15` never preserved across calls for V128)
// ---------------------------------------------------------------------------

#[test]
fn neon_v128_clobbers_v8_to_v15_across_calls() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let ext_id = m.declare_extern_func("external_barrier", ext_sig);

    let sig = Signature::new(
        vec![TypeId::PTR, TypeId::V128_I32, TypeId::V128_I32],
        vec![TypeId::V128_I32],
        cc,
    );
    let fid = m.define_function(
        "v128_across_call",
        sig,
        Some(darwin_meta(Arm64Features::apple_silicon())),
    );
    let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
    let bb = b.create_block();
    b.switch_to_block(bb);
    let p = b.param(0);
    let a = b.param(1);
    let c = b.param(2);

    // Create 10 distinct V128 values all live across an external call.
    let mut vs = Vec::new();
    let mut cur = a;
    for i in 0..10i64 {
        let off = b.const_int(TypeId::I64, (i * 16) as u128);
        let ptr_i = b.ptr_offset(p, off);
        let ld = b.load(ptr_i, TypeId::V128_I32, 16);
        cur = b.add(cur, ld);
        vs.push(cur);
    }
    let k = b.const_int(TypeId::I64, 42);
    let _ = b.call(ext_id, &[k], TypeId::I64, None, None);
    let mut acc = c;
    for v in vs {
        acc = b.add(acc, v);
    }
    b.ret(&[acc]);

    // `compile_mod` runs with `verify_regalloc: true`, proving no `v8..=v15` was kept live across `bl`.
    let compiled = compile_mod(&m, false, 0);
    let ws = words(&compiled.functions[0].bytes);
    // Must spill/reload 128-bit `q` registers (`str q` = 0x3D80_0000 / `ldr q` = 0x3DC0_0000, scaled).
    assert!(
        ws.iter().any(|&w| (w & 0xFFC0_0000) == 0x3D80_0000),
        "expected 128-bit q-register spill across call"
    );
    assert!(
        ws.iter().any(|&w| (w & 0xFFC0_0000) == 0x3DC0_0000),
        "expected 128-bit q-register reload across call"
    );
}

// ---------------------------------------------------------------------------
// 6. Frameless leaf frames (0-inst prologue + small-local leaf) across Mach-O, ELF64, COFF
// ---------------------------------------------------------------------------

#[test]
fn frameless_leaf_frames_all_platforms() {
    let targets = [
        ("aarch64-apple-darwin", CallingConv::AppleAapcs64, Arm64Features::apple_silicon()),
        ("aarch64-unknown-linux-gnu", CallingConv::Aapcs64, Arm64Features::baseline()),
        ("aarch64-pc-windows-msvc", CallingConv::Aapcs64, Arm64Features::baseline()),
    ];

    for (triple, cc, feats) in targets {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = Module::new(target);

        // 6a. Zero-local leaf: `fn add2(x: i64, y: i64) -> i64 { x + y }`
        {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], cc);
            let fid = m.define_function("leaf_zero", sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let bb = b.create_block();
            b.switch_to_block(bb);
            let sum = b.add(b.param(0), b.param(1));
            b.ret(&[sum]);
        }

        // 6b. Small-local leaf (16B stack slot + 9th integer arg from `InArg` via `sp + locals_size`)
        {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(vec![TypeId::I64; 9], vec![TypeId::I64], cc);
            let fid = m.define_function("leaf_small_local", sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let slot = b.create_slot(16, 8);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let ptr = b.addr_of_slot(slot);
            b.store(ptr, b.param(8), 8);
            let v = b.load(ptr, TypeId::I64, 8);
            let out = b.add(v, b.param(0));
            b.ret(&[out]);
        }

        let (compiled, obj_bytes) = compile_and_write_obj(&m, false);
        let parsed = object::File::parse(&*obj_bytes).expect("object must parse cleanly");
        assert!(parsed.sections().count() > 0);

        // Zero-local leaf: NO `stp x29, x30`, NO `sub sp`, just `add` + `ret` (8 bytes)!
        let z_ws = words(&compiled.functions[0].bytes);
        assert_eq!(
            z_ws.len(),
            2,
            "zero-local leaf on {triple} should be 2 instructions (add + ret), got {z_ws:#x?}"
        );
        assert_eq!(z_ws[1], 0xD65F_03C0, "must end with ret");

        // Small-local leaf: starts with `sub sp, sp, #16` (0xD100_43FF), ends with `add sp, sp, #16` (0x9100_43FF) + `ret`!
        let s_ws = words(&compiled.functions[1].bytes);
        assert_eq!(
            s_ws[0], 0xD100_43FF,
            "small-local leaf on {triple} must start with `sub sp, sp, #16`, got {s_ws:#x?}"
        );
        assert_eq!(
            s_ws[s_ws.len() - 2],
            0x9100_43FF,
            "small-local leaf on {triple} must restore sp with `add sp, sp, #16`"
        );
        assert_eq!(s_ws[s_ws.len() - 1], 0xD65F_03C0);
        // Must NOT contain `stp x29, x30` (pre-index 0xA9BF_7BFD or signed-offset 0xA900_7BFD).
        assert!(!s_ws.iter().any(|&w| w == 0xA9BF_7BFD || (w & 0xFFC0_7FFF) == 0xA900_7BFD));

        // Verify platform-specific frameless unwind records.
        match triple {
            "aarch64-apple-darwin" => {
                match compiled.functions[0].unwind {
                    UnwindRecord::MachoCompact { encoding, .. } => {
                        assert_eq!(encoding & UNWIND_ARM64_MODE_MASK, UNWIND_ARM64_MODE_FRAMELESS);
                        assert_eq!(encoding, UNWIND_ARM64_MODE_FRAMELESS);
                    }
                    ref other => panic!("expected MachoCompact, got {other:?}"),
                }
                match compiled.functions[1].unwind {
                    UnwindRecord::MachoCompact { encoding, .. } => {
                        assert_eq!(encoding, UNWIND_ARM64_MODE_FRAMELESS | (1 << 12));
                    }
                    ref other => panic!("expected MachoCompact, got {other:?}"),
                }
            }
            "aarch64-unknown-linux-gnu" => {
                match &compiled.functions[0].unwind {
                    UnwindRecord::DwarfCfi { cfi_ops, .. } => assert!(cfi_ops.is_empty()),
                    other => panic!("expected DwarfCfi, got {other:?}"),
                }
                match &compiled.functions[1].unwind {
                    UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                        assert_eq!(
                            cfi_ops,
                            &vec![CfiOp::AdvanceLoc(4), CfiOp::DefCfaOffset(16)]
                        );
                    }
                    other => panic!("expected DwarfCfi, got {other:?}"),
                }
            }
            "aarch64-pc-windows-msvc" => {
                match &compiled.functions[1].unwind {
                    UnwindRecord::WinArm64Unwind {
                        packed_or_xdata:
                            WinArm64UnwindData::Extended {
                                unwind_codes,
                                epilog_scopes,
                                ..
                            },
                        ..
                    } => {
                        // alloc_s(16B = 1 unit) = 0x01, END = 0xE4
                        assert_eq!(unwind_codes, &vec![0x01, 0xE4]);
                        assert_eq!(epilog_scopes.len(), 1);
                    }
                    other => panic!("expected WinArm64Unwind Extended, got {other:?}"),
                }
            }
            _ => unreachable!(),
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Callee-saved shrink-wrapping + DWARF CFI (`RememberState` / `RestoreState`)
// ---------------------------------------------------------------------------

#[test]
fn callee_saved_shrink_wrapping_macho_and_elf() {
    for (triple, cc, feats) in [
        ("aarch64-apple-darwin", CallingConv::AppleAapcs64, Arm64Features::apple_silicon()),
        ("aarch64-unknown-linux-gnu", CallingConv::Aapcs64, Arm64Features::baseline()),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = Module::new(target);

        let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let slow_fn = m.declare_extern_func("slow_helper", ext_sig);

        let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
        meta.calling_conv = cc;
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function("fast_guard", sig, Some(meta));
        {
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let entry = b.create_block();
            let fast_ret = b.create_block();
            let slow = b.create_block();

            b.switch_to_block(entry);
            let x = b.param(0);
            let zero = b.const_int(TypeId::I64, 0);
            let is_zero = b.icmp(ICmpPred::Eq, x, zero);
            b.branch(is_zero, fast_ret, slow);

            b.switch_to_block(fast_ret);
            let zret = b.const_int(TypeId::I64, 0);
            b.ret(&[zret]);

            b.switch_to_block(slow);
            // `r1..=r4` are live across subsequent calls only inside `slow`, so 4 callee-saved
            // registers (`x19..=x22`, `csr_size == 32`) are needed strictly in `slow` (never in
            // `entry` or `fast_ret`), meeting the shrink-wrap profitability threshold.
            let r1 = b.call(slow_fn, &[x], TypeId::I64, None, None).unwrap();
            let r2 = b.call(slow_fn, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = b.call(slow_fn, &[r2], TypeId::I64, None, None).unwrap();
            let r4 = b.call(slow_fn, &[r3], TypeId::I64, None, None).unwrap();
            let r5 = b.call(slow_fn, &[r4], TypeId::I64, None, None).unwrap();
            let s1 = b.add(r1, r2);
            let s2 = b.add(r3, r4);
            let s3 = b.add(s1, s2);
            let out = b.add(s3, r5);
            b.ret(&[out]);
        }

        let (compiled, obj_bytes) = compile_and_write_obj(&m, false);
        let parsed = object::File::parse(&*obj_bytes).expect("shrink-wrapped object must parse");
        assert!(parsed.sections().count() > 0);

        let ws = words(&compiled.functions[0].bytes);
        // `stp x29, x30, [sp, #-16]!` (0xA9BF_7BFD) or parallel `stp x29, x30, [sp, #off]` (0xA900_7BFD mask).
        let first_stp = ws
            .iter()
            .position(|&w| w == 0xA9BF_7BFD || (w & 0xFFC0_7FFF) == 0xA900_7BFD)
            .expect("slow path must emit stp x29, x30");
        assert!(
            first_stp > 0,
            "shrink-wrapped entry block 0 must NOT start with stp x29, x30: {ws:#x?}"
        );
        // Fast-path early `ret` must occur without saving `x29`/`x30`.
        let ret_count = ws.iter().filter(|&&w| w == 0xD65F_03C0).count();
        assert_eq!(ret_count, 2, "expected both fast-path and slow-path ret");

        // Verify DWARF CFI with `RememberState` and `RestoreState`.
        let cfi = match (&compiled.functions[0].unwind, triple) {
            (
                UnwindRecord::MachoCompact {
                    encoding,
                    fallback_cfi: Some(ops),
                    ..
                },
                "aarch64-apple-darwin",
            ) => {
                assert_eq!(*encoding, UNWIND_ARM64_MODE_DWARF);
                ops
            }
            (UnwindRecord::DwarfCfi { cfi_ops, .. }, "aarch64-unknown-linux-gnu") => cfi_ops,
            (other, _) => panic!("unexpected unwind record for {triple}: {other:?}"),
        };
        assert!(
            cfi.contains(&CfiOp::RememberState) && cfi.contains(&CfiOp::RestoreState),
            "shrink-wrapped CFI on {triple} must use RememberState/RestoreState: {cfi:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. Bottom-up DAG folding: `ubfx`, `sbfx`, `bfi`, `extr`, and `ccmp`
// ---------------------------------------------------------------------------

#[test]
fn dag_folding_bitfields_and_ccmp() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    // 8a. Bitfields: ubfx, sbfx, bfi, extr
    {
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            cc,
        );
        let fid = m.define_function(
            "bitfields",
            sig,
            Some(darwin_meta(Arm64Features::apple_silicon())),
        );
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let x = b.param(0);
        let y = b.param(1);
        let z = b.param(2);

        // ubfx: (x >> 5) & 0x3f (lsb=5, width=6)
        let k5 = b.const_int(TypeId::I64, 5);
        let k3f = b.const_int(TypeId::I64, 0x3f);
        let x_shr = b.binop(Opcode::LShr, InstFlags::NONE, x, k5);
        let u = b.binop(Opcode::And, InstFlags::NONE, x_shr, k3f);

        // sbfx: (x << 10) >>s 18 (lsb=8, width=46)
        let k10 = b.const_int(TypeId::I64, 10);
        let k18 = b.const_int(TypeId::I64, 18);
        let x_shl = b.binop(Opcode::Shl, InstFlags::NONE, x, k10);
        let s = b.binop(Opcode::AShr, InstFlags::NONE, x_shl, k18);

        // bfi: (y & ~0xff00) | ((z << 8) & 0xff00) (lsb=8, width=8)
        let kinv = b.const_int(TypeId::I64, !0xff00u64 as u128);
        let kmask = b.const_int(TypeId::I64, 0xff00);
        let k8 = b.const_int(TypeId::I64, 8);
        let lhs_bfi = b.binop(Opcode::And, InstFlags::NONE, y, kinv);
        let sh_z = b.binop(Opcode::Shl, InstFlags::NONE, z, k8);
        let rhs_bfi = b.binop(Opcode::And, InstFlags::NONE, sh_z, kmask);
        let bf = b.binop(Opcode::Or, InstFlags::NONE, lhs_bfi, rhs_bfi);

        // extr: (y << 52) | (z >> 12) (lsb=12)
        let k52 = b.const_int(TypeId::I64, 52);
        let k12 = b.const_int(TypeId::I64, 12);
        let y_shl = b.binop(Opcode::Shl, InstFlags::NONE, y, k52);
        let z_shr = b.binop(Opcode::LShr, InstFlags::NONE, z, k12);
        let ex = b.binop(Opcode::Or, InstFlags::NONE, y_shl, z_shr);

        let us = b.add(u, s);
        let bfe = b.add(bf, ex);
        let out = b.add(us, bfe);
        b.ret(&[out]);
    }

    // 8b. Multi-condition `ccmp`: both `And` (fused into Branch) and `Or` (into cset)
    {
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            cc,
        );
        let fid = m.define_function(
            "ccmp_fusion",
            sig,
            Some(darwin_meta(Arm64Features::apple_silicon())),
        );
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let entry = b.create_block();
        let yes = b.create_block();
        let no = b.create_block();

        b.switch_to_block(entry);
        let (a0, a1, a2, a3) = (b.param(0), b.param(1), b.param(2), b.param(3));
        let c1 = b.icmp(ICmpPred::Eq, a0, a1);
        let c2 = b.icmp(ICmpPred::Slt, a2, a3);
        let both = b.binop(Opcode::And, InstFlags::NONE, c1, c2);
        b.branch(both, yes, no);

        b.switch_to_block(yes);
        let k10 = b.const_int(TypeId::I64, 10);
        let c3 = b.icmp(ICmpPred::Ne, a0, k10);
        let c4 = b.icmp(ICmpPred::Sge, a2, k10);
        let either = b.binop(Opcode::Or, InstFlags::NONE, c3, c4);
        let ext = b.cast(Opcode::ZExt, either, TypeId::I64);
        b.ret(&[ext]);

        b.switch_to_block(no);
        let z = b.const_int(TypeId::I64, 0);
        b.ret(&[z]);
    }

    let compiled = compile_mod(&m, false, 0);

    let bf_ws = words(&compiled.functions[0].bytes);
    // `ubfx xD, xN, #5, #6`: sf=1, opc=10, N=1, immr=5, imms=10 -> 0xD345_2800 (mask 0xFFFF_FC00)
    assert!(
        bf_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0xD345_2800),
        "expected ubfx #5, #6 in {bf_ws:#x?}"
    );
    // `sbfx xD, xN, #8, #46`: sf=1, opc=00, N=1, immr=8, imms=53 -> 0x9348_D400 (mask 0xFFFF_FC00)
    assert!(
        bf_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x9348_D400),
        "expected sbfx #8, #46 in {bf_ws:#x?}"
    );
    // `bfi xD, xN, #8, #8`: sf=1, opc=01, N=1, immr=56, imms=7 -> 0xB378_1C00 (mask 0xFFFF_FC00)
    assert!(
        bf_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0xB378_1C00),
        "expected bfi #8, #8 in {bf_ws:#x?}"
    );
    // `extr xD, xN, xM, #12`: sf=1, op21=00, N=1, imms=12 -> 0x93C0_3000 (mask 0xFFE0_FC00)
    assert!(
        bf_ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x93C0_3000),
        "expected extr #12 in {bf_ws:#x?}"
    );

    let cc_ws = words(&compiled.functions[1].bytes);
    // `ccmp` (64-bit reg or imm): sf=1, op=1, S=1, 11010010 -> 0xFA40_0000 (mask 0xFFE0_0410)
    let ccmp_count = cc_ws
        .iter()
        .filter(|&&w| (w & 0xFFE0_0410) == 0xFA40_0000)
        .count();
    assert_eq!(
        ccmp_count, 2,
        "expected 2 ccmp instructions (1 for And-branch, 1 for Or-cset) in {cc_ws:#x?}"
    );
}

// ---------------------------------------------------------------------------
// 9. Post-index writeback fusion: intra-block AND cross-branch
// ---------------------------------------------------------------------------

#[test]
fn post_index_writeback_intra_block_and_cross_branch() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    // 9a. Intra-block: `fn step(p: ptr, out: ptr) -> ptr { let v = *p; let p2 = p + 8; *out = v; p2 }`
    {
        let sig = Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![TypeId::PTR], cc);
        let fid = m.define_function(
            "post_index_intra",
            sig,
            Some(darwin_meta(Arm64Features::apple_silicon())),
        );
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.param(0);
        let out = b.param(1);
        let v = b.load(p, TypeId::I64, 8);
        let k8 = b.const_int(TypeId::I64, 8);
        let p2 = b.ptr_offset(p, k8);
        b.store(out, v, 8);
        b.ret(&[p2]);
    }

    // 9b. Cross-branch: B0 loads `*p`, branches on `v != 0` to B1 vs B2,
    //     BOTH B1 and B2 begin with `p2 = p + 8` and return `p2` (with different side store).
    {
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![TypeId::PTR],
            cc,
        );
        let fid = m.define_function(
            "post_index_cross_branch",
            sig,
            Some(darwin_meta(Arm64Features::apple_silicon())),
        );
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let b0 = b.create_block();
        let b1 = b.create_block();
        let b2 = b.create_block();

        b.switch_to_block(b0);
        let p = b.param(0);
        let out1 = b.param(1);
        let out2 = b.param(2);
        let v = b.load(p, TypeId::I64, 8);
        let zero = b.const_int(TypeId::I64, 0);
        let nz = b.icmp(ICmpPred::Ne, v, zero);
        b.branch(nz, b1, b2);

        b.switch_to_block(b1);
        let k8_1 = b.const_int(TypeId::I64, 8);
        let p_b1 = b.ptr_offset(p, k8_1);
        b.store(out1, v, 8);
        b.ret(&[p_b1]);

        b.switch_to_block(b2);
        let k8_2 = b.const_int(TypeId::I64, 8);
        let p_b2 = b.ptr_offset(p, k8_2);
        b.store(out2, v, 8);
        b.ret(&[p_b2]);
    }

    let compiled = compile_mod(&m, false, 0);

    // `ldr xT, [xN], #8`: size=11, V=0, opc=01, imm9=8, idx=01 -> 0xF840_8400 (mask 0xFFFF_FC00)
    let intra_ws = words(&compiled.functions[0].bytes);
    assert!(
        intra_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0xF840_8400),
        "expected intra-block `ldr xT, [xN], #8` in {intra_ws:#x?}"
    );
    // Must not also have a redundant `add x0, x0, #8` (0x9100_2000).
    assert!(
        !intra_ws.contains(&0x9100_2000),
        "intra-block post-index fusion must eliminate `add x0, x0, #8`"
    );

    let cross_ws = words(&compiled.functions[1].bytes);
    assert!(
        cross_ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0xF840_8400),
        "expected cross-branch `ldr xT, [xN], #8` in {cross_ws:#x?}"
    );
    assert!(
        !cross_ws.contains(&0x9100_2000),
        "cross-branch post-index fusion must eliminate duplicate `add x0, x0, #8` in both branches"
    );
}

// ---------------------------------------------------------------------------
// 10. `JitPatchBundle` roundtrip & patchable entry (`>= 4` bytes)
// ---------------------------------------------------------------------------

#[test]
fn jit_patch_bundle_roundtrip_and_patchable_entry() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let ext_id = m.declare_extern_func("jit_ext_fn", ext_sig);

    let helper_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let helper_id = m.define_function(
        "jit_helper",
        helper_sig,
        Some(darwin_meta(Arm64Features::apple_silicon())),
    );
    {
        let mut b = FunctionBuilder::new(m.defined_func_mut(helper_id).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let one = b.const_int(TypeId::I64, 1);
        let out = b.add(b.param(0), one);
        b.ret(&[out]);
    }

    let data_id = m.add_data_object("jit_table", 8, DataSection::Rodata, vec![0u8; 8]);
    m.data_objects[data_id.index()].relocs.push(DataReloc {
        offset: 0,
        target: GlobalRef::Func(helper_id),
        addend: 0,
        kind: DataRelocKind::AbsPtr,
    });

    let entry_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
    let entry_id = m.define_function(
        "jit_entry",
        entry_sig,
        Some(darwin_meta(Arm64Features::apple_silicon())),
    );
    {
        let mut b = FunctionBuilder::new(m.defined_func_mut(entry_id).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let tbl = b.addr_of_data(data_id);
        let fp = b.load(tbl, TypeId::PTR, 8);
        let _ = b.call(helper_id, &[b.param(0)], TypeId::I64, None, None);
        let r = b.call(ext_id, &[b.param(0)], TypeId::I64, None, None).unwrap();
        let fp_i = b.cast(Opcode::PtrToInt, fp, TypeId::I64);
        let out = b.add(r, fp_i);
        b.ret(&[out]);
    }

    verify_module(&m).expect("JIT module must verify");
    let nf = m.func_index.len() as u32;
    let nd = m.data_objects.len() as u32;
    let func_syms: Vec<SymRef> = (0..nf).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..nd).map(|i| SymRef(nf + i)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[],
        first_free_sym: nf + nd,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };

    let bundle_bytes = compile_module_to_jit_bundle(&m, &ctx).expect("bundle build must succeed");
    let parsed = parse_jit_patch_bundle(&bundle_bytes).expect("WJ1 bundle must parse cleanly");

    assert_eq!(parsed.functions.len(), 2);
    assert_eq!(parsed.datas.len(), 1);
    assert_eq!(parsed.external_symbols, vec!["jit_ext_fn"]);
    for f in &parsed.functions {
        assert!(f.code.len() >= 4, "every function must be patchable (>= 4B)");
        assert!(f.exported);
    }
    assert_eq!(parsed.datas[0].relocations.len(), 1);
    assert_eq!(
        parsed.datas[0].relocations[0].target,
        ParsedRelocationTarget::Function(0)
    );
    let entry_fn = &parsed.functions[1];
    assert_eq!(entry_fn.name, "jit_entry");
    assert!(
        entry_fn.relocations.iter().any(|r| {
            r.kind == JitRelocationKind::Arm64Call26
                && r.target == ParsedRelocationTarget::Function(0)
        }),
        "expected internal call relocation to jit_helper"
    );
    assert!(
        entry_fn.relocations.iter().any(|r| {
            r.kind == JitRelocationKind::Arm64Call26
                && r.target == ParsedRelocationTarget::External(0)
        }),
        "expected external call relocation to jit_ext_fn"
    );
    assert!(
        entry_fn
            .relocations
            .iter()
            .any(|r| r.target == ParsedRelocationTarget::Data(0)),
        "expected data relocation to jit_table"
    );
}

// ---------------------------------------------------------------------------
// 11. `-Os`/`-Oz` post-emission tail outlining on Mach-O & ELF64
// ---------------------------------------------------------------------------

#[test]
fn size_opt_tail_outlining_macho_and_elf() {
    for (triple, cc, feats) in [
        ("aarch64-apple-darwin", CallingConv::AppleAapcs64, Arm64Features::apple_silicon()),
        ("aarch64-unknown-linux-gnu", CallingConv::Aapcs64, Arm64Features::baseline()),
    ] {
        let target = TargetSpec::parse(triple).unwrap();
        let mut m = Module::new(target);

        let helper_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
        let work_fn = m.declare_extern_func("outline_work", helper_sig);
        let panic_sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![], cc);
        let panic_fn = m.declare_extern_func("outline_panic", panic_sig);

        // 4 functions sharing an identical multi-instruction epilogue (restoring 2+ CSR pairs + fp/lr + ret).
        for k in 0..4u64 {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                cc,
            );
            let fid = m.define_function(format!("epil_fn_{k}"), sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (p0, p1, p2, p3) = (b.param(0), b.param(1), b.param(2), b.param(3));
            let c = b.const_int(TypeId::I64, (k + 1) as u128);
            let arg = b.add(p0, c);
            let r = b.call(work_fn, &[arg], TypeId::I64, None, None).unwrap();
            let s1 = b.add(r, p1);
            let s2 = b.add(p2, p3);
            let s = b.add(s1, s2);
            b.ret(&[s]);
        }

        // 4 functions sharing an identical noreturn panic tail (`mov x0, #7; mov x1, #9; bl outline_panic; brk #1`).
        for k in 0..4u64 {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
            let fid = m.define_function(format!("panic_fn_{k}"), sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let entry = b.create_block();
            let ok_bb = b.create_block();
            let fail_bb = b.create_block();

            b.switch_to_block(entry);
            // Call `work_fn` in entry so the function uses a normal entry prologue (not shrink-wrapped).
            let val = b.call(work_fn, &[b.param(0)], TypeId::I64, None, None).unwrap();
            let lim = b.const_int(TypeId::I64, (10 + k) as u128);
            let oob = b.icmp(ICmpPred::Uge, val, lim);
            // Put `fail_bb` as the trailing cold block of the function.
            b.branch(oob, fail_bb, ok_bb);

            b.switch_to_block(ok_bb);
            b.ret(&[val]);

            b.switch_to_block(fail_bb);
            let a0 = b.const_int(TypeId::I64, 7);
            let a1 = b.const_int(TypeId::I64, 9);
            let _ = b.call(panic_fn, &[a0, a1], TypeId::VOID, None, None);
            b.trap(TrapCode::BoundsCheck);
        }

        let no_outline = compile_mod(&m, false, 0);
        let (outlined, obj_bytes) = compile_and_write_obj(&m, true);

        let total_before: usize = no_outline.functions.iter().map(|f| f.bytes.len()).sum();
        let total_after: usize = outlined.functions.iter().map(|f| f.bytes.len()).sum::<usize>()
            + outlined
                .outlined_functions
                .iter()
                .map(|o| o.bytes.len())
                .sum::<usize>();

        assert!(
            !outlined.outlined_functions.is_empty(),
            "expected outlined helper functions on {triple}"
        );
        assert!(
            outlined
                .outlined_functions
                .iter()
                .any(|o| o.name == "__wz_epil_0"),
            "expected __wz_epil_0 on {triple}: {:?}",
            outlined
                .outlined_functions
                .iter()
                .map(|o| &o.name)
                .collect::<Vec<_>>()
        );
        assert!(
            outlined
                .outlined_functions
                .iter()
                .any(|o| o.name == "__wz_out_0"),
            "expected __wz_out_0 on {triple}: {:?}",
            outlined
                .outlined_functions
                .iter()
                .map(|o| &o.name)
                .collect::<Vec<_>>()
        );
        assert!(
            total_after < total_before,
            "tail outlining on {triple} must strictly reduce total code size ({total_after} < {total_before})"
        );

        // Verify valid Mach-O / ELF64 object file containing the outlined symbols.
        let parsed = object::File::parse(&*obj_bytes).expect("outlined object must parse cleanly");
        assert!(parsed.sections().count() > 0);
    }
}

// ---------------------------------------------------------------------------
// 12. Audit Part B regression tests (BUG 1..=4)
// ---------------------------------------------------------------------------

#[test]
fn neon_shrn_ctz_zero_mask_width_fixup() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    for (name, res_ty) in [
        ("shrn_ctz_i32", TypeId::I32),
        ("shrn_ctz_i64", TypeId::I64),
        ("shrn_ctz_i16", TypeId::I16),
    ] {
        let sig = Signature::new(vec![TypeId::V128_I8, TypeId::V128_I8], vec![res_ty], cc);
        let fid = m.define_function(name, sig, Some(darwin_meta(Arm64Features::apple_silicon())));
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let cmp = b.icmp(ICmpPred::Eq, b.param(0), b.param(1));
        let mm = b.vec_movemask(cmp, res_ty);
        let idx = b.unop(Opcode::Ctz, InstFlags::NONE, mm);
        b.ret(&[idx]);
    }

    let compiled = compile_mod(&m, false, 0);

    // `cmp xN, #0`: `subs xzr, xN, #0` -> 0xF100_001F (mask 0xFFFF_FC1F)
    let is_cmp_x_zero = |w: u32| (w & 0xFFFF_FC1F) == 0xF100_001F;
    // `csel xD, xN, xM, eq`: sf=1, op=0, S=0, 11010100, rm, cond=0000, o2=0, rn, rd -> 0x9A80_0000 (mask 0xFFE0_FC00)
    let is_csel_x_eq = |w: u32| (w & 0xFFE0_FC00) == 0x9A80_0000;
    // `movz wD/xD, #imm16`: (w & 0x7FE0_0000) == 0x5280_0000 && ((w >> 5) & 0xffff) == imm
    let is_movz_imm = |w: u32, imm: u32| (w & 0x7FE0_0000) == 0x5280_0000 && ((w >> 5) & 0xffff) == imm;

    // I32: must emit `cmp x, #0` + `csel ..., eq` selecting `32` on zero mask.
    let ws32 = words(&compiled.functions[0].bytes);
    assert!(ws32.iter().any(|&w| is_cmp_x_zero(w)), "expected `cmp x, #0` in shrn_ctz_i32: {ws32:#x?}");
    assert!(ws32.iter().any(|&w| is_csel_x_eq(w)), "expected `csel x, k32, idx, eq` in shrn_ctz_i32: {ws32:#x?}");
    assert!(ws32.iter().any(|&w| is_movz_imm(w, 32)), "expected `#32` constant in shrn_ctz_i32: {ws32:#x?}");

    // I64: must emit `cmp x, #0` + `csel ..., eq` selecting `64` on zero mask.
    let ws64 = words(&compiled.functions[1].bytes);
    assert!(ws64.iter().any(|&w| is_cmp_x_zero(w)), "expected `cmp x, #0` in shrn_ctz_i64: {ws64:#x?}");
    assert!(ws64.iter().any(|&w| is_csel_x_eq(w)), "expected `csel x, k64, idx, eq` in shrn_ctz_i64: {ws64:#x?}");
    assert!(ws64.iter().any(|&w| is_movz_imm(w, 64)), "expected `#64` constant in shrn_ctz_i64: {ws64:#x?}");

    // I16: `clz(0) >> 2 == 16`, so no `csel` fixup needed.
    let ws16 = words(&compiled.functions[2].bytes);
    assert!(!ws16.iter().any(|&w| is_csel_x_eq(w)), "shrn_ctz_i16 should not need zero-mask csel: {ws16:#x?}");
}

#[test]
fn outline_preserves_jump_tables_prologues_returning_bl_and_shrink_wrap() {
    let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let cc = CallingConv::Aapcs64;
    let feats = Arm64Features::baseline();

    // A. Functions with a dense JumpTable must NEVER be truncated or outlined.
    {
        let mut m = Module::new(target);
        let ext = m.declare_extern_func(
            "jt_ext",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
        );
        for k in 0..4u64 {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                cc,
            );
            let fid = m.define_function(format!("jt_fn_{k}"), sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let entry = b.create_block();
            let def_bb = b.create_block();
            let join = b.create_block();
            let case_bbs: Vec<_> = (0..6).map(|_| b.create_block()).collect();

            b.switch_to_block(entry);
            let cases: Vec<(u128, _)> = case_bbs
                .iter()
                .enumerate()
                .map(|(i, &bb)| (i as u128, bb))
                .collect();
            b.switch(b.param(0), def_bb, cases);

            let mut incoming = Vec::new();
            for (i, &cb) in case_bbs.iter().enumerate() {
                b.switch_to_block(cb);
                let c = b.const_int(TypeId::I64, (i as u64 + 10 + k) as u128);
                let v = b.add(b.param(1), c);
                b.jump(join);
                incoming.push((cb, v));
            }
            b.switch_to_block(def_bb);
            let d = b.const_int(TypeId::I64, 99);
            b.jump(join);
            incoming.push((def_bb, d));

            b.switch_to_block(join);
            let (_, phi) = b.phi(TypeId::I64, &incoming);
            let r = b.call(ext, &[phi], TypeId::I64, None, None).unwrap();
            let out = b.add(r, b.param(2));
            b.ret(&[out]);
        }

        let no_out = compile_mod(&m, false, 0);
        let with_out = compile_mod(&m, true, 0);
        // `outline_module_tails` may only outline a pure post-`bl` epilogue strictly AFTER
        // the inline jump table, all switch target blocks, and `bl jt_ext` — never cutting
        // into or truncating the jump table or any case/default target.
        for stub in &with_out.outlined_functions {
            let sws = words(&stub.bytes);
            assert!(
                !sws.iter().any(|&w| (w & 0xFC00_0000) == 0x9400_0000),
                "outlined jump-table tail `{}` must not contain `bl`: {sws:#x?}",
                stub.name
            );
            assert!(
                stub.relocs.is_empty(),
                "outlined jump-table tail `{}` must not carry relocations: {:?}",
                stub.name,
                stub.relocs
            );
            assert_eq!(sws.last().copied(), Some(0xD65F_03C0), "stub must end in `ret`");
        }
        for (orig, out) in no_out.functions.iter().zip(&with_out.functions) {
            let bl_off = orig
                .relocs
                .iter()
                .find(|r| r.kind == wz_obj::RelocKind::Arm64Call26)
                .expect("jt_fn must retain `bl jt_ext`")
                .offset as usize;
            let protected_end = bl_off + 4;
            assert!(
                out.bytes.len() >= protected_end,
                "jump-table prefix and `bl jt_ext` must never be truncated"
            );
            assert_eq!(
                &out.bytes[..protected_end],
                &orig.bytes[..protected_end],
                "prologue, jump table, switch targets, and `bl jt_ext` must remain byte-identical"
            );
            if out.bytes != orig.bytes {
                let cut_byte = out.bytes.len() - 4;
                assert!(
                    cut_byte >= protected_end,
                    "outlining cut ({cut_byte}) must lie strictly after jump table and `bl jt_ext` ({protected_end})"
                );
                assert_eq!(&out.bytes[..cut_byte], &orig.bytes[..cut_byte]);
                let tail_reloc = out
                    .relocs
                    .iter()
                    .find(|r| r.offset as usize == cut_byte)
                    .expect("outlined jump-table tail must end with a branch relocation");
                let stub = with_out
                    .outlined_functions
                    .iter()
                    .find(|s| s.sym.0 == tail_reloc.symbol.0)
                    .expect("tail branch must target an outlined stub");
                assert_eq!(
                    stub.bytes.as_slice(),
                    &orig.bytes[cut_byte..],
                    "outlined stub must match removed post-`bl` epilogue bytes verbatim"
                );
            }
        }
    }

    // B. Returning `bl` in `fn f(x) { foo(x) }` must NOT be outlined into `__wz_epil_*`,
    //    and the entry prologue must never be cut into!
    {
        let mut m = Module::new(target);
        let foo = m.declare_extern_func(
            "ret_bl_foo",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
        );
        for k in 0..4u64 {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
            let fid = m.define_function(format!("call_wrapper_{k}"), sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let bb = b.create_block();
            b.switch_to_block(bb);
            let r = b.call(foo, &[b.param(0)], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
        }

        let no_out = compile_mod(&m, false, 0);
        let with_out = compile_mod(&m, true, 0);
        // Any outlined epilogue stub must contain ONLY post-`bl` epilogue instructions (no `bl`, no relocs).
        for stub in &with_out.outlined_functions {
            let sws = words(&stub.bytes);
            assert!(
                !sws.iter().any(|&w| (w & 0xFC00_0000) == 0x9400_0000),
                "outlined epilogue `{}` must NEVER contain a returning `bl`: {sws:#x?}",
                stub.name
            );
            assert!(
                stub.relocs.is_empty(),
                "outlined epilogue `{}` must not carry call relocations: {:?}",
                stub.name,
                stub.relocs
            );
        }
        // Every caller must retain its intact prologue (first 2 instructions) AND its `bl ret_bl_foo`.
        for (orig, out) in no_out.functions.iter().zip(&with_out.functions) {
            let ows = words(&orig.bytes);
            let nws = words(&out.bytes);
            assert!(nws.len() >= 4, "wrapper function unexpectedly short: {nws:#x?}");
            assert_eq!(&nws[..2], &ows[..2], "entry prologue must remain untouched");
            assert!(
                nws.iter().any(|&w| (w & 0xFC00_0000) == 0x9400_0000),
                "caller must retain its own `bl` instruction: {nws:#x?}"
            );
        }
    }

    // B2. Direct prologue-boundary test: `outline_module_tails` must NEVER cut before `prolog_end`.
    {
        let mut m = Module::new(target);
        for k in 0..4u64 {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            // Frameless leaf with a 16-byte stack slot (`sub sp, sp, #16; add x0, x0, #1; add sp, sp, #16; ret`):
            // 4 instructions total, with `prolog_end == 4` (only 3 instructions remain after `sub sp`,
            // so `sub sp` itself must NEVER be outlined!).
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
            let fid = m.define_function(format!("tiny_prolog_fn_{k}"), sig, Some(meta));
            let f = m.defined_func_mut(fid).unwrap();
            let slot = f.create_slot(wz_ir::StackSlot::new(16, 16));
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.addr_of_slot(slot);
            b.store(p, b.param(0), 8);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
        }
        let no_out = compile_mod(&m, false, 0);
        let with_out = compile_mod(&m, true, 0);
        for (orig, out) in no_out.functions.iter().zip(&with_out.functions) {
            let ows = words(&orig.bytes);
            let nws = words(&out.bytes);
            // First instruction (`sub sp, sp, #16`) must NEVER be overwritten by `b __wz_epil_*`.
            assert_eq!(nws[0], ows[0], "prologue `sub sp` must never be outlined");
        }
    }

    // C. Shrink-wrapped functions must NOT be truncated or have their DWARF CFI corrupted by outlining.
    {
        let mut m = Module::new(target);
        let helper_fn = m.declare_extern_func(
            "sw_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc),
        );
        let panic_fn = m.declare_extern_func(
            "sw_panic",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], cc),
        );
        for k in 0..4u64 {
            let mut meta = FunctionMeta::new(CpuFeatures::AArch64(feats));
            meta.calling_conv = cc;
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], cc);
            let fid = m.define_function(format!("sw_panic_fn_{k}"), sig, Some(meta));
            let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
            let entry = b.create_block();
            let ok_bb = b.create_block();
            let fail_bb = b.create_block();

            b.switch_to_block(entry);
            let lim = b.const_int(TypeId::I64, (10 + k) as u128);
            let oob = b.icmp(ICmpPred::Uge, b.param(0), lim);
            b.branch(oob, fail_bb, ok_bb);

            b.switch_to_block(ok_bb);
            b.ret(&[b.param(0)]);

            b.switch_to_block(fail_bb);
            // Force 4 CSRs strictly inside `fail_bb` so shrink-wrapping activates
            // (`csr_size >= 32`) while keeping an identical outlineable tail across all 4 functions.
            let v1 = b.call(helper_fn, &[b.param(0)], TypeId::I64, None, None).unwrap();
            let v2 = b.call(helper_fn, &[v1], TypeId::I64, None, None).unwrap();
            let v3 = b.call(helper_fn, &[v2], TypeId::I64, None, None).unwrap();
            let v4 = b.call(helper_fn, &[v3], TypeId::I64, None, None).unwrap();
            let v5 = b.call(helper_fn, &[v4], TypeId::I64, None, None).unwrap();
            let s1 = b.add(v1, v2);
            let s2 = b.add(v3, v4);
            let s3 = b.add(s1, s2);
            let _ = b.call(panic_fn, &[s3, v5], TypeId::VOID, None, None);
            b.trap(TrapCode::BoundsCheck);
        }

        let no_out = compile_mod(&m, false, 0);
        let (with_out, obj_bytes) = compile_and_write_obj(&m, true);
        assert!(
            with_out.outlined_functions.is_empty(),
            "shrink-wrapped functions must not be outlined"
        );
        for (a, b) in no_out.functions.iter().zip(&with_out.functions) {
            assert_eq!(a.bytes, b.bytes, "shrink-wrapped function bytes must stay intact");
            if let UnwindRecord::DwarfCfi { ref cfi_ops, .. } = b.unwind {
                let cfi_pc: u32 = cfi_ops
                    .iter()
                    .filter_map(|op| match *op {
                        CfiOp::AdvanceLoc(d) => Some(d),
                        _ => None,
                    })
                    .sum();
                assert!(
                    (cfi_pc as usize) <= b.bytes.len(),
                    "DWARF CFI AdvanceLoc total ({cfi_pc}) must stay within function length ({})",
                    b.bytes.len()
                );
            }
        }
        object::File::parse(&*obj_bytes).expect("valid ELF with untouched shrink-wrapped functions");
    }
}

#[test]
fn bitfield_extr_matcher_huge_shift_does_not_overflow() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cc = CallingConv::AppleAapcs64;
    let mut m = Module::new(target);

    // `(hi << u64::MAX) | (lo >> 1)` must not panic in debug mode inside `match_bitfield_op`.
    {
        let sig = Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], cc);
        let fid = m.define_function(
            "huge_shift_i64",
            sig,
            Some(darwin_meta(Arm64Features::apple_silicon())),
        );
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let max_sh = b.const_int(TypeId::I64, u128::from(u64::MAX));
        let one = b.const_int(TypeId::I64, 1);
        let a = b.binop(Opcode::Shl, InstFlags::NONE, b.param(0), max_sh);
        let c = b.binop(Opcode::LShr, InstFlags::NONE, b.param(1), one);
        let out = b.binop(Opcode::Or, InstFlags::NONE, a, c);
        b.ret(&[out]);
    }
    // Also test `(hi << u32::MAX) | (lo >> 1)` on 32-bit.
    {
        let sig = Signature::new(vec![TypeId::I32, TypeId::I32], vec![TypeId::I32], cc);
        let fid = m.define_function(
            "huge_shift_i32",
            sig,
            Some(darwin_meta(Arm64Features::apple_silicon())),
        );
        let mut b = FunctionBuilder::new(m.defined_func_mut(fid).unwrap());
        let bb = b.create_block();
        b.switch_to_block(bb);
        let max_sh = b.const_int(TypeId::I32, u128::from(u32::MAX));
        let one = b.const_int(TypeId::I32, 1);
        let a = b.binop(Opcode::Shl, InstFlags::NONE, b.param(0), max_sh);
        let c = b.binop(Opcode::LShr, InstFlags::NONE, b.param(1), one);
        let out = b.binop(Opcode::Or, InstFlags::NONE, a, c);
        b.ret(&[out]);
    }

    let compiled = compile_mod(&m, false, 0);
    assert_eq!(compiled.functions.len(), 2);
}
