use wz_ir::{
    CallingConv, InstFlags, InterpConfig, InterpValue, Interpreter, ModuleBuilder, Opcode,
    TargetSpec, TypeId, verify_module,
};
use wz_target::OptLevel;

use crate::passes::{DseAdcePass, InstCombinePass};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

pub(super) fn run_ic_and_dce(func: &mut wz_ir::Function, target: TargetSpec) {
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = FunctionAnalysisCache::new();
    let p1 = InstCombinePass.run(func, None, &cfg, &mut cache).unwrap();
    cache.invalidate(p1);
    let p2 = DseAdcePass.run(func, None, &cfg, &mut cache).unwrap();
    cache.invalidate(p2);
}

#[test]
fn guarded_payload_shift() {
    let ty = TypeId::I32;
    for (sentinel, shift, folds) in [(2, 8, true), (258, 8, false), (258, 16, true)] {
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("payload", vec![TypeId::I1, ty], vec![ty], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, arm, join] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let empty = b.const_int(ty, sentinel);
        let eight = b.const_int(ty, 8);
        b.branch(b.param(0), arm, join);
        b.switch_to_block(arm);
        let packed = b.binop(Opcode::Shl, InstFlags::NONE, b.param(1), eight);
        b.jump(join);
        b.switch_to_block(join);
        let (_, p) = b.phi(ty, &[(entry, empty), (arm, packed)]);
        let tag = b.cast(Opcode::Trunc, p, TypeId::I8);
        let key = b.const_int(TypeId::I8, 2);
        let hit = b.icmp(wz_ir::ICmpPred::Eq, tag, key);
        let zero = b.const_zero(ty);
        let value = b.select(hit, zero, p);
        let count = b.const_int(ty, shift);
        let out = b.binop(Opcode::LShr, InstFlags::NONE, value, count);
        b.ret(&[out]);
        b.finish();
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(id).unwrap(), target);
        verify_module(&opt).unwrap();
        let f = opt.defined_func(id).unwrap();
        assert_eq!(f.block_insts(join).all(|i| f.insts[i.index()].op != Opcode::Select), folds);
        for path in [0, 1] {
            let args = [InterpValue::int(path, 1), InterpValue::int(0x123456, 32)];
            let run = |m| Interpreter::new(m, InterpConfig::default()).run(id, &args).unwrap().status;
            assert_eq!(run(&orig), run(&opt));
        }
    }
}

#[test]
fn combines_only_lossless_logical_shift_pairs() {
    for (name, mask, narrow, widen_last, folds) in [
        ("plain", None, None, false, true),
        ("mask", Some(0xfff0), None, false, true),
        ("hole", Some(0xffe0), None, false, false),
        ("wide", None, Some(TypeId::I16), false, true),
        ("narrow", None, Some(TypeId::I16), true, true),
        ("lossy", None, Some(TypeId::I8), true, false),
    ] {
        let target = TargetSpec::host();
        let mut mb = ModuleBuilder::new(target);
        let ty = TypeId::I64;
        let id = mb.declare_function(name, vec![ty], vec![ty], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let x = b.param(0);
        let a = b.const_int(ty, 48);
        let mut v = b.binop(Opcode::LShr, InstFlags::NONE, x, a);
        if let Some(m) = mask {
            let m = b.const_int(ty, m);
            v = b.binop(Opcode::And, InstFlags::NONE, m, v);
        }
        if let Some(t) = narrow {
            v = b.cast(Opcode::Trunc, v, t);
            if !widen_last {
                v = b.cast(Opcode::ZExt, v, ty);
            }
        }
        let n = b.const_int(if widen_last { narrow.unwrap() } else { ty }, 4);
        v = b.binop(Opcode::LShr, InstFlags::NONE, v, n);
        if widen_last {
            v = b.cast(Opcode::ZExt, v, ty);
        }
        b.ret(&[v]);
        b.finish();

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        run_ic_and_dce(opt.defined_func_mut(id).unwrap(), target);
        verify_module(&opt).unwrap();
        let f = opt.defined_func(id).unwrap();
        let shifts: Vec<_> = f.block_insts(bb)
            .map(|i| &f.insts[i.index()])
            .filter(|i| i.op == Opcode::LShr)
            .map(|i| super::const_int_of(f, wz_ir::ValueId::new(f.inst_raw_operands(i)[1])).unwrap().0)
            .collect();
        assert_eq!(shifts == [52], folds, "{name}: {shifts:?}");
        for x in [0, 1u64 << 52, 1 << 63, 0xabc5_1234_5678_9000, u64::MAX] {
            let args = [InterpValue::int(u128::from(x), 64)];
            let run = |m| Interpreter::new(m, InterpConfig::default()).run(id, &args).unwrap().status;
            assert_eq!(run(&orig), run(&opt), "{name} {x:#x}");
        }
    }
}

/// Exact packed `(i32, i32)`-in-`i64` extraction pattern from 2-output remainder loops:
/// `zext(lo) -> lshr 32 -> trunc -> or(_, hi) -> zext -> shl 32 -> or(zext(lo), _) -> trunc`
/// must simplify directly to `(lo, hi)` with zero shift/or/zext/trunc instructions left.
#[test]
fn packed_i32_pair_in_i64_folds_completely_to_direct_lo_and_hi() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "unpack_pair",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I64, TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (lo, hi) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c32 = fb.const_int(TypeId::I64, 32);
        let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
        let shifted0 = fb.binop(Opcode::LShr, InstFlags::NONE, lo64, c32);
        let zero32 = fb.cast(Opcode::Trunc, shifted0, TypeId::I32);
        let hi_or = fb.binop(Opcode::Or, InstFlags::NONE, zero32, hi);
        let hi64 = fb.cast(Opcode::ZExt, hi_or, TypeId::I64);
        let hi_shl = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
        let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_shl);
        let lo_out = fb.cast(Opcode::Trunc, packed, TypeId::I32);
        let lo_sext = fb.cast(Opcode::SExt, lo_out, TypeId::I64);
        let hi_sext = fb.cast(Opcode::SExt, hi_or, TypeId::I64);
        fb.ret(&[lo_sext, hi_sext]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();

    let mut opt = orig.clone();
    run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    verify_module(&opt).unwrap();

    let f = opt.defined_func(fid).unwrap();
    let live_ops: Vec<Opcode> = f
        .block_insts(wz_ir::BlockId::new(0))
        .map(|iid| f.insts[iid.index()].op)
        .collect();
    assert!(
        !live_ops.contains(&Opcode::LShr)
            && !live_ops.contains(&Opcode::Shl)
            && !live_ops.contains(&Opcode::Or)
            && !live_ops.contains(&Opcode::ZExt)
            && !live_ops.contains(&Opcode::Trunc),
        "expected all packing ops eliminated, got {live_ops:?}"
    );

    for (a, b) in [
        (0u32, 0u32),
        (1, 2),
        (u32::MAX, 0x8000_0000),
        (0x7fff_ffff, 0x1234_5678),
        (0xdead_beef, 0xcafe_babe),
    ] {
        let args = vec![
            InterpValue::int(u128::from(a), 32),
            InterpValue::int(u128::from(b), 32),
        ];
        let s_orig = Interpreter::new(&orig, InterpConfig::default())
            .run(fid, &args)
            .unwrap()
            .status;
        let s_opt = Interpreter::new(&opt, InterpConfig::default())
            .run(fid, &args)
            .unwrap()
            .status;
        assert_eq!(s_opt, s_orig, "mismatch for ({a:#x}, {b:#x})");
    }
}

/// Tests `LShr(ZExt)` boundary (folds when `C >= src_bits`, keeps when `C < src_bits`),
/// `Trunc(LShr(Or(ZExt(lo), Shl(ZExt(hi), 32)), 32)) -> hi`,
/// `LShr(Or(And(packed, HI_MASK), ZExt(lo)), 32) -> LShr(packed, 32)`,
/// and negative cases where low bits are NOT known zero.
#[test]
fn shift_and_trunc_pack_folds_positive_and_negative_boundaries() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // 1. `lshr(zext(x: i16 -> i64), 16) -> 0`, while `lshr(zext(x: i16 -> i64), 15)` must NOT fold to 0.
    let f_zext_lshr = mb.declare_function(
        "zext_lshr_boundary",
        vec![TypeId::I16],
        vec![TypeId::I64, TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_zext_lshr);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let zx = fb.cast(Opcode::ZExt, x, TypeId::I64);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c15 = fb.const_int(TypeId::I64, 15);
        let r_zero = fb.binop(Opcode::LShr, InstFlags::NONE, zx, c16);
        let r_keep = fb.binop(Opcode::LShr, InstFlags::NONE, zx, c15);
        fb.ret(&[r_zero, r_keep]);
        fb.finish();
    }

    // 2. `trunc(lshr(or(zext(lo), shl(zext(hi), 32)), 32)) -> hi`
    let f_hi_extract = mb.declare_function(
        "pack_unpack_hi",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_hi_extract);
        let (lo, hi) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c32 = fb.const_int(TypeId::I64, 32);
        let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
        let hi64 = fb.cast(Opcode::ZExt, hi, TypeId::I64);
        let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
        let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_sh);
        let unsh = fb.binop(Opcode::LShr, InstFlags::NONE, packed, c32);
        let out = fb.cast(Opcode::Trunc, unsh, TypeId::I32);
        fb.ret(&[out]);
        fb.finish();
    }

    // 3. `lshr(or(and(packed, 0xffff_ffff_0000_0000), zext(lo)), 32) -> lshr(packed, 32)`
    let f_mid_lshr = mb.declare_function(
        "mid_lshr_strip",
        vec![TypeId::I64, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_mid_lshr);
        let (packed, lo) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let hi_mask = fb.const_int(TypeId::I64, 0xFFFF_FFFF_0000_0000);
        let c32 = fb.const_int(TypeId::I64, 32);
        let keep_hi = fb.binop(Opcode::And, InstFlags::NONE, packed, hi_mask);
        let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
        let mid = fb.binop(Opcode::Or, InstFlags::NONE, keep_hi, lo64);
        let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mid, c32);
        let out = fb.cast(Opcode::Trunc, shr, TypeId::I32);
        fb.ret(&[out]);
        fb.finish();
    }

    // 4. Negative test: `trunc(or(zext(lo), shl(zext(hi), 31)) -> i32)` must NOT drop `shl`!
    let f_neg_sh31 = mb.declare_function(
        "neg_trunc_shl31",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(f_neg_sh31);
        let (lo, hi) = (fb.param(0), fb.param(1));
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c31 = fb.const_int(TypeId::I64, 31);
        let lo64 = fb.cast(Opcode::ZExt, lo, TypeId::I64);
        let hi64 = fb.cast(Opcode::ZExt, hi, TypeId::I64);
        let hi_sh = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c31);
        let packed = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_sh);
        let out = fb.cast(Opcode::Trunc, packed, TypeId::I32);
        fb.ret(&[out]);
        fb.finish();
    }

    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    for fid in [f_zext_lshr, f_hi_extract, f_mid_lshr, f_neg_sh31] {
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    }
    verify_module(&opt).unwrap();

    let ops_of = |fid| -> Vec<Opcode> {
        let f = opt.defined_func(fid).unwrap();
        f.block_insts(wz_ir::BlockId::new(0))
            .map(|iid| f.insts[iid.index()].op)
            .collect()
    };
    assert_eq!(
        ops_of(f_zext_lshr).iter().filter(|&&o| o == Opcode::LShr).count(),
        1,
        "shift by 16 must fold to 0, shift by 15 must remain"
    );
    assert_eq!(
        ops_of(f_hi_extract),
        vec![Opcode::Return],
        "pack + unpack hi must collapse straight to param hi"
    );
    assert!(
        !ops_of(f_mid_lshr).contains(&Opcode::Or) && !ops_of(f_mid_lshr).contains(&Opcode::And),
        "mid_lshr_strip must eliminate Or and And, got {:?}",
        ops_of(f_mid_lshr)
    );
    assert!(
        ops_of(f_neg_sh31).contains(&Opcode::Or),
        "shift by 31 overlaps bit 31 of i32 and must NOT fold away"
    );

    // Bit-exact interpreter check across all 4 functions.
    for x in [0u16, 1, 0x7fff, 0x8000, 0xffff] {
        let a = vec![InterpValue::int(u128::from(x), 16)];
        assert_eq!(
            Interpreter::new(&opt, InterpConfig::default()).run(f_zext_lshr, &a).unwrap().status,
            Interpreter::new(&orig, InterpConfig::default()).run(f_zext_lshr, &a).unwrap().status,
        );
    }
    for (a, b) in [(0u32, 1u32), (0x1234_5678, 0x8000_0001), (u32::MAX, 0)] {
        let args = vec![
            InterpValue::int(u128::from(a), 32),
            InterpValue::int(u128::from(b), 32),
        ];
        for fid in [f_hi_extract, f_neg_sh31] {
            assert_eq!(
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
            );
        }
        let args64 = vec![
            InterpValue::int((u128::from(b) << 32) | u128::from(a), 64),
            InterpValue::int(u128::from(a ^ 0x5555_aaaa), 32),
        ];
        assert_eq!(
            Interpreter::new(&opt, InterpConfig::default()).run(f_mid_lshr, &args64).unwrap().status,
            Interpreter::new(&orig, InterpConfig::default()).run(f_mid_lshr, &args64).unwrap().status,
        );
    }
}

#[test]
fn zero_shift_poison_undef() {
    let mut orig = wz_ir::parse_module(
        r#"target = "aarch64-apple-darwin"
func @masked(%b: i64, %x: i64) -> i64 {
bb0:
  %z: i64 = const_zero
  %m: i64 = const.i64 63
  %d: i64 = sub.wrap %b, %x
  %a: i64 = and %d, %m
  %e: i64 = shl.nuw %z, %a
  %f: i64 = lshr.exact %z, %a
  %g: i64 = ashr %z, %a
  %h: i64 = add.wrap %b, %e
  %j: i64 = add.wrap %h, %f
  %o: i64 = add.wrap %j, %g
  ret %o
}
func @hazards(%x: i64, %y: i64) -> [i64, i64, i64, i64] {
bb0:
  %z: i64 = const_zero
  %c: i64 = const.i64 63
  %k: i64 = const.i64 64
  %q: i64 = poison
  %w: i64 = and %x, %k
  %s: i64 = add.nsw %x, %y
  %t: i64 = and %s, %c
  %p: i64 = and %q, %c
  %e: i64 = shl.wrap %z, %x
  %f: i64 = shl.wrap %z, %w
  %g: i64 = shl.wrap %z, %t
  %h: i64 = shl.wrap %z, %p
  ret %e, %f, %g, %h
}
func @uninitialized() -> i64 {
bb0:
  %z: i64 = const_zero
  %c: i64 = const.i64 63
  %u: i64 = undef
  %a: i64 = and %u, %c
  %r: i64 = shl.wrap %z, %a
  ret %r
}"#,
    )
    .unwrap();
    // An unannotated parameter may be poison even after masking.
    let mut unknown = orig.clone();
    run_ic_and_dce(&mut unknown.functions[0], orig.target);
    let f = &unknown.functions[0];
    assert!(f.block_insts(wz_ir::BlockId::new(0)).any(|id| matches!(
        f.insts[id.index()].op,
        Opcode::Shl | Opcode::LShr | Opcode::AShr
    )));
    let f = &mut orig.functions[0];
    for &param in &f.params {
        let flags = &mut f.values[param.index()].flags;
        *flags = flags.union(wz_ir::ValueFlags::NO_UNDEF);
    }
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    for f in &mut opt.functions {
        run_ic_and_dce(f, orig.target);
    }
    verify_module(&opt).unwrap();
    let (b0, f, i) = (wz_ir::BlockId::new(0), &opt.functions, InterpValue::i64);
    let shls = |k: usize| {
        f[k].block_insts(b0)
            .filter(|&j| f[k].insts[j.index()].op == Opcode::Shl)
            .count()
    };
    assert_eq!((f[0].block_insts(b0).count(), shls(1), shls(2)), (1, 4, 1));
    let ev = |m: &wz_ir::Module, k: usize, a: &[InterpValue]| {
        Interpreter::new(m, InterpConfig::default())
            .run(m.functions[k].id, a)
            .map(|o| o.status)
    };
    for (k, a) in [
        (0, &[i(7), i(9)][..]),
        (1, &[i(64), i(0)]),
        (1, &[i(i64::MAX), i(1)]),
        (2, &[]),
    ] {
        assert_eq!(ev(&opt, k, a), ev(&orig, k, a));
    }
}

#[test]
fn widens_subword_digit_range_check_and_dominated_zext_bit_exact() {
    use wz_ir::{BlockId, ICmpPred};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "parse_digit",
        vec![TypeId::I8, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (b, acc) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let in_range = fb.create_block();
        let out_range = fb.create_block();

        fb.switch_to_block(entry);
        let c48 = fb.const_int(TypeId::I8, 48);
        let d = fb.binop(Opcode::Sub, InstFlags::NONE, b, c48);
        let c9 = fb.const_int(TypeId::I8, 9);
        let bad = fb.icmp(ICmpPred::Ugt, d, c9);
        fb.branch(bad, out_range, in_range);

        fb.switch_to_block(in_range);
        let d64 = fb.cast(Opcode::ZExt, d, TypeId::I64);
        let c10 = fb.const_int(TypeId::I64, 10);
        let mul = fb.binop(Opcode::Mul, InstFlags::NONE, acc, c10);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, mul, d64);
        fb.ret(&[sum]);

        fb.switch_to_block(out_range);
        fb.ret(&[acc]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    verify_module(&opt).unwrap();

    let f = opt.defined_func(fid).unwrap();
    assert!(
        !f.block_insts(BlockId::new(0)).any(|iid| {
            let inst = f.insts[iid.index()];
            inst.op == Opcode::Sub && f.value_type(inst.result) == Some(TypeId::I8)
        }),
        "i8 sub should be widened to i32 to avoid redundant and #0xff"
    );
    for byte in 0u8..=255 {
        let args = vec![InterpValue::int(u128::from(byte), 8), InterpValue::i64(7)];
        let r_orig = Interpreter::new(&orig, InterpConfig::default())
            .run(fid, &args)
            .unwrap()
            .status;
        let r_opt = Interpreter::new(&opt, InterpConfig::default())
            .run(fid, &args)
            .unwrap()
            .status;
        assert_eq!(r_orig, r_opt, "mismatch for byte={byte}");
    }
}

#[test]
fn folds_float_load_bitcast_to_int_load_and_sinks_cold_float_bitcast() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data(
        "NUM",
        8,
        wz_ir::DataSection::Rodata,
        42.5f64.to_le_bytes().to_vec(),
    );
    let fid = mb.declare_function(
        "parse_num_union",
        vec![TypeId::PTR, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let cold_bb;
    {
        let mut fb = mb.build_function(fid);
        let (p, is_float) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let hot_int = fb.create_block();
        let cold_flt = fb.create_block();
        cold_bb = cold_flt;

        fb.switch_to_block(entry);
        let fl = fb.load(p, TypeId::F64, 8);
        let bits = fb.cast(Opcode::Bitcast, fl, TypeId::I64);
        fb.branch(is_float, cold_flt, hot_int);

        fb.switch_to_block(hot_int);
        let c1 = fb.const_int(TypeId::I64, 1);
        let res = fb.binop(Opcode::Add, InstFlags::NONE, bits, c1);
        fb.ret(&[res]);

        fb.switch_to_block(cold_flt);
        let doubled = fb.binop(Opcode::FAdd, InstFlags::NONE, fl, fl);
        let doubled_bits = fb.cast(Opcode::Bitcast, doubled, TypeId::I64);
        fb.ret(&[doubled_bits]);
        fb.finish();
    }
    let drv = mb.declare_function(
        "drv",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(drv);
        let flag = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(data_id);
        let r = fb.call(fid, &[p, flag], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(fid).unwrap().blocks[cold_bb.index()].cold = true;
    verify_module(&m).unwrap();
    let orig = m.clone();
    run_ic_and_dce(m.defined_func_mut(fid).unwrap(), target);
    verify_module(&m).unwrap();

    let f = m.defined_func(fid).unwrap();
    assert!(
        f.block_insts(wz_ir::BlockId::new(0)).any(|iid| {
            f.insts[iid.index()].op == Opcode::Load
                && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I64)
        }),
        "hot F64 load only bitcast to I64 on hot path must flip to I64 load"
    );
    assert!(
        !f.block_insts(wz_ir::BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::Bitcast),
        "hot block Bitcast(Load(F64), I64) must be eliminated"
    );
    for is_flt in [false, true] {
        let args = [InterpValue::bool_val(is_flt)];
        let r_orig = Interpreter::new(&orig, InterpConfig::default())
            .run(drv, &args)
            .unwrap()
            .status;
        let r_opt = Interpreter::new(&m, InterpConfig::default())
            .run(drv, &args)
            .unwrap()
            .status;
        assert_eq!(r_orig, r_opt, "mismatch for is_flt={is_flt}");
    }
}

#[test]
fn folds_same_block_float_load_bitcast_when_float_arm_not_marked_cold() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let data_id = mb.add_data(
        "NUM_NONCOLD",
        8,
        wz_ir::DataSection::Rodata,
        13.25f64.to_le_bytes().to_vec(),
    );
    let fid = mb.declare_function(
        "parse_num_noncold",
        vec![TypeId::PTR, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let flt_bb;
    {
        let mut fb = mb.build_function(fid);
        let (p, is_float) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let int_arm = fb.create_block();
        let flt_arm = fb.create_block();
        flt_bb = flt_arm;

        fb.switch_to_block(entry);
        let fl = fb.load(p, TypeId::F64, 8);
        let bits = fb.cast(Opcode::Bitcast, fl, TypeId::I64);
        fb.branch(is_float, flt_arm, int_arm);

        fb.switch_to_block(int_arm);
        let c5 = fb.const_int(TypeId::I64, 5);
        let res = fb.binop(Opcode::Add, InstFlags::NONE, bits, c5);
        fb.ret(&[res]);

        fb.switch_to_block(flt_arm);
        let sum = fb.binop(Opcode::FAdd, InstFlags::NONE, fl, fl);
        let out = fb.cast(Opcode::Bitcast, sum, TypeId::I64);
        fb.ret(&[out]);
        fb.finish();
    }
    let drv = mb.declare_function(
        "drv_noncold",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(drv);
        let flag = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(data_id);
        let r = fb.call(fid, &[p, flag], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let mut m = mb.finish();
    // Leave `flt_bb.cold == false` (matches `ParserNumber` before cold block materialization).
    verify_module(&m).unwrap();
    let orig = m.clone();
    run_ic_and_dce(m.defined_func_mut(fid).unwrap(), target);
    verify_module(&m).unwrap();

    let f = m.defined_func(fid).unwrap();
    assert!(
        f.block_insts(wz_ir::BlockId::new(0)).any(|iid| {
            f.insts[iid.index()].op == Opcode::Load
                && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I64)
        }),
        "same-block Bitcast(Load(F64), I64) must flip Load to I64 even when float arm is not cold"
    );
    assert!(
        !f.block_insts(wz_ir::BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::Bitcast),
        "entry block must not retain Bitcast"
    );
    assert_eq!(
        f.block_insts(flt_bb)
            .filter(|&iid| {
                f.insts[iid.index()].op == Opcode::Bitcast
                    && f.value_type(f.insts[iid.index()].result) == Some(TypeId::F64)
            })
            .count(),
        1,
        "float arm must materialize exactly one I64->F64 Bitcast"
    );
    for is_flt in [false, true] {
        let args = [InterpValue::bool_val(is_flt)];
        assert_eq!(
            Interpreter::new(&orig, InterpConfig::default()).run(drv, &args).unwrap().status,
            Interpreter::new(&m, InterpConfig::default()).run(drv, &args).unwrap().status,
        );
    }
}

#[test]
fn preserves_i8_range_predicate_without_zext_consumer_for_simd_byte_reductions() {
    use wz_ir::{BlockId, ICmpPred};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "is_digit_count_step",
        vec![TypeId::I8, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (b, acc) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let c48 = fb.const_int(TypeId::I8, 48);
        let d = fb.binop(Opcode::Sub, InstFlags::NONE, b, c48);
        let c9 = fb.const_int(TypeId::I8, 9);
        let is_d = fb.icmp(ICmpPred::Ule, d, c9);
        let inc = fb.cast(Opcode::ZExt, is_d, TypeId::I64);
        let out = fb.binop(Opcode::Add, InstFlags::NONE, acc, inc);
        fb.ret(&[out]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    verify_module(&opt).unwrap();

    let f = opt.defined_func(fid).unwrap();
    assert!(
        f.block_insts(BlockId::new(0)).any(|iid| {
            let inst = f.insts[iid.index()];
            inst.op == Opcode::Sub && f.value_type(inst.result) == Some(TypeId::I8)
        }),
        "i8 range check without ZExt(d) consumer must stay i8 so ByteReductionsPass vectorizes wz_digits"
    );
}

#[test]
fn rewrites_store_of_int_to_fp_bitcast_to_direct_int_store_bit_exact() {
    use wz_ir::BlockId;
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "store_f64_bits",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bits = fb.param(0);
        let slot = fb.create_slot(8, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let ptr = fb.addr_of_slot(slot);
        let fp = fb.cast(Opcode::Bitcast, bits, TypeId::F64);
        fb.store(ptr, fp, 8);
        let out = fb.load(ptr, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    verify_module(&opt).unwrap();

    let f = opt.defined_func(fid).unwrap();
    assert!(
        !f.block_insts(BlockId::new(0))
            .any(|iid| f.insts[iid.index()].op == Opcode::Bitcast),
        "Store(ptr, Bitcast(i64 -> f64)) must fold to Store(ptr, i64) and DCE Bitcast"
    );
    for bits in [0u64, 0x3ff0_0000_0000_0000, 0x7ff8_0000_0000_0001, u64::MAX] {
        let args = [InterpValue::i64(bits as i64)];
        assert_eq!(
            Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
            Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
        );
    }
}

#[test]
fn folds_sub_lowbit_to_and_dec_bit_exact() {
    use wz_ir::BlockId;
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "clear_lowbit",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let zero = fb.const_int(TypeId::I64, 0);
        let neg = fb.sub(zero, x);
        let low = fb.binop(Opcode::And, InstFlags::NONE, x, neg);
        let out = fb.sub(x, low);
        fb.ret(&[out]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    verify_module(&opt).unwrap();
    let f = opt.defined_func(fid).unwrap();
    assert!(
        !f.block_insts(BlockId::new(0))
            .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Sub | Opcode::Neg)),
        "x - (x & -x) must fold to x & (x + -1) and DCE Neg/Sub"
    );
    for v in [0i64, 1, 2, 3, 6, 12, 0x4000, i64::MAX, i64::MIN, -1, -2] {
        let args = [InterpValue::i64(v)];
        assert_eq!(
            Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
            Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
        );
    }
}

#[test]
fn folds_popcnt_ctz_clz_comparisons_and_clear_lowest_bit_via_ctz() {
    use wz_ir::{BlockId, ICmpPred};
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let f_pop = mb.declare_function("pop_zext_eq0", vec![TypeId::I32], vec![TypeId::I1], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_pop);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let p = fb.unop(Opcode::Popcnt, InstFlags::NONE, x);
        let p64 = fb.cast(Opcode::ZExt, p, TypeId::I64);
        let z = fb.const_int(TypeId::I64, 0);
        let eq = fb.icmp(ICmpPred::Eq, p64, z);
        fb.ret(&[eq]);
        fb.finish();
    }
    let f_ctz = mb.declare_function("ctz_lt_32", vec![TypeId::I32], vec![TypeId::I1], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_ctz);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
        let c64 = fb.cast(Opcode::ZExt, c, TypeId::I64);
        let w = fb.const_int(TypeId::I64, 32);
        let lt = fb.icmp(ICmpPred::Ult, c64, w);
        fb.ret(&[lt]);
        fb.finish();
    }
    let f_clz = mb.declare_function("clz_eq_0", vec![TypeId::I32], vec![TypeId::I1], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_clz);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c = fb.unop(Opcode::Clz, InstFlags::NONE, x);
        let z = fb.const_int(TypeId::I32, 0);
        let eq = fb.icmp(ICmpPred::Eq, c, z);
        fb.ret(&[eq]);
        fb.finish();
    }
    let f_blsr = mb.declare_function("clear_lsb_ctz", vec![TypeId::I32], vec![TypeId::I32], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f_blsr);
        let x = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let tz = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
        let one = fb.const_int(TypeId::I32, 1);
        let bit = fb.binop(Opcode::Shl, InstFlags::NONE, one, tz);
        let mask = fb.unop(Opcode::Not, InstFlags::NONE, bit);
        let out = fb.binop(Opcode::And, InstFlags::NONE, x, mask);
        fb.ret(&[out]);
        fb.finish();
    }

    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    for fid in [f_pop, f_ctz, f_clz, f_blsr] {
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    }
    verify_module(&opt).unwrap();

    for fid in [f_pop, f_ctz, f_clz, f_blsr] {
        let f = opt.defined_func(fid).unwrap();
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Popcnt | Opcode::Ctz | Opcode::Clz)),
            "bitcount op must fold away completely in {}",
            f.name
        );
    }
    for v in [0i32, 1, 2, 3, 0x100, 0x7FFF_FFFF, i32::MIN, -1, -2] {
        let args = [InterpValue::i32(v)];
        for fid in [f_pop, f_ctz, f_clz, f_blsr] {
            if fid == f_blsr && v == 0 {
                // `Shl(1, 32)` on `v == 0` wraps/masks differently in raw IR; verify `0 & (0-1) == 0`.
                let res = Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status;
                assert_eq!(res, wz_ir::InterpStatus::Returned(vec![InterpValue::i32(0)]));
                continue;
            }
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                "parity mismatch for {} on {v}",
                orig.defined_func(fid).unwrap().name
            );
        }
    }
}

#[test]
fn folds_trunc_lshr_and_redundant_mask_bit_exact() {
    use wz_ir::BlockId;
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let make = |mb: &mut ModuleBuilder, name: &str, mask: u64, shift: u64| {
        let fid = mb.declare_function(name, vec![TypeId::I64], vec![TypeId::I32], CallingConv::Rust);
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let m = fb.const_int(TypeId::I64, u128::from(mask));
        let k = fb.const_int(TypeId::I64, u128::from(shift));
        let masked = fb.binop(Opcode::And, InstFlags::NONE, x, m);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, masked, k);
        let out = fb.cast(Opcode::Trunc, shifted, TypeId::I32);
        fb.ret(&[out]);
        fb.finish();
        fid
    };
    let f_onepass = make(&mut mb, "onepass_slots", 0x3FF_FFFF_FFFF, 10);
    let f_hi32 = make(&mut mb, "hi32_mask", 0xFFFF_FFFF_FFFF, 16);
    let f_neg = make(&mut mb, "keeps_bit31_clear", 0x1FF_FFFF_FFFF, 10);

    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    for fid in [f_onepass, f_hi32, f_neg] {
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    }
    verify_module(&opt).unwrap();

    let has_and = |fid| {
        let f = opt.defined_func(fid).unwrap();
        f.block_insts(BlockId::new(0)).any(|iid| f.insts[iid.index()].op == Opcode::And)
    };
    assert!(!has_and(f_onepass), "redundant 42-bit mask before lshr 10 + trunc i32 must fold");
    assert!(!has_and(f_hi32), "redundant 48-bit mask before lshr 16 + trunc i32 must fold");
    assert!(has_and(f_neg), "41-bit mask clears bit 31 after lshr 10 and must be kept");

    for x in [0u64, 1, 0x400, 0x1FF_FFFF_FFFF, 0x3FF_FFFF_FFFF, 0xFFFF_FC00_0000_0000, u64::MAX] {
        let args = [InterpValue::int(u128::from(x), 64)];
        for fid in [f_onepass, f_hi32, f_neg] {
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                "parity mismatch on {x:#x}"
            );
        }
    }
}

#[test]
fn folds_parallel_phi_ctz_clear_lsb_to_blsr_bit_exact() {
    use wz_ir::{BlockId, ICmpPred};
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("sum_set_bit_indices", vec![TypeId::I32], vec![TypeId::I32], CallingConv::Rust);
    let loop_bb;
    {
        let mut fb = mb.build_function(fid);
        let x0 = fb.param(0);
        let entry = fb.create_block();
        loop_bb = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let z0 = fb.const_int(TypeId::I32, 0);
        let c0 = fb.unop(Opcode::Ctz, InstFlags::NONE, x0);
        let nz0 = fb.icmp(ICmpPred::Ne, x0, z0);
        fb.branch(nz0, loop_bb, exit);

        fb.switch_to_block(loop_bb);
        let (x_phi_id, x_val) = fb.phi(TypeId::I32, &[(entry, x0)]);
        let (c_phi_id, c_val) = fb.phi(TypeId::I32, &[(entry, c0)]);
        let (acc_phi_id, acc_val) = fb.phi(TypeId::I32, &[(entry, z0)]);
        let one = fb.const_int(TypeId::I32, 1);
        let bit = fb.binop(Opcode::Shl, InstFlags::NONE, one, c_val);
        let mask = fb.unop(Opcode::Not, InstFlags::NONE, bit);
        let next_x = fb.binop(Opcode::And, InstFlags::NONE, x_val, mask);
        let next_c = fb.unop(Opcode::Ctz, InstFlags::NONE, next_x);
        let next_acc = fb.binop(Opcode::Add, InstFlags::NONE, acc_val, c_val);
        let nz = fb.icmp(ICmpPred::Ne, next_x, z0);
        fb.add_phi_incoming(x_phi_id, loop_bb, next_x);
        fb.add_phi_incoming(c_phi_id, loop_bb, next_c);
        fb.add_phi_incoming(acc_phi_id, loop_bb, next_acc);
        fb.branch(nz, loop_bb, exit);

        fb.switch_to_block(exit);
        let (_, res) = fb.phi(TypeId::I32, &[(entry, z0), (loop_bb, next_acc)]);
        fb.ret(&[res]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    verify_module(&opt).unwrap();

    let f = opt.defined_func(fid).unwrap();
    let loop_ops: Vec<Opcode> = f.block_insts(loop_bb).map(|iid| f.insts[iid.index()].op).collect();
    assert!(
        !loop_ops.contains(&Opcode::Shl) && !loop_ops.contains(&Opcode::Not),
        "parallel phi ctz clear-lsb must fold to x & (x - 1), got {loop_ops:?}"
    );
    assert!(f.block_insts(BlockId::new(0)).count() > 0);
    for v in [0u32, 1, 2, 3, 0x15, 0x8000_0001, 0x5555_AAAA, u32::MAX] {
        let args = [InterpValue::int(u128::from(v), 32)];
        assert_eq!(
            Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
            Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
            "parity mismatch for {v:#x}"
        );
    }
}

#[test]
fn folds_i128_bit_test_to_64bit_select_and_lshr_bit_exact() {
    use wz_ir::{BlockId, ICmpPred};
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let f_shl = mb.declare_function(
        "ascii_deny_shl",
        vec![TypeId::I128, TypeId::I32],
        vec![TypeId::I1],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_shl);
        let (mask, c) = (fb.param(0), fb.param(1));
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c128 = fb.cast(Opcode::ZExt, c, TypeId::I128);
        let one = fb.const_int(TypeId::I128, 1);
        let zero = fb.const_int(TypeId::I128, 0);
        let bit = fb.binop(Opcode::Shl, InstFlags::NONE, one, c128);
        let masked = fb.binop(Opcode::And, InstFlags::NONE, mask, bit);
        let res = fb.icmp(ICmpPred::Ne, masked, zero);
        fb.ret(&[res]);
        fb.finish();
    }
    let f_lshr = mb.declare_function(
        "ascii_deny_lshr_eq",
        vec![TypeId::I128, TypeId::I8],
        vec![TypeId::I1],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_lshr);
        let (mask, c) = (fb.param(0), fb.param(1));
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c128 = fb.cast(Opcode::ZExt, c, TypeId::I128);
        let one = fb.const_int(TypeId::I128, 1);
        let zero = fb.const_int(TypeId::I128, 0);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, mask, c128);
        let bit = fb.binop(Opcode::And, InstFlags::NONE, shifted, one);
        let res = fb.icmp(ICmpPred::Eq, bit, zero);
        fb.ret(&[res]);
        fb.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    for fid in [f_shl, f_lshr] {
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    }
    verify_module(&opt).unwrap();

    for fid in [f_shl, f_lshr] {
        let f = opt.defined_func(fid).unwrap();
        let has_i128_icmp = f.block_insts(BlockId::new(0)).any(|iid| {
            let inst = f.insts[iid.index()];
            inst.op == Opcode::ICmp
                && f.value_type(wz_ir::ValueId::new(f.inst_raw_operands(&inst)[0]))
                    == Some(TypeId::I128)
        });
        assert!(!has_i128_icmp, "i128 bit-test must fold away i128 ICmp in {}", f.name);
        assert!(
            f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select),
            "i128 bit-test must select between lo64 and hi64 words in {}",
            f.name
        );
    }

    let masks: [u128; 4] = [
        0,
        u128::MAX,
        0xA800_0000_0000_0001_8000_0000_0000_002F,
        (1u128 << 127) | (1u128 << 64) | (1u128 << 63) | 1,
    ];
    for m in masks {
        for c in [0u32, 1, 5, 31, 62, 63, 64, 65, 95, 126, 127] {
            let a1 = [InterpValue::int(m, 128), InterpValue::int(u128::from(c), 32)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(f_shl, &a1).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(f_shl, &a1).unwrap().status,
                "f_shl mismatch m={m:#x} c={c}"
            );
            let a2 = [InterpValue::int(m, 128), InterpValue::int(u128::from(c), 8)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(f_lshr, &a2).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(f_lshr, &a2).unwrap().status,
                "f_lshr mismatch m={m:#x} c={c}"
            );
        }
    }
}

#[test]
fn folds_const_undef_enum_packing_chain_to_constant() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let f_pack = mb.declare_function("pack_undef", vec![], vec![TypeId::I64], CallingConv::Win64);
    let f_or_x = mb.declare_function("or_undef", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
    {
        // Mirrors `Event::serialize` padding chain:
        // `(((zext(undef:i16) << 16) | 0x100) | (zext(undef:i32) << 32)) & !0xFF00 | 0x200 -> 0x200`
        let mut b = mb.build_function(f_pack);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let u16_v = b.const_undef(TypeId::I16);
        let u32_v = b.const_undef(TypeId::I32);
        let z16 = b.cast(Opcode::ZExt, u16_v, TypeId::I64);
        let c16 = b.const_int(TypeId::I64, 16);
        let s16 = b.binop(Opcode::Shl, InstFlags::NONE, z16, c16);
        let c100 = b.const_int(TypeId::I64, 0x100);
        let o1 = b.binop(Opcode::Or, InstFlags::NONE, s16, c100);
        let z32 = b.cast(Opcode::ZExt, u32_v, TypeId::I64);
        let c32 = b.const_int(TypeId::I64, 32);
        let s32 = b.binop(Opcode::Shl, InstFlags::NONE, z32, c32);
        let o2 = b.binop(Opcode::Or, InstFlags::NONE, o1, s32);
        let mask = b.const_int(TypeId::I64, !0xFF00u64 as u128);
        let masked = b.binop(Opcode::And, InstFlags::NONE, o2, mask);
        let c200 = b.const_int(TypeId::I64, 0x200);
        let res = b.binop(Opcode::Or, InstFlags::NONE, masked, c200);
        b.ret(&[res]);
        b.finish();
    }
    {
        // `((x | undef) + undef) ^ undef -> x`.
        let mut b = mb.build_function(f_or_x);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let x = b.param(0);
        let u = b.const_undef(TypeId::I64);
        let a = b.binop(Opcode::Or, InstFlags::NONE, x, u);
        let c = b.binop(Opcode::Add, InstFlags::NUW, a, u);
        let out = b.binop(Opcode::Xor, InstFlags::NONE, c, u);
        b.ret(&[out]);
        b.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let mut opt = orig.clone();
    for fid in [f_pack, f_or_x] {
        run_ic_and_dce(opt.defined_func_mut(fid).unwrap(), target);
    }
    verify_module(&opt).unwrap();

    let fp = opt.defined_func(f_pack).unwrap();
    let ops: Vec<Opcode> = fp.block_insts(wz_ir::BlockId::new(0)).map(|id| fp.insts[id.index()].op).collect();
    assert_eq!(ops, vec![Opcode::ConstInt, Opcode::Return], "pack_undef must fold to const 0x200: {ops:?}");
    let out = Interpreter::new(&opt, InterpConfig::default()).run(f_pack, &[]).unwrap();
    assert_eq!(out.status, wz_ir::InterpStatus::Returned(vec![InterpValue::i64(0x200)]));

    let fx = opt.defined_func(f_or_x).unwrap();
    let ops_x: Vec<Opcode> = fx.block_insts(wz_ir::BlockId::new(0)).map(|id| fx.insts[id.index()].op).collect();
    assert_eq!(ops_x, vec![Opcode::Return], "or_undef must fold directly to param x: {ops_x:?}");
    let out_x = Interpreter::new(&opt, InterpConfig::default()).run(f_or_x, &[InterpValue::i64(0x1234_5678)]).unwrap();
    assert_eq!(out_x.status, wz_ir::InterpStatus::Returned(vec![InterpValue::i64(0x1234_5678)]));
}
