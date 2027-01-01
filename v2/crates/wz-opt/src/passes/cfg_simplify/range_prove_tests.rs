use crate::passes::{CfgSimplifyPass, InstCombinePass};
use crate::pipeline::{OptPipeline, OptPipelineConfig};
use wz_ir::{
    BlockId, CallingConv, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue,
    Interpreter, Module, ModuleBuilder, Opcode, TypeId, verify_module,
};
use wz_target::{OptLevel, TargetSpec};

fn run_cfg_simplify(orig: &Module) -> Module {
    let mut opt = orig.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, orig.target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.run_module(&mut opt, None).unwrap();
    verify_module(&opt).unwrap();
    opt
}

fn run_cfg_instcombine(orig: &Module) -> Module {
    let mut opt = orig.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, orig.target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(InstCombinePass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.run_module(&mut opt, None).unwrap();
    verify_module(&opt).unwrap();
    opt
}

#[test]
fn indexed_ranges_keep_exact_carry_boundary() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let fid = mb.declare_function("bounds", vec![TypeId::I8; 10], vec![TypeId::I8], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let entry = b.create_block();
    b.switch_to_block(entry);
    for i in 0..9 {
        b.set_value_range(b.param(i), wz_ir::ValueRange::new(0, 255 - i as u128));
    }
    let x = b.param(8);
    let y = b.param(9);
    b.ret(&[x]);
    b.finish();
    let m = mb.finish();
    verify_module(&m).unwrap();
    let f = m.defined_func(fid).unwrap();
    let cfg = super::CfgInfo::compute(f);
    let dom = super::DomTree::compute(f, &cfg);
    let p = super::DiffProver::new(f, &dom);
    assert!(p.is_below_max_by(x, 8, entry, 8));
    assert!(!p.is_below_max_by(x, 9, entry, 8));
    assert!(!p.is_below_max_by(y, 1, entry, 8));
}

#[test]
fn checked_product_low_bits_prove_only_safe_unsigned_adds() {
    for (scale, offset, signed, flags) in [
        (2, 1, false, 1),
        (32, 7, false, 1),
        (256, 255, false, 1),
        (2, 2, false, 2),
        (3, 1, false, 2),
        (2, 1, true, 2),
        (2, 2, true, 2),
    ] {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("index", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let [entry, add, fail, ok] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let x = b.param(0);
            let k = b.const_int(TypeId::I64, scale);
            let c = b.const_int(TypeId::I64, offset);
            let mul = b.int_overflow(Opcode::MulOverflow, false, k, x);
            let product = b.extract_result(mul, 0);
            let overflow = b.extract_result(mul, 1);
            b.branch(overflow, fail, add);
            b.switch_to_block(add);
            let sum = b.int_overflow(Opcode::AddOverflow, signed, c, product);
            let carry = b.extract_result(sum, 1);
            b.branch(carry, fail, ok);
            b.switch_to_block(fail);
            b.trap(wz_ir::TrapCode::Overflow);
            b.switch_to_block(ok);
            let result = b.extract_result(sum, 0);
            b.ret(&[result]);
            b.finish();
        }
        let orig = mb.finish();
        let opt = run_cfg_simplify(&orig);
        let f = opt.defined_func(fid).unwrap();
        let remaining = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .map(|iid| &f.insts[iid.index()])
            .filter(|i| i.op == Opcode::ExtractResult && i.aux == 1)
            .count();
        assert_eq!(remaining, flags, "{scale} * x + {offset}, signed={signed}");
        let last = u64::MAX / scale as u64;
        for x in [0, 1, i64::MAX as u64 / 2, last, last + 1, u64::MAX] {
            let eval = |m: &Module| {
                let mut vm = Interpreter::new(m, InterpConfig::default());
                vm.run(fid, &[InterpValue::i64(x as i64)]).unwrap().status
            };
            assert_eq!(eval(&opt), eval(&orig));
        }
    }
}

#[test]
fn offset_plus_min_rem_fits_and_does_not_overflow_bit_exact() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "dict_slice_check",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(fid);
        let [bb, ok_bb, trap_bb] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(bb);
        let (pos, raw_cnt) = (b.param(0), b.param(1));
        let mask = b.const_int(TypeId::I64, 0x7fff);
        let lim = b.const_int(TypeId::I64, 0x8000);
        let off = b.binop(Opcode::And, InstFlags::NONE, pos, mask);
        let rem = b.binop(Opcode::Sub, InstFlags::NONE, lim, off);
        let take_raw = b.icmp(ICmpPred::Ult, raw_cnt, rem);
        let cnt = b.select(take_raw, raw_cnt, rem);
        let pair = b.int_overflow(Opcode::AddOverflow, false, off, cnt);
        let sum = b.extract_result(pair, 0);
        let ov = b.extract_result(pair, 1);
        let oob = b.icmp(ICmpPred::Ugt, sum, lim);
        let wrap = b.icmp(ICmpPred::Ult, sum, off);
        let bad0 = b.binop(Opcode::Or, InstFlags::NONE, ov, oob);
        let bad = b.binop(Opcode::Or, InstFlags::NONE, bad0, wrap);
        b.branch(bad, trap_bb, ok_bb);

        b.switch_to_block(trap_bb);
        b.trap(wz_ir::TrapCode::BoundsCheck);

        b.switch_to_block(ok_bb);
        b.ret(&[sum]);
        b.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let single = run_cfg_simplify(&orig);
    let fs = single.defined_func(fid).unwrap();
    let ov_extracts: usize = (0..fs.blocks.len())
        .flat_map(|bi| fs.block_insts(BlockId::from_usize(bi)))
        .filter(|iid| {
            let inst = &fs.insts[iid.index()];
            inst.op == Opcode::ExtractResult && inst.aux == 1
        })
        .count();
    let remaining_icmps: usize = (0..fs.blocks.len())
        .flat_map(|bi| fs.block_insts(BlockId::from_usize(bi)))
        .filter(|iid| fs.insts[iid.index()].op == Opcode::ICmp)
        .count();
    assert_eq!(ov_extracts, 0, "expected AddOverflow flag extract folded by CfgSimplifyPass");
    assert_eq!(remaining_icmps, 1, "expected only min-select ICmp left (oob + wrap folded)");

    let opt = run_cfg_instcombine(&orig);
    let f = opt.defined_func(fid).unwrap();
    let trap_cnt: usize = (0..f.blocks.len())
        .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
        .filter(|iid| f.insts[iid.index()].op == Opcode::Trap)
        .count();
    assert_eq!(trap_cnt, 0, "expected ov + oob + wrap trap eliminated");

    for (pos, cnt) in [(0u64, 0u64), (0, 0x9000), (0x7fff, 100), (0x12345, 5), (u64::MAX, u64::MAX)] {
        let eval = |m: &Module| {
            let mut vm = Interpreter::new(m, InterpConfig::default());
            vm.run(fid, &[InterpValue::i64(pos as i64), InterpValue::i64(cnt as i64)])
                .unwrap()
                .status
        };
        assert_eq!(eval(&opt), eval(&orig));
    }
}

#[test]
fn sub_gap_guard_proves_two_literal_bounds_and_rejects_unproven_underflow() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let build = |nuw: bool| {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "decompress_check",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let [entry, hot, ret_bad] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let (pos, end) = (b.param(0), b.param(1));
        let rem = b.binop(Opcode::Sub, if nuw { InstFlags::NUW } else { InstFlags::NONE }, end, pos);
        let c259 = b.const_int(TypeId::I64, 259);
        let ok = b.icmp(ICmpPred::Uge, rem, c259);
        b.branch(ok, hot, ret_bad);

        b.switch_to_block(hot);
        let c1 = b.const_int(TypeId::I64, 1);
        let p1 = b.binop(Opcode::Add, InstFlags::NONE, pos, c1);
        let oob0 = b.icmp(ICmpPred::Uge, pos, end);
        let oob1 = b.icmp(ICmpPred::Uge, p1, end);
        let any_oob = b.binop(Opcode::Or, InstFlags::NONE, oob0, oob1);
        let r = b.cast(Opcode::ZExt, any_oob, TypeId::I64);
        b.ret(&[r]);

        b.switch_to_block(ret_bad);
        let c9 = b.const_int(TypeId::I64, 9);
        b.ret(&[c9]);
        b.finish();
        (mb.finish(), fid, hot)
    };

    // With NUW, `end - pos >= 259` proves both `pos < end` and `pos + 1 < end`.
    let (orig_nuw, fid_nuw, hot_nuw) = build(true);
    verify_module(&orig_nuw).unwrap();
    let opt_nuw = run_cfg_simplify(&orig_nuw);
    let hot_icmps = opt_nuw
        .defined_func(fid_nuw)
        .unwrap()
        .block_insts(hot_nuw)
        .filter(|iid| opt_nuw.defined_func(fid_nuw).unwrap().insts[iid.index()].op == Opcode::ICmp)
        .count();
    assert_eq!(hot_icmps, 0, "expected both literal bounds checks eliminated");

    // Without NUW or `pos <= end`, `end=0, pos=1` wraps to `u64::MAX >= 259` and MUST NOT fold!
    let (orig_wrap, fid_wrap, hot_wrap) = build(false);
    verify_module(&orig_wrap).unwrap();
    let opt_wrap = run_cfg_simplify(&orig_wrap);
    let wrap_icmps = opt_wrap
        .defined_func(fid_wrap)
        .unwrap()
        .block_insts(hot_wrap)
        .filter(|iid| opt_wrap.defined_func(fid_wrap).unwrap().insts[iid.index()].op == Opcode::ICmp)
        .count();
    assert_eq!(wrap_icmps, 2, "must not fold underflowable Sub(end, pos) >= 259");
    let mut vm_orig = Interpreter::new(&orig_wrap, InterpConfig::default());
    let mut vm_opt = Interpreter::new(&opt_wrap, InterpConfig::default());
    assert_eq!(
        vm_orig.run(fid_wrap, &[InterpValue::i64(1), InterpValue::i64(0)]).unwrap().status,
        InterpStatus::Returned(vec![InterpValue::i64(1)])
    );
    assert_eq!(
        vm_opt.run(fid_wrap, &[InterpValue::i64(1), InterpValue::i64(0)]).unwrap().status,
        InterpStatus::Returned(vec![InterpValue::i64(1)])
    );
}


fn count_traps(func: &wz_ir::Function) -> usize {
    func.blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, _)| func.block_insts(BlockId::from_usize(bi)))
        .filter(|&iid| func.insts[iid.index()].op == Opcode::Trap)
        .count()
}

#[test]
fn lz4_mflimit_sub_12_proves_add_8_no_wrap_and_in_bounds() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "lz4_probe_check",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(fid);
        let [entry, ok_start, ok_len, check_cur, in_lim, ok_wrap, ok_hi, trap, ret0] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let (start, len, cur) = (b.param(0), b.param(1), b.param(2));
        let c0 = b.const_int(TypeId::I64, 0);
        let c8 = b.const_int(TypeId::I64, 8);
        let c12 = b.const_int(TypeId::I64, 12);
        let c13 = b.const_int(TypeId::I64, 13);
        let start_le = b.icmp(ICmpPred::Ule, start, len);
        b.branch(start_le, ok_start, ret0);

        b.switch_to_block(ok_start);
        let span = b.binop(Opcode::Sub, InstFlags::NONE, len, start);
        let enough = b.icmp(ICmpPred::Uge, span, c13);
        b.branch(enough, ok_len, ret0);

        b.switch_to_block(ok_len);
        let mflimit = b.binop(Opcode::Sub, InstFlags::NONE, len, c12);
        b.jump(check_cur);

        b.switch_to_block(check_cur);
        let le_lim = b.icmp(ICmpPred::Ule, cur, mflimit);
        b.branch(le_lim, in_lim, ret0);

        b.switch_to_block(in_lim);
        let end8 = b.binop(Opcode::Add, InstFlags::NONE, cur, c8);
        let wrap = b.icmp(ICmpPred::Ult, end8, cur);
        b.branch(wrap, trap, ok_wrap);

        b.switch_to_block(ok_wrap);
        let oob = b.icmp(ICmpPred::Ugt, end8, len);
        b.branch(oob, trap, ok_hi);

        b.switch_to_block(trap);
        b.trap(wz_ir::TrapCode::BoundsCheck);

        b.switch_to_block(ok_hi);
        b.ret(&[end8]);

        b.switch_to_block(ret0);
        b.ret(&[c0]);
        b.finish();
    }
    let orig = mb.finish();
    verify_module(&orig).unwrap();
    let opt = run_cfg_instcombine(&orig);
    assert_eq!(count_traps(opt.defined_func(fid).unwrap()), 0, "expected lz4 cur+8 wrap + oob checks eliminated");

    for (start, len, cur) in [(0u64, 100u64, 0u64), (0, 100, 88), (0, 100, 89), (5, 17, 0), (0, 13, 1)] {
        let eval = |m: &Module| {
            let mut vm = Interpreter::new(m, InterpConfig::default());
            vm.run(fid, &[InterpValue::i64(start as i64), InterpValue::i64(len as i64), InterpValue::i64(cur as i64)])
                .unwrap()
                .status
        };
        assert_eq!(eval(&opt), eval(&orig));
    }
}

#[test]
fn rotated_loop_phi_lower_bound_eliminates_chained_sub_16_checks() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let build = |latch_min: u128| {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "crc_64b_loop",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let [pre, hdr, b1, b2, b3, latch, trap, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(pre);
        let rem0 = b.param(0);
        let c16 = b.const_int(TypeId::I64, 16);
        let c64 = b.const_int(TypeId::I64, 64);
        let clatch = b.const_int(TypeId::I64, latch_min);
        let enter = b.icmp(ICmpPred::Uge, rem0, c64);
        b.branch(enter, hdr, exit);

        b.switch_to_block(hdr);
        let (rphi, rem) = b.phi(TypeId::I64, &[(pre, rem0)]);
        let bad0 = b.icmp(ICmpPred::Ult, rem, c16);
        b.branch(bad0, trap, b1);

        b.switch_to_block(b1);
        let rem1 = b.binop(Opcode::Sub, InstFlags::NONE, rem, c16);
        let bad1 = b.icmp(ICmpPred::Ult, rem1, c16);
        b.branch(bad1, trap, b2);

        b.switch_to_block(b2);
        let rem2 = b.binop(Opcode::Sub, InstFlags::NONE, rem1, c16);
        let bad2 = b.icmp(ICmpPred::Ult, rem2, c16);
        b.branch(bad2, trap, b3);

        b.switch_to_block(b3);
        let rem3 = b.binop(Opcode::Sub, InstFlags::NONE, rem2, c16);
        let bad3 = b.icmp(ICmpPred::Ult, rem3, c16);
        b.branch(bad3, trap, latch);

        b.switch_to_block(latch);
        let rem4 = b.binop(Opcode::Sub, InstFlags::NONE, rem3, c16);
        b.add_phi_incoming(rphi, latch, rem4);
        let more = b.icmp(ICmpPred::Uge, rem4, clatch);
        b.branch(more, hdr, exit);

        b.switch_to_block(trap);
        b.trap(wz_ir::TrapCode::BoundsCheck);

        b.switch_to_block(exit);
        let (_, out) = b.phi(TypeId::I64, &[(pre, rem0), (latch, rem4)]);
        b.ret(&[out]);
        b.finish();
        (mb.finish(), fid)
    };

    let (orig64, fid64) = build(64);
    verify_module(&orig64).unwrap();
    let opt64 = run_cfg_instcombine(&orig64);
    assert_eq!(count_traps(opt64.defined_func(fid64).unwrap()), 0, "expected all 4 rem < 16 checks eliminated");
    for n in [0u64, 63, 64, 127, 256] {
        let eval = |m: &Module| {
            let mut vm = Interpreter::new(m, InterpConfig::default());
            vm.run(fid64, &[InterpValue::i64(n as i64)]).unwrap().status
        };
        assert_eq!(eval(&opt64), eval(&orig64));
    }

    // Negative: latch checks >= 32, so 3rd/4th sub-16 checks can trap and MUST remain!
    let (orig32, fid32) = build(32);
    verify_module(&orig32).unwrap();
    let opt32 = run_cfg_instcombine(&orig32);
    assert_eq!(count_traps(opt32.defined_func(fid32).unwrap()), 1, "must keep trap when latch only guarantees >= 32");
}

fn enumerate_bitmap_traps(flags: InstFlags, rotated: bool, guarded: bool) -> usize {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "enumerate_bitmap", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    let mut fb = mb.build_function(fid);
    let (base, n) = (fb.param(0), fb.param(1));
    let [pre, hdr, latch, trap, exit] = std::array::from_fn(|_| fb.create_block());
    fb.switch_to_block(pre);
    let [zero, one, six, mask, stride] = [0, 1, 6, 63, 48].map(|k| fb.const_int(TypeId::I64, k));
    let bytes = fb.binop(Opcode::Mul, flags, n, stride);
    let end = fb.ptr_offset(base, bytes);
    let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, six);
    let rem = fb.binop(Opcode::And, InstFlags::NONE, n, mask);
    let nz = fb.icmp(ICmpPred::Ne, rem, zero);
    let extra = fb.cast(Opcode::ZExt, nz, TypeId::I64);
    let words = fb.add(q, extra);
    if guarded {
        let enter = fb.icmp(ICmpPred::Ne, n, zero);
        fb.branch(enter, hdr, exit);
    } else {
        fb.jump(hdr);
    }
    fb.switch_to_block(hdr);
    let (pp, ptr) = fb.phi(TypeId::PTR, &[(pre, base)]);
    let (ip, idx) = fb.phi(TypeId::I64, &[(pre, zero)]);
    if !rotated {
        let body = fb.create_block();
        let done = fb.icmp(ICmpPred::Eq, ptr, end);
        fb.branch(done, exit, body);
        fb.switch_to_block(body);
    }
    let word = fb.binop(Opcode::LShr, InstFlags::NONE, idx, six);
    let ok = fb.icmp(ICmpPred::Ult, word, words);
    fb.branch(ok, latch, trap);
    fb.switch_to_block(latch);
    let next = fb.ptr_offset(ptr, stride);
    let inc = fb.add(idx, one);
    fb.add_phi_incoming(pp, latch, next);
    fb.add_phi_incoming(ip, latch, inc);
    if rotated {
        let more = fb.icmp(ICmpPred::Ne, next, end);
        fb.branch(more, hdr, exit);
    } else {
        fb.jump(hdr);
    }
    fb.switch_to_block(trap);
    fb.trap(wz_ir::TrapCode::BoundsCheck);
    fb.switch_to_block(exit);
    fb.ret(&[n]);
    fb.finish();
    let opt = run_cfg_simplify(&mb.finish());
    count_traps(&opt.functions[0])
}

#[test]
fn enumerate_bitmap_proves_lockstep_bounds() {
    assert_eq!(enumerate_bitmap_traps(InstFlags::NUW, false, false), 0);
    assert_eq!(enumerate_bitmap_traps(InstFlags::NUW, true, true), 0);
}

#[test]
fn enumerate_bitmap_requires_exact_extent_and_guarded_rotation() {
    assert_eq!(enumerate_bitmap_traps(InstFlags::NONE, false, false), 1);
    assert_eq!(enumerate_bitmap_traps(InstFlags::NUW, true, false), 1);
}

#[test]
fn proves_bitmap_ceil_shr_bounds_check_and_rejects_unconstrained() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "bitmap_ceil_shr_ok", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let (i, n) = (fb.param(0), fb.param(1));
        let [bb0, bb_in, bb_ok, bb_trap, bb_ret] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(bb0);
        let (c6, c63, c0) = (fb.const_int(TypeId::I64, 6), fb.const_int(TypeId::I64, 63), fb.const_int(TypeId::I64, 0));
        let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, c6);
        let rem = fb.binop(Opcode::And, InstFlags::NONE, n, c63);
        let has_rem = fb.icmp(ICmpPred::Ne, rem, c0);
        let rem_u64 = fb.cast(Opcode::ZExt, has_rem, TypeId::I64);
        let words = fb.add(q, rem_u64);
        let in_bounds = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(in_bounds, bb_in, bb_ret);
        fb.switch_to_block(bb_in);
        let word_idx = fb.binop(Opcode::LShr, InstFlags::NONE, i, c6);
        let chk = fb.icmp(ICmpPred::Ult, word_idx, words);
        fb.branch(chk, bb_ok, bb_trap);
        fb.switch_to_block(bb_trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bb_ok);
        fb.ret(&[word_idx]);
        fb.switch_to_block(bb_ret);
        fb.ret(&[c0]);
        fb.finish();
    }
    let opt = run_cfg_simplify(&mb.finish());
    assert_eq!(count_traps(&opt.functions[0]), 0);

    let mut mb2 = ModuleBuilder::new(target);
    let fid2 = mb2.declare_function(
        "bitmap_ceil_shr_ule_must_keep", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb2.build_function(fid2);
        let (i, n) = (fb.param(0), fb.param(1));
        let [bb0, bb_in, bb_ok, bb_trap, bb_ret] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(bb0);
        let (c6, c63, c0) = (fb.const_int(TypeId::I64, 6), fb.const_int(TypeId::I64, 63), fb.const_int(TypeId::I64, 0));
        let q = fb.binop(Opcode::LShr, InstFlags::NONE, n, c6);
        let rem = fb.binop(Opcode::And, InstFlags::NONE, n, c63);
        let has_rem = fb.icmp(ICmpPred::Ne, rem, c0);
        let rem_u64 = fb.cast(Opcode::ZExt, has_rem, TypeId::I64);
        let words = fb.add(q, rem_u64);
        let le_n = fb.icmp(ICmpPred::Ule, i, n);
        fb.branch(le_n, bb_in, bb_ret);
        fb.switch_to_block(bb_in);
        let word_idx = fb.binop(Opcode::LShr, InstFlags::NONE, i, c6);
        let chk = fb.icmp(ICmpPred::Ult, word_idx, words);
        fb.branch(chk, bb_ok, bb_trap);
        fb.switch_to_block(bb_trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bb_ok);
        fb.ret(&[word_idx]);
        fb.switch_to_block(bb_ret);
        fb.ret(&[c0]);
        fb.finish();
    }
    let opt2 = run_cfg_simplify(&mb2.finish());
    assert_eq!(count_traps(&opt2.functions[0]), 1);
}

#[test]
fn proves_and_cap_minus_one_only_when_nonzero() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "mask_cap_nonzero", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let (h, cap) = (fb.param(0), fb.param(1));
        let [bb0, bb_in, bb_ok, bb_trap, bb_ret] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(bb0);
        let c0 = fb.const_int(TypeId::I64, 0);
        let cm1 = fb.const_int(TypeId::I64, u64::MAX as u128);
        let nz = fb.icmp(ICmpPred::Ne, cap, c0);
        fb.branch(nz, bb_in, bb_ret);
        fb.switch_to_block(bb_in);
        let mask = fb.add(cap, cm1);
        let idx = fb.binop(Opcode::And, InstFlags::NONE, h, mask);
        let chk = fb.icmp(ICmpPred::Ult, idx, cap);
        fb.branch(chk, bb_ok, bb_trap);
        fb.switch_to_block(bb_trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bb_ok);
        fb.ret(&[idx]);
        fb.switch_to_block(bb_ret);
        fb.ret(&[c0]);
        fb.finish();
    }
    let opt = run_cfg_simplify(&mb.finish());
    assert_eq!(count_traps(&opt.functions[0]), 0);

    let mut mb2 = ModuleBuilder::new(target);
    let fid2 = mb2.declare_function(
        "mask_cap_maybe_zero", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb2.build_function(fid2);
        let (h, cap) = (fb.param(0), fb.param(1));
        let [bb0, bb_ok, bb_trap] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(bb0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let mask = fb.sub(cap, c1);
        let idx = fb.binop(Opcode::And, InstFlags::NONE, h, mask);
        let chk = fb.icmp(ICmpPred::Ult, idx, cap);
        fb.branch(chk, bb_ok, bb_trap);
        fb.switch_to_block(bb_trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bb_ok);
        fb.ret(&[idx]);
        fb.finish();
    }
    let opt2 = run_cfg_simplify(&mb2.finish());
    assert_eq!(count_traps(&opt2.functions[0]), 1);
}

#[test]
fn proves_fused_div_mod_and_add_one_and_overflow_discharge() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "fused_urem_and_ovf", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let (x, d) = (fb.param(0), fb.param(1));
        let [bb0, bb_ok1, bb_ok2, bb_ok3, bb_trap] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(bb0);
        let q = fb.udiv(x, d);
        let prod = fb.mul(q, d);
        let r = fb.sub(x, prod);
        let chk1 = fb.icmp(ICmpPred::Ult, r, d);
        fb.branch(chk1, bb_ok1, bb_trap);
        fb.switch_to_block(bb_ok1);
        let c1 = fb.const_int(TypeId::I64, 1);
        let ov_pair = fb.int_overflow(Opcode::AddOverflow, false, r, c1);
        let r_plus_1 = fb.extract_result(ov_pair, 0);
        let ov_flag = fb.extract_result(ov_pair, 1);
        fb.branch(ov_flag, bb_trap, bb_ok2);
        fb.switch_to_block(bb_ok2);
        let chk2 = fb.icmp(ICmpPred::Ule, r_plus_1, d);
        fb.branch(chk2, bb_ok3, bb_trap);
        fb.switch_to_block(bb_trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bb_ok3);
        fb.ret(&[r_plus_1]);
        fb.finish();
    }
    let opt = run_cfg_simplify(&mb.finish());
    assert_eq!(count_traps(&opt.functions[0]), 0);
}

#[test]
fn rejects_wrapping_add_one_when_only_ule_known() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "add_one_ule_must_keep", vec![TypeId::I64, TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let (x, len) = (fb.param(0), fb.param(1));
        let [bb0, bb_in, bb_ok, bb_trap, bb_ret] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(bb0);
        let (c0, c1) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1));
        let le = fb.icmp(ICmpPred::Ule, x, len);
        fb.branch(le, bb_in, bb_ret);
        fb.switch_to_block(bb_in);
        let x1 = fb.add(x, c1);
        let chk = fb.icmp(ICmpPred::Ule, x1, len);
        fb.branch(chk, bb_ok, bb_trap);
        fb.switch_to_block(bb_trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bb_ok);
        fb.ret(&[x1]);
        fb.switch_to_block(bb_ret);
        fb.ret(&[c0]);
        fb.finish();
    }
    let opt = run_cfg_simplify(&mb.finish());
    assert_eq!(count_traps(&opt.functions[0]), 1);
}

#[test]
fn eliminates_monotonic_unit_iv_sub_start_bounds_check() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "coin_change_bce", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let coin = fb.param(0);
        let [entry, hdr, ok1, ok2, trap1, trap2, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let (c0, c1, c8193) = (fb.const_int(TypeId::I64, 0), fb.const_int(TypeId::I64, 1), fb.const_int(TypeId::I64, 8193));
        let enter = fb.icmp(ICmpPred::Slt, coin, c8193);
        fb.branch(enter, hdr, exit);
        fb.switch_to_block(hdr);
        let (j_phi, j) = fb.phi(TypeId::I64, &[(entry, coin)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let in_j = fb.icmp(ICmpPred::Ult, j, c8193);
        fb.branch(in_j, ok1, trap1);
        fb.switch_to_block(ok1);
        let sub = fb.sub(j, coin);
        let in_sub = fb.icmp(ICmpPred::Ult, sub, c8193);
        fb.branch(in_sub, ok2, trap2);
        fb.switch_to_block(ok2);
        let acc_n = fb.add(acc, sub);
        let j_n = fb.add(j, c1);
        fb.add_phi_incoming(j_phi, ok2, j_n);
        fb.add_phi_incoming(acc_phi, ok2, acc_n);
        let more = fb.icmp(ICmpPred::Slt, j_n, c8193);
        fb.branch(more, hdr, exit);
        fb.switch_to_block(trap1);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(trap2);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(exit);
        let (_, res) = fb.phi(TypeId::I64, &[(entry, c0), (ok2, acc_n)]);
        fb.ret(&[res]);
        fb.finish();
    }
    let orig = mb.finish();
    assert_eq!(count_traps(&orig.functions[0]), 2);
    let opt = run_cfg_simplify(&orig);
    assert_eq!(count_traps(&opt.functions[0]), 1);
}


#[test]
fn a_sum_behind_an_overflow_check_does_not_prove_the_check() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("checked", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let [entry, ok, overflowed] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let one = fb.const_int(TypeId::I64, 1);
        let sum = fb.int_overflow(Opcode::AddOverflow, false, x, one);
        let wrapped = fb.extract_result(sum, 1);
        fb.branch(wrapped, overflowed, ok);
        fb.switch_to_block(overflowed);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(ok);
        let next = fb.binop(Opcode::Add, InstFlags::NUW, x, one);
        fb.ret(&[next]);
        fb.finish();
    }
    let opt = run_cfg_simplify(&mb.finish());
    assert_eq!(count_traps(&opt.functions[0]), 1, "the overflow check was removed");
}

#[test]
fn eliminates_masked_add_sub_bounds_and_add_overflow_via_sub_range_guard() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "dict_probe_bce",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let (pos, best_len) = (fb.param(0), fb.param(1));
        let [entry, in_range, ok1, ok2, ok3, trap1, trap2, trap3, bail] =
            std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c8 = fb.const_int(TypeId::I64, 8);
        let cmask = fb.const_int(TypeId::I64, 0x7fff);
        let c258 = fb.const_int(TypeId::I64, 0x102);
        let clim = fb.const_int(TypeId::I64, 0x8102);
        // Guard: `(best_len - 1) <u 0x102` proves `1 <= best_len <= 0x102`.
        let bm1 = fb.sub(best_len, c1);
        let ok_len = fb.icmp(ICmpPred::Ult, bm1, c258);
        fb.branch(ok_len, in_range, bail);
        fb.switch_to_block(in_range);
        let idx = fb.binop(Opcode::And, InstFlags::NONE, pos, cmask);
        let sum = fb.add(idx, best_len);
        let off0 = fb.sub(sum, c1);
        let chk0 = fb.icmp(ICmpPred::Ult, off0, clim);
        fb.branch(chk0, ok1, trap1);
        fb.switch_to_block(ok1);
        let off1 = fb.add(off0, c1);
        let chk1 = fb.icmp(ICmpPred::Ult, off1, clim);
        fb.branch(chk1, ok2, trap2);
        fb.switch_to_block(ok2);
        // Masked `idx + 8` cannot overflow unsigned 64-bit arithmetic.
        let ov = fb.int_overflow(Opcode::AddOverflow, false, idx, c8);
        let ov_flag = fb.extract_result(ov, 1);
        let idx8 = fb.extract_result(ov, 0);
        fb.branch(ov_flag, trap3, ok3);
        fb.switch_to_block(ok3);
        let out = fb.add(off1, idx8);
        fb.ret(&[out]);
        for tr in [trap1, trap2, trap3] {
            fb.switch_to_block(tr);
            fb.trap(wz_ir::TrapCode::BoundsCheck);
        }
        fb.switch_to_block(bail);
        fb.ret(&[c0]);
        fb.finish();
    }
    let orig = mb.finish();
    assert_eq!(count_traps(&orig.functions[0]), 3);
    let opt = run_cfg_simplify(&orig);
    assert_eq!(count_traps(&opt.functions[0]), 0, "all three bounds/overflow checks should fold");
}

#[test]
fn eliminates_bounds_via_umin_select_and_csinc_nonzero() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "dict_preloop_bce",
        vec![TypeId::I64, TypeId::I32, TypeId::I32],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let (pos, lookahead, cur_len) = (fb.param(0), fb.param(1), fb.param(2));
        let [entry, body, ok, trap, bail] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let c0_32 = fb.const_int(TypeId::I32, 0);
        let c1_32 = fb.const_int(TypeId::I32, 1);
        let c258_a = fb.const_int(TypeId::I32, 0x102);
        let c258_b = fb.const_int(TypeId::I32, 0x102);
        let c0_64 = fb.const_int(TypeId::I64, 0);
        let c1_64 = fb.const_int(TypeId::I64, 1);
        let cmask = fb.const_int(TypeId::I64, 0x7fff);
        let clim = fb.const_int(TypeId::I64, 0x8102);
        // `max_len = min(lookahead, 0x102)`, `best = if cur_len == 0 { 1 } else { cur_len }`.
        let gt = fb.icmp(ICmpPred::Ugt, lookahead, c258_a);
        let max_len = fb.select(gt, c258_b, lookahead);
        let is_z = fb.icmp(ICmpPred::Eq, cur_len, c0_32);
        let best = fb.select(is_z, c1_32, cur_len);
        let can_probe = fb.icmp(ICmpPred::Ugt, max_len, best);
        fb.branch(can_probe, body, bail);
        fb.switch_to_block(body);
        let best64 = fb.cast(Opcode::ZExt, best, TypeId::I64);
        let idx = fb.binop(Opcode::And, InstFlags::NONE, pos, cmask);
        let sum = fb.add(idx, best64);
        let off = fb.sub(sum, c1_64);
        let chk = fb.icmp(ICmpPred::Ult, off, clim);
        fb.branch(chk, ok, trap);
        fb.switch_to_block(ok);
        fb.ret(&[off]);
        fb.switch_to_block(trap);
        fb.trap(wz_ir::TrapCode::BoundsCheck);
        fb.switch_to_block(bail);
        fb.ret(&[c0_64]);
        fb.finish();
    }
    let orig = mb.finish();
    assert_eq!(count_traps(&orig.functions[0]), 1);
    let opt = run_cfg_simplify(&orig);
    assert_eq!(count_traps(&opt.functions[0]), 0, "pre-loop min+csinc bounds check should fold");
}
