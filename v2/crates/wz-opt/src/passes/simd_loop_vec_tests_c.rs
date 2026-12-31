use wz_ir::{
    CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, ModuleBuilder, Opcode,
    TargetSpec, TypeId,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::diff_check_pass;

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn tiny_peel_checks_exit_dominance_and_rewrites_only_the_matching_phi_edge() {
    // The early return bypasses normal -> mid -> via. A direct use in ret
    // needs dominance of ret, but a PHI input only needs it on its own edge.
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    for (early, use_phi) in [(false, false), (true, true), (true, false)] {
        let mut mb = ModuleBuilder::new(target);
        let k = mb.declare_function(
            "counter",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut b = mb.build_function(k);
        let stop = b.param(0);
        let pre = b.create_block();
        let hdr = b.create_block();
        let body = b.create_block();
        let latch = b.create_block();
        let normal = b.create_block();
        let mid = b.create_block();
        let via = b.create_block();
        let ret = b.create_block();

        b.switch_to_block(pre);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let two = b.const_int(TypeId::I64, 2);
        b.jump(hdr);
        b.switch_to_block(hdr);
        let (ph, i) = b.phi(TypeId::I64, &[(pre, zero)]);
        let done = b.icmp(ICmpPred::Uge, i, two);
        b.branch(done, normal, body);
        b.switch_to_block(body);
        let found = b.icmp(ICmpPred::Eq, i, stop);
        b.branch(found, if early { ret } else { normal }, latch);
        b.switch_to_block(latch);
        let next = b.binop(Opcode::Add, InstFlags::NONE, i, one);
        b.jump(hdr);
        b.add_phi_incoming(ph, latch, next);

        b.switch_to_block(normal);
        b.jump(mid);
        b.switch_to_block(mid);
        b.jump(via);
        b.switch_to_block(via);
        b.jump(ret);
        b.switch_to_block(ret);
        let result = if use_phi {
            b.phi(TypeId::I64, &[(body, i), (via, i)]).1
        } else {
            i
        };
        b.ret(&[result]);
        b.finish();

        let mut m = mb.finish();
        wz_ir::verify_function(&m, k).unwrap();
        let f = m.defined_func_mut(k).unwrap();
        let before = f.blocks.len();
        TinyConstLoopUnrollPass
            .run(f, None, &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        if !early || use_phi {
            assert!(f.blocks.len() > before, "legal peel should still fire");
        }
        wz_ir::verify_function(&m, k).unwrap();
    }
}

#[test]
fn part_b1_tiny_const_loop_unroll_handles_6_cold_panic_blocks() {
    // Part B.1: 2-trip outer loop with a child inner loop and 6 cold panic stubs
    // (matching `Network::evaluate`'s 6 `slice_index_fail` blocks) must unroll completely!
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let panic_fn = mb.declare_function("panic_stub", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = mb.build_function(panic_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.unreachable();
        fb.finish();
    }
    let fid = mb.declare_function(
        "two_trip_6_cold",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let p = fb.param(0);
        let n = fb.param(1);
        let entry = fb.create_block();
        let outer_hdr = fb.create_block();
        let check_bbs: Vec<BlockId> = (0..6).map(|_| fb.create_block()).collect();
        let cold_bbs: Vec<BlockId> = (0..6).map(|_| fb.create_block()).collect();
        let inner_hdr = fb.create_block();
        let inner_body = fb.create_block();
        let outer_latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c100 = fb.const_int(TypeId::I64, 100);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (ov_id, ov) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let (osum_id, osum) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let ocond = fb.icmp(ICmpPred::Ult, ov, c2);
        fb.branch(ocond, check_bbs[0], exit);

        // 6 cold blocks inside the 2-trip outer loop (exercising the `cold_blocks <= 8` cap
        // raised from `< 4` in Part B.1!).
        for k in 0..6 {
            fb.switch_to_block(check_bbs[k]);
            let lim = fb.const_int(TypeId::I64, 100 + k as u128);
            let ok = fb.icmp(ICmpPred::Ule, n, lim);
            let next_ok = if k + 1 < 6 { check_bbs[k + 1] } else { inner_hdr };
            fb.branch(ok, next_ok, cold_bbs[k]);

            fb.switch_to_block(cold_bbs[k]);
            fb.jump(next_ok);
        }

        fb.switch_to_block(inner_hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(check_bbs[5], c0), (cold_bbs[5], c0)]);
        let (isum_id, isum) = fb.phi(TypeId::I64, &[(check_bbs[5], osum), (cold_bbs[5], osum)]);
        let icond = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(icond, inner_body, outer_latch);

        fb.switch_to_block(inner_body);
        let half = fb.binop(Opcode::Mul, InstFlags::NONE, ov, n);
        let idx = fb.binop(Opcode::Add, InstFlags::NONE, half, iv);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
        let ptr = fb.ptr_offset(p, off);
        let v = fb.load(ptr, TypeId::I16, 2);
        let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
        let isum_n = fb.binop(Opcode::Add, InstFlags::NONE, isum, v64);
        let iv_n = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(inner_hdr);
        fb.add_phi_incoming(iv_id, inner_body, iv_n);
        fb.add_phi_incoming(isum_id, inner_body, isum_n);

        fb.switch_to_block(outer_latch);
        let _ = c100;
        let ov_n = fb.binop(Opcode::Add, InstFlags::NONE, ov, c1);
        fb.jump(outer_hdr);
        fb.add_phi_incoming(ov_id, outer_latch, ov_n);
        fb.add_phi_incoming(osum_id, outer_latch, isum);

        fb.switch_to_block(exit);
        fb.ret(&[osum]);
        fb.finish();
    }
    let vals: Vec<i16> = (0..32).map(|i| (i * 5 - 30) as i16).collect();
    let d_vals = mb.add_data("vals", 2, DataSection::Rodata, i16_bytes(&vals));
    let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(main_f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p = fb.addr_of_data(d_vals);
        let cn = fb.const_int(TypeId::I64, 16);
        let r = fb.call(fid, &[p, cn], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let mut m = mb.finish();
    // Mark the 6 cold blocks `cold = true` (explicitly exceeding the old `< 4` cap!).
    {
        let f = m.defined_func_mut(fid).unwrap();
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            let insts: Vec<InstId> = f.block_insts(bb).collect();
            if insts.len() == 1
                && f.insts[insts[0].index()].op == Opcode::Jump
                && (8..=13).contains(&bi)
            {
                f.blocks[bi].cold = true;
            }
        }
    }
    let _ = panic_fn;
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut after = diff_check_pass(
        &m,
        &TinyConstLoopUnrollPass,
        main_f,
        &[],
        cfg.clone(),
        InterpConfig::default(),
    )
    .expect("Part B.1: 2-trip outer loop with 6 cold blocks must match interpreter");
    // Clean up folded `br const 0` dead backedge via CfgSimplifyPass (just like the pipeline).
    {
        let mut cache = FunctionAnalysisCache::new();
        let f = after.defined_func_mut(fid).unwrap();
        let _ = crate::passes::cfg_simplify::CfgSimplifyPass.run(f, None, &cfg, &mut cache);
        let _ = crate::passes::cfg_simplify::CfgSimplifyPass.run(f, None, &cfg, &mut cache);
    }
    wz_ir::verify_module(&after).expect("verify after cleanup");
    let f = after.defined_func(fid).unwrap();
    let mut cache = FunctionAnalysisCache::new();
    let (_, _, loops, _) = cache.cfg_dom_loops_cold_tiers(f, None);
    let outer_loops = loops.loops.iter().filter(|l| !l.children.is_empty()).count();
    assert_eq!(
        outer_loops, 0,
        "Part B.1: 2-trip outer loop with 6 cold blocks must be completely unrolled!"
    );
}

#[test]
fn part_b2_chunked_wide_reduce_rust_slice_iter_2_exit_and_and_masks() {
    // Part B.2: adjacent `ElemMap` + `ChunkedWideReduce` whose outer loop has Rust's
    // `slice::Iter::next()` 2nd exit (`icmp.eq(ptr, null)` -> trivial trampoline -> exit)
    // AND high-bit `And` masks on `chunks_val` (`0x007f_ffff_ffff_ffff`) and remainder
    // (`0x7fff_ffff_ffff_ffff`). Verify bit-exact parity AND write-through SIMD fusion!
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let from: Vec<i16> = (0..520).map(|i| ((i * 23) % 400) as i16 - 120).collect();
    let a: Vec<i16> = (0..520).map(|i| ((i * 11) % 70) as i16 - 25).collect();
    let w: Vec<i16> = (0..520).map(|i| ((i * 13) % 200) as i16 - 100).collect();

    for &len in &[0usize, 1, 7, 16, 255, 256, 257, 512] {
        let mut mb = ModuleBuilder::new(target);
        let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
        let k = mb.declare_function(
            "rust_slice_iter_2exit_kernel",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let pf = fb.param(1);
            let pa = fb.param(2);
            let pw = fb.param(3);
            let n = fb.param(4);

            let entry = fb.create_block();
            let l1_hdr = fb.create_block();
            let l1_body = fb.create_block();
            let bridge = fb.create_block();
            let outer_hdr = fb.create_block();
            let null_chk = fb.create_block();
            let null_tramp = fb.create_block();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let outer_latch = fb.create_block();
            let rem_check = fb.create_block();
            let rem_hdr = fb.create_block();
            let rem_body = fb.create_block();
            let rem_exit = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c256 = fb.const_int(TypeId::I64, 256);
            let c512 = fb.const_int(TypeId::I64, 512);
            let mask_chunks = fb.const_int(TypeId::I64, 0x007f_ffff_ffff_ffff);
            let mask_rem = fb.const_int(TypeId::I64, 0x7fff_ffff_ffff_ffff);
            let null_ptr = fb.cast(Opcode::IntToPtr, c0, TypeId::PTR);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo16 = fb.const_int(TypeId::I16, 0);
            let hi16 = fb.const_int(TypeId::I16, 255);
            fb.jump(l1_hdr);

            // L1: ElemMap `dst[i] = from[i] + a[i]`
            fb.switch_to_block(l1_hdr);
            let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let c1_ok = fb.icmp(ICmpPred::Ult, i1, n);
            fb.branch(c1_ok, l1_body, bridge);

            fb.switch_to_block(l1_body);
            let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
            let p_f1 = fb.ptr_offset(pf, off1);
            let vf = fb.load(p_f1, TypeId::I16, 2);
            let p_a1 = fb.ptr_offset(pa, off1);
            let va = fb.load(p_a1, TypeId::I16, 2);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
            let p_d1 = fb.ptr_offset(dst, off1);
            fb.store(p_d1, out, 2);
            let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
            fb.jump(l1_hdr);
            fb.add_phi_incoming(i1_id, l1_body, i1_n);

            // Bridge: masked `chunks = (n >> 8) & 0x007f_ffff_ffff_ffff`, masked `rem_len`
            fb.switch_to_block(bridge);
            let raw_chunks = fb.binop(Opcode::LShr, InstFlags::NONE, n, c8);
            let chunks = fb.binop(Opcode::And, InstFlags::NONE, raw_chunks, mask_chunks);
            let aligned = fb.binop(Opcode::Shl, InstFlags::NONE, chunks, c8);
            let raw_rem = fb.binop(Opcode::Sub, InstFlags::NONE, n, aligned);
            let rem_len = fb.binop(Opcode::And, InstFlags::NONE, raw_rem, mask_rem);
            let aligned_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, aligned, c1);
            let rest_dst = fb.ptr_offset(dst, aligned_bytes);
            let rest_w = fb.ptr_offset(pw, aligned_bytes);
            fb.jump(outer_hdr);

            // Outer loop with 2nd `slice::Iter::next()` null-pointer check exit!
            fb.switch_to_block(outer_hdr);
            let (ci_id, ci) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let (dp_id, dp) = fb.phi(TypeId::PTR, &[(bridge, dst)]);
            let (wp_id, wp) = fb.phi(TypeId::PTR, &[(bridge, pw)]);
            let (osum_id, osum) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let cok = fb.icmp(ICmpPred::Ult, ci, chunks);
            fb.branch(cok, null_chk, rem_check);

            fb.switch_to_block(null_chk);
            let is_null = fb.icmp(ICmpPred::Eq, dp, null_ptr);
            fb.branch(is_null, null_tramp, inner_hdr);

            fb.switch_to_block(null_tramp);
            fb.jump(rem_check);

            fb.switch_to_block(inner_hdr);
            let (ji_id, ji) = fb.phi(TypeId::I64, &[(null_chk, c0)]);
            let (isum_id, isum) = fb.phi(TypeId::I32, &[(null_chk, z32)]);
            let jok = fb.icmp(ICmpPred::Ult, ji, c256);
            fb.branch(jok, inner_body, outer_latch);

            fb.switch_to_block(inner_body);
            let joff = fb.binop(Opcode::Shl, InstFlags::NONE, ji, c1);
            let p_dp = fb.ptr_offset(dp, joff);
            let vd = fb.load(p_dp, TypeId::I16, 2);
            let p_wp = fb.ptr_offset(wp, joff);
            let vw = fb.load(p_wp, TypeId::I16, 2);
            let chi = fb.icmp(ICmpPred::Slt, vd, hi16);
            let thi = fb.select(chi, vd, hi16);
            let clo = fb.icmp(ICmpPred::Slt, vd, lo16);
            let x = fb.select(clo, lo16, thi);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let isum_n = fb.binop(Opcode::Add, InstFlags::NONE, isum, prod);
            let ji_n = fb.binop(Opcode::Add, InstFlags::NONE, ji, c1);
            fb.jump(inner_hdr);
            fb.add_phi_incoming(ji_id, inner_body, ji_n);
            fb.add_phi_incoming(isum_id, inner_body, isum_n);

            fb.switch_to_block(outer_latch);
            let isum64 = fb.cast(Opcode::SExt, isum, TypeId::I64);
            let osum_n = fb.binop(Opcode::Add, InstFlags::NONE, osum, isum64);
            let ci_n = fb.binop(Opcode::Add, InstFlags::NONE, ci, c1);
            let dp_n = fb.ptr_offset(dp, c512);
            let wp_n = fb.ptr_offset(wp, c512);
            fb.jump(outer_hdr);
            fb.add_phi_incoming(ci_id, outer_latch, ci_n);
            fb.add_phi_incoming(dp_id, outer_latch, dp_n);
            fb.add_phi_incoming(wp_id, outer_latch, wp_n);
            fb.add_phi_incoming(osum_id, outer_latch, osum_n);

            // Remainder loop (Form R2: top-tested `ri < rem_len` with `i32` sum + `SExt`)
            fb.switch_to_block(rem_check);
            let (_, sum_after_chunks) = fb.phi(
                TypeId::I64,
                &[(outer_hdr, osum), (null_tramp, osum)],
            );
            fb.jump(rem_hdr);

            fb.switch_to_block(rem_hdr);
            let (ri_id, ri) = fb.phi(TypeId::I64, &[(rem_check, c0)]);
            let (rsum_id, rsum) = fb.phi(TypeId::I32, &[(rem_check, z32)]);
            let rok = fb.icmp(ICmpPred::Ult, ri, rem_len);
            fb.branch(rok, rem_body, rem_exit);

            fb.switch_to_block(rem_body);
            let roff = fb.binop(Opcode::Shl, InstFlags::NONE, ri, c1);
            let p_rd = fb.ptr_offset(rest_dst, roff);
            let rvd = fb.load(p_rd, TypeId::I16, 2);
            let p_rw = fb.ptr_offset(rest_w, roff);
            let rvw = fb.load(p_rw, TypeId::I16, 2);
            let rchi = fb.icmp(ICmpPred::Slt, rvd, hi16);
            let rthi = fb.select(rchi, rvd, hi16);
            let rclo = fb.icmp(ICmpPred::Slt, rvd, lo16);
            let rx = fb.select(rclo, lo16, rthi);
            let rxw = fb.binop(Opcode::Mul, InstFlags::NONE, rx, rvw);
            let rxw32 = fb.cast(Opcode::SExt, rxw, TypeId::I32);
            let rx32 = fb.cast(Opcode::SExt, rx, TypeId::I32);
            let rprod = fb.binop(Opcode::Mul, InstFlags::NONE, rxw32, rx32);
            let rsum_n = fb.binop(Opcode::Add, InstFlags::NONE, rsum, rprod);
            let ri_n = fb.binop(Opcode::Add, InstFlags::NONE, ri, c1);
            fb.jump(rem_hdr);
            fb.add_phi_incoming(ri_id, rem_body, ri_n);
            fb.add_phi_incoming(rsum_id, rem_body, rsum_n);

            fb.switch_to_block(rem_exit);
            let rem64 = fb.cast(Opcode::SExt, rsum, TypeId::I64);
            let sum_with_rem = fb.binop(Opcode::Add, InstFlags::NONE, sum_after_chunks, rem64);
            fb.jump(done);

            fb.switch_to_block(done);
            fb.ret(&[sum_with_rem]);
            fb.finish();
        }

        let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(main_f);
            let slot = fb.create_slot(1040, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(slot);
            let pf = fb.addr_of_data(d_from);
            let pa = fb.addr_of_data(d_a);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, len as u128);
            let mut res = fb
                .call(k, &[dst, pf, pa, pw, cn], TypeId::I64, None, None)
                .unwrap();
            for i in 0..len {
                let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                let pd_v = fb.ptr_offset(dst, off);
                let v = fb.load(pd_v, TypeId::I16, 2);
                let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
                res = fb.binop(Opcode::Xor, InstFlags::NONE, res, v64);
            }
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &SimdLoopVecPass,
            main_f,
            &[],
            cfg,
            InterpConfig {
                step_fuel: 5_000_000,
                ..InterpConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("Part B.2 2-exit slice::Iter failed for len={len}: {e}"));

        if len == 512 {
            let f = after.defined_func(k).unwrap();
            let mut fused_inner = false;
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let mut vl = 0usize;
                let mut vs = 0usize;
                for iid in f.block_insts(bb) {
                    let inst = f.insts[iid.index()];
                    if inst.op == Opcode::Load
                        && f.value_type(inst.result).is_some_and(|t| t.is_vec())
                    {
                        vl += 1;
                    }
                    if inst.op == Opcode::Store
                        && f.value_type(ValueId::new(f.inst_raw_operands(&inst)[1]))
                            .is_some_and(|t| t.is_vec())
                    {
                        vs += 1;
                    }
                }
                if vs == 4 && vl == 12 {
                    // 2 producer bases * 4 + 1 weight base * 4 = 12 vector loads (ZERO dst reload!).
                    fused_inner = true;
                }
            }
            assert!(
                fused_inner,
                "Part B.2: 2-exit slice::Iter + masked chunks must fuse into write-through SIMD!"
            );
        }
    }
}

#[test]
fn regression_prevec_guard_bb_rejects_phi_and_local_base_def() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    // Helper building a pre-vectorized ElemMap shape:
    //   entry -> (pre_a, pre_b) -> guard_bb -> (vec_bb -> vec_tail -> hdr, fallback_bb -> hdr)
    //   hdr -> body -> hdr | exit
    // Mode 0: clean (accepted)
    // Mode 1: `guard_bb` contains a `Phi` (must be rejected)
    // Mode 2: `guard_bb` defines `dst_base` (must be rejected)
    // Mode 3: `guard_bb` defines `iv_end` (must be rejected)
    for mode in 0..=3u8 {
        let mut mb = ModuleBuilder::new(target);
        let f = mb.declare_function(
            format!("prevec_guard_mode_{mode}"),
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f);
            let dst_p = fb.param(0);
            let src_p = fb.param(1);
            let n_p = fb.param(2);
            let cond_p = fb.param(3);

            let entry = fb.create_block();
            let pre_a = fb.create_block();
            let pre_b = fb.create_block();
            let guard_bb = fb.create_block();
            let vec_bb = fb.create_block();
            let vec_tail = fb.create_block();
            let fallback_bb = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c_one16 = fb.const_int(TypeId::I16, 1);
            fb.branch(cond_p, pre_a, pre_b);

            fb.switch_to_block(pre_a);
            fb.jump(guard_bb);
            fb.switch_to_block(pre_b);
            fb.jump(guard_bb);

            fb.switch_to_block(guard_bb);
            if mode == 1 {
                let _ = fb.phi(TypeId::I64, &[(pre_a, c0), (pre_b, c1)]);
            }
            let dst_use = if mode == 2 {
                fb.ptr_offset(dst_p, c0)
            } else {
                dst_p
            };
            let iv_end_use = if mode == 3 {
                fb.binop(Opcode::Add, InstFlags::NONE, n_p, c0)
            } else {
                n_p
            };
            let ge16 = fb.icmp(ICmpPred::Uge, iv_end_use, c16);
            fb.branch(ge16, vec_bb, fallback_bb);

            fb.switch_to_block(vec_bb);
            let vec_done = fb.icmp(ICmpPred::Eq, iv_end_use, c16);
            fb.branch(vec_done, exit, vec_tail);

            fb.switch_to_block(vec_tail);
            fb.jump(hdr);

            fb.switch_to_block(fallback_bb);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(fallback_bb, c0), (vec_tail, c16)]);
            let lt = fb.icmp(ICmpPred::Ult, iv, iv_end_use);
            fb.branch(lt, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let ps = fb.ptr_offset(src_p, off);
            let v = fb.load(ps, TypeId::I16, 2);
            let v1 = fb.binop(Opcode::Add, InstFlags::NONE, v, c_one16);
            let pd = fb.ptr_offset(dst_use, off);
            fb.store(pd, v1, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }

        let m = mb.finish();
        wz_ir::verify_module(&m).expect("valid module");
        let func = m.defined_func(f).unwrap();
        let mut cache = FunctionAnalysisCache::new();
        let (cfg_info, _dom, loops, cold_tiers) = cache.cfg_dom_loops_cold_tiers(func, None);
        assert_eq!(loops.loops.len(), 1);
        let plan = analyze_elem_map_or_prevec(func, cfg_info, &loops.loops[0], cold_tiers, &cfg);
        if mode == 0 {
            assert!(
                plan.as_ref().and_then(|p| p.prevec_entry_bb).is_some(),
                "clean prevec guard_bb should be recognized"
            );
        } else {
            assert!(
                plan.is_none(),
                "mode={mode}: guard_bb with Phi or local dst_base/iv_end def MUST be rejected"
            );
        }
    }
}

#[test]
fn tiny_stack_cursor_loop_unrolls_up_to_16_and_skips_min_size() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let f = mb.declare_function("stack_cursor_12", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(f);
        let slot = fb.create_slot(12 * 8, 8);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let base = fb.addr_of_slot(slot);
        for k in 0..12u64 {
            let off = fb.const_int(TypeId::I64, u128::from(k * 8));
            let p = fb.ptr_offset(base, off);
            let v = fb.const_int(TypeId::I64, u128::from(k * 3 + 1));
            fb.store(p, v, 8);
        }
        let c_end = fb.const_int(TypeId::I64, 12 * 8);
        let end_p = fb.ptr_offset(base, c_end);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c8 = fb.const_int(TypeId::I64, 8);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (p_pid, cur_p) = fb.phi(TypeId::PTR, &[(entry, base)]);
        let (s_pid, acc) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let done = fb.icmp(ICmpPred::Eq, cur_p, end_p);
        fb.branch(done, exit, body);

        fb.switch_to_block(body);
        let v = fb.load(cur_p, TypeId::I64, 8);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, v);
        let p_next = fb.ptr_offset(cur_p, c8);
        fb.jump(hdr);
        fb.add_phi_incoming(p_pid, body, p_next);
        fb.add_phi_incoming(s_pid, body, acc_next);

        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();

    // At `-O3`: pure stack-cursor 12-trip loop MUST fully unroll & match interpreter.
    let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after_o3 = diff_check_pass(
        &m,
        &TinyConstLoopUnrollPass,
        f,
        &[],
        cfg_o3,
        InterpConfig::default(),
    )
    .expect("stack cursor 12-trip unroll must match interpreter");
    let fn_o3 = &after_o3.functions[f.index()];
    // Entry should jump into unrolled block (not original loop header), with 12 loads in unrolled chain.
    let total_loads = fn_o3
        .insts
        .iter()
        .filter(|i| i.op == Opcode::Load)
        .count();
    assert!(
        total_loads >= 13,
        "expected 12 unrolled loads (+1 dead original), got {total_loads}"
    );

    // At `-Oz`: MUST NOT unroll `trip > 4`.
    let mut m_oz = m.clone();
    let cfg_oz = OptPipelineConfig::for_level(OptLevel::MinSize, target);
    let mut cache = FunctionAnalysisCache::new();
    let pres = TinyConstLoopUnrollPass
        .run(&mut m_oz.functions[f.index()], None, &cfg_oz, &mut cache)
        .unwrap();
    assert_eq!(pres, PreservedAnalyses::ALL, "-Oz must skip 12-trip stack cursor unroll");
}

#[test]
fn elem_map_descending_byte_and_halfword_loads_match_interpreter() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for &(elem_ty, elem_bytes, n_elems) in &[
        (TypeId::I8, 1u64, 0u64),
        (TypeId::I8, 1, 15),
        (TypeId::I8, 1, 16),
        (TypeId::I8, 1, 71),
        (TypeId::I16, 2, 19),
        (TypeId::I16, 2, 70),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let k = mb.declare_function(
            "desc_map",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let cx = fb.const_int(elem_ty, 0x5A);
            let n_m1 = fb.binop(Opcode::Sub, InstFlags::NONE, n, c1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let lt = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(lt, body, exit);
            fb.switch_to_block(body);
            let rev_idx = fb.binop(Opcode::Sub, InstFlags::NONE, n_m1, iv);
            let src_off = if elem_bytes == 1 {
                rev_idx
            } else {
                fb.binop(Opcode::Shl, InstFlags::NONE, rev_idx, c1)
            };
            let dst_off = if elem_bytes == 1 {
                iv
            } else {
                fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1)
            };
            let ps = fb.ptr_offset(src, src_off);
            let v = fb.load(ps, elem_ty, elem_bytes as u32);
            let vx = fb.binop(Opcode::Xor, InstFlags::NONE, v, cx);
            let pd = fb.ptr_offset(dst, dst_off);
            fb.store(pd, vx, elem_bytes as u32);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_pid, body, iv_next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }

        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let buf_bytes = (n_elems.max(1) * elem_bytes) as u32;
            let s_src = fb.create_slot(buf_bytes, 8);
            let s_dst = fb.create_slot(buf_bytes, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let ps = fb.addr_of_slot(s_src);
            let pd = fb.addr_of_slot(s_dst);
            for i in 0..n_elems {
                let off = fb.const_int(TypeId::I64, u128::from(i * elem_bytes));
                let p = fb.ptr_offset(ps, off);
                let v = fb.const_int(elem_ty, u128::from((i * 13 + 7) & 0xFFFF));
                fb.store(p, v, elem_bytes as u32);
            }
            let cn = fb.const_int(TypeId::I64, u128::from(n_elems));
            fb.call(k, &[pd, ps, cn], TypeId::VOID, None, None);
            // Also test aliasing (`dst == src`) fallback on `n_elems == 19`!
            if n_elems == 19 {
                fb.call(k, &[ps, ps, cn], TypeId::VOID, None, None);
            }
            let mut acc = fb.const_int(TypeId::I64, 0);
            for i in 0..n_elems {
                let off = fb.const_int(TypeId::I64, u128::from(i * elem_bytes));
                let p = fb.ptr_offset(pd, off);
                let v = fb.load(p, elem_ty, elem_bytes as u32);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                let m = fb.const_int(TypeId::I64, u128::from(i + 1));
                let term = fb.binop(Opcode::Mul, InstFlags::NONE, v64, m);
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, term);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("descending byte/halfword map must match interpreter");
        assert!(
            after.functions[k.index()]
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecShuffle),
            "expected reverse VecShuffle in descending map"
        );
    }
}

#[test]
fn slice_ptr_len_reload_hoisting_and_alias_safety() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for &(n_elems, test_alias) in &[(0u64, false), (37, false), (37, true)] {
        let mut mb = ModuleBuilder::new(target);
        // `hdr_ptr` points to `{ src_ptr: *const u8, src_len: usize }`, reloaded inside loop!
        let k = mb.declare_function(
            "reload_slice_hdr",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let slice_hdr = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let cont = fb.create_block();
            let panic_bb = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c_add = fb.const_int(TypeId::I8, 5);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let lt = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(lt, body, exit);

            fb.switch_to_block(body);
            // Reload `(src_ptr, src_len)` inside the loop body!
            let s_ptr = fb.load(slice_hdr, TypeId::PTR, 8);
            let len_addr = fb.ptr_offset(slice_hdr, c8);
            let s_len = fb.load(len_addr, TypeId::I64, 8);
            let inb = fb.icmp(ICmpPred::Ult, iv, s_len);
            fb.branch(inb, cont, panic_bb);

            fb.switch_to_block(panic_bb);
            fb.trap(wz_ir::TrapCode::BoundsCheck);

            fb.switch_to_block(cont);
            let ps = fb.ptr_offset(s_ptr, iv);
            let v = fb.load(ps, TypeId::I8, 1);
            let v2 = fb.binop(Opcode::Add, InstFlags::NONE, v, c_add);
            let pd = fb.ptr_offset(dst, iv);
            fb.store(pd, v2, 1);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_pid, cont, iv_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }

        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let s_src = fb.create_slot(64, 8);
            let s_dst = fb.create_slot(64, 8);
            let s_hdr = fb.create_slot(16, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let ps = fb.addr_of_slot(s_src);
            let pd = fb.addr_of_slot(s_dst);
            let ph = fb.addr_of_slot(s_hdr);
            let c8 = fb.const_int(TypeId::I64, 8);
            let cn = fb.const_int(TypeId::I64, u128::from(n_elems));
            fb.store(ph, ps, 8);
            let ph8 = fb.ptr_offset(ph, c8);
            fb.store(ph8, cn, 8);
            for i in 0..n_elems {
                let off = fb.const_int(TypeId::I64, u128::from(i));
                let p = fb.ptr_offset(ps, off);
                let v = fb.const_int(TypeId::I8, u128::from((i * 7 + 3) & 0xFF));
                fb.store(p, v, 1);
            }
            let call_dst = if test_alias { ps } else { pd };
            fb.call(k, &[call_dst, ph, cn], TypeId::VOID, None, None);
            let mut acc = fb.const_int(TypeId::I64, 0);
            for i in 0..n_elems {
                let off = fb.const_int(TypeId::I64, u128::from(i));
                let p = fb.ptr_offset(pd, off);
                let v = fb.load(p, TypeId::I8, 1);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v64);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("hoisted slice (ptr, len) reload must match interpreter");
        assert!(
            after.functions[k.index()]
                .insts
                .iter()
                .any(|i| i.op == Opcode::Load && after.functions[k.index()].value_type(i.result).is_some_and(|t| t.is_vec())),
            "expected vectorized loop after hoisting slice (ptr, len) reloads"
        );
    }
}

#[test]
fn bit_ops_and_narrowed_urhadd_vectorize_on_arm64_and_respect_x86_legality() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let x86 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

    // 1. Bit-op loop (`Bswap`, `Rotl 16`, `BitRev`, `Clz`) on `i32`.
    let build_bitop_mod = |target: TargetSpec| {
        let mut mb = ModuleBuilder::new(target);
        let k = mb.declare_function(
            "bitops_i32",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let n = fb.param(2);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let k16 = fb.const_int(TypeId::I32, 16);
            let k7 = fb.const_int(TypeId::I32, 7);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let lt = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(lt, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c2);
            let ps = fb.ptr_offset(src, off);
            let x = fb.load(ps, TypeId::I32, 4);
            let a = fb.unop(Opcode::Bswap, InstFlags::NONE, x);
            let b = fb.binop(Opcode::Rotl, InstFlags::NONE, a, k16);
            let c = fb.binop(Opcode::Rotr, InstFlags::NONE, b, k7);
            let d = fb.unop(Opcode::BitRev, InstFlags::NONE, c);
            let e = fb.unop(Opcode::Clz, InstFlags::NONE, d);
            let res = fb.binop(Opcode::Xor, InstFlags::NONE, d, e);
            let pd = fb.ptr_offset(dst, off);
            fb.store(pd, res, 4);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_pid, body, iv_next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let s_src = fb.create_slot(21 * 4, 4);
            let s_dst = fb.create_slot(21 * 4, 4);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let ps = fb.addr_of_slot(s_src);
            let pd = fb.addr_of_slot(s_dst);
            for i in 0..21u64 {
                let off = fb.const_int(TypeId::I64, u128::from(i * 4));
                let p = fb.ptr_offset(ps, off);
                let v = fb.const_int(TypeId::I32, u128::from((i * 0x1234_5679) as u32));
                fb.store(p, v, 4);
            }
            let cn = fb.const_int(TypeId::I64, 21);
            fb.call(k, &[pd, ps, cn], TypeId::VOID, None, None);
            let mut acc = fb.const_int(TypeId::I64, 0);
            for i in 0..21u64 {
                let off = fb.const_int(TypeId::I64, u128::from(i * 4));
                let p = fb.ptr_offset(pd, off);
                let v = fb.load(p, TypeId::I32, 4);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v64);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        (mb.finish(), k, entry)
    };

    let (m_a64, k_a64, e_a64) = build_bitop_mod(arm64);
    let cfg_a64 = OptPipelineConfig::for_level(OptLevel::Aggressive, arm64);
    let after_a64 = diff_check_pass(&m_a64, &SimdLoopVecPass, e_a64, &[], cfg_a64, InterpConfig::default())
        .expect("ARM64 bit-op vectorization must match interpreter");
    let f_a64 = &after_a64.functions[k_a64.index()];
    assert!(f_a64.insts.iter().any(|i| i.op == Opcode::Bswap && f_a64.value_type(i.result).is_some_and(|t| t.is_vec())));
    assert!(f_a64.insts.iter().any(|i| i.op == Opcode::BitRev && f_a64.value_type(i.result).is_some_and(|t| t.is_vec())));
    assert!(f_a64.insts.iter().any(|i| i.op == Opcode::Clz && f_a64.value_type(i.result).is_some_and(|t| t.is_vec())));

    // On x86-64: MUST NOT emit illegal vector Bswap/BitRev/Clz/Rotl!
    let (mut m_x86, k_x86, _) = build_bitop_mod(x86);
    let cfg_x86 = OptPipelineConfig::for_level(OptLevel::Aggressive, x86);
    let mut cache = FunctionAnalysisCache::new();
    SimdLoopVecPass
        .run(&mut m_x86.functions[k_x86.index()], None, &cfg_x86, &mut cache)
        .unwrap();
    let f_x86 = &m_x86.functions[k_x86.index()];
    assert!(
        !f_x86.insts.iter().any(|i| matches!(i.op, Opcode::Bswap | Opcode::BitRev | Opcode::Clz | Opcode::Rotl) && f_x86.value_type(i.result).is_some_and(|t| t.is_vec())),
        "x86-64 must never receive unsupported vector bit-ops"
    );

    // 2. Narrowed-lane packing: `u8` rounded average `((a as u32 + b as u32 + 1) >> 1) as u8` (`urhadd`).
    let mut mb = ModuleBuilder::new(arm64);
    let k = mb.declare_function(
        "urhadd_u8",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dst = fb.param(0);
        let a_p = fb.param(1);
        let b_p = fb.param(2);
        let n = fb.param(3);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c1_32 = fb.const_int(TypeId::I32, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let pa = fb.ptr_offset(a_p, iv);
        let pb = fb.ptr_offset(b_p, iv);
        let va = fb.load(pa, TypeId::I8, 1);
        let vb = fb.load(pb, TypeId::I8, 1);
        let za = fb.cast(Opcode::ZExt, va, TypeId::I32);
        let zb = fb.cast(Opcode::ZExt, vb, TypeId::I32);
        let s1 = fb.binop(Opcode::Add, InstFlags::NONE, za, zb);
        let s2 = fb.binop(Opcode::Add, InstFlags::NONE, s1, c1_32);
        let avg32 = fb.binop(Opcode::LShr, InstFlags::NONE, s2, c1_32);
        let avg8 = fb.cast(Opcode::Trunc, avg32, TypeId::I8);
        let pd = fb.ptr_offset(dst, iv);
        fb.store(pd, avg8, 1);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let sa = fb.create_slot(40, 8);
        let sb = fb.create_slot(40, 8);
        let sd = fb.create_slot(40, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let pa = fb.addr_of_slot(sa);
        let pb = fb.addr_of_slot(sb);
        let pd = fb.addr_of_slot(sd);
        for i in 0..40u64 {
            let off = fb.const_int(TypeId::I64, u128::from(i));
            let xa = fb.const_int(TypeId::I8, u128::from((i * 19 + 250) & 0xFF));
            let xb = fb.const_int(TypeId::I8, u128::from((i * 31 + 255) & 0xFF));
            let p1 = fb.ptr_offset(pa, off);
            let p2 = fb.ptr_offset(pb, off);
            fb.store(p1, xa, 1);
            fb.store(p2, xb, 1);
        }
        let cn = fb.const_int(TypeId::I64, 40);
        fb.call(k, &[pd, pa, pb, cn], TypeId::VOID, None, None);
        let mut acc = fb.const_int(TypeId::I64, 0);
        for i in 0..40u64 {
            let off = fb.const_int(TypeId::I64, u128::from(i));
            let p = fb.ptr_offset(pd, off);
            let v = fb.load(p, TypeId::I8, 1);
            let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v64);
        }
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, arm64);
    let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
        .expect("narrowed urhadd u8 map must match interpreter bit-for-bit");
    assert!(
        after.functions[k.index()]
            .insts
            .iter()
            .any(|i| i.op == Opcode::LShr && after.functions[k.index()].value_type(i.result) == Some(TypeId::V128_I8)),
        "expected V128_I8 urhadd pattern `(a|b) - ((a^b)>>1)`"
    );
}

#[test]
fn byte_classifier_and_cond_store_projection_match_interpreter() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    // 1. Byte classifier: `dst[i] = ((src[i] >= b'0') && (src[i] <= b'9')) as u8`.
    let mut mb = ModuleBuilder::new(arm64);
    let k_cls = mb.declare_function(
        "classify_digits",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_cls);
        let dst = fb.param(0);
        let src = fb.param(1);
        let n = fb.param(2);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c_zero = fb.const_int(TypeId::I8, u128::from(b'0'));
        let c_nine = fb.const_int(TypeId::I8, u128::from(b'9'));
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let ps = fb.ptr_offset(src, iv);
        let b = fb.load(ps, TypeId::I8, 1);
        let ge0 = fb.icmp(ICmpPred::Uge, b, c_zero);
        let le9 = fb.icmp(ICmpPred::Ule, b, c_nine);
        let is_dig = fb.binop(Opcode::And, InstFlags::NONE, ge0, le9);
        let out = fb.cast(Opcode::ZExt, is_dig, TypeId::I8);
        let pd = fb.ptr_offset(dst, iv);
        fb.store(pd, out, 1);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    // 2. Conditional-store projection: `if src[i] > 50 { dst[i] = src[i] + 3; }` (with `dst_len` check).
    let k_cstore = mb.declare_function(
        "cond_store_proj",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_cstore);
        let dst = fb.param(0);
        let src = fb.param(1);
        let n = fb.param(2);
        let dst_len = fb.param(3);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let store_bb = fb.create_block();
        let store_ok = fb.create_block();
        let panic_bb = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c50 = fb.const_int(TypeId::I8, 50);
        let c3 = fb.const_int(TypeId::I8, 3);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);

        fb.switch_to_block(body);
        let ps = fb.ptr_offset(src, iv);
        let x = fb.load(ps, TypeId::I8, 1);
        let gt = fb.icmp(ICmpPred::Ugt, x, c50);
        fb.branch(gt, store_bb, latch);

        fb.switch_to_block(store_bb);
        let inb = fb.icmp(ICmpPred::Ult, iv, dst_len);
        fb.branch(inb, store_ok, panic_bb);

        fb.switch_to_block(panic_bb);
        fb.trap(wz_ir::TrapCode::BoundsCheck);

        fb.switch_to_block(store_ok);
        let x3 = fb.binop(Opcode::Add, InstFlags::NONE, x, c3);
        let pd = fb.ptr_offset(dst, iv);
        fb.store(pd, x3, 1);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, latch, iv_next);

        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let s_src = fb.create_slot(73, 8);
        let s_d1 = fb.create_slot(73, 8);
        let s_d2 = fb.create_slot(73, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let ps = fb.addr_of_slot(s_src);
        let pd1 = fb.addr_of_slot(s_d1);
        let pd2 = fb.addr_of_slot(s_d2);
        for i in 0..73u64 {
            let off = fb.const_int(TypeId::I64, u128::from(i));
            let v = fb.const_int(TypeId::I8, u128::from((b'0' as u64 + (i % 15)) & 0xFF));
            let init = fb.const_int(TypeId::I8, u128::from((i * 3) & 0xFF));
            let p1 = fb.ptr_offset(ps, off);
            let p2 = fb.ptr_offset(pd2, off);
            fb.store(p1, v, 1);
            fb.store(p2, init, 1);
        }
        let cn = fb.const_int(TypeId::I64, 73);
        fb.call(k_cls, &[pd1, ps, cn], TypeId::VOID, None, None);
        fb.call(k_cstore, &[pd2, ps, cn, cn], TypeId::VOID, None, None);
        let mut acc = fb.const_int(TypeId::I64, 0);
        for i in 0..73u64 {
            let off = fb.const_int(TypeId::I64, u128::from(i));
            let p1 = fb.ptr_offset(pd1, off);
            let p2 = fb.ptr_offset(pd2, off);
            let b1 = fb.load(p1, TypeId::I8, 1);
            let b2 = fb.load(p2, TypeId::I8, 1);
            let v1 = fb.cast(Opcode::ZExt, b1, TypeId::I64);
            let v2 = fb.cast(Opcode::ZExt, b2, TypeId::I64);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v1);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v2);
        }
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, arm64);
    let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
        .expect("byte classifier & cond-store projection must match interpreter");
    assert!(after.functions[k_cls.index()].insts.iter().any(|i| i.op == Opcode::ICmp && after.functions[k_cls.index()].value_type(i.result) == Some(TypeId::V128_I8)));
    assert!(after.functions[k_cstore.index()].insts.iter().any(|i| i.op == Opcode::VecSelect));
}

#[test]
fn multi_stream_parallel_writebacks_and_byte_struct3_split_merge() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(arm64);

    // 1. Multi-stream 2-store parallel writeback: `d0[i] = a[i]+b[i]; d1[i] = a[i]-b[i];`.
    let k_multi = mb.declare_function(
        "multi_writeback",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_multi);
        let d0 = fb.param(0);
        let d1 = fb.param(1);
        let a = fb.param(2);
        let b = fb.param(3);
        let n = fb.param(4);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let pa = fb.ptr_offset(a, iv);
        let pb = fb.ptr_offset(b, iv);
        let va = fb.load(pa, TypeId::I8, 1);
        let vb = fb.load(pb, TypeId::I8, 1);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, va, vb);
        let diff = fb.binop(Opcode::Sub, InstFlags::NONE, va, vb);
        let pd0 = fb.ptr_offset(d0, iv);
        let pd1 = fb.ptr_offset(d1, iv);
        fb.store(pd0, sum, 1);
        fb.store(pd1, diff, 1);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    // 2. Disjoint 3-stream byte split (`ld3.16b`) & merge (`st3.16b`).
    let k_split = mb.declare_function(
        "byte_split3",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_split);
        let src = fb.param(0);
        let r = fb.param(1);
        let g = fb.param(2);
        let b = fb.param(3);
        let n = fb.param(4);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        // Strength-reduced `3 * iv = (iv << 1) + iv`.
        let i2 = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let i3 = fb.binop(Opcode::Add, InstFlags::NONE, i2, iv);
        let i3_1 = fb.binop(Opcode::Add, InstFlags::NONE, i3, c1);
        let i3_2 = fb.binop(Opcode::Add, InstFlags::NONE, i3, c2);
        let p_r = fb.ptr_offset(src, i3);
        let p_g = fb.ptr_offset(src, i3_1);
        let p_b = fb.ptr_offset(src, i3_2);
        let vr = fb.load(p_r, TypeId::I8, 1);
        let vg = fb.load(p_g, TypeId::I8, 1);
        let vb = fb.load(p_b, TypeId::I8, 1);
        let dr = fb.ptr_offset(r, iv);
        let dg = fb.ptr_offset(g, iv);
        let db = fb.ptr_offset(b, iv);
        fb.store(dr, vr, 1);
        fb.store(dg, vg, 1);
        fb.store(db, vb, 1);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let k_merge = mb.declare_function(
        "byte_merge3",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_merge);
        let dst = fb.param(0);
        let r = fb.param(1);
        let g = fb.param(2);
        let b = fb.param(3);
        let n = fb.param(4);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c3 = fb.const_int(TypeId::I64, 3);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let i3 = fb.binop(Opcode::Mul, InstFlags::NONE, iv, c3);
        let p0 = fb.ptr_offset(dst, i3);
        let p1 = fb.ptr_offset(p0, c1);
        let p2 = fb.ptr_offset(p0, c2);
        let pr_i = fb.ptr_offset(r, iv);
        let pg_i = fb.ptr_offset(g, iv);
        let pb_i = fb.ptr_offset(b, iv);
        let vr = fb.load(pr_i, TypeId::I8, 1);
        let vg = fb.load(pg_i, TypeId::I8, 1);
        let vb = fb.load(pb_i, TypeId::I8, 1);
        fb.store(p0, vr, 1);
        fb.store(p1, vg, 1);
        fb.store(p2, vb, 1);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let n_rec = 37u64;
        let s_rgb = fb.create_slot((n_rec * 3) as u32, 8);
        let s_out_rgb = fb.create_slot((n_rec * 3) as u32, 8);
        let s_r = fb.create_slot(n_rec as u32, 8);
        let s_g = fb.create_slot(n_rec as u32, 8);
        let s_b = fb.create_slot(n_rec as u32, 8);
        let s_d0 = fb.create_slot(n_rec as u32, 8);
        let s_d1 = fb.create_slot(n_rec as u32, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let prgb = fb.addr_of_slot(s_rgb);
        let poutrgb = fb.addr_of_slot(s_out_rgb);
        let pr = fb.addr_of_slot(s_r);
        let pg = fb.addr_of_slot(s_g);
        let pb = fb.addr_of_slot(s_b);
        let pd0 = fb.addr_of_slot(s_d0);
        let pd1 = fb.addr_of_slot(s_d1);
        for i in 0..(n_rec * 3) {
            let off = fb.const_int(TypeId::I64, u128::from(i));
            let v = fb.const_int(TypeId::I8, u128::from((i * 29 + 11) & 0xFF));
            let p = fb.ptr_offset(prgb, off);
            fb.store(p, v, 1);
        }
        let cn = fb.const_int(TypeId::I64, u128::from(n_rec));
        fb.call(k_split, &[prgb, pr, pg, pb, cn], TypeId::VOID, None, None);
        fb.call(k_multi, &[pd0, pd1, pr, pg, cn], TypeId::VOID, None, None);
        fb.call(k_merge, &[poutrgb, pd0, pd1, pb, cn], TypeId::VOID, None, None);
        let mut acc = fb.const_int(TypeId::I64, 0);
        for i in 0..(n_rec * 3) {
            let off = fb.const_int(TypeId::I64, u128::from(i));
            let p = fb.ptr_offset(poutrgb, off);
            let b = fb.load(p, TypeId::I8, 1);
            let v = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let w = fb.const_int(TypeId::I64, u128::from(i + 1));
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, v, w);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
        }
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, arm64);
    let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
        .expect("multi-stream writeback + 3-stream byte split/merge must match interpreter");
    assert!(after.functions[k_multi.index()].insts.iter().any(|i| i.op == Opcode::Store && after.functions[k_multi.index()].value_type(ValueId::new(after.functions[k_multi.index()].inst_raw_operands(i)[1])) == Some(TypeId::V128_I8)));
    assert!(after.functions[k_split.index()].insts.iter().any(|i| i.op == Opcode::VecShuffle));
    assert!(after.functions[k_merge.index()].insts.iter().any(|i| i.op == Opcode::VecShuffle));
}

#[test]
fn record32_ld3_ld4_and_wide_map_pairwise_sq_and_umlsl_match_interpreter() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(arm64);

    // 1. 3-field `i32` record map (`ld3.4s`): `dst[i] = x + 2*y - z`.
    let k_ld3 = mb.declare_function(
        "rec3_map",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_ld3);
        let dst = fb.param(0);
        let src = fb.param(1);
        let n = fb.param(2);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c4 = fb.const_int(TypeId::I64, 4);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c12 = fb.const_int(TypeId::I64, 12);
        let k1_32 = fb.const_int(TypeId::I32, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let off12 = fb.binop(Opcode::Mul, InstFlags::NONE, iv, c12);
        let base_rec = fb.ptr_offset(src, off12);
        let x = fb.load(base_rec, TypeId::I32, 4);
        let py = fb.ptr_offset(base_rec, c4);
        let pz = fb.ptr_offset(base_rec, c8);
        let y = fb.load(py, TypeId::I32, 4);
        let z = fb.load(pz, TypeId::I32, 4);
        let y2 = fb.binop(Opcode::Shl, InstFlags::NONE, y, k1_32);
        let xy = fb.binop(Opcode::Add, InstFlags::NONE, x, y2);
        let out = fb.binop(Opcode::Sub, InstFlags::NONE, xy, z);
        let doff = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c2);
        let pd = fb.ptr_offset(dst, doff);
        fb.store(pd, out, 4);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    // 2. Consumer-driven 4-field `i32` record reduction (`ld4.4s` reading ONLY fields `{0, 2}`!).
    let k_ld4 = mb.declare_function(
        "rec4_partial_reduce",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_ld4);
        let src = fb.param(0);
        let n = fb.param(1);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c4 = fb.const_int(TypeId::I64, 4);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c0_32 = fb.const_int(TypeId::I32, 0);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let (acc_pid, acc) = fb.phi(TypeId::I32, &[(entry, c0_32)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let off16 = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c4);
        let base_rec = fb.ptr_offset(src, off16);
        let f0 = fb.load(base_rec, TypeId::I32, 4);
        let pf2 = fb.ptr_offset(base_rec, c8);
        let f2 = fb.load(pf2, TypeId::I32, 4);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, f0, f2);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.add_phi_incoming(acc_pid, body, acc_next);
        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }

    // 3. Unsigned widening multiply-subtract reduction (`umlsl`/`umlsl2`)!
    let k_umlsl = mb.declare_function(
        "umlsl_reduce",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_umlsl);
        let a = fb.param(0);
        let b = fb.param(1);
        let n = fb.param(2);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let init = fb.const_int(TypeId::I32, 1_000_000);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let (acc_pid, acc) = fb.phi(TypeId::I32, &[(entry, init)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let pa = fb.ptr_offset(a, off);
        let pb = fb.ptr_offset(b, off);
        let va = fb.load(pa, TypeId::I16, 2);
        let vb = fb.load(pb, TypeId::I16, 2);
        let za = fb.cast(Opcode::ZExt, va, TypeId::I32);
        let zb = fb.cast(Opcode::ZExt, vb, TypeId::I32);
        let prod = fb.binop(Opcode::Mul, InstFlags::NONE, za, zb);
        let acc_next = fb.binop(Opcode::Sub, InstFlags::NONE, acc, prod);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.add_phi_incoming(acc_pid, body, acc_next);
        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }

    // 4. Pairwise signed 16-bit squares (`smull` + `smlal` via `uzp1.8h`/`uzp2.8h`).
    let k_pwsq = mb.declare_function(
        "pairwise_sq_i16",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k_pwsq);
        let dst = fb.param(0);
        let src = fb.param(1);
        let n = fb.param(2);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_pid, iv) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let lt = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(lt, body, exit);
        fb.switch_to_block(body);
        let off4 = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c2);
        let base_p = fb.ptr_offset(src, off4);
        let v0 = fb.load(base_p, TypeId::I16, 2);
        let p1 = fb.ptr_offset(base_p, c2);
        let v1 = fb.load(p1, TypeId::I16, 2);
        let e0 = fb.cast(Opcode::SExt, v0, TypeId::I32);
        let e1 = fb.cast(Opcode::SExt, v1, TypeId::I32);
        let sq0 = fb.binop(Opcode::Mul, InstFlags::NONE, e0, e0);
        let sq1 = fb.binop(Opcode::Mul, InstFlags::NONE, e1, e1);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, sq0, sq1);
        let pd = fb.ptr_offset(dst, off4);
        fb.store(pd, sum, 4);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_pid, body, iv_next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(entry);
        let n = 19u64;
        let s_rec3 = fb.create_slot((n * 12) as u32, 8);
        let s_rec4 = fb.create_slot((n * 16) as u32, 8);
        let s_d3 = fb.create_slot((n * 4) as u32, 8);
        let s_a16 = fb.create_slot((n * 4) as u32, 8);
        let s_b16 = fb.create_slot((n * 2) as u32, 8);
        let s_dpw = fb.create_slot((n * 4) as u32, 8);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let pr3 = fb.addr_of_slot(s_rec3);
        let pr4 = fb.addr_of_slot(s_rec4);
        let pd3 = fb.addr_of_slot(s_d3);
        let pa16 = fb.addr_of_slot(s_a16);
        let pb16 = fb.addr_of_slot(s_b16);
        let pdpw = fb.addr_of_slot(s_dpw);
        for i in 0..(n * 3) {
            let off = fb.const_int(TypeId::I64, u128::from(i * 4));
            let v = fb.const_int(TypeId::I32, u128::from((i as i32 * 17 - 40) as u32));
            let p = fb.ptr_offset(pr3, off);
            fb.store(p, v, 4);
        }
        for i in 0..(n * 4) {
            let off = fb.const_int(TypeId::I64, u128::from(i * 4));
            let v = fb.const_int(TypeId::I32, u128::from((i as i32 * 11 - 25) as u32));
            let p = fb.ptr_offset(pr4, off);
            fb.store(p, v, 4);
        }
        for i in 0..(n * 2) {
            let off = fb.const_int(TypeId::I64, u128::from(i * 2));
            let v = fb.const_int(TypeId::I16, u128::from(((i as i16).wrapping_mul(13) - 100) as u16));
            let p = fb.ptr_offset(pa16, off);
            fb.store(p, v, 2);
        }
        for i in 0..n {
            let off = fb.const_int(TypeId::I64, u128::from(i * 2));
            let v = fb.const_int(TypeId::I16, u128::from(((i * 7 + 5) & 0xFF) as u16));
            let p = fb.ptr_offset(pb16, off);
            fb.store(p, v, 2);
        }
        let cn = fb.const_int(TypeId::I64, u128::from(n));
        fb.call(k_ld3, &[pd3, pr3, cn], TypeId::VOID, None, None);
        let r4 = fb.call(k_ld4, &[pr4, cn], TypeId::I32, None, None).unwrap();
        let ru = fb.call(k_umlsl, &[pa16, pb16, cn], TypeId::I32, None, None).unwrap();
        fb.call(k_pwsq, &[pdpw, pa16, cn], TypeId::VOID, None, None);
        let r4_64 = fb.cast(Opcode::SExt, r4, TypeId::I64);
        let ru_64 = fb.cast(Opcode::SExt, ru, TypeId::I64);
        let mut acc = fb.binop(Opcode::Add, InstFlags::NONE, r4_64, ru_64);
        for i in 0..n {
            let off = fb.const_int(TypeId::I64, u128::from(i * 4));
            let p3 = fb.ptr_offset(pd3, off);
            let pp = fb.ptr_offset(pdpw, off);
            let l3 = fb.load(p3, TypeId::I32, 4);
            let lp = fb.load(pp, TypeId::I32, 4);
            let v3 = fb.cast(Opcode::SExt, l3, TypeId::I64);
            let vp = fb.cast(Opcode::SExt, lp, TypeId::I64);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v3);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, vp);
        }
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, arm64);
    let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
        .expect("ld3/ld4 record32 + umlsl + pairwise sq must match interpreter");
    assert!(after.functions[k_ld3.index()].insts.iter().any(|i| i.op == Opcode::VecShuffle));
    assert!(after.functions[k_ld4.index()].insts.iter().any(|i| i.op == Opcode::VecReduceAdd));
    assert!(after.functions[k_umlsl.index()].insts.iter().any(|i| i.op == Opcode::VecReduceAdd));
    assert!(after.functions[k_pwsq.index()].insts.iter().any(|i| i.op == Opcode::VecShuffle));
}
