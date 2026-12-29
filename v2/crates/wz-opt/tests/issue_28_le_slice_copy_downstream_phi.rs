//! Regression tests for GitHub issue #28: `SimdLoopVecPass` (`LeSliceCopy`) must
//! preserve SSA dominance when loop-defined values escape into downstream merge PHIs
//! whose incoming predecessor (not the PHI's own block) is dominated by a single-pred
//! loop exit, and must handle niche-merge `src_next_raw` and bottom-tested exits soundly.

use wz_ir::{
    CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, ModuleBuilder, Opcode, TypeId,
    verify_module,
};
use wz_opt::fuzz::diff_check_pass;
use wz_opt::passes::SimdLoopVecPass;
use wz_opt::{OptPipeline, OptPipelineConfig};
use wz_target::{OptLevel, TargetSpec};

fn u16_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Exact CFG shape from issue #28 (`items.into_iter().chain([last]).collect()` at `-O3`):
/// - `entry` branches on `skip` to `merge_bb` (bypassing the loop) or `ph`.
/// - Loop `hdr` (`idx_phi`, `src_phi`) exits on `src == end` to single-pred `exit_end`.
/// - `exit_end` branches to `after_exit` or `side_bb -> after_exit`.
/// - `after_exit` (dominated by `exit_end`) jumps to `merge_bb` (NOT dominated by `exit_end`).
/// - `merge_bb` has `phi [entry: 0], [after_exit: idx_phi]`, then appends `last` at that index.
#[test]
fn issue_28_top_tested_le_slice_copy_rewrites_downstream_merge_phi() {
    let src_vals: Vec<u16> = (0..32u16).map(|i| i * 7 + 3).collect();
    for triple in ["aarch64-apple-darwin", "x86_64-pc-windows-msvc"] {
        let target = TargetSpec::parse(triple).unwrap();
        for &(skip, len, side) in &[
            (true, 0i64, false),
            (false, 0i64, false),
            (false, 2i64, false),
            (false, 2i64, true),
            (false, 16i64, false),
            (false, 24i64, true),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let d_src = mb.add_data("src", 2, DataSection::Rodata, u16_bytes(&src_vals));
            let k = mb.declare_function(
                "copy_then_append",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I1, TypeId::I1, TypeId::I16],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let src = fb.param(1);
                let end = fb.param(2);
                let do_skip = fb.param(3);
                let do_side = fb.param(4);
                let last = fb.param(5);

                let entry = fb.create_block();
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit_end = fb.create_block();
                let side_bb = fb.create_block();
                let after_exit = fb.create_block();
                let merge_bb = fb.create_block();

                fb.switch_to_block(entry);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c2 = fb.const_int(TypeId::I64, 2);
                fb.branch(do_skip, merge_bb, ph);

                fb.switch_to_block(ph);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (sp_id, sp) = fb.phi(TypeId::PTR, &[(ph, src)]);
                let at_end = fb.icmp(ICmpPred::Eq, sp, end);
                fb.branch(at_end, exit_end, body);

                fb.switch_to_block(body);
                let val = fb.load(sp, TypeId::I16, 2);
                let sp_next = fb.ptr_offset(sp, c2);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
                let dp = fb.ptr_offset(dst, off);
                fb.store(dp, val, 2);
                let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(idx_id, body, idx_next);
                fb.add_phi_incoming(sp_id, body, sp_next);

                fb.switch_to_block(exit_end);
                fb.branch(do_side, side_bb, after_exit);

                fb.switch_to_block(side_bb);
                fb.jump(after_exit);

                fb.switch_to_block(after_exit);
                fb.jump(merge_bb);

                // Downstream merge block NOT dominated by `exit_end`, consuming `idx` on edge `after_exit`.
                fb.switch_to_block(merge_bb);
                let (_, merged_len) = fb.phi(TypeId::I64, &[(entry, c0), (after_exit, idx)]);
                let tail_off = fb.binop(Opcode::Shl, InstFlags::NONE, merged_len, c1);
                let tail_p = fb.ptr_offset(dst, tail_off);
                fb.store(tail_p, last, 2);
                let total = fb.binop(Opcode::Add, InstFlags::NONE, merged_len, c1);
                fb.ret(&[total]);
                fb.finish();
            }

            let entry_fn = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(entry_fn);
                let dst_slot = fb.create_slot(80, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst_p = fb.addr_of_slot(dst_slot);
                let src_p = fb.addr_of_data(d_src);
                let byte_len = fb.const_int(TypeId::I64, (len * 2) as u128);
                let end_p = fb.ptr_offset(src_p, byte_len);
                let skip_v = fb.const_int(TypeId::I1, u128::from(skip));
                let side_v = fb.const_int(TypeId::I1, u128::from(side));
                let last_v = fb.const_int(TypeId::I16, 999);
                let total = fb
                    .call(k, &[dst_p, src_p, end_p, skip_v, side_v, last_v], TypeId::I64, None, None)
                    .unwrap();
                let written = if skip { 1 } else { len + 1 };
                let mut checksum = total;
                for i in 0..written {
                    let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                    let p = fb.ptr_offset(dst_p, off);
                    let v = fb.load(p, TypeId::I16, 2);
                    let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                    checksum = fb.binop(Opcode::Add, InstFlags::NONE, checksum, v64);
                }
                fb.ret(&[checksum]);
                fb.finish();
            }

            let m = mb.finish();
            verify_module(&m).expect("input IR valid");

            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let m_pass = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                entry_fn,
                &[],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("{triple} skip={skip} len={len} side={side}: {e}"));
            verify_module(&m_pass).expect("post-simd-loop-vec IR must satisfy dominance");
            assert!(
                m_pass.functions[k.index()].insts.iter().any(|i| i.op == Opcode::Memcpy),
                "{triple}: expected LeSliceCopy Memcpy fast path"
            );

            let mut m_full = m.clone();
            let mut pipe = OptPipeline::for_level(OptLevel::Aggressive, target);
            pipe.config_mut().verify_each = true;
            pipe.run_module(&mut m_full, None)
                .unwrap_or_else(|e| panic!("{triple} full -O3 failed: {e}"));
            verify_module(&m_full).expect("post-O3 IR valid");
        }
    }
}

/// Niche-merge top-tested `LeSliceCopy` where `src_next_raw` (defined in `step_bb`, distinct
/// from `merge_opt`'s `src_next_latch` PHI) escapes via `exit_take` into a downstream merge PHI.
#[test]
fn issue_28_niche_merge_src_next_raw_escaping_to_downstream_phi() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let src_vals: Vec<u16> = (0..40u16).map(|i| i * 11 + 5).collect();
    for &(avail, take_n) in &[(32i64, 20i64), (32, 32), (20, 32), (10, 8), (8, 12)] {
        let mut mb = ModuleBuilder::new(target);
        let d_src = mb.add_data("src", 2, DataSection::Rodata, u16_bytes(&src_vals));
        let k = mb.declare_function(
            "niche_copy_take",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let end = fb.param(2);
            let rem0 = fb.param(3);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let step = fb.create_block();
            let set_null = fb.create_block();
            let merge_opt = fb.create_block();
            let body = fb.create_block();
            let exit_end = fb.create_block();
            let exit_take = fb.create_block();
            let after_take = fb.create_block();
            let join = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let null_p = fb.const_zero(TypeId::PTR);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (sp_id, sp) = fb.phi(TypeId::PTR, &[(ph, src)]);
            let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (rem_id, rem) = fb.phi(TypeId::I64, &[(ph, rem0)]);
            let at_end = fb.icmp(ICmpPred::Eq, sp, end);
            fb.branch(at_end, set_null, step);

            fb.switch_to_block(step);
            let sp_next_raw = fb.ptr_offset(sp, c2);
            fb.jump(merge_opt);

            fb.switch_to_block(set_null);
            fb.jump(merge_opt);

            fb.switch_to_block(merge_opt);
            let (_, opt_p) = fb.phi(TypeId::PTR, &[(step, sp), (set_null, null_p)]);
            let (_, sp_next_m) = fb.phi(TypeId::PTR, &[(step, sp_next_raw), (set_null, sp)]);
            let opt_i = fb.cast(Opcode::PtrToInt, opt_p, TypeId::I64);
            let is_null = fb.icmp(ICmpPred::Eq, opt_i, c0);
            fb.branch(is_null, exit_end, body);

            fb.switch_to_block(body);
            let val = fb.load(opt_p, TypeId::I16, 2);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
            let dp = fb.ptr_offset(dst, off);
            fb.store(dp, val, 2);
            let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1);
            let done = fb.icmp(ICmpPred::Ult, rem, c1);
            let rem_sub = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c1);
            let rem_next = fb.select(done, c0, rem_sub);
            fb.branch(done, exit_take, hdr);

            fb.add_phi_incoming(sp_id, body, sp_next_m);
            fb.add_phi_incoming(idx_id, body, idx_next);
            fb.add_phi_incoming(rem_id, body, rem_next);

            fb.switch_to_block(exit_end);
            fb.jump(join);

            fb.switch_to_block(exit_take);
            fb.jump(after_take);

            fb.switch_to_block(after_take);
            fb.jump(join);

            // `join` merges `sp` from `exit_end` and `sp_next_m` (defined in `merge_opt`) from `after_take`.
            fb.switch_to_block(join);
            let (_, final_p) = fb.phi(TypeId::PTR, &[(exit_end, sp), (after_take, sp_next_m)]);
            let (_, final_n) = fb.phi(TypeId::I64, &[(exit_end, idx), (after_take, idx_next)]);
            let fp_i = fb.cast(Opcode::PtrToInt, final_p, TypeId::I64);
            let sp_i = fb.cast(Opcode::PtrToInt, src, TypeId::I64);
            let delta = fb.binop(Opcode::Sub, InstFlags::NONE, fp_i, sp_i);
            let res = fb.binop(Opcode::Add, InstFlags::NONE, final_n, delta);
            fb.ret(&[res]);
            fb.finish();
        }

        let entry_fn = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry_fn);
            let dst_slot = fb.create_slot(96, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst_p = fb.addr_of_slot(dst_slot);
            let src_p = fb.addr_of_data(d_src);
            let byte_len = fb.const_int(TypeId::I64, (avail * 2) as u128);
            let end_p = fb.ptr_offset(src_p, byte_len);
            let rem0 = fb.const_int(TypeId::I64, (take_n - 1) as u128);
            let mut sum = fb.call(k, &[dst_p, src_p, end_p, rem0], TypeId::I64, None, None).unwrap();
            for i in 0..avail.min(take_n) {
                let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                let p = fb.ptr_offset(dst_p, off);
                let v = fb.load(p, TypeId::I16, 2);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, v64);
            }
            fb.ret(&[sum]);
            fb.finish();
        }

        let m = mb.finish();
        verify_module(&m).expect("input IR valid");
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let m_pass = diff_check_pass(&m, &SimdLoopVecPass, entry_fn, &[], cfg, InterpConfig::default())
            .unwrap_or_else(|e| panic!("avail={avail} take={take_n}: {e}"));
        verify_module(&m_pass).expect("post-pass IR valid");
        assert!(m_pass.functions[k.index()].insts.iter().any(|i| i.op == Opcode::Memcpy));
    }
}

/// Bottom-tested 2-block `LeSliceCopy` with `.take()` where BOTH `exit_end -> after_end -> join`
/// and `exit_take -> after_take -> join` feed the SAME `idx_next` value into `join`'s PHI.
/// Verifies per-edge PHI rewriting keeps `after_end` on `exit_end`'s LCSSA PHI and `after_take`
/// on `exit_take`'s LCSSA PHI without cross-wiring.
#[test]
fn issue_28_bottom_tested_le_slice_copy_multi_exit_downstream_phi() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let src_vals: Vec<u16> = (0..40u16).map(|i| i * 13 + 7).collect();
    for &(avail, take_n) in &[(32i64, 20i64), (20, 32), (24, 24), (10, 6), (6, 10)] {
        let mut mb = ModuleBuilder::new(target);
        let d_src = mb.add_data("src", 2, DataSection::Rodata, u16_bytes(&src_vals));
        let k = mb.declare_function(
            "bt_copy_take",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let end = fb.param(2);
            let rem0 = fb.param(3);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let latch = fb.create_block();
            let exit_end = fb.create_block();
            let exit_take = fb.create_block();
            let after_end = fb.create_block();
            let after_take = fb.create_block();
            let join = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (sp_id, sp) = fb.phi(TypeId::PTR, &[(ph, src)]);
            let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (rem_id, rem) = fb.phi(TypeId::I64, &[(ph, rem0)]);
            let val = fb.load(sp, TypeId::I16, 2);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
            let dp = fb.ptr_offset(dst, off);
            fb.store(dp, val, 2);
            let sp_next = fb.ptr_offset(sp, c2);
            let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1);
            let done = fb.icmp(ICmpPred::Eq, rem, c0);
            let rem_next = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c1);
            fb.branch(done, exit_take, latch);

            fb.switch_to_block(latch);
            let at_end = fb.icmp(ICmpPred::Eq, sp_next, end);
            fb.branch(at_end, exit_end, hdr);
            fb.add_phi_incoming(sp_id, latch, sp_next);
            fb.add_phi_incoming(idx_id, latch, idx_next);
            fb.add_phi_incoming(rem_id, latch, rem_next);

            fb.switch_to_block(exit_end);
            fb.jump(after_end);
            fb.switch_to_block(after_end);
            fb.jump(join);

            fb.switch_to_block(exit_take);
            fb.jump(after_take);
            fb.switch_to_block(after_take);
            fb.jump(join);

            // Both incoming edges reference the same `idx_next`, via distinct single-pred exits.
            fb.switch_to_block(join);
            let (_, final_n) = fb.phi(TypeId::I64, &[(after_end, idx_next), (after_take, idx_next)]);
            fb.ret(&[final_n]);
            fb.finish();
        }

        let entry_fn = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry_fn);
            let dst_slot = fb.create_slot(96, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst_p = fb.addr_of_slot(dst_slot);
            let src_p = fb.addr_of_data(d_src);
            let byte_len = fb.const_int(TypeId::I64, (avail * 2) as u128);
            let end_p = fb.ptr_offset(src_p, byte_len);
            let rem0 = fb.const_int(TypeId::I64, (take_n - 1) as u128);
            let mut sum = fb.call(k, &[dst_p, src_p, end_p, rem0], TypeId::I64, None, None).unwrap();
            for i in 0..avail.min(take_n) {
                let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                let p = fb.ptr_offset(dst_p, off);
                let v = fb.load(p, TypeId::I16, 2);
                let v64 = fb.cast(Opcode::ZExt, v, TypeId::I64);
                sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, v64);
            }
            fb.ret(&[sum]);
            fb.finish();
        }

        let m = mb.finish();
        verify_module(&m).expect("input IR valid");
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let m_pass = diff_check_pass(&m, &SimdLoopVecPass, entry_fn, &[], cfg, InterpConfig::default())
            .unwrap_or_else(|e| panic!("avail={avail} take={take_n}: {e}"));
        verify_module(&m_pass).expect("post-pass IR valid");
        assert!(m_pass.functions[k.index()].insts.iter().any(|i| i.op == Opcode::Memcpy));
    }
}

/// Bottom-tested `LeSliceCopy` where `idx_phi` (which equals `count - 1`, NOT `count`) escapes
/// at `exit_end` must fail closed rather than silently remapping `idx_phi -> final_idx`.
#[test]
fn issue_28_bottom_tested_idx_phi_escape_fails_closed() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let src_vals: Vec<u16> = (0..32u16).map(|i| i + 1).collect();
    let mut mb = ModuleBuilder::new(target);
    let d_src = mb.add_data("src", 2, DataSection::Rodata, u16_bytes(&src_vals));
    let k = mb.declare_function(
        "bt_last_idx",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dst = fb.param(0);
        let src = fb.param(1);
        let end = fb.param(2);

        let ph = fb.create_block();
        let hdr = fb.create_block();
        let exit_end = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (sp_id, sp) = fb.phi(TypeId::PTR, &[(ph, src)]);
        let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let val = fb.load(sp, TypeId::I16, 2);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
        let dp = fb.ptr_offset(dst, off);
        fb.store(dp, val, 2);
        let sp_next = fb.ptr_offset(sp, c2);
        let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1);
        let at_end = fb.icmp(ICmpPred::Eq, sp_next, end);
        fb.branch(at_end, exit_end, hdr);
        fb.add_phi_incoming(sp_id, hdr, sp_next);
        fb.add_phi_incoming(idx_id, hdr, idx_next);

        fb.switch_to_block(exit_end);
        // Returns `idx` (= count - 1 = 23), NOT `idx_next` (= 24).
        fb.ret(&[idx]);
        fb.finish();
    }

    let entry_fn = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry_fn);
        let dst_slot = fb.create_slot(64, 2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let dst_p = fb.addr_of_slot(dst_slot);
        let src_p = fb.addr_of_data(d_src);
        let byte_len = fb.const_int(TypeId::I64, 48);
        let end_p = fb.ptr_offset(src_p, byte_len);
        let last_idx = fb.call(k, &[dst_p, src_p, end_p], TypeId::I64, None, None).unwrap();
        fb.ret(&[last_idx]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("input IR valid");
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    diff_check_pass(&m, &SimdLoopVecPass, entry_fn, &[], cfg, InterpConfig::default())
        .expect("bottom-tested idx_phi escape must stay bit-identical");
}
