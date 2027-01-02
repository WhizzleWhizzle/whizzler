use wz_ir::{
    CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
    Opcode, TargetSpec, TypeId,
};
use wz_target::OptLevel;

use super::*;
use crate::fuzz::diff_check_pass;

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn screlu_dot_product_widening_reduction_matches_interpreter() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
    let ws: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
    let expected: i32 = vs
        .iter()
        .zip(&ws)
        .map(|(&v, &w)| {
            let x = v.clamp(0, 255);
            i32::from(x.wrapping_mul(w)) * i32::from(x)
        })
        .sum();

    for &n in &[0i64, 1, 7, 8, 9, 31, 32, 33, 256] {
        let mut mb = ModuleBuilder::new(target);
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&ws));
        let k = mb.declare_function(
            "run_sum",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let wp = fb.param(1);
            let len = fb.param(2);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let s0 = fb.const_int(TypeId::I32, 0);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, s0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let pw = fb.ptr_offset(wp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let wv = fb.load(pw, TypeId::I16, 2);
            let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
            let t_hi = fb.select(c_hi, vv, hi);
            let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
            let x = fb.select(c_lo, lo, t_hi);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(acc_id, body, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, n as u128);
            let r = fb.call(k, &[pv, pw, cn], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after_mod =
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("widening reduction must match interpreter");
        if n == 256 {
            let mut interp = wz_ir::Interpreter::new(&after_mod, InterpConfig::default());
            let res = interp.run(entry, &[]).expect("interpret");
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![InterpValue::int(
                    expected as u32 as u128,
                    32
                )])
            );
        }
    }
}

#[test]
fn elem_map_i16_add_sub_matches_interpreter_and_aliasing() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let from: Vec<i16> = (0..100).map(|i| (i * 13 - 500) as i16).collect();
    let a: Vec<i16> = (0..100).map(|i| (i * 7 + 11) as i16).collect();
    let s: Vec<i16> = (0..100).map(|i| (i * 5 - 30) as i16).collect();

    for &n in &[0i64, 1, 7, 8, 9, 31, 32, 33, 100] {
        let mut mb = ModuleBuilder::new(target);
        let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_s = mb.add_data("s", 2, DataSection::Rodata, i16_bytes(&s));
        let k = mb.declare_function(
            "update",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let ap = fb.param(2);
            let sp = fb.param(3);
            let len = fb.param(4);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let p_src = fb.ptr_offset(src, off);
            let v0 = fb.load(p_src, TypeId::I16, 2);
            let p_a = fb.ptr_offset(ap, off);
            let va = fb.load(p_a, TypeId::I16, 2);
            let p_s = fb.ptr_offset(sp, off);
            let vs = fb.load(p_s, TypeId::I16, 2);
            let t = fb.binop(Opcode::Add, InstFlags::NONE, v0, va);
            let r = fb.binop(Opcode::Sub, InstFlags::NONE, t, vs);
            let p_dst = fb.ptr_offset(dst, off);
            fb.store(p_dst, r, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(iv_id, body, iv_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let slot = fb.create_slot(200, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let c200 = fb.const_int(TypeId::I64, 200);
            fb.memset(dst, z8, c200, 2, false);
            let pf = fb.addr_of_data(d_from);
            let pa = fb.addr_of_data(d_a);
            let ps = fb.addr_of_data(d_s);
            let cn = fb.const_int(TypeId::I64, n as u128);
            fb.call(k, &[dst, pf, pa, ps, cn], TypeId::VOID, None, None);
            // Checksum result buffer.
            let mut acc = fb.const_int(TypeId::I32, 0);
            for idx in 0..n {
                let off = fb.const_int(TypeId::I64, (idx * 2) as u128);
                let p_dst = fb.ptr_offset(dst, off);
                let v = fb.load(p_dst, TypeId::I16, 2);
                let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v32);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("elem_map must match interpreter");
    }
}

#[test]
fn dual_acc_screlu_run_sums_matches_interpreter() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
    let ws0: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
    let ws1: Vec<i16> = (0..256).map(|i| ((i * 29) % 240) as i16 - 115).collect();
    let (exp0, exp1): (i32, i32) = vs.iter().zip(&ws0).zip(&ws1).fold((0, 0), |(s0, s1), ((&v, &a), &b)| {
        let x = v.clamp(0, 255);
        (
            s0.wrapping_add(i32::from(x.wrapping_mul(a)) * i32::from(x)),
            s1.wrapping_add(i32::from(x.wrapping_mul(b)) * i32::from(x)),
        )
    });

    let mut mb = ModuleBuilder::new(target);
    let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
    let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&ws0));
    let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&ws1));
    let k = mb.declare_function(
        "run_sums",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let vp = fb.param(0);
        let ap = fb.param(1);
        let bp = fb.param(2);
        let len = fb.param(3);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let z32 = fb.const_int(TypeId::I32, 0);
        let lo = fb.const_int(TypeId::I16, 0);
        let hi = fb.const_int(TypeId::I16, 255);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let (s0_id, s0) = fb.phi(TypeId::I32, &[(ph, z32)]);
        let (s1_id, s1) = fb.phi(TypeId::I32, &[(ph, z32)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let pv = fb.ptr_offset(vp, off);
        let pa = fb.ptr_offset(ap, off);
        let pb = fb.ptr_offset(bp, off);
        let vv = fb.load(pv, TypeId::I16, 2);
        let av = fb.load(pa, TypeId::I16, 2);
        let bv = fb.load(pb, TypeId::I16, 2);
        let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
        let t_hi = fb.select(c_hi, vv, hi);
        let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
        let x = fb.select(c_lo, lo, t_hi);
        let xa = fb.binop(Opcode::Mul, InstFlags::NONE, x, av);
        let xb = fb.binop(Opcode::Mul, InstFlags::NONE, x, bv);
        let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
        let xa32 = fb.cast(Opcode::SExt, xa, TypeId::I32);
        let xb32 = fb.cast(Opcode::SExt, xb, TypeId::I32);
        let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xa32, x32);
        let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xb32, x32);
        let s0_next = fb.binop(Opcode::Add, InstFlags::NONE, s0, p0);
        let s1_next = fb.binop(Opcode::Add, InstFlags::NONE, s1, p1);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);

        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.add_phi_incoming(s0_id, body, s0_next);
        fb.add_phi_incoming(s1_id, body, s1_next);

        fb.switch_to_block(exit);
        let e0 = fb.cast(Opcode::ZExt, s0, TypeId::I64);
        let e1 = fb.cast(Opcode::ZExt, s1, TypeId::I64);
        let sh32 = fb.const_int(TypeId::I64, 32);
        let hi64 = fb.binop(Opcode::Shl, InstFlags::NONE, e1, sh32);
        let packed = fb.binop(Opcode::Or, InstFlags::NONE, e0, hi64);
        fb.ret(&[packed]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pv = fb.addr_of_data(d_v);
        let pa = fb.addr_of_data(d_a);
        let pb = fb.addr_of_data(d_b);
        let cn = fb.const_int(TypeId::I64, 256);
        let r = fb.call(k, &[pv, pa, pb, cn], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after_mod =
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("dual-acc widening reduction must match interpreter");
    let mut interp = wz_ir::Interpreter::new(&after_mod, InterpConfig::default());
    let res = interp.run(entry, &[]).expect("interpret");
    let exp_packed = (u64::from(exp0 as u32)) | (u64::from(exp1 as u32) << 32);
    assert_eq!(
        res.status,
        wz_ir::InterpStatus::Returned(vec![InterpValue::int(u128::from(exp_packed), 64)])
    );
}

#[test]
fn packed_i64_dual_acc_run_sums_matches_interpreter() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
    let ws0: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
    let ws1: Vec<i16> = (0..256).map(|i| ((i * 29) % 240) as i16 - 115).collect();
    let (exp0, exp1): (i32, i32) =
        vs.iter()
            .zip(&ws0)
            .zip(&ws1)
            .fold((0, 0), |(s0, s1), ((&v, &a), &b)| {
                let x = v.clamp(0, 255);
                (
                    s0.wrapping_add(i32::from(x.wrapping_mul(a)) * i32::from(x)),
                    s1.wrapping_add(i32::from(x.wrapping_mul(b)) * i32::from(x)),
                )
            });

    let mut mb = ModuleBuilder::new(target);
    let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
    let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&ws0));
    let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&ws1));
    let k = mb.declare_function(
        "run_sums_packed",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let vp = fb.param(0);
        let ap = fb.param(1);
        let bp = fb.param(2);
        let len = fb.param(3);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c32 = fb.const_int(TypeId::I64, 32);
        let hi_mask = fb.const_int(TypeId::I64, 0xFFFF_FFFF_0000_0000);
        let lo_mask = fb.const_int(TypeId::I64, 0x0000_0000_FFFF_FFFF);
        let lo = fb.const_int(TypeId::I16, 0);
        let hi = fb.const_int(TypeId::I16, 255);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let (pack_id, pack) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let pv = fb.ptr_offset(vp, off);
        let pa = fb.ptr_offset(ap, off);
        let pb = fb.ptr_offset(bp, off);
        let vv = fb.load(pv, TypeId::I16, 2);
        let av = fb.load(pa, TypeId::I16, 2);
        let bv = fb.load(pb, TypeId::I16, 2);
        let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
        let t_hi = fb.select(c_hi, vv, hi);
        let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
        let x = fb.select(c_lo, lo, t_hi);
        let xa = fb.binop(Opcode::Mul, InstFlags::NONE, x, av);
        let xb = fb.binop(Opcode::Mul, InstFlags::NONE, x, bv);
        let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
        let xa32 = fb.cast(Opcode::SExt, xa, TypeId::I32);
        let xb32 = fb.cast(Opcode::SExt, xb, TypeId::I32);
        let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xa32, x32);
        let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xb32, x32);
        let s0_old = fb.cast(Opcode::Trunc, pack, TypeId::I32);
        let s0_new = fb.binop(Opcode::Add, InstFlags::NONE, s0_old, p0);
        let hi_keep = fb.binop(Opcode::And, InstFlags::NONE, pack, hi_mask);
        let s0_zext = fb.cast(Opcode::ZExt, s0_new, TypeId::I64);
        let mid = fb.binop(Opcode::Or, InstFlags::NONE, hi_keep, s0_zext);
        let hi_shr = fb.binop(Opcode::LShr, InstFlags::NONE, mid, c32);
        let s1_old = fb.cast(Opcode::Trunc, hi_shr, TypeId::I32);
        let s1_new = fb.binop(Opcode::Add, InstFlags::NONE, s1_old, p1);
        let lo_keep = fb.binop(Opcode::And, InstFlags::NONE, mid, lo_mask);
        let s1_zext = fb.cast(Opcode::ZExt, s1_new, TypeId::I64);
        let s1_shl = fb.binop(Opcode::Shl, InstFlags::NONE, s1_zext, c32);
        let pack_next = fb.binop(Opcode::Or, InstFlags::NONE, lo_keep, s1_shl);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);

        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.add_phi_incoming(pack_id, body, pack_next);

        fb.switch_to_block(exit);
        fb.ret(&[pack]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let pv = fb.addr_of_data(d_v);
        let pa = fb.addr_of_data(d_a);
        let pb = fb.addr_of_data(d_b);
        let cn = fb.const_int(TypeId::I64, 256);
        let r = fb.call(k, &[pv, pa, pb, cn], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after_mod =
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("packed i64 dual-acc widening reduction must match interpreter");
    // Verify vectorization actually fired (V256 VecReduceAdd present in kernel).
    assert!(
        after_mod.functions[k.index()]
            .insts
            .iter()
            .any(|i| i.op == Opcode::VecReduceAdd),
        "expected packed i64 dual-acc reduction to vectorize"
    );
    let mut interp = wz_ir::Interpreter::new(&after_mod, InterpConfig::default());
    let res = interp.run(entry, &[]).expect("interpret");
    let exp_packed = (u64::from(exp0 as u32)) | (u64::from(exp1 as u32) << 32);
    assert_eq!(
        res.status,
        wz_ir::InterpStatus::Returned(vec![InterpValue::int(u128::from(exp_packed), 64)])
    );
}

#[test]
fn elem_map_overlapping_buffers_falls_back_cleanly() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let init: Vec<i16> = (0..64).map(|i| (i * 3 + 1) as i16).collect();
    let mut mb = ModuleBuilder::new(target);
    let d_init = mb.add_data("init", 2, DataSection::Rodata, i16_bytes(&init));
    let k = mb.declare_function(
        "shift_add",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let dst = fb.param(0);
        let src = fb.param(1);
        let len = fb.param(2);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let k5 = fb.const_int(TypeId::I16, 5);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, len);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let ps = fb.ptr_offset(src, off);
        let v = fb.load(ps, TypeId::I16, 2);
        let r = fb.binop(Opcode::Add, InstFlags::NONE, v, k5);
        let pd = fb.ptr_offset(dst, off);
        fb.store(pd, r, 2);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);

        fb.add_phi_incoming(iv_id, body, iv_next);

        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let slot = fb.create_slot(128, 2);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let buf = fb.addr_of_slot(slot);
        let src_data = fb.addr_of_data(d_init);
        let c128 = fb.const_int(TypeId::I64, 128);
        fb.memcpy(buf, src_data, c128, 2, false);
        // Overlapping: dst = buf + 2, src = buf (loop-carried dependence dst[i] = dst[i-1] + 5!).
        let c2 = fb.const_int(TypeId::I64, 2);
        let dst = fb.ptr_offset(buf, c2);
        let cn = fb.const_int(TypeId::I64, 40);
        fb.call(k, &[dst, buf, cn], TypeId::VOID, None, None);
        let mut acc = fb.const_int(TypeId::I32, 0);
        for idx in 0..41i64 {
            let off = fb.const_int(TypeId::I64, (idx * 2) as u128);
            let p = fb.ptr_offset(buf, off);
            let v = fb.load(p, TypeId::I16, 2);
            let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
            acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v32);
        }
        fb.ret(&[acc]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
        .expect("overlapping elem_map must fall back to exact scalar execution");
}

#[test]
fn le_slice_copy_i16_from_le_bytes_with_take_and_iter_slot() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let src_vals: Vec<i16> = (0..64).map(|i| (i * 113 - 2000) as i16).collect();
    for &(avail_n, take_n) in &[(64i64, 64i64), (64, 32), (32, 64), (16, 16), (15, 15), (64, 1)] {
        let mut mb = ModuleBuilder::new(target);
        let d_src = mb.add_data("src", 1, DataSection::Rodata, i16_bytes(&src_vals));
        let k = mb.declare_function(
            "decode_i16_take",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let end = fb.param(2);
            let iter_slot = fb.param(3);
            let take_rem_init = fb.param(4); // take_n - 1

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let step = fb.create_block();
            let set_null = fb.create_block();
            let merge_opt = fb.create_block();
            let body = fb.create_block();
            let exit_end = fb.create_block();
            let exit_take = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c8_16 = fb.const_int(TypeId::I16, 8);
            let null_p = fb.const_zero(TypeId::PTR);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (sp_id, sp) = fb.phi(TypeId::PTR, &[(ph, src)]);
            let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (rem_id, rem) = fb.phi(TypeId::I64, &[(ph, take_rem_init)]);
            let at_end = fb.icmp(ICmpPred::Eq, sp, end);
            fb.branch(at_end, set_null, step);

            fb.switch_to_block(step);
            let sp_next = fb.ptr_offset(sp, c2);
            fb.store(iter_slot, sp_next, 8);
            fb.jump(merge_opt);

            fb.switch_to_block(set_null);
            fb.jump(merge_opt);

            fb.switch_to_block(merge_opt);
            let (_, opt_p) = fb.phi(TypeId::PTR, &[(step, sp), (set_null, null_p)]);
            let (_, sp_next_m) = fb.phi(TypeId::PTR, &[(step, sp_next), (set_null, sp)]);
            let opt_i = fb.cast(Opcode::PtrToInt, opt_p, TypeId::I64);
            let is_null = fb.icmp(ICmpPred::Eq, opt_i, c0);
            fb.branch(is_null, exit_end, body);

            fb.switch_to_block(body);
            let b0 = fb.load(opt_p, TypeId::I8, 1);
            let p1 = fb.ptr_offset(opt_p, c1);
            let b1 = fb.load(p1, TypeId::I8, 1);
            let lo = fb.cast(Opcode::ZExt, b0, TypeId::I16);
            let hi0 = fb.cast(Opcode::ZExt, b1, TypeId::I16);
            let hi = fb.binop(Opcode::Shl, InstFlags::NONE, hi0, c8_16);
            let val = fb.binop(Opcode::Or, InstFlags::NONE, lo, hi);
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
            fb.ret(&[idx]);

            fb.switch_to_block(exit_take);
            fb.ret(&[idx_next]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let dst_slot = fb.create_slot(128, 2);
            let iter_slot = fb.create_slot(8, 8);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst_p = fb.addr_of_slot(dst_slot);
            let it_p = fb.addr_of_slot(iter_slot);
            let src_p = fb.addr_of_data(d_src);
            fb.store(it_p, src_p, 8);
            let byte_len = fb.const_int(TypeId::I64, (avail_n * 2) as u128);
            let end_p = fb.ptr_offset(src_p, byte_len);
            let rem0 = fb.const_int(TypeId::I64, (take_n - 1) as u128);
            let written = fb
                .call(
                    k,
                    &[dst_p, src_p, end_p, it_p, rem0],
                    TypeId::I64,
                    None,
                    None,
                )
                .unwrap();
            // Check both written elements AND final `*iter_slot - src_p`!
            let final_it = fb.load(it_p, TypeId::PTR, 8);
            let final_i = fb.cast(Opcode::PtrToInt, final_it, TypeId::I64);
            let src_i = fb.cast(Opcode::PtrToInt, src_p, TypeId::I64);
            let delta = fb.binop(Opcode::Sub, InstFlags::NONE, final_i, src_i);
            let mut sum = fb.binop(Opcode::Add, InstFlags::NONE, written, delta);
            let count = avail_n.min(take_n);
            for idx in 0..count {
                let off = fb.const_int(TypeId::I64, (idx * 2) as u128);
                let p = fb.ptr_offset(dst_p, off);
                let v = fb.load(p, TypeId::I16, 2);
                let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
                sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, v64);
            }
            fb.ret(&[sum]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut m2 = m.clone();
        let mut cache = FunctionAnalysisCache::new();
        SimdLoopVecPass
            .run(&mut m2.functions[k.index()], None, &cfg, &mut cache)
            .unwrap();
        let has_memcpy = m2.functions[k.index()]
            .insts
            .iter()
            .any(|i| i.op == Opcode::Memcpy);
        assert!(has_memcpy, "expected LE slice copy -> Memcpy fast path");
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .unwrap_or_else(|e| panic!("avail={avail_n} take={take_n}: {e}"));
    }
}

#[test]
fn peel_const_backedge_loop_eliminates_first_iter_check() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let vals: Vec<i16> = (0..16).map(|i| ((i * 7 + 3) % 50) as i16).collect();
    for &skip_n in &[0i64, 1, 5, 15] {
        let mut mb = ModuleBuilder::new(target);
        let d_arr = mb.add_data("arr", 2, DataSection::Rodata, i16_bytes(&vals));
        let k = mb.declare_function(
            "skip_max",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let base = fb.param(0);
            let len = fb.param(1);
            let init_skip = fb.param(2);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let do_skip = fb.create_block();
            let step = fb.create_block();
            let check_end = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let best0 = fb.const_int(TypeId::I32, (-1000i32) as u32 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (sk_id, sk) = fb.phi(TypeId::I64, &[(ph, init_skip)]);
            let (best_id, best) = fb.phi(TypeId::I32, &[(ph, best0)]);
            let has_skip = fb.icmp(ICmpPred::Ne, sk, c0);
            fb.branch(has_skip, do_skip, step);

            fb.switch_to_block(do_skip);
            let idx_sk = fb.binop(Opcode::Add, InstFlags::NONE, idx, sk);
            fb.jump(check_end);

            fb.switch_to_block(step);
            fb.jump(check_end);

            fb.switch_to_block(check_end);
            let (_, cur_idx) = fb.phi(TypeId::I64, &[(do_skip, idx_sk), (step, idx)]);
            let at_end = fb.icmp(ICmpPred::Uge, cur_idx, len);
            fb.branch(at_end, exit, latch);

            fb.switch_to_block(latch);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, cur_idx, c1);
            let p = fb.ptr_offset(base, off);
            let v = fb.load(p, TypeId::I16, 2);
            let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
            let gt = fb.icmp(ICmpPred::Sgt, v32, best);
            let best_next = fb.select(gt, v32, best);
            let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, cur_idx, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(idx_id, latch, idx_next);
            fb.add_phi_incoming(sk_id, latch, c0);
            fb.add_phi_incoming(best_id, latch, best_next);

            fb.switch_to_block(exit);
            fb.ret(&[best]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(d_arr);
            let n = fb.const_int(TypeId::I64, 16);
            let sk = fb.const_int(TypeId::I64, skip_n as u128);
            let r = fb.call(k, &[p, n, sk], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut m2 = m.clone();
        let mut cache = FunctionAnalysisCache::new();
        TinyConstLoopUnrollPass
            .run(&mut m2.functions[k.index()], None, &cfg, &mut cache)
            .unwrap();
        assert!(
            m2.functions[k.index()].blocks.len() > m.functions[k.index()].blocks.len(),
            "expected 1-iteration peel on constant-backedge PHI loop"
        );
        diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .unwrap_or_else(|e| panic!("skip={skip_n}: {e}"));
    }
}

#[test]
fn tiny_ptr_loop_unroll_eliminates_zero_trip_loop() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let k = mb.declare_function(
        "zero_trip_ptr_loop",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let init_acc = fb.param(0);
        let slot = fb.create_slot(16, 8);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let base = fb.addr_of_slot(slot);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c7 = fb.const_int(TypeId::I32, 7);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (p_id, p) = fb.phi(TypeId::PTR, &[(ph, base)]);
        let (a_id, a) = fb.phi(TypeId::I32, &[(ph, init_acc)]);
        let done = fb.icmp(ICmpPred::Eq, p, base);
        fb.branch(done, exit, body);

        fb.switch_to_block(body);
        let a_next = fb.binop(Opcode::Add, InstFlags::NONE, a, c7);
        let p_next = fb.ptr_offset(p, c16);
        fb.jump(hdr);
        fb.add_phi_incoming(p_id, body, p_next);
        fb.add_phi_incoming(a_id, body, a_next);

        fb.switch_to_block(exit);
        let (_, out) = fb.phi(TypeId::I32, &[(hdr, a)]);
        fb.ret(&[out]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.const_int(TypeId::I32, 42);
        let r = fb.call(k, &[x], TypeId::I32, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let after = diff_check_pass(
        &m,
        &TinyConstLoopUnrollPass,
        entry,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("0-trip unroll must verify and preserve semantics");
    let f = after.defined_func(k).unwrap();
    let mut cache = FunctionAnalysisCache::new();
    // Original loop is bypassed (unreachable from entry); reachable CFG has no loops.
    assert_eq!(
        f.block_succs(BlockId::new(0)).len(),
        1,
        "preheader must jump to unroll bypass block"
    );
    assert_ne!(
        f.block_succs(BlockId::new(0))[0],
        BlockId::new(1),
        "preheader must no longer branch to the 0-trip loop header"
    );
    let _ = cache.loop_forest(f);
}

#[test]
fn tiny_const_loop_unroll_peels_2_trip_outer_loop_with_inner_loop_and_call() {
    // Models a 2-trip outer loop (`for side in 0..2`) containing an inner runtime-trip
    // accumulation loop and a direct helper call (e.g. `Network::score`'s two-perspective
    // outer loop wrapping slice-chunk accumulation). At `-O3`, the outer 2-trip loop must
    // peel completely and verify cleanly while preserving exact interpreter output; at `-O2`,
    // outer loops with inner loops must NOT be expanded.
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let helper = mb.declare_function(
        "mix_val",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(helper);
        let a = fb.param(0);
        let b = fb.param(1);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
        let s = fb.binop(Opcode::Add, InstFlags::NONE, x, a);
        fb.ret(&[s]);
        fb.finish();
    }
    let k = mb.declare_function(
        "two_side_outer",
        vec![TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(k);
        let side0 = fb.param(0);
        let side1 = fb.param(1);
        let inner_n = fb.param(2);
        let ph = fb.create_block();
        let outer_hdr = fb.create_block();
        let outer_body = fb.create_block();
        let inner_hdr = fb.create_block();
        let inner_body = fb.create_block();
        let outer_latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(ph);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (i_id, i_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let (sum_id, sum_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let done = fb.icmp(ICmpPred::Uge, i_val, c2);
        fb.branch(done, exit, outer_body);

        fb.switch_to_block(outer_body);
        let is_zero = fb.icmp(ICmpPred::Eq, i_val, c0);
        let cur_side = fb.select(is_zero, side0, side1);
        fb.jump(inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (j_id, j_val) = fb.phi(TypeId::I64, &[(outer_body, c0)]);
        let (isum_id, isum_val) = fb.phi(TypeId::I64, &[(outer_body, sum_val)]);
        let id_done = fb.icmp(ICmpPred::Uge, j_val, inner_n);
        fb.branch(id_done, outer_latch, inner_body);

        fb.switch_to_block(inner_body);
        let mixed = fb.call(helper, &[cur_side, j_val], TypeId::I64, None, None).unwrap();
        let isum_next = fb.binop(Opcode::Add, InstFlags::NONE, isum_val, mixed);
        let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j_val, c1);
        fb.jump(inner_hdr);
        fb.add_phi_incoming(j_id, inner_body, j_next);
        fb.add_phi_incoming(isum_id, inner_body, isum_next);

        fb.switch_to_block(outer_latch);
        let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
        fb.jump(outer_hdr);
        fb.add_phi_incoming(i_id, outer_latch, i_next);
        fb.add_phi_incoming(sum_id, outer_latch, isum_val);

        fb.switch_to_block(exit);
        fb.ret(&[sum_val]);
        fb.finish();
    }
    let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.const_int(TypeId::I64, 17);
        let b = fb.const_int(TypeId::I64, 53);
        let n = fb.const_int(TypeId::I64, 4);
        let r = fb.call(k, &[a, b, n], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    let m = mb.finish();

    // At -O2, outer loops with children must NOT be expanded.
    {
        let mut m_o2 = m.clone();
        let cfg_o2 = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut analyses = FunctionAnalysisCache::new();
        let f_o2 = m_o2.defined_func_mut(k).unwrap();
        let pres = TinyConstLoopUnrollPass
            .run(f_o2, None, &cfg_o2, &mut analyses)
            .unwrap();
        assert_eq!(pres, PreservedAnalyses::ALL);
    }

    // At -O3, outer 2-trip loop peels completely and matches interpreter bit-for-bit.
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut after = diff_check_pass(
        &m,
        &TinyConstLoopUnrollPass,
        entry,
        &[],
        cfg.clone(),
        InterpConfig::default(),
    )
    .expect("2-trip outer loop peel must verify and preserve exact semantics");
    let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
    pipe.add_function_pass(crate::passes::CfgSimplifyPass);
    pipe.add_function_pass(crate::passes::InstCombinePass);
    pipe.run_module(&mut after, None).unwrap();
    wz_ir::verify_module(&after).unwrap();
    let f = after.defined_func(k).unwrap();
    let mut cache = FunctionAnalysisCache::new();
    let lf = cache.loop_forest(f);
    assert!(
        lf.loops.iter().all(|lp| lp.children.is_empty()),
        "2-trip outer loop must be fully unrolled, leaving only innermost loops"
    );
    assert_eq!(
        lf.loops.len(),
        2,
        "unrolling 2-trip outer loop must leave 2 independent straight-line inner loops"
    );
}

#[test]
fn peel_const_backedge_preserves_dominance_on_multi_exit_and_unreachable_uses() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    // Case 1: header exits to `normal_exit` (`succs = [done]`, sole normal exit), while body
    // defines `%v_body` (does NOT dominate `hdr`) and uses it in an unreachable block outside
    // the loop. Previously `single_normal` blindly inserted an LCSSA PHI for `%v_body` in
    // `normal_exit`, failing dominance on predecessor `hdr`.
    {
        let mut mb = ModuleBuilder::new(target);
        let k = mb.declare_function(
            "peel_unreachable_body_use",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let seed = fb.param(0);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let normal_exit = fb.create_block();
            let done = fb.create_block();
            let dead_user = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I64, &[(ph, seed)]);
            let at_end = fb.icmp(ICmpPred::Uge, i, c3);
            fb.branch(at_end, normal_exit, body);

            fb.switch_to_block(body);
            let v_body = fb.binop(Opcode::Add, InstFlags::NONE, acc, i);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(i_id, body, i_next);
            fb.add_phi_incoming(acc_id, body, v_body);

            fb.switch_to_block(normal_exit);
            fb.jump(done);

            fb.switch_to_block(done);
            fb.ret(&[acc]);

            fb.switch_to_block(dead_user);
            let dead_sum = fb.binop(Opcode::Add, InstFlags::NONE, v_body, c1);
            fb.ret(&[dead_sum]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let s = fb.const_int(TypeId::I64, 10);
            let r = fb.call(k, &[s], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("peeling with unreachable outside use of body value must preserve dominance");
        wz_ir::verify_module(&after).unwrap();
        assert!(after.defined_func(k).unwrap().blocks.len() > m.defined_func(k).unwrap().blocks.len());
    }

    // Case 2: body defines `%v_body` (does NOT dominate `hdr -> normal_exit`) and escapes
    // through a shared non-pure side exit (`side_exit` with `succs == []` and an unreachable
    // outside pred). Must NEVER insert an undominated LCSSA PHI in `normal_exit`.
    {
        let mut mb = ModuleBuilder::new(target);
        let k = mb.declare_function(
            "peel_shared_side_exit",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let seed = fb.param(0);
            let stop_at = fb.param(1);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let normal_exit = fb.create_block();
            let done = fb.create_block();
            let dead_pred = fb.create_block();
            let shared_ret = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, i) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I64, &[(ph, seed)]);
            let at_end = fb.icmp(ICmpPred::Uge, i, c3);
            fb.branch(at_end, normal_exit, body);

            fb.switch_to_block(body);
            let v_body = fb.binop(Opcode::Add, InstFlags::NONE, acc, i);
            let hit = fb.icmp(ICmpPred::Eq, i, stop_at);
            fb.branch(hit, shared_ret, latch);

            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(i_id, latch, i_next);
            fb.add_phi_incoming(acc_id, latch, v_body);

            fb.switch_to_block(normal_exit);
            fb.jump(done);

            fb.switch_to_block(done);
            fb.ret(&[acc]);

            fb.switch_to_block(dead_pred);
            fb.jump(shared_ret);

            fb.switch_to_block(shared_ret);
            fb.ret(&[v_body]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let s = fb.const_int(TypeId::I64, 10);
            let st = fb.const_int(TypeId::I64, 1);
            let r = fb.call(k, &[s, st], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("peeling with non-pure side exit using body value must preserve dominance");
        wz_ir::verify_module(&after).unwrap();
    }
}


