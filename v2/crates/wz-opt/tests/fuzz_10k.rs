//! Spec `06-wz-opt.md` §6 — 10,000-program differential reference-interpreter fuzz gate.
//!
//! Runs `>= 10,000` seeded random and targeted `wz-ir` programs through the full
//! `OptPipeline::for_level` with `verify_each = true` across `OptLevel::{Less,
//! Default, Aggressive, Size, MinSize}` and asserts ZERO semantic mismatches
//! against `wz-ir`'s reference interpreter.

use std::sync::atomic::{AtomicUsize, Ordering};

use wz_ir::{
    FCmpPred, FuzzGenConfig, ICmpPred, InstFlags, InterpConfig, InterpValue, Linkage, Module,
    ModuleBuilder, Opcode, RandomIrGenerator, TypeId, verify_module,
};
use wz_opt::{OptLevel, OptPipeline, diff_check_pipeline};
use wz_target::{CpuFeatures, TargetSpec, X86_64Features};

fn x86_avx2_target() -> TargetSpec {
    let mut t = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut f = X86_64Features::baseline();
    f.avx = true;
    f.avx2 = true;
    f.xsave_xgetbv = true;
    t.features = CpuFeatures::X86_64(f);
    t
}

fn arm64_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

fn synth_args(module: &Module, entry: wz_ir::FuncId, seed: u64) -> Vec<InterpValue> {
    let entry_fn = module.defined_func(entry).expect("entry defined");
    entry_fn
        .sig
        .params
        .iter()
        .enumerate()
        .map(|(i, &ty)| {
            let s = seed
                .wrapping_add(i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            match ty {
                TypeId::I1 => InterpValue::bool_val((s & 1) != 0),
                TypeId::I8 => InterpValue::int(u128::from(s as u8), 8),
                TypeId::I16 => InterpValue::int(u128::from(s as u16), 16),
                TypeId::I32 => InterpValue::int(u128::from(s as u32), 32),
                TypeId::I64 => InterpValue::int(u128::from(s), 64),
                TypeId::I128 => {
                    InterpValue::int(u128::from(s) | (u128::from(s.rotate_left(17)) << 64), 128)
                }
                TypeId::F32 => match s % 6 {
                    0 => InterpValue::f32(0.0f32),
                    1 => InterpValue::f32(-0.0f32),
                    2 => InterpValue::f32(f32::NAN),
                    3 => InterpValue::f32(f32::INFINITY),
                    4 => InterpValue::f32(f32::from_bits(1)), // subnormal
                    _ => InterpValue::f32(((s % 200) as i32 - 100) as f32 * 0.25),
                },
                TypeId::F64 => match s % 6 {
                    0 => InterpValue::f64(0.0f64),
                    1 => InterpValue::f64(-0.0f64),
                    2 => InterpValue::f64(f64::NAN),
                    3 => InterpValue::f64(f64::NEG_INFINITY),
                    4 => InterpValue::f64(f64::from_bits(1)), // subnormal
                    _ => InterpValue::f64(((s % 200) as i64 - 100) as f64 * 0.125),
                },
                _ => InterpValue::zero_of(ty).unwrap_or_else(|| InterpValue::i64(0)),
            }
        })
        .collect()
}

/// Targeted generator 1: wrapping/overflow (`i128` + narrow ints) + disjoint-OR + deep assoc chains.
fn build_arith_reassoc_and_disjoint_or(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f = mb.declare_function(
        "f_arith",
        vec![TypeId::I64, TypeId::I64, TypeId::I128],
        vec![TypeId::I64],
        cc,
    );
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let a = fb.param(0);
        let b = fb.param(1);
        let wide = fb.param(2);

        // Deep associative chain with constants and wrapping adds (no NSW/NUW)
        let c1 = fb.const_int(TypeId::I64, u128::from(seed & 0xFFFF));
        let c2 = fb.const_int(TypeId::I64, u128::from((seed >> 16) & 0xFFFF));
        let t1 = fb.add(a, c1);
        let t2 = fb.add(t1, b);
        let t3 = fb.add(t2, c2);
        let t4 = fb.add(t3, a);

        // Disjoint-OR pattern: (t4 << 4) | (b & 0xF)
        let sh = fb.const_int(TypeId::I64, 4);
        let msk = fb.const_int(TypeId::I64, 0xF);
        let hi = fb.binop(Opcode::Shl, InstFlags::NONE, t4, sh);
        let lo = fb.binop(Opcode::And, InstFlags::NONE, b, msk);
        let disj = fb.binop(Opcode::Or, InstFlags::NONE, hi, lo);

        // i128 wrapping arithmetic + trunc
        let w1 = fb.const_int(
            TypeId::I128,
            u128::from(seed).wrapping_mul(1_000_003).wrapping_add(7),
        );
        let wsum = fb.add(wide, w1);
        let wtrunc = fb.cast(Opcode::Trunc, wsum, TypeId::I64);
        let out = fb.binop(Opcode::Xor, InstFlags::NONE, disj, wtrunc);
        fb.ret(&[out]);
        fb.finish();
    }
    (mb.finish(), f)
}

/// Targeted generator 2: IEEE-754 `-0.0` / `NaN` / subnormals with strict vs `FM_REASSOC` ops.
fn build_ieee754_edge_case(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f = mb.declare_function(
        "f_fp",
        vec![TypeId::F64, TypeId::F64],
        vec![TypeId::I64],
        cc,
    );
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let y = fb.param(1);

        let z = fb.const_f64(0.0);
        let nz = fb.const_f64(-0.0);
        let s1 = fb.binop(Opcode::FAdd, InstFlags::NONE, x, z);
        let s2 = fb.binop(Opcode::FAdd, InstFlags::NONE, s1, nz);
        let flags = if seed.is_multiple_of(2) {
            InstFlags::FM_REASSOC
        } else {
            InstFlags::NONE
        };
        let s3 = fb.binop(Opcode::FAdd, flags, s2, y);
        let m = fb.binop(Opcode::FMin, InstFlags::NONE, s3, y);
        let is_ord = fb.fcmp(FCmpPred::Ord, m, m);
        let bits = fb.cast(Opcode::Bitcast, m, TypeId::I64);
        let fallback = fb.const_int(TypeId::I64, 0x5A5A);
        let res = fb.select(is_ord, bits, fallback);
        fb.ret(&[res]);
        fb.finish();
    }
    (mb.finish(), f)
}

/// Targeted generator 3: Aliasing local slots + Select/Phi + Memcpy copy narrowing + stack coloring.
fn build_alias_copy_and_slot_coloring(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f = mb.declare_function(
        "f_mem",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        cc,
    );
    {
        let mut fb = mb.build_function(f);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let v = fb.param(0);
        let cond = fb.param(1);

        let src_slot = fb.create_slot(32, 8);
        let dst_slot = fb.create_slot(32, 8);
        let tmp_a = fb.create_slot(16, 8);
        let tmp_b = fb.create_slot(16, 8);

        // Disjoint lifetimes for stack coloring
        fb.lifetime_start(tmp_a);
        let pa = fb.addr_of_slot(tmp_a);
        fb.store(pa, v, 8);
        let va = fb.load(pa, TypeId::I64, 8);
        fb.lifetime_end(tmp_a);

        fb.lifetime_start(tmp_b);
        let pb = fb.addr_of_slot(tmp_b);
        let c = fb.const_int(TypeId::I64, u128::from(seed));
        let sum = fb.add(va, c);
        fb.store(pb, sum, 8);
        let vb = fb.load(pb, TypeId::I64, 8);
        fb.lifetime_end(tmp_b);

        // Struct memcpy into dst_slot where only first 8 bytes are read
        fb.lifetime_start(src_slot);
        fb.lifetime_start(dst_slot);
        let ps = fb.addr_of_slot(src_slot);
        let pd = fb.addr_of_slot(dst_slot);
        fb.store(ps, vb, 8);
        let off8 = fb.const_int(TypeId::I64, 8);
        let ps8 = fb.ptr_offset(ps, off8);
        fb.store(ps8, v, 8);
        let len32 = fb.const_int(TypeId::I64, 32);
        fb.memcpy(pd, ps, len32, 8, false);

        // Select between aliasing slot pointers
        let sel = fb.select(cond, pd, ps);
        let r = fb.load(sel, TypeId::I64, 8);
        fb.lifetime_end(dst_slot);
        fb.lifetime_end(src_slot);
        fb.ret(&[r]);
        fb.finish();
    }
    (mb.finish(), f)
}

/// Targeted generator 4: Dense switch + ICF duplicates.
fn build_switch_and_icf(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f1 = mb.declare_function("dup_a", vec![TypeId::I32], vec![TypeId::I32], cc);
    let f2 = mb.declare_function("dup_b", vec![TypeId::I32], vec![TypeId::I32], cc);
    let entry = mb.declare_function("entry", vec![TypeId::I32], vec![TypeId::I32], cc);

    for fid in [f1, f2] {
        let mut fb = mb.build_function(fid);
        fb.func_mut().meta.address_significant = false;
        fb.func_mut().meta.linkage = Linkage::Internal;
        let bb0 = fb.create_block();
        let merge = fb.create_block();
        let def_bb = fb.create_block();

        let mut cases = Vec::new();
        let mut phi_edges = Vec::new();
        for ci in 0..6u32 {
            let cbb = fb.create_block();
            fb.switch_to_block(cbb);
            let val = fb.const_int(
                TypeId::I32,
                u128::from((seed as u32).wrapping_add(ci * 17) & 0x7FFF),
            );
            fb.jump(merge);
            cases.push((u128::from(ci), cbb));
            phi_edges.push((cbb, val));
        }
        fb.switch_to_block(def_bb);
        let def_val = fb.const_int(TypeId::I32, 999);
        fb.jump(merge);
        phi_edges.push((def_bb, def_val));

        fb.switch_to_block(bb0);
        let k = fb.param(0);
        fb.switch(k, def_bb, cases);

        fb.switch_to_block(merge);
        let (_, res) = fb.phi(TypeId::I32, &phi_edges);
        fb.ret(&[res]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(entry);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let r1 = fb.call(f1, &[x], TypeId::I32, None, None).unwrap();
        let r2 = fb.call(f2, &[x], TypeId::I32, None, None).unwrap();
        let sum = fb.add(r1, r2);
        fb.ret(&[sum]);
        fb.finish();
    }
    (mb.finish(), entry)
}

/// Targeted generator 5: Counted loop with offset-carrying min/max recurrence.
fn build_counted_min_max_loop(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f = mb.declare_function(
        "f_loop",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        cc,
    );
    {
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let init = fb.param(0);
        let bias = fb.param(1);
        let mask = fb.const_int(TypeId::I64, 0xFFF);
        let init_b = fb.binop(Opcode::And, InstFlags::NONE, init, mask);
        let bias_b = fb.binop(Opcode::And, InstFlags::NONE, bias, mask);
        let zero = fb.const_int(TypeId::I64, 0);
        let limit = fb.const_int(TypeId::I64, u128::from((seed % 24) + 4));
        let one = fb.const_int(TypeId::I64, 1);
        let c3 = fb.const_int(TypeId::I64, 3);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (iv_inst, iv_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let (acc_inst, acc_phi) = fb.phi(TypeId::I64, &[(entry, init_b)]);
        let acc_plus = fb.binop(Opcode::Add, InstFlags::NSW, acc_phi, one);
        let cand_base = fb.binop(Opcode::Xor, InstFlags::NONE, bias_b, iv_phi);
        let cand = fb.binop(Opcode::Add, InstFlags::NSW, cand_base, c3);
        let lt = fb.icmp(ICmpPred::Slt, acc_plus, cand);
        let next_acc = fb.select(lt, acc_plus, cand);
        let nsw_nuw = InstFlags(InstFlags::NSW.0 | InstFlags::NUW.0);
        let next_iv = fb.binop(Opcode::Add, nsw_nuw, iv_phi, one);
        let cont = fb.icmp(ICmpPred::Slt, next_iv, limit);
        fb.branch(cont, hdr, exit);
        fb.add_phi_incoming(iv_inst, hdr, next_iv);
        fb.add_phi_incoming(acc_inst, hdr, next_acc);

        fb.switch_to_block(exit);
        fb.ret(&[next_acc]);
        fb.finish();
    }
    (mb.finish(), f)
}

/// Targeted generator 6: Byte-predicate count & early-exit byte scan loop over a local byte buffer.
fn build_byte_scan_and_count(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f = mb.declare_function("f_bytes", vec![TypeId::I8], vec![TypeId::I64], cc);
    {
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let fill_hdr = fb.create_block();
        let count_hdr = fb.create_block();
        let scan_hdr = fb.create_block();
        let scan_body = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(entry);
        let needle = fb.param(0);
        let len = (seed % 96) as u32 + 16; // 16..111 bytes (crosses 16B and 64B boundaries)
        let buf = fb.create_slot(len, 1);
        let base = fb.addr_of_slot(buf);
        let n_val = fb.const_int(TypeId::I64, u128::from(len));
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let seed_b = fb.const_int(TypeId::I64, u128::from(seed & 0xFF));
        let nsw_nuw = InstFlags(InstFlags::NSW.0 | InstFlags::NUW.0);
        fb.jump(fill_hdr);

        // Fill buffer deterministically
        fb.switch_to_block(fill_hdr);
        let (fi_inst, fi) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let p_fill = fb.ptr_offset(base, fi);
        let ftmp = fb.binop(Opcode::Xor, InstFlags::NONE, fi, seed_b);
        let fbyte = fb.cast(Opcode::Trunc, ftmp, TypeId::I8);
        fb.store(p_fill, fbyte, 1);
        let fi_next = fb.binop(Opcode::Add, nsw_nuw, fi, one);
        let f_cont = fb.icmp(ICmpPred::Ult, fi_next, n_val);
        fb.branch(f_cont, fill_hdr, count_hdr);
        fb.add_phi_incoming(fi_inst, fill_hdr, fi_next);

        // Count matching bytes
        fb.switch_to_block(count_hdr);
        let (ci_inst, ci) = fb.phi(TypeId::I64, &[(fill_hdr, zero)]);
        let (acc_inst, acc) = fb.phi(TypeId::I64, &[(fill_hdr, zero)]);
        let p_cnt = fb.ptr_offset(base, ci);
        let b = fb.load(p_cnt, TypeId::I8, 1);
        let eq = fb.icmp(ICmpPred::Eq, b, needle);
        let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
        let acc_next = fb.add(acc, inc);
        let ci_next = fb.binop(Opcode::Add, nsw_nuw, ci, one);
        let c_cont = fb.icmp(ICmpPred::Ult, ci_next, n_val);
        fb.branch(c_cont, count_hdr, scan_hdr);
        fb.add_phi_incoming(ci_inst, count_hdr, ci_next);
        fb.add_phi_incoming(acc_inst, count_hdr, acc_next);

        // Early-exit scan for needle
        fb.switch_to_block(scan_hdr);
        let (si_inst, si) = fb.phi(TypeId::I64, &[(count_hdr, zero)]);
        let s_in = fb.icmp(ICmpPred::Ult, si, n_val);
        fb.branch(s_in, scan_body, done);

        fb.switch_to_block(scan_body);
        let p_scan = fb.ptr_offset(base, si);
        let sb = fb.load(p_scan, TypeId::I8, 1);
        let hit = fb.icmp(ICmpPred::Eq, sb, needle);
        let si_next = fb.binop(Opcode::Add, nsw_nuw, si, one);
        fb.branch(hit, done, scan_hdr);
        fb.add_phi_incoming(si_inst, scan_body, si_next);

        fb.switch_to_block(done);
        let (_, found_idx) = fb.phi(TypeId::I64, &[(scan_hdr, n_val), (scan_body, si)]);
        let sh = fb.const_int(TypeId::I64, 16);
        let out_hi = fb.binop(Opcode::Shl, InstFlags::NONE, acc_next, sh);
        let out = fb.binop(Opcode::Or, InstFlags::NONE, out_hi, found_idx);
        fb.ret(&[out]);
        fb.finish();
    }
    (mb.finish(), f)
}

/// Targeted generator 7: Min-plus DP row recurrence (`PrefixScanPass`) over two disjoint local rows.
fn build_prefix_scan_dp_row(target: TargetSpec, seed: u64) -> (Module, wz_ir::FuncId) {
    let mut mb = ModuleBuilder::new(target);
    let cc = target.default_c_call_conv();
    let f = mb.declare_function("f_dp_row", vec![TypeId::I32], vec![TypeId::I32], cc);
    {
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let fill_hdr = fb.create_block();
        let dp_pre = fb.create_block();
        let dp_hdr = fb.create_block();
        let dp_body = fb.create_block();
        let dp_done = fb.create_block();

        fb.switch_to_block(entry);
        let bias_raw = fb.param(0);
        let mask_ff = fb.const_int(TypeId::I32, 0xFF);
        let bias = fb.binop(Opcode::And, InstFlags::NONE, bias_raw, mask_ff);
        let len = (seed % 32) as u32 + 8; // 8..=39 i32 elements (crosses V128 and V256 widths)
        let dp_slot = fb.create_slot(len * 4, 4);
        let prev_slot = fb.create_slot(len * 4, 4);
        let dp_base = fb.addr_of_slot(dp_slot);
        let prev_base = fb.addr_of_slot(prev_slot);
        let n_val = fb.const_int(TypeId::I64, u128::from(len));
        let zero64 = fb.const_int(TypeId::I64, 0);
        let one64 = fb.const_int(TypeId::I64, 1);
        let two64 = fb.const_int(TypeId::I64, 2);
        let neg4 = fb.const_int(TypeId::I64, (-4i64) as u64 as u128);
        let mask_3ff = fb.const_int(TypeId::I32, 0x3FF);
        let seed_lo = fb.const_int(TypeId::I32, u128::from((seed as u32) & 0x3FF));
        let seed_hi = fb.const_int(TypeId::I32, u128::from(((seed >> 16) as u32) & 0x3FF));
        let c_up = fb.const_int(TypeId::I32, u128::from((seed % 3) + 1));
        let c_diag = fb.const_int(TypeId::I32, u128::from(((seed >> 2) % 3) + 1));
        let c_left = fb.const_int(TypeId::I32, u128::from(((seed >> 4) % 3) + 1));
        let nsw_nuw = InstFlags(InstFlags::NSW.0 | InstFlags::NUW.0);
        let cmp_pred = if seed.is_multiple_of(2) {
            ICmpPred::Slt
        } else {
            ICmpPred::Ult
        };
        fb.jump(fill_hdr);

        // Initialize `dp[0..len]` and `prev[0..len]` with bounded positive values (zero overflow).
        fb.switch_to_block(fill_hdr);
        let (fi_id, fi) = fb.phi(TypeId::I64, &[(entry, zero64)]);
        let fi_off = fb.binop(Opcode::Shl, InstFlags::NONE, fi, two64);
        let fi32 = fb.cast(Opcode::Trunc, fi, TypeId::I32);
        let d_raw = fb.binop(Opcode::Xor, InstFlags::NONE, fi32, seed_lo);
        let d_bnd = fb.binop(Opcode::And, InstFlags::NONE, d_raw, mask_3ff);
        let d_val = fb.binop(Opcode::Add, nsw_nuw, d_bnd, bias);
        let p_dp_fill = fb.ptr_offset(dp_base, fi_off);
        fb.store(p_dp_fill, d_val, 4);
        let p_raw = fb.binop(Opcode::Xor, InstFlags::NONE, fi32, seed_hi);
        let p_bnd = fb.binop(Opcode::And, InstFlags::NONE, p_raw, mask_3ff);
        let p_val = fb.binop(Opcode::Add, nsw_nuw, p_bnd, bias);
        let p_prev_fill = fb.ptr_offset(prev_base, fi_off);
        fb.store(p_prev_fill, p_val, 4);
        let fi_next = fb.binop(Opcode::Add, nsw_nuw, fi, one64);
        let f_cont = fb.icmp(ICmpPred::Ult, fi_next, n_val);
        fb.add_phi_incoming(fi_id, fill_hdr, fi_next);
        fb.branch(f_cont, fill_hdr, dp_pre);

        // Preheader for DP row recurrence.
        fb.switch_to_block(dp_pre);
        let carry0 = fb.load(dp_base, TypeId::I32, 4);
        fb.jump(dp_hdr);

        // DP row loop: `dp[j] = min(min(dp[j] + c_up, prev[j-1] + c_diag), carry + c_left)`.
        fb.switch_to_block(dp_hdr);
        let (j_id, j_phi) = fb.phi(TypeId::I64, &[(dp_pre, one64)]);
        let (c_id, c_phi) = fb.phi(TypeId::I32, &[(dp_pre, carry0)]);
        let dp_cont = fb.icmp(ICmpPred::Ult, j_phi, n_val);
        fb.branch(dp_cont, dp_body, dp_done);

        fb.switch_to_block(dp_body);
        let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, two64);
        let dp_ptr = fb.ptr_offset(dp_base, off_j);
        let dp_old = fb.load(dp_ptr, TypeId::I32, 4);
        let up = fb.binop(Opcode::Add, nsw_nuw, dp_old, c_up);

        let off_jm1 = fb.add(off_j, neg4);
        let prev_ptr = fb.ptr_offset(prev_base, off_jm1);
        let prev_v = fb.load(prev_ptr, TypeId::I32, 4);
        let diag = fb.binop(Opcode::Add, nsw_nuw, prev_v, c_diag);

        let cmp_a = fb.icmp(cmp_pred, up, diag);
        let a_val = fb.select(cmp_a, up, diag);
        let left = fb.binop(Opcode::Add, nsw_nuw, c_phi, c_left);
        let cmp_f = fb.icmp(cmp_pred, a_val, left);
        let dp_new = fb.select(cmp_f, a_val, left);
        fb.store(dp_ptr, dp_new, 4);

        let j_next = fb.binop(Opcode::Add, nsw_nuw, j_phi, one64);
        fb.add_phi_incoming(j_id, dp_body, j_next);
        fb.add_phi_incoming(c_id, dp_body, dp_new);
        fb.jump(dp_hdr);

        fb.switch_to_block(dp_done);
        let last_off = fb.const_int(TypeId::I64, u128::from((len - 1) * 4));
        let last_ptr = fb.ptr_offset(dp_base, last_off);
        let last_v = fb.load(last_ptr, TypeId::I32, 4);
        let mid_off = fb.const_int(TypeId::I64, u128::from((len / 2) * 4));
        let mid_ptr = fb.ptr_offset(dp_base, mid_off);
        let mid_v = fb.load(mid_ptr, TypeId::I32, 4);
        let mix = fb.binop(Opcode::Xor, InstFlags::NONE, c_phi, last_v);
        let out = fb.binop(Opcode::Add, InstFlags::NONE, mix, mid_v);
        fb.ret(&[out]);
        fb.finish();
    }
    (mb.finish(), f)
}

#[test]
fn differential_fuzz_gate_10000_programs_zero_mismatches() {
    let levels = [
        OptLevel::Less,
        OptLevel::Default,
        OptLevel::Aggressive,
        OptLevel::Size,
        OptLevel::MinSize,
    ];
    let interp_cfg = InterpConfig {
        step_fuel: 60_000,
        ..InterpConfig::default()
    };

    // 1,600 random seeds × 5 OptLevels = 8,000 random differential runs
    // + 400 targeted seeds × 5 OptLevels = 2,000 targeted differential runs
    // Total = 10,000 full-pipeline differential checks with `verify_each = true`.
    let total_random_seeds: u64 = 1_600;
    let total_targeted_seeds: u64 = 400;
    let completed = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let completed_ref = &completed;
            handles.push(s.spawn(move || {
                let x86 = x86_avx2_target();
                let arm = arm64_target();
                let gen_x86 = RandomIrGenerator::new(FuzzGenConfig {
                    target: x86,
                    ops_per_block: 10,
                    ..FuzzGenConfig::default()
                });
                let gen_arm = RandomIrGenerator::new(FuzzGenConfig {
                    target: arm,
                    ops_per_block: 10,
                    ..FuzzGenConfig::default()
                });

                // 1. Random IR programs across x86-64 AVX2 and AArch64 NEON
                let mut seed_idx = worker_id as u64;
                while seed_idx < total_random_seeds {
                    let target = if seed_idx.is_multiple_of(2) { x86 } else { arm };
                    let ir_gen = if seed_idx.is_multiple_of(2) {
                        &gen_x86
                    } else {
                        &gen_arm
                    };
                    let raw_seed = seed_idx
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(0x517C_C1B7_2722_0A95);
                    let (module, entry) = ir_gen.generate(raw_seed);
                    if verify_module(&module).is_ok() {
                        let args = synth_args(&module, entry, raw_seed);
                        for &level in &levels {
                            let mut pipe = OptPipeline::for_level(level, target);
                            pipe.config_mut().verify_each = true;
                            if let Err(err) =
                                diff_check_pipeline(&module, &pipe, entry, &args, interp_cfg)
                            {
                                panic!(
                                    "random fuzz mismatch: seed_idx={seed_idx} raw_seed={raw_seed:#x} target={target} level={level:?}: {err}"
                                );
                            }
                            completed_ref.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    seed_idx += workers as u64;
                }

                // 2. Targeted Spec 06 §6 stress programs across all 7 families
                let mut t_idx = worker_id as u64;
                while t_idx < total_targeted_seeds {
                    let target = if t_idx.is_multiple_of(2) { x86 } else { arm };
                    let raw_seed = t_idx
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        .wrapping_add(0x94D0_49BB_1331_11EB);
                    let (module, entry) = match t_idx % 7 {
                        0 => build_arith_reassoc_and_disjoint_or(target, raw_seed),
                        1 => build_ieee754_edge_case(target, raw_seed),
                        2 => build_alias_copy_and_slot_coloring(target, raw_seed),
                        3 => build_switch_and_icf(target, raw_seed),
                        4 => build_counted_min_max_loop(target, raw_seed),
                        5 => build_byte_scan_and_count(target, raw_seed),
                        _ => build_prefix_scan_dp_row(target, raw_seed),
                    };
                    verify_module(&module).expect("targeted program must verify");
                    let args = synth_args(&module, entry, raw_seed);
                    for &level in &levels {
                        let mut pipe = OptPipeline::for_level(level, target);
                        pipe.config_mut().verify_each = true;
                        if let Err(err) =
                            diff_check_pipeline(&module, &pipe, entry, &args, interp_cfg)
                        {
                            panic!(
                                "targeted fuzz mismatch: family={} t_idx={t_idx} target={target} level={level:?}: {err}",
                                t_idx % 7
                            );
                        }
                        completed_ref.fetch_add(1, Ordering::Relaxed);
                    }
                    t_idx += workers as u64;
                }
            }));
        }
        for h in handles {
            h.join().expect("fuzz worker panicked");
        }
    });

    let total = completed.load(Ordering::Relaxed);
    assert!(
        total >= 10_000,
        "expected >= 10,000 verified differential fuzz runs, got {total}"
    );
    eprintln!("wz-opt 10k differential fuzz gate PASSED: {total} verified runs, 0 mismatches");
}
