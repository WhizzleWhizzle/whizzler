use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Opcode, TargetSpec, TypeId};

use super::*;
use crate::pipeline::{OptPipeline, OptPipelineConfig};
use wz_target::OptLevel;

/// A list that moves to the heap in one round is read as such in the next one. Its tag shares a
/// word with other fields, so the split sees both a narrow and a full access to it.
#[test]
fn sroa_keeps_a_partly_read_word_from_one_loop_round_to_the_next() {
    for with_lifetime in [false, true] {
        let start = if with_lifetime { "  lifetime_start %s0\n" } else { "" };
        let text = format!(
            r#"target = "aarch64-apple-darwin"
func @rounds(%next: i64, %n: i64) -> i64 {{
  slot %s0: size 16, align 8
bb0:
{start}  %state: ptr = slot_addr %s0
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %eight: i64 = const.i64 8
  store %state, %zero, align 8
  jmp bb1
bb1:
  %i: i64 = phi [bb0: %zero], [bb3: %i2]
  %seen: i64 = load %state, align 8
  %first: i1 = icmp.eq %seen, %zero
  %tag: ptr = ptr_offset %state, %eight
  br %first, bb3, bb2
bb2:
  %low: i8 = load %tag, align 8
  %whole: i64 = load %tag, align 8
  %wide: i64 = zext %low
  %sum: i64 = add.wrap %wide, %whole
  ret %sum
bb3:
  store %state, %one, align 8
  store %tag, %next, align 8
  %i2: i64 = add.wrap %i, %one
  jmp bb1
}}
"#
        );
        let mut m = wz_ir::parse_module(&text).unwrap_or_else(|err| panic!("{err:?}"));
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            TargetSpec::parse("aarch64-apple-darwin").unwrap(),
        ));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        let printed = wz_ir::print::print_function(&m, &m.functions[0]);

        assert!(!printed.contains("load"), "{printed}");
        let entry_block = printed.split("bb1:").nth(1).unwrap();
        assert!(!entry_block.contains("const_zero"), "{printed}");
        assert!(!entry_block.contains("const.i64 0"), "{printed}");
    }
}

#[test]
fn sroa_promotes_enumerate_into_iter_2_element_array_to_ssa() {
    // Models Rust's `for (i, v) in [a, b].into_iter().enumerate()` layout on a 32-byte slot:
    //   [0..8]  alive.start (i64, starts 0, increments +1)
    //   [8..16] alive.end   (i64, constant 2)
    //   [16..18] data       ([i8; 2] dynamic runtime values a, b)
    //   [24..32] count      (i64, starts 0, increments +1)
    // Promoting the bounded dynamic byte load to `Select(idx == 0, v0, v1)` must allow
    // SROA + mem2reg to eliminate ALL stack loads/stores on the 32-byte slot in one pass.
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "iter_enum_2",
        vec![TypeId::I8, TypeId::I8],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let a = fb.param(0);
        let b = fb.param(1);
        let iter_slot = fb.create_slot(32, 8);
        let acc_slot = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        let bb_hdr = fb.create_block();
        let bb_body = fb.create_block();
        let bb_exit = fb.create_block();

        fb.switch_to_block(bb0);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c17 = fb.const_int(TypeId::I64, 17);
        let c24 = fb.const_int(TypeId::I64, 24);
        fb.lifetime_start(iter_slot);
        let sp = fb.addr_of_slot(iter_slot);
        fb.store(sp, c0, 8);
        let p_end = fb.ptr_offset(sp, c8);
        fb.store(p_end, c2, 8);
        let p_d0 = fb.ptr_offset(sp, c16);
        fb.store(p_d0, a, 1);
        let p_d1 = fb.ptr_offset(sp, c17);
        fb.store(p_d1, b, 1);
        let p_cnt = fb.ptr_offset(sp, c24);
        fb.store(p_cnt, c0, 8);
        let ap = fb.addr_of_slot(acc_slot);
        fb.store(ap, c0, 8);
        fb.jump(bb_hdr);

        fb.switch_to_block(bb_hdr);
        let sp_h = fb.addr_of_slot(iter_slot);
        let start = fb.load(sp_h, TypeId::I64, 8);
        let p_end_h = fb.ptr_offset(sp_h, c8);
        let end = fb.load(p_end_h, TypeId::I64, 8);
        let has_more = fb.icmp(ICmpPred::Ult, start, end);
        fb.branch(has_more, bb_body, bb_exit);

        fb.switch_to_block(bb_body);
        let next_start = fb.add(start, c1);
        fb.store(sp_h, next_start, 8);
        let data_base = fb.ptr_offset(sp_h, c16);
        let elem_ptr = fb.ptr_offset(data_base, start);
        let elem = fb.load(elem_ptr, TypeId::I8, 1);
        let p_cnt_b = fb.ptr_offset(sp_h, c24);
        let cnt = fb.load(p_cnt_b, TypeId::I64, 8);
        let next_cnt = fb.add(cnt, c1);
        fb.store(p_cnt_b, next_cnt, 8);
        let elem64 = fb.cast(Opcode::ZExt, elem, TypeId::I64);
        let weighted = fb.add(elem64, cnt);
        let cur_acc = fb.load(ap, TypeId::I64, 8);
        let new_acc = fb.add(cur_acc, weighted);
        fb.store(ap, new_acc, 8);
        fb.jump(bb_hdr);

        fb.switch_to_block(bb_exit);
        fb.lifetime_end(iter_slot);
        let res = fb.load(ap, TypeId::I64, 8);
        fb.ret(&[res]);
        fb.finish();
    }
    let mut m = mb.finish();
    let before = wz_ir::interp::Interpreter::new(&m, wz_ir::interp::InterpConfig::default())
        .run(
            fid,
            &[
                wz_ir::interp::InterpValue::int(10, 8),
                wz_ir::interp::InterpValue::int(20, 8),
            ],
        )
        .unwrap();
    let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
        OptLevel::Aggressive,
        target,
    ));
    pipe.add_function_pass(SroaMem2RegPass);
    pipe.run_module(&mut m, None).unwrap();
    wz_ir::verify_module(&m).unwrap();
    let after = wz_ir::interp::Interpreter::new(&m, wz_ir::interp::InterpConfig::default())
        .run(
            fid,
            &[
                wz_ir::interp::InterpValue::int(10, 8),
                wz_ir::interp::InterpValue::int(20, 8),
            ],
        )
        .unwrap();
    assert_eq!(before.status, after.status);
    assert_eq!(
        after.status,
        wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::i64(31)])
    );
    let f = m.defined_func(fid).unwrap();
    let live_mem: usize = (0..f.blocks.len())
        .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
        .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store))
        .count();
    assert_eq!(
        live_mem, 0,
        "Enumerate<IntoIter<[i8; 2]>> must promote completely to SSA with zero Load/Store"
    );
}

#[test]
fn sroa_skips_small_dyn_array_promotion_when_element_uninit() {
    // Soundness test: if element [1] is uninitialized on a path reaching the dynamic load,
    // `promote_small_dyn_array_loads` must NOT speculate a load of element [1].
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "uninit_elem_neg",
        vec![TypeId::I8, TypeId::I1],
        vec![TypeId::I8],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let a = fb.param(0);
        let cond = fb.param(1);
        let slot = fb.create_slot(2, 1);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let sp = fb.addr_of_slot(slot);
        // Only initialize byte 0; byte 1 is uninitialized!
        fb.store(sp, a, 1);
        let idx = fb.cast(Opcode::ZExt, cond, TypeId::I64);
        let p = fb.ptr_offset(sp, idx);
        let v = fb.load(p, TypeId::I8, 1);
        fb.ret(&[v]);
        fb.finish();
    }
    let mut m = mb.finish();
    let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
        OptLevel::Aggressive,
        target,
    ));
    pipe.add_function_pass(SroaMem2RegPass);
    pipe.run_module(&mut m, None).unwrap();
    wz_ir::verify_module(&m).unwrap();
    // Executing with cond = false (index 0) must still succeed without trapping on byte 1.
    let out = wz_ir::interp::Interpreter::new(&m, wz_ir::interp::InterpConfig::default())
        .run(
            fid,
            &[
                wz_ir::interp::InterpValue::int(42, 8),
                wz_ir::interp::InterpValue::bool_val(false),
            ],
        )
        .unwrap();
    assert_eq!(
        out.status,
        wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::int(42, 8)])
    );
    let f = m.defined_func(fid).unwrap();
    let loads: usize = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
        .count();
    assert_eq!(loads, 1, "must not speculate load of uninitialized element [1]");
}

#[test]
fn sroa_dyn_array_load_does_not_miscompile_non_exit_ne_guard() {
    // Soundness test for `i != bc` non-exit guard:
    //   for i in 0..4 { if i != 2 { sum += arr[i]; } }
    // `i` is `Phi(0, i + 1)` and `arr[i]` is dominated by `i != 2`, which does NOT exit
    // the loop. `promote_small_dyn_array_loads` must NOT infer `i < 2` (which would
    // silently miscompile `arr[3]` as `arr[1]`).
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Case 1: Phi induction counter with inner `if i != 2 { sum += arr[i]; }`.
    let phi_fid = mb.declare_function(
        "non_exit_ne_phi",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(phi_fid);
        let a0 = fb.param(0);
        let a1 = fb.param(1);
        let a2 = fb.param(2);
        let a3 = fb.param(3);
        let slot = fb.create_slot(32, 8);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let load_bb = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let sp = fb.addr_of_slot(slot);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c3 = fb.const_int(TypeId::I64, 3);
        let c4 = fb.const_int(TypeId::I64, 4);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c24 = fb.const_int(TypeId::I64, 24);
        fb.store(sp, a0, 8);
        let p1 = fb.ptr_offset(sp, c8);
        fb.store(p1, a1, 8);
        let p2 = fb.ptr_offset(sp, c16);
        fb.store(p2, a2, 8);
        let p3 = fb.ptr_offset(sp, c24);
        fb.store(p3, a3, 8);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_id, i_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let (s_id, s_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let in_range = fb.icmp(ICmpPred::Ult, i_val, c4);
        fb.branch(in_range, body, exit);

        fb.switch_to_block(body);
        let ne2 = fb.icmp(ICmpPred::Ne, i_val, c2);
        fb.branch(ne2, load_bb, latch);

        fb.switch_to_block(load_bb);
        let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, i_val, c3);
        let elem_p = fb.ptr_offset(sp, byte_off);
        let elem = fb.load(elem_p, TypeId::I64, 8);
        let s_added = fb.binop(Opcode::Add, InstFlags::NONE, s_val, elem);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let (_, s_next) = fb.phi(TypeId::I64, &[(body, s_val), (load_bb, s_added)]);
        let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(i_id, latch, i_next);
        fb.add_phi_incoming(s_id, latch, s_next);

        fb.switch_to_block(exit);
        fb.ret(&[s_val]);
        fb.finish();
    }

    // Case 2: `if cond { continue; } if i == 2 { break; } sum += arr[i];`
    // Even though `i == 2` exits the loop, the `continue` path bypasses it and steps `i`
    // to `3`, so `i < 2` is NOT guaranteed at `arr[i]`.
    let cont_fid = mb.declare_function(
        "continue_bypass_ne_phi",
        vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cont_fid);
        let a0 = fb.param(0);
        let a1 = fb.param(1);
        let a2 = fb.param(2);
        let a3 = fb.param(3);
        let slot = fb.create_slot(32, 8);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let check_skip = fb.create_block();
        let check_break = fb.create_block();
        let load_bb = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let sp = fb.addr_of_slot(slot);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c3 = fb.const_int(TypeId::I64, 3);
        let c4 = fb.const_int(TypeId::I64, 4);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c24 = fb.const_int(TypeId::I64, 24);
        fb.store(sp, a0, 8);
        let p1 = fb.ptr_offset(sp, c8);
        fb.store(p1, a1, 8);
        let p2 = fb.ptr_offset(sp, c16);
        fb.store(p2, a2, 8);
        let p3 = fb.ptr_offset(sp, c24);
        fb.store(p3, a3, 8);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_id, i_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let (s_id, s_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let in_range = fb.icmp(ICmpPred::Ult, i_val, c4);
        fb.branch(in_range, check_skip, exit);

        fb.switch_to_block(check_skip);
        // Skip directly to latch when `i == 2`, bypassing `check_break`.
        let is_two = fb.icmp(ICmpPred::Eq, i_val, c2);
        fb.branch(is_two, latch, check_break);

        fb.switch_to_block(check_break);
        let ne2 = fb.icmp(ICmpPred::Ne, i_val, c2);
        fb.branch(ne2, load_bb, exit);

        fb.switch_to_block(load_bb);
        let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, i_val, c3);
        let elem_p = fb.ptr_offset(sp, byte_off);
        let elem = fb.load(elem_p, TypeId::I64, 8);
        let s_added = fb.binop(Opcode::Add, InstFlags::NONE, s_val, elem);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let (_, s_next) = fb.phi(TypeId::I64, &[(check_skip, s_val), (load_bb, s_added)]);
        let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(i_id, latch, i_next);
        fb.add_phi_incoming(s_id, latch, s_next);

        fb.switch_to_block(exit);
        fb.ret(&[s_val]);
        fb.finish();
    }

    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = [
        wz_ir::interp::InterpValue::i64(10),
        wz_ir::interp::InterpValue::i64(20),
        wz_ir::interp::InterpValue::i64(300),
        wz_ir::interp::InterpValue::i64(4000),
    ];
    // Expected: arr[0] + arr[1] + arr[3] = 10 + 20 + 4000 = 4030 (NOT 10 + 20 + 20 = 50!).
    for fid in [phi_fid, cont_fid] {
        let mut m_opt = m.clone();
        let before =
            wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                .run(fid, &args)
                .unwrap();
        assert_eq!(
            before.status,
            wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::i64(4030)])
        );
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m_opt, None).unwrap();
        wz_ir::verify_module(&m_opt).unwrap();
        let after =
            wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                .run(fid, &args)
                .unwrap();
        assert_eq!(
            before.status, after.status,
            "SROA must not miscompile non-exit `i != 2` or `continue`-bypassed guard"
        );
    }
}

#[test]
fn sroa_dyn_array_load_rejects_memset_overwriting_counter_or_bound() {
    // Soundness test: `Memset` overwriting the `end` bound field (Case 1) or the `start`
    // counter field (Case 2) must invalidate `resolve_const_bound` / monotonic counter
    // proofs in `promote_small_dyn_array_loads`.
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Case 1: Slot layout `{ start: u64 @0, end: u64 @8, data: [i8; 4] @16 }`.
    // Store `end = 2`, then `memset(&end, 3, 1)` -> on little-endian, `end` becomes `3`!
    // Loop `while start != end` reads `data[0..3]`. If `Memset` were ignored, SROA would
    // think `end == 2` and miscompile `data[2]` as `data[1]`.
    let bound_fid = mb.declare_function(
        "memset_overwrites_bound",
        vec![TypeId::I8, TypeId::I8, TypeId::I8, TypeId::I8],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(bound_fid);
        let a0 = fb.param(0);
        let a1 = fb.param(1);
        let a2 = fb.param(2);
        let a3 = fb.param(3);
        let slot = fb.create_slot(24, 8);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let sp = fb.addr_of_slot(slot);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c17 = fb.const_int(TypeId::I64, 17);
        let c18 = fb.const_int(TypeId::I64, 18);
        let c19 = fb.const_int(TypeId::I64, 19);
        let fill3 = fb.const_int(TypeId::I8, 3);
        fb.store(sp, c0, 8);
        let end_p = fb.ptr_offset(sp, c8);
        fb.store(end_p, c2, 8);
        // Overwrite low byte of `end` with 3 via `Memset` -> `end` becomes 3!
        fb.memset(end_p, fill3, c1, 1, false);
        let d0 = fb.ptr_offset(sp, c16);
        fb.store(d0, a0, 1);
        let d1 = fb.ptr_offset(sp, c17);
        fb.store(d1, a1, 1);
        let d2 = fb.ptr_offset(sp, c18);
        fb.store(d2, a2, 1);
        let d3 = fb.ptr_offset(sp, c19);
        fb.store(d3, a3, 1);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (acc_id, acc_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let cur_s = fb.load(sp, TypeId::I64, 8);
        let cur_e = fb.load(end_p, TypeId::I64, 8);
        let done = fb.icmp(ICmpPred::Eq, cur_s, cur_e);
        fb.branch(done, exit, body);

        fb.switch_to_block(body);
        let next_s = fb.binop(Opcode::Add, InstFlags::NONE, cur_s, c1);
        fb.store(sp, next_s, 8);
        let elem_p = fb.ptr_offset(d0, cur_s);
        let b = fb.load(elem_p, TypeId::I8, 1);
        let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc_val, b64);
        fb.jump(hdr);
        fb.add_phi_incoming(acc_id, body, acc_next);

        fb.switch_to_block(exit);
        fb.ret(&[acc_val]);
        fb.finish();
    }

    // Case 2: `Memset` overwrites `start` with `3` before checking `start != 2` (with
    // secondary exit `start < 4`), so the loop reads `data[3]`. If `Memset` were ignored,
    // `is_loop_exit_monotonic_zero_step_one` would think `start < 2` and miscompile `data[3]`.
    let ctr_fid = mb.declare_function(
        "memset_overwrites_counter",
        vec![TypeId::I8, TypeId::I8, TypeId::I8, TypeId::I8],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(ctr_fid);
        let a0 = fb.param(0);
        let a1 = fb.param(1);
        let a2 = fb.param(2);
        let a3 = fb.param(3);
        let slot = fb.create_slot(24, 8);
        let entry = fb.create_block();
        let hdr = fb.create_block();
        let guard = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let sp = fb.addr_of_slot(slot);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c4 = fb.const_int(TypeId::I64, 4);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c17 = fb.const_int(TypeId::I64, 17);
        let c18 = fb.const_int(TypeId::I64, 18);
        let c19 = fb.const_int(TypeId::I64, 19);
        let fill3 = fb.const_int(TypeId::I8, 3);
        fb.store(sp, c0, 8);
        // Overwrite low byte of `start` with 3 via `Memset` -> `start` starts at 3!
        fb.memset(sp, fill3, c1, 1, false);
        let d0 = fb.ptr_offset(sp, c16);
        fb.store(d0, a0, 1);
        let d1 = fb.ptr_offset(sp, c17);
        fb.store(d1, a1, 1);
        let d2 = fb.ptr_offset(sp, c18);
        fb.store(d2, a2, 1);
        let d3 = fb.ptr_offset(sp, c19);
        fb.store(d3, a3, 1);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (acc_id, acc_val) = fb.phi(TypeId::I64, &[(entry, c0)]);
        let cur_s = fb.load(sp, TypeId::I64, 8);
        let in_bounds = fb.icmp(ICmpPred::Ult, cur_s, c4);
        fb.branch(in_bounds, guard, exit);

        fb.switch_to_block(guard);
        let is_two = fb.icmp(ICmpPred::Eq, cur_s, c2);
        fb.branch(is_two, exit, body);

        fb.switch_to_block(body);
        let next_s = fb.binop(Opcode::Add, InstFlags::NONE, cur_s, c1);
        fb.store(sp, next_s, 8);
        let elem_p = fb.ptr_offset(d0, cur_s);
        let b = fb.load(elem_p, TypeId::I8, 1);
        let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc_val, b64);
        fb.jump(hdr);
        fb.add_phi_incoming(acc_id, body, acc_next);

        fb.switch_to_block(exit);
        fb.ret(&[acc_val]);
        fb.finish();
    }

    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = [
        wz_ir::interp::InterpValue::int(5, 8),
        wz_ir::interp::InterpValue::int(11, 8),
        wz_ir::interp::InterpValue::int(29, 8),
        wz_ir::interp::InterpValue::int(73, 8),
    ];
    // Case 1 expected: 5 + 11 + 29 = 45. Case 2 expected: 73.
    for (fid, expected) in [(bound_fid, 45i64), (ctr_fid, 73i64)] {
        let mut m_opt = m.clone();
        let before =
            wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                .run(fid, &args)
                .unwrap();
        assert_eq!(
            before.status,
            wz_ir::interp::InterpStatus::Returned(vec![wz_ir::interp::InterpValue::i64(
                expected
            )])
        );
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m_opt, None).unwrap();
        wz_ir::verify_module(&m_opt).unwrap();
        let after =
            wz_ir::interp::Interpreter::new(&m_opt, wz_ir::interp::InterpConfig::default())
                .run(fid, &args)
                .unwrap();
        assert_eq!(
            before.status, after.status,
            "Memset overwriting counter/bound field must not cause miscompilation"
        );
    }
}

#[test]
fn fold_const_init_slot_loads_handles_64_byte_slot() {
    let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "const_init_64b_slot",
        vec![],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let slot = fb.create_slot(64, 16);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let sp = fb.addr_of_slot(slot);
        let zb = fb.const_zero(TypeId::I8);
        let c64 = fb.const_int(TypeId::I64, 64);
        let off32 = fb.const_int(TypeId::I64, 32);
        let val = fb.const_int(TypeId::I8, 0x5a);
        fb.memset(sp, zb, c64, 16, false);
        let p32 = fb.ptr_offset(sp, off32);
        fb.store(p32, val, 1);
        let l0 = fb.load(sp, TypeId::I64, 8);
        let l32 = fb.load(p32, TypeId::I8, 1);
        let l32_64 = fb.cast(Opcode::ZExt, l32, TypeId::I64);
        let sum = fb.add(l0, l32_64);
        fb.ret(&[sum]);
        fb.finish();
    }
    let mut m = mb.finish();
    let mut pipe = crate::pipeline::OptPipeline::empty(OptPipelineConfig::for_level(
        OptLevel::Aggressive,
        target,
    ));
    pipe.add_function_pass(SroaMem2RegPass);
    pipe.run_module(&mut m, None).unwrap();
    wz_ir::verify_module(&m).unwrap();
    let f = m.defined_func(fid).unwrap();
    let loads = f
        .block_insts(BlockId::new(0))
        .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
        .count();
    assert_eq!(loads, 0, "64B const-init slot loads must fold to constants");
    let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
        .run(fid, &[])
        .unwrap();
    assert_eq!(
        res.status,
        wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(0x5a)])
    );
}
