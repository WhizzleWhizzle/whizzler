use super::*;
use crate::enc::encode;
use crate::regs::{pv, px};
use wz_regalloc::{EditPhase, PlacedEdit, SpillSlot, SpillSlotDesc, SpillSlotTable};

#[test]
fn o0_enables_opt_cache_and_dedup_traps_only_past_min_bytes_and_skips_nop_trampolines() {
    // 1. `-O0` with `patchable_min_prefix == 0` folds zero-store, caches multi-inst imm,
    //    and deduplicates consecutive traps while keeping monotonic debug offsets.
    let mut vc = VCode::default();
    let x0 = vc.new_vreg(RegClass::Gpr64);
    let x1 = vc.new_vreg(RegClass::Gpr64);
    let x2 = vc.new_vreg(RegClass::Gpr64);
    vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Const { bits: 0 },
        ops_start: 0,
        ops_len: 1,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: Some(1),
    });
    vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
    vc.ops.push(Operand::Use(x2, Constraint::Fixed(px(2))));
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Mem {
            load: false,
            op: MemOp::Int(LdStOp::StrX),
            base: MBase::Reg,
            off: 0,
            volatile: false,
            zero: false,
        },
        ops_start: 1,
        ops_len: 2,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: Some(2),
    });
    vc.ops.push(Operand::Def(x0, Constraint::Fixed(px(0))));
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Const { bits: 0x1234_5678 },
        ops_start: 3,
        ops_len: 1,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: Some(3),
    });
    vc.ops.push(Operand::Def(x1, Constraint::Fixed(px(1))));
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Const { bits: 0x1234_5678 },
        ops_start: 4,
        ops_len: 1,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: Some(4),
    });
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Trap { imm: 1 },
        ops_start: 5,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: Some(5),
    });
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Trap { imm: 1 },
        ops_start: 5,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: Some(6),
    });
    vc.blocks.push(crate::vcode::VBlock {
        start: 0,
        end: 6,
        ..crate::vcode::VBlock::default()
    });
    let alloc = AllocOutput {
        inst_op_start: vec![0, 1, 3, 4, 5, 5, 5],
        allocs: vec![px(0), px(0), px(2), px(0), px(1)],
        ..AllocOutput::default()
    };
    let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let ctx = crate::ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: true,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&mi_m, &ctx);
    let lowered = Lowered {
        vcode: vc,
        frame_objs: Vec::new(),
        out_args: 0,
        landing_pads: Vec::new(),
        itanium_personality: None,
        itanium_landing_pads: Vec::new(),
        has_calls: false,
        has_inline_asm: false,
        force_fp: false,
        is_naked: false,
    };
    let layout = FrameLayout {
        os: Os::MacOs,
        frameless: true,
        ..FrameLayout::default()
    };
    let em = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 0, OptLevel::None)
        .expect("o0 emit");
    let ws: Vec<u32> = em
        .asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let str_xzr = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::ZR, Gpr::new(2), AddrMode::Scaled(0)));
    let mov_x1_x0 = encode(&A64Inst::mov(Size::X, Gpr::new(1), Gpr::new(0)));
    let brk1 = encode(&A64Inst::Brk { imm: 1 });
    assert!(ws.contains(&str_xzr), "-O0 should fold zero store to xzr: {ws:#x?}");
    assert!(ws.contains(&mov_x1_x0), "-O0 should reuse cached multi-inst imm: {ws:#x?}");
    assert_eq!(ws.iter().filter(|&&w| w == brk1).count(), 1, "-O0 should dedup traps: {ws:#x?}");
    assert!(em.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1));

    // With `patchable_min_prefix == 12`, instructions inside `[0, 12)` stay untouched.
    let em_p = emit_function_with_opt(&mi, &lowered, &alloc, &layout, true, 12, OptLevel::None)
        .expect("patchable o0 emit");
    let ws_p: Vec<u32> = em_p
        .asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let str_x0 = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::new(2), AddrMode::Scaled(0)));
    assert!(ws_p.contains(&str_x0), "patchable prefix must keep str x0 untouched: {ws_p:#x?}");

    // 2. `empty_jump_target` skips `Nop` + no-op self-move trampoline blocks.
    let mut vc2 = VCode::default();
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Jump { target: 1 },
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Nop,
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Jump { target: 2 },
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Ret,
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
    move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.blocks.push(crate::vcode::VBlock { start: 0, end: 1, ..crate::vcode::VBlock::default() });
    vc2.blocks.push(crate::vcode::VBlock { start: 1, end: 3, ..crate::vcode::VBlock::default() });
    vc2.blocks.push(crate::vcode::VBlock { start: 3, end: 4, ..crate::vcode::VBlock::default() });
    let mut alloc2 = AllocOutput {
        inst_op_start: vec![0, 0, 0, 0, 0],
        ..AllocOutput::default()
    };
    alloc2.edits.push(PlacedEdit {
        point: InstPoint::use_pt(Inst(2)),
        order: PlacedEdit::order_key(EditPhase::EdgeOut, 0),
        edit: Edit::Move {
            from: px(0),
            to: px(0),
            class: RegClass::Gpr64,
        },
    });
    let lowered2 = Lowered {
        vcode: vc2,
        frame_objs: Vec::new(),
        out_args: 0,
        landing_pads: Vec::new(),
        itanium_personality: None,
        itanium_landing_pads: Vec::new(),
        has_calls: false,
        has_inline_asm: false,
        force_fp: false,
        is_naked: false,
    };
    let em2 = emit_function_with_opt(&mi, &lowered2, &alloc2, &layout, false, 0, OptLevel::Default)
        .expect("trampoline emit");
    assert_eq!(em2.asm.code.len(), 4, "nop + self-move jump trampoline must vanish");
}

#[test]
fn darwin_chkstk_does_not_reuse_x9() {
    let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let m = wz_ir::Module::new(target);
    let ctx = crate::ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = crate::isel::ModuleInfo::new(&m, &ctx);
    let vc = VCode::default();
    let alloc = AllocOutput::default();
    let emit_prologue_words = |locals_size: u64| -> Vec<u32> {
        let layout = FrameLayout {
            os: Os::MacOs,
            locals_size,
            ..FrameLayout::default()
        };
        let mut e = Emitter {
            a: Assembler::new(),
            vc: &vc,
            alloc: &alloc,
            layout: &layout,
            format: ObjectFormat::MachO,
            labels: Vec::new(),
            resolved_target: Vec::new(),
            next_emitted: Vec::new(),
            invoke_sites: Vec::new(),
            non_invoke_call_labels: Vec::new(),
            epilog_labels: Vec::new(),
            slow_epilog_spans: Vec::new(),
            region_exits: Vec::new(),
            post_index: Vec::new(),
            pair_inst: Vec::new(),
            copy_dyn_32_sym: None,
            nounwind_syms: None,
            noreturn_syms: None,
            has_inline_asm: false, seh_invoke_labels: Vec::new(), seh_invoke_map: Default::default(),
            is_naked: false,
            dedup_traps: true,
            opt_cache_enabled: true,
            min_opt_offset: 0,
            last_trap_imm: None,
            last_was_call: false,
            last_code_block: 0,
            has_jump_table: false,
            x17_base: None,
            gpr_imm_cache: [None; 31],
            edit_cursor: 0,
            sp_reload_cache: [None; 8],
        };
        let _ = e.prologue(SymRef(42));
        let out = e.a.finish().expect("chkstk finish");
        out.code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    };

    // Page-aligned 0x2_0000: uses shifted immediate `sub sp, sp, #0x20, lsl #12` (never x9).
    let ws_aligned = emit_prologue_words(0x2_0000);
    let expected_aligned_sub = crate::enc::encode(&A64Inst::AddSubImm {
        op: AddSubOp::Sub,
        size: Size::X,
        rd: Gpr::SP,
        rn: Gpr::SP,
        imm12: 0x20,
        lsl12: true,
    });
    assert_eq!(ws_aligned.len(), 5, "expected 5 prologue instructions: {ws_aligned:#x?}");
    assert_eq!(ws_aligned[4], expected_aligned_sub, "expected sub sp, sp, #0x20, lsl #12");

    // Non-page-aligned 0x3870: rematerializes total in x17 and emits `sub sp, sp, x17`.
    let ws_unaligned = emit_prologue_words(0x3870);
    let expected_unaligned_sub = crate::enc::encode(&A64Inst::AddSubExtended {
        op: AddSubOp::Sub,
        size: Size::X,
        rd: Gpr::SP,
        rn: Gpr::SP,
        rm: X17,
        extend: Extend::Uxtx,
        amount: 0,
    });
    assert_eq!(ws_unaligned.len(), 6, "expected 6 prologue instructions: {ws_unaligned:#x?}");
    assert_eq!(ws_unaligned[5], expected_unaligned_sub, "expected sub sp, sp, x17");
    let _ = mi;
}

#[test]
fn sp_reload_cache_elides_reuses_and_invalidates_cleanly() {
    let mut vc = VCode::default();
    let x0 = vc.new_vreg(RegClass::Gpr64);
    // 0: Call sym 0 (invalidates cache)
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Call {
            tgt: CallTgt::Sym(SymRef(0)),
        },
        ops_start: 0,
        ops_len: 0,
        is_call: true,
        move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    // 1: Frame/SP store `str x0, [sp, #0]` (invalidates cache)
    vc.ops.push(Operand::Use(x0, Constraint::Fixed(px(0))));
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Mem {
            load: false,
            op: MemOp::Int(LdStOp::StrX),
            base: MBase::OutArg,
            off: 0,
            volatile: false,
            zero: false,
        },
        ops_start: 0,
        ops_len: 1,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    // 2: Def `mov x10, x11` (invalidates only x10, not x9)
    vc.insts.push(crate::vcode::VInst {
        kind: MKind::Real(A64Inst::mov(Size::X, Gpr::new(0), Gpr::new(1))),
        ops_start: 1,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc.blocks.push(crate::vcode::VBlock {
        start: 0,
        end: 3,
        ..crate::vcode::VBlock::default()
    });
    let pt0 = InstPoint::use_pt(Inst(0));
    let pt1 = InstPoint::use_pt(Inst(1));
    let pt2 = InstPoint::use_pt(Inst(2));
    let spill_slots = SpillSlotTable {
        slots: vec![
            SpillSlotDesc {
                offset: 0,
                size: 8,
                align: 8,
                class: RegClass::Gpr64,
                is_scalable: false,
            },
            SpillSlotDesc {
                offset: 16,
                size: 16,
                align: 16,
                class: RegClass::Vec128,
                is_scalable: false,
            },
            SpillSlotDesc {
                offset: 32,
                size: 8,
                align: 8,
                class: RegClass::Gpr64,
                is_scalable: false,
            },
        ],
        frame_size: 48,
        max_align: 16,
        scalable_z_units: 0,
        scalable_p_units: 0,
    };
    let alloc = AllocOutput {
        inst_op_start: vec![0, 0, 1, 1],
        allocs: vec![px(0)],
        spill_slots,
        edits: vec![
            PlacedEdit {
                point: pt0,
                order: PlacedEdit::order_key(EditPhase::DefSpill, 0),
                edit: Edit::Spill {
                    src: px(9),
                    slot: SpillSlot(0),
                    class: RegClass::Gpr64,
                },
            },
            PlacedEdit {
                point: pt0,
                order: PlacedEdit::order_key(EditPhase::DefSpill, 1),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: px(9),
                    class: RegClass::Gpr64,
                },
            },
            PlacedEdit {
                point: pt0,
                order: PlacedEdit::order_key(EditPhase::DefSpill, 2),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: px(10),
                    class: RegClass::Gpr64,
                },
            },
            PlacedEdit {
                point: pt0,
                order: PlacedEdit::order_key(EditPhase::DefSpill, 3),
                edit: Edit::Spill {
                    src: pv(3),
                    slot: SpillSlot(1),
                    class: RegClass::Vec128,
                },
            },
            PlacedEdit {
                point: pt0,
                order: PlacedEdit::order_key(EditPhase::DefSpill, 4),
                edit: Edit::Reload {
                    slot: SpillSlot(1),
                    dst: pv(3),
                    class: RegClass::Vec128,
                },
            },
            PlacedEdit {
                point: pt0,
                order: PlacedEdit::order_key(EditPhase::DefSpill, 5),
                edit: Edit::Reload {
                    slot: SpillSlot(1),
                    dst: pv(4),
                    class: RegClass::Vec128,
                },
            },
            // After call at inst 0, reload slot 0 into x10 must emit ldr.
            PlacedEdit {
                point: pt1,
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: px(10),
                    class: RegClass::Gpr64,
                },
            },
            // After SP store at inst 1, reload slot 0 into x10 must emit ldr again.
            PlacedEdit {
                point: pt2,
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: px(10),
                    class: RegClass::Gpr64,
                },
            },
        ],
        ..AllocOutput::default()
    };
    let layout = FrameLayout::default();
    let mut e = Emitter {
        a: Assembler::new(),
        vc: &vc,
        alloc: &alloc,
        layout: &layout,
        format: ObjectFormat::MachO,
        labels: Vec::new(),
        resolved_target: Vec::new(),
        next_emitted: Vec::new(),
        invoke_sites: Vec::new(),
        non_invoke_call_labels: Vec::new(),
        epilog_labels: Vec::new(),
        slow_epilog_spans: Vec::new(),
        region_exits: Vec::new(),
        post_index: Vec::new(),
        pair_inst: Vec::new(),
        copy_dyn_32_sym: None,
        nounwind_syms: None,
        noreturn_syms: None,
        has_inline_asm: false, seh_invoke_labels: Vec::new(), seh_invoke_map: Default::default(),
        is_naked: false,
        dedup_traps: true,
        opt_cache_enabled: true,
        min_opt_offset: 0,
        last_trap_imm: None,
        last_was_call: false,
        last_code_block: 0,
        has_jump_table: false,
        x17_base: None,
        gpr_imm_cache: [None; 31],
        edit_cursor: 0,
        sp_reload_cache: [None; 8],
    };

    // 1. Spill x9 -> [sp,#0], reload x9 (elided), reload x10 (mov x10, x9),
    //    spill q3 -> [sp,#16], reload q3 (elided), reload q4 (vmov v4, v3).
    e.edits(pt0).expect("pt0 edits");
    assert_eq!(e.sp_reload_cache_lookup(0, 8, px(9)), Some(px(10)));
    assert_eq!(e.sp_reload_cache_lookup(16, 16, pv(3)), Some(pv(4)));

    // 2. Def of x10 invalidates slot 0 (which was held in x10) but keeps slot 1 in v4.
    e.emit_a64(A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(11)));
    assert_eq!(e.sp_reload_cache_lookup(0, 8, px(10)), None);
    assert_eq!(e.sp_reload_cache_lookup(16, 16, pv(4)), Some(pv(4)));

    // 3. Call invalidates entire cache.
    e.inst(0, 0).expect("call inst");
    assert!(e.sp_reload_cache.iter().all(Option::is_none));
    e.edits(pt1).expect("pt1 edits");
    assert_eq!(e.sp_reload_cache_lookup(0, 8, px(10)), Some(px(10)));

    // 4. SP store invalidates entire cache.
    e.inst(1, 0).expect("sp store inst");
    assert!(e.sp_reload_cache.iter().all(Option::is_none));
    e.edits(pt2).expect("pt2 edits");
    assert_eq!(e.sp_reload_cache_lookup(0, 8, px(10)), Some(px(10)));

    // 5. Block label bind resets cache (test via `emit_function_with_opt` with 2 blocks).
    let asm = e.a.finish().expect("asm finish");
    let words: Vec<u32> = asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let str_x9 = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(0)));
    let mov_x10_x9 = encode(&A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(9)));
    let str_q3 = encode(&A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: VReg::new(3),
        rn: Gpr::SP,
        mode: AddrMode::Scaled(16),
    });
    let mov_v4_v3 = encode(&A64Inst::vmov(VReg::new(4), VReg::new(3)));
    let mov_x10_x11 = encode(&A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(11)));
    let ldr_x10 = encode(&A64Inst::ldst(LdStOp::LdrX, Gpr::new(10), Gpr::SP, AddrMode::Scaled(0)));
    let str_x0 = encode(&A64Inst::ldst(LdStOp::StrX, Gpr::new(0), Gpr::SP, AddrMode::Scaled(0)));
    assert_eq!(words.len(), 9, "unexpected word count: {words:#x?}");
    assert_eq!(words[0], str_x9);
    assert_eq!(words[1], mov_x10_x9);
    assert_eq!(words[2], str_q3);
    assert_eq!(words[3], mov_v4_v3);
    assert_eq!(words[4], mov_x10_x11);
    // words[5] is `bl sym0`
    assert_eq!(words[6], ldr_x10);
    assert_eq!(words[7], str_x0);
    assert_eq!(words[8], ldr_x10);

    // 6. Verify block-label reset across blocks in `emit_function_with_opt`.
    // Insert an intervening `ret` block (`b1`) so `str` and `ldr` are not adjacent in the
    // instruction stream (avoiding `peephole_misc_cleanup`'s adjacent store-load rule).
    let mut vc2 = VCode::default();
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Jump { target: 2 },
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Ret,
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.insts.push(crate::vcode::VInst {
        kind: MKind::Ret,
        ops_start: 0,
        ops_len: 0,
        is_call: false,
        move_dst: crate::vcode::VInst::NO_MOVE,
        move_src: crate::vcode::VInst::NO_MOVE,
        ir_inst: None,
    });
    vc2.blocks.push(crate::vcode::VBlock {
        start: 0,
        end: 1,
        ..crate::vcode::VBlock::default()
    });
    vc2.blocks.push(crate::vcode::VBlock {
        start: 1,
        end: 2,
        ..crate::vcode::VBlock::default()
    });
    vc2.blocks.push(crate::vcode::VBlock {
        start: 2,
        end: 3,
        ..crate::vcode::VBlock::default()
    });
    let alloc2 = AllocOutput {
        inst_op_start: vec![0, 0, 0, 0],
        spill_slots: SpillSlotTable {
            slots: vec![SpillSlotDesc {
                offset: 0,
                size: 8,
                align: 8,
                class: RegClass::Gpr64,
                is_scalable: false,
            }],
            frame_size: 16,
            max_align: 16,
            scalable_z_units: 0,
            scalable_p_units: 0,
        },
        edits: vec![
            PlacedEdit {
                point: InstPoint::use_pt(Inst(0)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Spill {
                    src: px(9),
                    slot: SpillSlot(0),
                    class: RegClass::Gpr64,
                },
            },
            PlacedEdit {
                point: InstPoint::use_pt(Inst(2)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: px(9),
                    class: RegClass::Gpr64,
                },
            },
        ],
        ..AllocOutput::default()
    };
    let mi_m = wz_ir::Module::new(wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let ctx = crate::ModuleCtx {
        func_syms: &[],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 0,
        pic: true,
        emit_debug: false,
        verify_regalloc: false,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let mi = ModuleInfo::new(&mi_m, &ctx);
    let lowered2 = Lowered {
        vcode: vc2,
        frame_objs: Vec::new(),
        out_args: 0,
        landing_pads: Vec::new(),
        itanium_personality: None,
        itanium_landing_pads: Vec::new(),
        has_calls: false,
        has_inline_asm: false,
        is_naked: false,
        force_fp: false,
    };
    let layout2 = FrameLayout {
        os: Os::MacOs,
        frameless: true,
        locals_size: 16,
        spill_base: 0,
        ..FrameLayout::default()
    };
    let em2 = emit_function_with_opt(&mi, &lowered2, &alloc2, &layout2, false, 0, OptLevel::Default)
        .expect("emit 3-block fn");
    let ws2: Vec<u32> = em2
        .asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let ldr_x9 = encode(&A64Inst::ldst(LdStOp::LdrX, Gpr::new(9), Gpr::SP, AddrMode::Scaled(0)));
    assert!(ws2.contains(&str_x9), "expected spill str x9 in block 0: {ws2:#x?}");
    assert!(
        ws2.contains(&ldr_x9),
        "block label bind must invalidate sp_reload_cache so block 2 emits ldr x9: {ws2:#x?}"
    );
}
