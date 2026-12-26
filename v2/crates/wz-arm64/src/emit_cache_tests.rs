//! Emission cache-preservation tests split out of `emit.rs`.

use super::*;
use crate::enc::encode;
use crate::regs::px;
use wz_regalloc::{EditPhase, PlacedEdit, SpillSlot, SpillSlotDesc, SpillSlotTable};

#[test]
fn preserves_caches_across_single_pred_fallthrough_and_clears_on_merge_or_invoke() {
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
    let mov_x1_x0 = encode(&A64Inst::mov(Size::X, Gpr::new(1), Gpr::new(0)));
    let mov_x10_x9 = encode(&A64Inst::mov(Size::X, Gpr::new(10), Gpr::new(9)));
    let ldr_x10 = encode(&A64Inst::ldst(
        LdStOp::LdrX,
        Gpr::new(10),
        Gpr::SP,
        AddrMode::Scaled(0),
    ));

    // 1. Positive: b0 sets Const 0x1234_5678 -> x0, spills x9 to slot 0, branches to b2 or
    //    falls through to single-pred b1; b1 materializes 0x1234_5678 -> x1 and reloads slot 0 -> x10.
    let mut vc = VCode::default();
    let x0 = vc.new_vreg(RegClass::Gpr64);
    let x1 = vc.new_vreg(RegClass::Gpr64);
    let push_const = |vc: &mut VCode, v, pr: PReg, bits: u64| {
        let s = vc.ops.len() as u32;
        vc.ops.push(Operand::Def(v, Constraint::Fixed(pr)));
        vc.insts.push(crate::vcode::VInst {
            kind: MKind::Const { bits },
            ops_start: s,
            ops_len: 1,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
    };
    let push_none = |vc: &mut VCode, kind: MKind| {
        let s = vc.ops.len() as u32;
        vc.insts.push(crate::vcode::VInst {
            kind,
            ops_start: s,
            ops_len: 0,
            is_call: false,
            move_dst: crate::vcode::VInst::NO_MOVE,
            move_src: crate::vcode::VInst::NO_MOVE,
            ir_inst: None,
        });
    };
    push_const(&mut vc, x0, px(0), 0x1234_5678);
    push_none(
        &mut vc,
        MKind::BrFlags {
            cond: Cond::Eq,
            taken: 2,
            not_taken: 1,
        },
    );
    push_const(&mut vc, x1, px(1), 0x1234_5678);
    push_none(&mut vc, MKind::Ret);
    push_none(&mut vc, MKind::Ret);
    vc.blocks.push(crate::vcode::VBlock {
        start: 0,
        end: 2,
        succs: vec![wz_regalloc::Block(1), wz_regalloc::Block(2)],
        preds: vec![],
        ..crate::vcode::VBlock::default()
    });
    vc.blocks.push(crate::vcode::VBlock {
        start: 2,
        end: 4,
        succs: vec![],
        preds: vec![wz_regalloc::Block(0)],
        ..crate::vcode::VBlock::default()
    });
    vc.blocks.push(crate::vcode::VBlock {
        start: 4,
        end: 5,
        succs: vec![],
        preds: vec![wz_regalloc::Block(0)],
        ..crate::vcode::VBlock::default()
    });
    let alloc = AllocOutput {
        inst_op_start: vec![0, 1, 1, 2, 2, 2],
        allocs: vec![px(0), px(1)],
        spill_slots: SpillSlotTable {
            slots: vec![SpillSlotDesc {
                offset: 0,
                size: 8,
                align: 8,
                class: RegClass::Gpr64,
            }],
            frame_size: 16,
            max_align: 16,
        },
        edits: vec![
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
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
                    dst: px(10),
                    class: RegClass::Gpr64,
                },
            },
        ],
        block_entry_start: vec![0; vc.blocks.len() + 1],
        ..AllocOutput::default()
    };
    let lowered = Lowered {
        vcode: vc,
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
    let layout = FrameLayout {
        os: Os::MacOs,
        frameless: true,
        locals_size: 16,
        spill_base: 0,
        ..FrameLayout::default()
    };
    let em =
        emit_function_with_opt(&mi, &lowered, &alloc, &layout, false, 0, OptLevel::Default)
            .unwrap();
    let ws: Vec<u32> = em
        .asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert!(
        ws.contains(&mov_x1_x0),
        "expected gpr_imm_cache reuse across single-pred fallthrough: {ws:#x?}"
    );
    assert!(
        ws.contains(&mov_x10_x9),
        "expected sp_reload_cache reuse across single-pred fallthrough: {ws:#x?}"
    );
    assert!(
        !ws.contains(&ldr_x10),
        "expected reload folded to mov x10, x9: {ws:#x?}"
    );

    // 2. Negative: multi-pred block b2 (preds b0 and b1) must clear both caches.
    let mut vc_m = VCode::default();
    let mx0 = vc_m.new_vreg(RegClass::Gpr64);
    let mx12 = vc_m.new_vreg(RegClass::Gpr64);
    let mx1 = vc_m.new_vreg(RegClass::Gpr64);
    push_const(&mut vc_m, mx0, px(0), 0x1234_5678);
    push_none(
        &mut vc_m,
        MKind::BrFlags {
            cond: Cond::Eq,
            taken: 2,
            not_taken: 1,
        },
    );
    // Keep b1 non-empty so it is not skipped/folded away (and separates str from ldr).
    push_const(&mut vc_m, mx12, px(12), 0x99);
    push_none(&mut vc_m, MKind::Jump { target: 2 });
    push_const(&mut vc_m, mx1, px(1), 0x1234_5678);
    push_none(&mut vc_m, MKind::Ret);
    vc_m.blocks.push(crate::vcode::VBlock {
        start: 0,
        end: 2,
        succs: vec![wz_regalloc::Block(1), wz_regalloc::Block(2)],
        preds: vec![],
        ..crate::vcode::VBlock::default()
    });
    vc_m.blocks.push(crate::vcode::VBlock {
        start: 2,
        end: 4,
        succs: vec![wz_regalloc::Block(2)],
        preds: vec![wz_regalloc::Block(0)],
        ..crate::vcode::VBlock::default()
    });
    vc_m.blocks.push(crate::vcode::VBlock {
        start: 4,
        end: 6,
        succs: vec![],
        preds: vec![wz_regalloc::Block(0), wz_regalloc::Block(1)],
        ..crate::vcode::VBlock::default()
    });
    let alloc_m = AllocOutput {
        inst_op_start: vec![0, 1, 1, 2, 2, 3, 3],
        allocs: vec![px(0), px(12), px(1)],
        spill_slots: alloc.spill_slots.clone(),
        edits: vec![
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Spill {
                    src: px(9),
                    slot: SpillSlot(0),
                    class: RegClass::Gpr64,
                },
            },
            PlacedEdit {
                point: InstPoint::use_pt(Inst(4)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: px(10),
                    class: RegClass::Gpr64,
                },
            },
        ],
        block_entry_start: vec![0; vc_m.blocks.len() + 1],
        ..AllocOutput::default()
    };
    let lowered_m = Lowered {
        vcode: vc_m,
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
    let em_m = emit_function_with_opt(
        &mi,
        &lowered_m,
        &alloc_m,
        &layout,
        false,
        0,
        OptLevel::Default,
    )
    .unwrap();
    let ws_m: Vec<u32> = em_m
        .asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert!(
        !ws_m.contains(&mov_x1_x0),
        "multi-pred merge must clear gpr_imm_cache: {ws_m:#x?}"
    );
    assert!(
        ws_m.contains(&ldr_x10),
        "multi-pred merge must clear sp_reload_cache: {ws_m:#x?}"
    );

    // 3. Negative: `Invoke` normal edge must clear both caches even with single pred.
    let mut vc_i = VCode::default();
    let ix0 = vc_i.new_vreg(RegClass::Gpr64);
    let ix1 = vc_i.new_vreg(RegClass::Gpr64);
    push_const(&mut vc_i, ix0, px(0), 0x1234_5678);
    push_none(
        &mut vc_i,
        MKind::Invoke {
            tgt: CallTgt::Sym(SymRef(0)),
            normal: 1,
            unwind: 2,
            unwind_ir: BlockId::new(2),
        },
    );
    push_const(&mut vc_i, ix1, px(1), 0x1234_5678);
    push_none(&mut vc_i, MKind::Ret);
    push_none(&mut vc_i, MKind::Ret);
    vc_i.blocks.push(crate::vcode::VBlock {
        start: 0,
        end: 2,
        succs: vec![wz_regalloc::Block(1), wz_regalloc::Block(2)],
        preds: vec![],
        ..crate::vcode::VBlock::default()
    });
    vc_i.blocks.push(crate::vcode::VBlock {
        start: 2,
        end: 4,
        succs: vec![],
        preds: vec![wz_regalloc::Block(0)],
        ..crate::vcode::VBlock::default()
    });
    vc_i.blocks.push(crate::vcode::VBlock {
        start: 4,
        end: 5,
        succs: vec![],
        preds: vec![wz_regalloc::Block(0)],
        ..crate::vcode::VBlock::default()
    });
    let alloc_i = AllocOutput {
        inst_op_start: vec![0, 1, 1, 2, 2, 2],
        allocs: vec![px(0), px(1)],
        spill_slots: alloc.spill_slots.clone(),
        edits: alloc.edits.clone(),
        block_entry_start: vec![0; vc_i.blocks.len() + 1],
        ..AllocOutput::default()
    };
    let lowered_i = Lowered {
        vcode: vc_i,
        frame_objs: Vec::new(),
        out_args: 0,
        landing_pads: vec![(2, BlockId::new(2))],
        itanium_personality: None,
        itanium_landing_pads: Vec::new(),
        has_calls: true,
        has_inline_asm: false,
        is_naked: false,
        force_fp: false,
    };
    let layout_i = FrameLayout {
        os: Os::MacOs,
        frameless: false,
        locals_size: 16,
        spill_base: 0,
        ..FrameLayout::default()
    };
    let em_i = emit_function_with_opt(
        &mi,
        &lowered_i,
        &alloc_i,
        &layout_i,
        false,
        0,
        OptLevel::Default,
    )
    .unwrap();
    let ws_i: Vec<u32> = em_i
        .asm
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    assert!(
        !ws_i.contains(&mov_x1_x0),
        "Invoke normal edge must clear gpr_imm_cache: {ws_i:#x?}"
    );
    assert!(
        ws_i.contains(&ldr_x10),
        "Invoke normal edge must clear sp_reload_cache: {ws_i:#x?}"
    );
}
