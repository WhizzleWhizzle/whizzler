//! Windows ARM64 MSVC `__CxxFrameHandler3` SEH funclet outlining.
//!
//! Transforms a Windows ARM64 MSVC PE/COFF `wz_ir::Function` using MSVC SEH pads
//! (`CleanupPad`, `CatchPad`, `CatchSwitch`, `CleanupRet`, `CatchRet`, `Invoke`) into:
//! - One parent [`CompiledFunction`] establishing `x29 == EstablisherFrame`,
//!   initializing `UnwindHelp = -2i64`, and carrying a PE/COFF [`MsvcSehFuncInfo`]
//!   table attached to `UnwindRecord::WinArm64Unwind`.
//! - Zero or more outlined [`OutlinedFunction`]s (`?dtor$N@0@<fn>` / `?catch$N@0@<fn>`)
//!   with standalone Windows ARM64 `.pdata`/`.xdata` unwind records, establisher frame
//!   pointer received in `x1` and saved at `[sp + disp_frame]`, parent stack-slot
//!   addressing via `parent_fp + parent_x29_rel_off`, and `CatchRet` continuation
//!   addresses returned in `x0`.
//!
//! Zero `unsafe` code.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};

use wz_ir::{
    AsmOperandKind, BlockId, DataId, EhAux, Function, Inst, InstFlags, InstId, Opcode, StackSlot,
    TypeId, ValueFlags, ValueId,
};
use wz_obj::{
    MSVC_EH_MAGIC_NUMBER, MsvcHandlerType, MsvcIpToStateEntry, MsvcSehFuncInfo,
    MsvcTryBlockMapEntry, MsvcUnwindMapEntry, ObjSymbolId,
};
use wz_regalloc::{AllocOutput, O0Scratch, PreparedEnv, RegallocOptions};
use wz_target::{ObjectFormat, OptLevel};

use crate::abi;
use crate::cfg::{MBlockInfo, MachCfg};
use crate::emit;
use crate::enc::SymRef;
use crate::enc::asm::AsmScratch;
use crate::frame::FrameLayout;
use crate::isel::{HelperId, ModuleInfo, SehLowerMode, lower_function_with_seh_and_cfg};
use crate::outline::OutlineFuncMeta;
use crate::unwind;
use crate::{
    CodegenError, CompiledFunction, FxHashMap, FxHashSet, ModuleCtx, NounwindSyms,
    OutlinedFunction,
};

#[path = "win_seh_demote.rs"]
mod demote;
use demote::*;

#[path = "win_seh_nested.rs"]
mod nested;
use nested::*;

/// Active funclet color of a basic block (`None` = root parent function, `Some(pad)` = funclet).
type Color = Option<ValueId>;

/// Returns `true` if `func` should be compiled through the Windows ARM64 MSVC SEH outlining pipeline.
pub(crate) fn uses_msvc_seh(mi: &ModuleInfo<'_>, func: &Function) -> bool {
    if !mi.m.target.uses_msvc_seh() {
        return false;
    }
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        for iid in func.block_insts(bb) {
            match func.insts[iid.index()].op {
                Opcode::CleanupPad
                | Opcode::CatchPad
                | Opcode::CatchSwitch
                | Opcode::CleanupRet
                | Opcode::CatchRet => return true,
                _ => {}
            }
        }
    }
    false
}

/// Extracted metadata for one `CatchPad` operand tuple (`[type_desc, adjectives, catch_obj_slot]`).
#[derive(Copy, Clone, Debug)]
struct CatchPadDesc {
    type_desc: Option<DataId>,
    adjectives: u32,
    catch_obj_slot: Option<u32>,
}

/// Extracted metadata for one `CatchSwitch` block.
#[derive(Clone, Debug)]
struct CatchSwitchInfo {
    parent_pad: Color,
    handlers: Vec<BlockId>,
    unwind_dest: Option<BlockId>,
}

/// Extracted metadata for one outlined funclet (`CleanupPad` or `CatchPad`).
#[derive(Clone, Debug)]
struct FuncletInfo {
    pad_val: ValueId,
    entry_bb: BlockId,
    is_catch: bool,
    catch_desc: Option<CatchPadDesc>,
    parent_pad: Color,
    enclosing_funclet: Option<usize>,
    has_nested_eh: bool,
    sym: SymRef,
    name: String,
    cleanup_unwind_dest: Option<BlockId>,
    catch_ret_targets: Vec<BlockId>,
}

/// Complete SEH analysis result over a function prior to outlining.
struct SehAnalysis {
    block_color: Vec<Option<Color>>,
    catch_switches: FxHashMap<BlockId, CatchSwitchInfo>,
    funclets: Vec<FuncletInfo>,
    funclet_by_entry: FxHashMap<BlockId, usize>,
    funclet_by_pad: FxHashMap<ValueId, usize>,
    catch_ret_targets: FxHashSet<BlockId>,
}

/// Returns all IR successors of `bb`, including Windows SEH terminators (`CatchSwitch`,
/// `CatchRet`, `CleanupRet`).
pub(super) fn seh_ir_succs(f: &Function, bb: BlockId) -> Vec<BlockId> {
    let mut out = Vec::new();
    let last_id = f.blocks[bb.index()].last_inst;
    if last_id.is_invalid() {
        return out;
    }
    let last = &f.insts[last_id.index()];
    let ops = f.inst_raw_operands(last);
    let mut push_uniq = |t: BlockId| {
        if !out.contains(&t) {
            out.push(t);
        }
    };
    match last.op {
        Opcode::Jump | Opcode::Branch | Opcode::Switch | Opcode::Invoke => {
            f.for_each_terminator_succ(last, push_uniq);
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            }) = f.aux_eh.get(last.aux as usize)
            {
                for &h in handlers {
                    push_uniq(h);
                }
                if let Some(u) = *unwind_dest {
                    push_uniq(u);
                }
            }
        }
        Opcode::CatchRet => {
            if let Some(&t) = ops.get(1) {
                push_uniq(BlockId::new(t));
            }
        }
        Opcode::CleanupRet if last.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
            if let Some(&u) = ops.get(1) {
                push_uniq(BlockId::new(u));
            }
        }
        _ => {}
    }
    out
}

/// Compiles one Windows ARM64 MSVC SEH function into its parent [`CompiledFunction`] plus
/// all outlined [`OutlinedFunction`] funclets (`?dtor$N` / `?catch$N`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_seh_function(
    mi: &ModuleInfo<'_>,
    env: &PreparedEnv,
    orig_func: &Function,
    ctx: &ModuleCtx<'_>,
    opt_level: OptLevel,
    nounwind_syms: Option<&NounwindSyms>,
    noreturn_syms: Option<&FxHashSet<u32>>,
    next_sym: &AtomicU32,
    alloc: &mut AllocOutput,
    o0_scratch: &mut O0Scratch,
    asm_scratch: &mut AsmScratch,
) -> Result<(CompiledFunction, OutlineFuncMeta, Vec<OutlinedFunction>), CodegenError> {
    if orig_func.sig.calling_conv == wz_target::CallingConv::PreserveNone {
        return Err(CodegenError::unsupported("`preserve_none` function with SEH funclets"));
    }
    let mut func = orig_func.clone();
    let os = mi.m.target.os;
    let is_o0 =
        matches!(opt_level, OptLevel::None | OptLevel::Less) || ctx.patchable_min_prefix > 0;
    let ra_opts = RegallocOptions {
        fast_path: true,
        fast_o0: is_o0,
        verify: ctx.verify_regalloc,
        validate_input: ctx.verify_regalloc,
    };

    // 1. Analyze funclet coloring (root + nested), CatchPad descriptors, and unwind chains.
    let mut analysis = analyze_seh(next_sym, &func)?;

    // 2. Build multi-domain MSVC `__CxxFrameHandler3` state plan.
    let mut eh_plan = build_eh_plan(mi, &func, &analysis)?;

    // 3. Scalarize cross-scope pairs and demote EH-pad/CatchRet Phis & cross-scope SSA values.
    scalarize_seh_pairs_and_multi(&mut func, &mut analysis)?;
    demote_funclet_entry_phis(&mut func, &analysis)?;
    demote_catchret_phis(&mut func, &mut analysis)?;

    let mut scope_succs_map: FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>> =
        FxHashMap::default();
    scope_succs_map.insert(None, compute_scope_succs(&func, &analysis, None));
    for fi in &analysis.funclets {
        let col = Some(fi.pad_val);
        scope_succs_map.insert(col, compute_scope_succs(&func, &analysis, col));
    }

    demote_cross_scope_values(&mut func, &analysis, &scope_succs_map)?;
    insert_cleanup_subdomain_unwind_help_inits(&mut func, &analysis, &mut eh_plan);

    // 4. Compile parent function first so parent IR slot `x29`-relative offsets and parent
    //    `CatchRet` continuation block offsets are finalized.
    let parent_succs = &scope_succs_map[&None];
    let parent_cfg = build_subgraph_cfg(&func, BlockId::new(0), parent_succs, true)?;
    let parent_catch_ret_targets: Vec<BlockId> = analysis
        .catch_ret_targets
        .iter()
        .copied()
        .filter(|&bb| analysis.block_color.get(bb.index()).copied().flatten() == Some(None))
        .collect();
    let unwind_help_obj = func.slots.len() as u32;

    let parent_lowered = lower_function_with_seh_and_cfg(
        mi,
        &func,
        opt_level,
        parent_cfg.clone(),
        SehLowerMode::Parent {
            invoke_states: eh_plan.domains[0].invoke_states.clone(),
            unwind_help_obj,
            catch_ret_targets: parent_catch_ret_targets,
        },
    )?;

    let parent_env = if matches!(
        func.sig.calling_conv,
        wz_target::CallingConv::PreserveMost
            | wz_target::CallingConv::Cold
            | wz_target::CallingConv::PreserveAll
    ) {
        crate::cached_prepared_env_for_cc(&mi.m.target, func.sig.calling_conv)?
    } else {
        env
    };
    wz_regalloc::allocate_into_prepared_with_scratch(
        &parent_lowered.vcode,
        parent_env,
        &ra_opts,
        o0_scratch,
        alloc,
    )
    .map_err(|e| CodegenError::new(format!("wz-arm64 SEH parent regalloc failed: {e}")))?;

    let mut parent_ret_regs = wz_regalloc::PRegSet::empty();
    if let Ok(planned) = abi::plan_rets(&func.sig.returns) {
        for regs in planned {
            for p in regs {
                parent_ret_regs.insert(p);
            }
        }
    }

    let mut force_used_objs = vec![false; parent_lowered.frame_objs.len()];
    if let Some(u) = force_used_objs.get_mut(unwind_help_obj as usize) {
        *u = true;
    }
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && let Some(&raw) = func.inst_raw_operands(&inst).first()
                && let Some(u) = force_used_objs.get_mut(raw as usize)
            {
                *u = true;
            }
        }
    }
    for domain in &eh_plan.domains {
        if let Some(slot) = domain.unwind_help_slot
            && let Some(u) = force_used_objs.get_mut(slot as usize)
        {
            *u = true;
        }
        for tb in &domain.try_blocks {
            for h in &tb.handlers {
                if let Some(slot) = h.catch_obj_slot
                    && let Some(u) = force_used_objs.get_mut(slot as usize)
                {
                    *u = true;
                }
            }
        }
    }

    let parent_frame = FrameLayout::compute_seh(
        &parent_lowered,
        alloc,
        os,
        opt_level,
        func.meta.cold,
        func.sig.calling_conv,
        parent_ret_regs,
        &force_used_objs,
    );
    let parent_slot_fp_offs: Vec<i64> = (0..func.slots.len())
        .map(|slot| parent_frame.fp_offset(slot))
        .collect();
    let parent_unwind_help_off = i32::try_from(parent_frame.fp_offset(unwind_help_obj as usize))
        .map_err(|_| CodegenError::new("wz-arm64: SEH UnwindHelp offset overflows i32".into()))?;

    let parent_emitted = emit::emit_function_with_opt_syms_and_scratch(
        mi,
        &parent_lowered,
        alloc,
        &parent_frame,
        ctx.emit_debug,
        ctx.patchable_min_prefix,
        opt_level,
        nounwind_syms,
        noreturn_syms,
        func.meta.cold,
        asm_scratch,
    )?;

    let mut parent_block_offsets: FxHashMap<BlockId, u32> = FxHashMap::default();
    for (bb_idx, &slot) in parent_cfg.ir_to_m.iter().enumerate().take(func.blocks.len()) {
        if let Some(mb) = slot {
            parent_block_offsets.insert(BlockId::from_usize(bb_idx), parent_emitted.block_offsets[mb as usize]);
        }
    }

    let parent_sym = mi.func_syms[func.id.index()];
    let mut scope_block_offsets: FxHashMap<Color, FxHashMap<BlockId, u32>> = FxHashMap::default();
    scope_block_offsets.insert(None, parent_block_offsets);

    // 5. Compile outlined funclets (`?dtor$N` / `?catch$N`) in topological parent-before-child order.
    struct RawFunclet {
        f_idx: usize,
        bytes: Vec<u8>,
        relocs: Vec<wz_obj::Relocation>,
        align: u32,
        unwind_data: wz_obj::WinArm64UnwindData,
        invoke_spans: Vec<(u32, u32, i32)>,
    }
    let mut raw_funclets: Vec<RawFunclet> = Vec::with_capacity(analysis.funclets.len());
    let mut funclet_disp_frames: FxHashMap<usize, u32> = FxHashMap::default();

    for (f_idx, fi) in analysis.funclets.iter().enumerate() {
        let f_succs = &scope_succs_map[&Some(fi.pad_val)];
        let f_cfg = build_subgraph_cfg(&func, fi.entry_bb, f_succs, true)?;
        let (enclosing_sym, enclosing_offsets) = match fi.enclosing_funclet {
            None => (parent_sym, scope_block_offsets[&None].clone()),
            Some(pf_idx) => {
                let pf = &analysis.funclets[pf_idx];
                (pf.sym, scope_block_offsets[&Some(pf.pad_val)].clone())
            }
        };
        let f_invoke_states = eh_plan.funclet_domain[f_idx]
            .map(|(d_idx, _)| eh_plan.domains[d_idx].invoke_states.clone())
            .unwrap_or_default();
        let f_catch_ret_targets: Vec<BlockId> = analysis
            .catch_ret_targets
            .iter()
            .copied()
            .filter(|&bb| {
                analysis.block_color.get(bb.index()).copied().flatten() == Some(Some(fi.pad_val))
            })
            .collect();

        let f_lowered = lower_function_with_seh_and_cfg(
            mi,
            &func,
            opt_level,
            f_cfg.clone(),
            SehLowerMode::Funclet {
                pad_val: fi.pad_val,
                enclosing_sym,
                enclosing_block_offsets: enclosing_offsets,
                parent_slot_fp_offs: parent_slot_fp_offs.clone(),
                parent_fp_vreg: None,
                est_frame_obj: 0,
                invoke_states: f_invoke_states,
                catch_ret_targets: f_catch_ret_targets,
            },
        )?;

        wz_regalloc::allocate_into_prepared_with_scratch(
            &f_lowered.vcode,
            env,
            &ra_opts,
            o0_scratch,
            alloc,
        )
        .map_err(|e| {
            CodegenError::new(format!(
                "wz-arm64 SEH funclet `{}` regalloc failed: {e}",
                fi.name
            ))
        })?;

        let mut f_force_used = vec![false; f_lowered.frame_objs.len()];
        if let Some(u) = f_force_used.get_mut(0) {
            *u = true;
        }
        let f_frame = FrameLayout::compute_seh(
            &f_lowered,
            alloc,
            os,
            opt_level,
            func.meta.cold,
            wz_target::CallingConv::C,
            wz_regalloc::PRegSet::empty(),
            &f_force_used,
        );
        let disp_frame = u32::try_from(f_frame.obj_offsets[0]).map_err(|_| {
            CodegenError::new(format!(
                "wz-arm64: funclet `{}` disp_frame overflows u32",
                fi.name
            ))
        })?;
        funclet_disp_frames.insert(f_idx, disp_frame);

        let f_emitted = emit::emit_function_with_opt_syms_and_scratch(
            mi,
            &f_lowered,
            alloc,
            &f_frame,
            false,
            0,
            opt_level,
            nounwind_syms,
            noreturn_syms,
            func.meta.cold,
            asm_scratch,
        )?;

        let mut f_block_offsets: FxHashMap<BlockId, u32> = FxHashMap::default();
        for (bb_idx, &slot) in f_cfg.ir_to_m.iter().enumerate().take(func.blocks.len()) {
            if let Some(mb) = slot {
                f_block_offsets.insert(BlockId::from_usize(bb_idx), f_emitted.block_offsets[mb as usize]);
            }
        }
        scope_block_offsets.insert(Some(fi.pad_val), f_block_offsets);

        let f_unwind_data = unwind::win_arm64_unwind_data(
            &f_frame,
            f_emitted.prolog_setup_nops,
            &f_emitted.epilog_offsets,
        );
        let f_relocs = f_emitted.asm.obj_relocs_for(ObjectFormat::Coff);
        let f_align = f_emitted.asm.align.max(4);
        raw_funclets.push(RawFunclet {
            f_idx,
            bytes: f_emitted.asm.code,
            relocs: f_relocs,
            align: f_align,
            unwind_data: f_unwind_data,
            invoke_spans: f_emitted.seh_invoke_spans,
        });
    }

    // 6. Finalize EH domains and attach `MsvcSehFuncInfo` + `__CxxFrameHandler3`.
    let mut final_try_blocks: Vec<Vec<MsvcTryBlockMapEntry>> =
        Vec::with_capacity(eh_plan.domains.len());
    let mut domain_unwind_help_offs: Vec<i32> = Vec::with_capacity(eh_plan.domains.len());
    for domain in &eh_plan.domains {
        final_try_blocks.push(finalize_domain_try_blocks(
            &domain.try_blocks,
            &parent_slot_fp_offs,
            &funclet_disp_frames,
        )?);
        let uh_off = match domain.unwind_help_slot {
            None => parent_unwind_help_off,
            Some(slot) => {
                let off = parent_slot_fp_offs.get(slot as usize).copied().ok_or_else(|| {
                    CodegenError::new(format!(
                        "wz-arm64: SEH Cleanup Sub-Domain UnwindHelp slot {slot} out of bounds"
                    ))
                })?;
                i32::try_from(off).map_err(|_| {
                    CodegenError::new(format!(
                        "wz-arm64: SEH Cleanup Sub-Domain UnwindHelp offset {off} overflows i32"
                    ))
                })?
            }
        };
        domain_unwind_help_offs.push(uh_off);
    }

    let handler_sym = ObjSymbolId(mi.helper(HelperId::CxxFrameHandler3).0);

    let mut compiled_funclets = Vec::with_capacity(raw_funclets.len());
    for rf in raw_funclets {
        let fi = &analysis.funclets[rf.f_idx];
        let (f_handler, f_seh_info) =
            if let Some((d_idx, base_state)) = eh_plan.funclet_domain[rf.f_idx] {
                let domain = &eh_plan.domains[d_idx];
                let f_ip_to_state = build_ip_to_state_map_with_base(&rf.invoke_spans, base_state);
                let f_info = MsvcSehFuncInfo {
                    magic_number: MSVC_EH_MAGIC_NUMBER,
                    max_state: domain.unwind_map.len() as i32,
                    unwind_map: domain.unwind_map.clone(),
                    try_blocks: final_try_blocks[d_idx].clone(),
                    ip_to_state: f_ip_to_state,
                    disp_unwind_help: domain_unwind_help_offs[d_idx],
                    eh_flags: 1,
                };
                (Some(handler_sym), Some(f_info))
            } else {
                (None, None)
            };
        compiled_funclets.push(OutlinedFunction {
            sym: fi.sym,
            name: fi.name.clone(),
            bytes: rf.bytes,
            relocs: rf.relocs,
            align: rf.align,
            unwind: wz_obj::UnwindRecord::WinArm64Unwind {
                packed_or_xdata: rf.unwind_data,
                handler: f_handler,
                seh_func_info: f_seh_info,
            },
        });
    }

    let root_domain = &eh_plan.domains[0];
    let ip_to_state = build_ip_to_state_map_with_base(&parent_emitted.seh_invoke_spans, -1);
    let parent_func_info = MsvcSehFuncInfo {
        magic_number: MSVC_EH_MAGIC_NUMBER,
        max_state: root_domain.unwind_map.len() as i32,
        unwind_map: root_domain.unwind_map.clone(),
        try_blocks: final_try_blocks[0].clone(),
        ip_to_state,
        disp_unwind_help: domain_unwind_help_offs[0],
        eh_flags: 1,
    };

    let parent_unwind = unwind::win_arm64_record_with_seh(
        &parent_frame,
        parent_emitted.prolog_setup_nops,
        &parent_emitted.epilog_offsets,
        Some(handler_sym),
        Some(parent_func_info),
    );
    let parent_relocs = parent_emitted.asm.obj_relocs_for(ObjectFormat::Coff);
    let parent_align = parent_emitted.asm.align.max(4);
    let parent_cf = CompiledFunction {
        func: func.id,
        bytes: parent_emitted.asm.code,
        relocs: parent_relocs,
        align: parent_align,
        unwind: parent_unwind,
        inst_offsets: parent_emitted.inst_offsets,
    };

    Ok((parent_cf, OutlineFuncMeta::default(), compiled_funclets))
}

// =============================================================================
// 1. Funclet Coloring & Pad Analysis
// =============================================================================

fn analyze_seh(next_sym: &AtomicU32, func: &Function) -> Result<SehAnalysis, CodegenError> {
    let num_blocks = func.blocks.len();
    if num_blocks == 0 {
        return Err(CodegenError::new("wz-arm64: SEH function has no blocks".into()));
    }

    let mut first_non_phi: Vec<Option<InstId>> = vec![None; num_blocks];
    let mut pad_parent: FxHashMap<ValueId, Color> = FxHashMap::default();
    let mut catch_switch_of_pad: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut catch_switches: FxHashMap<BlockId, CatchSwitchInfo> = FxHashMap::default();
    let mut pad_entry_info: FxHashMap<ValueId, (BlockId, bool, Option<CatchPadDesc>)> =
        FxHashMap::default();

    for (bb_idx, first_slot) in first_non_phi.iter_mut().enumerate() {
        let bb = BlockId::from_usize(bb_idx);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if first_slot.is_none() {
                *first_slot = Some(iid);
            }
            match inst.op {
                Opcode::LandingPad | Opcode::Resume => {
                    return Err(CodegenError::unsupported(
                        "Itanium LandingPad/Resume on Windows ARM64 MSVC SEH",
                    ));
                }
                Opcode::CatchSwitch => {
                    let Some(EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    }) = func.aux_eh.get(inst.aux as usize).cloned()
                    else {
                        return Err(CodegenError::new(
                            "wz-arm64: invalid CatchSwitch EhAux index".into(),
                        ));
                    };
                    pad_parent.insert(inst.result, parent_pad);
                    catch_switches.insert(
                        bb,
                        CatchSwitchInfo {
                            parent_pad,
                            handlers,
                            unwind_dest,
                        },
                    );
                }
                Opcode::CatchPad => {
                    let ops = func.inst_raw_operands(&inst);
                    let sw_val = ops
                        .first()
                        .copied()
                        .map(ValueId::new)
                        .ok_or_else(|| {
                            CodegenError::new("wz-arm64: CatchPad missing switch token".into())
                        })?;
                    catch_switch_of_pad.insert(inst.result, sw_val);
                    let desc = inspect_catch_pad_desc(func, ops);
                    pad_entry_info.insert(inst.result, (bb, true, Some(desc)));
                }
                Opcode::CleanupPad => {
                    let ops = func.inst_raw_operands(&inst);
                    let parent = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                        ops.first().copied().map(ValueId::new)
                    } else {
                        None
                    };
                    pad_parent.insert(inst.result, parent);
                    pad_entry_info.insert(inst.result, (bb, false, None));
                }
                _ => {}
            }
        }
    }

    for (&cp_val, &sw_val) in &catch_switch_of_pad {
        let parent = pad_parent.get(&sw_val).copied().flatten();
        pad_parent.insert(cp_val, parent);
    }

    let mut block_color: Vec<Option<Color>> = vec![None; num_blocks];
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    block_color[0] = Some(None);
    queue.push_back(BlockId::new(0));

    let visit = |target: BlockId,
                 incoming: Color,
                 block_color: &mut [Option<Color>],
                 queue: &mut VecDeque<BlockId>| {
        if target.index() >= num_blocks {
            return;
        }
        let target_first = first_non_phi[target.index()].map(|id| func.insts[id.index()]);
        let assigned = match target_first {
            Some(fi) if matches!(fi.op, Opcode::CatchPad | Opcode::CleanupPad) => Some(fi.result),
            _ => incoming,
        };
        if block_color[target.index()].is_none() {
            block_color[target.index()] = Some(assigned);
            queue.push_back(target);
        }
    };

    while let Some(bb) = queue.pop_front() {
        let cur = block_color[bb.index()].expect("queued block has color");
        let last_id = func.blocks[bb.index()].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let ops = func.inst_raw_operands(&last);
        match last.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    visit(BlockId::new(t), cur, &mut block_color, &mut queue);
                }
            }
            Opcode::Branch => {
                if let Some(&t) = ops.get(1) {
                    visit(BlockId::new(t), cur, &mut block_color, &mut queue);
                }
                if let Some(&e) = ops.get(2) {
                    visit(BlockId::new(e), cur, &mut block_color, &mut queue);
                }
            }
            Opcode::Switch => {
                if let Some(&d) = ops.get(1) {
                    visit(BlockId::new(d), cur, &mut block_color, &mut queue);
                }
                if let Some(sw) = func.aux_switches.get(last.aux as usize) {
                    for &(_, t) in &sw.cases {
                        visit(t, cur, &mut block_color, &mut queue);
                    }
                }
            }
            Opcode::Invoke => {
                if let Some(&n) = ops.first() {
                    visit(BlockId::new(n), cur, &mut block_color, &mut queue);
                }
                if let Some(&u) = ops.get(1) {
                    visit(BlockId::new(u), cur, &mut block_color, &mut queue);
                }
            }
            Opcode::CatchSwitch => {
                if let Some(cs) = catch_switches.get(&bb) {
                    for &h in &cs.handlers {
                        visit(h, cur, &mut block_color, &mut queue);
                    }
                    if let Some(u) = cs.unwind_dest {
                        visit(u, cur, &mut block_color, &mut queue);
                    }
                }
            }
            Opcode::CatchRet => {
                if let (Some(&tok_raw), Some(&target_raw)) = (ops.first(), ops.get(1)) {
                    let tok = ValueId::new(tok_raw);
                    let parent = pad_parent.get(&tok).copied().flatten();
                    visit(BlockId::new(target_raw), parent, &mut block_color, &mut queue);
                }
            }
            Opcode::CleanupRet => {
                if last.flags.contains(InstFlags::HAS_UNWIND_DEST)
                    && let (Some(&tok_raw), Some(&u_raw)) = (ops.first(), ops.get(1))
                {
                    let tok = ValueId::new(tok_raw);
                    let parent = pad_parent.get(&tok).copied().flatten();
                    visit(BlockId::new(u_raw), parent, &mut block_color, &mut queue);
                }
            }
            _ => {}
        }
    }

    let (funclets, funclet_by_entry, funclet_by_pad, catch_ret_targets) =
        collect_reachable_funclets(
            next_sym,
            func,
            &block_color,
            &pad_parent,
            &pad_entry_info,
            &catch_switches,
        );

    Ok(SehAnalysis {
        block_color,
        catch_switches,
        funclets,
        funclet_by_entry,
        funclet_by_pad,
        catch_ret_targets,
    })
}

fn inspect_catch_pad_desc(func: &Function, ops: &[u32]) -> CatchPadDesc {
    if ops.len() < 4 {
        return CatchPadDesc {
            type_desc: None,
            adjectives: 0x40,
            catch_obj_slot: None,
        };
    }

    let type_desc = {
        let v = ValueId::new(ops[1]);
        def_inst_of(func, v).and_then(|inst| {
            if inst.op == Opcode::AddrOfGlobal && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                func.inst_raw_operands(&inst)
                    .first()
                    .copied()
                    .map(DataId::new)
            } else {
                None
            }
        })
    };

    let adjectives = {
        let v = ValueId::new(ops[2]);
        const_int_of(func, v).map_or(0x40, |val| val as u32)
    };

    let catch_obj_slot = {
        let v = ValueId::new(ops[3]);
        def_inst_of(func, v).and_then(|inst| {
            if inst.op == Opcode::AddrOfSlot {
                func.inst_raw_operands(&inst).first().copied()
            } else {
                None
            }
        })
    };

    CatchPadDesc {
        type_desc,
        adjectives,
        catch_obj_slot,
    }
}

fn def_inst_of(func: &Function, v: ValueId) -> Option<Inst> {
    let vm = func.value_meta(v)?;
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(vm.def as usize).copied()
}

fn const_int_of(func: &Function, v: ValueId) -> Option<u128> {
    let inst = def_inst_of(func, v)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
            wz_ir::ConstData::Int(val) => Some(*val),
            _ => None,
        },
        _ => None,
    }
}

// =============================================================================
// 2. Subgraph CFG Builder with Dominators
// =============================================================================

fn compute_rpo_idom(blocks: &[MBlockInfo]) -> Vec<u32> {
    let n = blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut idom = vec![u32::MAX; n];
    idom[0] = 0;
    let intersect = |idom: &[u32], mut a: u32, mut b: u32| -> u32 {
        while a != b {
            while a > b {
                a = idom[a as usize];
            }
            while b > a {
                b = idom[b as usize];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut new_idom = u32::MAX;
            for &p in &blocks[b].preds {
                if idom[p as usize] != u32::MAX {
                    new_idom = if new_idom == u32::MAX {
                        p
                    } else {
                        intersect(&idom, p, new_idom)
                    };
                }
            }
            if new_idom != u32::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    for d in &mut idom {
        if *d == u32::MAX {
            *d = 0;
        }
    }
    idom
}

fn build_subgraph_cfg(
    f: &Function,
    entry: BlockId,
    custom_succs: &FxHashMap<BlockId, Vec<BlockId>>,
    split_invoke_phi_edges: bool,
) -> Result<MachCfg, CodegenError> {
    let n = f.blocks.len();
    if entry.index() >= n {
        return Err(CodegenError::new(format!(
            "wz-arm64: SEH subgraph entry {entry:?} out of range"
        )));
    }

    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut reach = vec![false; n];
    let mut stack = vec![entry];
    reach[entry.index()] = true;
    while let Some(b) = stack.pop() {
        let s = custom_succs.get(&b).cloned().unwrap_or_default();
        for &t in &s {
            if t.index() >= n {
                return Err(CodegenError::new(format!(
                    "wz-arm64: branch to out-of-range block {t:?}"
                )));
            }
            if !reach[t.index()] {
                reach[t.index()] = true;
                stack.push(t);
            }
        }
        succs[b.index()] = s;
    }

    let mut ir_preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for b in 0..n {
        if !reach[b] {
            continue;
        }
        for &t in &succs[b] {
            ir_preds[t.index()].push(BlockId::from_usize(b));
        }
    }
    if !ir_preds[entry.index()].is_empty() {
        return Err(CodegenError::new(
            "wz-arm64: SEH subgraph entry block has predecessors".into(),
        ));
    }

    let mut node_ir: Vec<Option<BlockId>> = (0..n).map(|b| Some(BlockId::from_usize(b))).collect();
    let mut node_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut edge_node: HashMap<(u32, u32), usize> = HashMap::new();
    for b in 0..n {
        if !reach[b] {
            continue;
        }
        let multi = succs[b].len() > 1;
        let is_invoke = f.blocks[b].last_inst.is_valid()
            && f.insts[f.blocks[b].last_inst.index()].op == Opcode::Invoke;
        for (edge_idx, &t) in succs[b].iter().enumerate() {
            let target_has_phi = f.blocks[t.index()].first_inst.is_valid()
                && f.insts[f.blocks[t.index()].first_inst.index()].op == Opcode::Phi;
            let force_split =
                split_invoke_phi_edges && multi && is_invoke && edge_idx == 0 && target_has_phi;
            let tgt = if (multi && ir_preds[t.index()].len() > 1) || force_split {
                let id = node_ir.len();
                node_ir.push(None);
                node_succs.push(vec![t.index()]);
                id
            } else {
                t.index()
            };
            node_succs[b].push(tgt);
            edge_node.insert((b as u32, t.raw()), tgt);
        }
    }

    let total = node_ir.len();
    let mut visited = vec![false; total];
    let mut post: Vec<usize> = Vec::with_capacity(total);
    let mut st: Vec<(usize, usize)> = vec![(entry.index(), 0)];
    visited[entry.index()] = true;
    while let Some(&mut (node, ref mut idx)) = st.last_mut() {
        if *idx < node_succs[node].len() {
            let s = node_succs[node][*idx];
            *idx += 1;
            if !visited[s] {
                visited[s] = true;
                st.push((s, 0));
            }
        } else {
            post.push(node);
            st.pop();
        }
    }
    post.reverse();

    let mut order = vec![u32::MAX; total];
    for (i, &node) in post.iter().enumerate() {
        order[node] = i as u32;
    }

    let mut blocks: Vec<MBlockInfo> = post
        .iter()
        .map(|&node| MBlockInfo {
            ir: node_ir[node],
            succs: node_succs[node].iter().map(|&s| order[s]).collect(),
            preds: Vec::new(),
            loop_depth: 0,
            cold: node_ir[node].is_some_and(|b| f.blocks[b.index()].cold),
        })
        .collect();

    for i in 0..blocks.len() {
        let ss = blocks[i].succs.clone();
        for s in ss {
            blocks[s as usize].preds.push(i as u32);
        }
    }

    let idom = compute_rpo_idom(&blocks);

    let mut ir_to_m = vec![None; n];
    for (b, slot) in ir_to_m.iter_mut().enumerate() {
        if reach[b] {
            *slot = Some(order[b]);
        }
    }

    let edge_target = edge_node.into_iter().map(|(k, v)| (k, order[v])).collect();

    Ok(MachCfg {
        blocks,
        ir_to_m,
        edge_target,
        ir_preds,
        idom,
    })
}

// =============================================================================
// 3. Funclet Entry, CatchRet, and Cross-Scope SSA Demotion
// =============================================================================

fn demote_funclet_entry_phis(
    func: &mut Function,
    analysis: &SehAnalysis,
) -> Result<(), CodegenError> {
    let mut ir_preds_map: Vec<Vec<BlockId>> = vec![Vec::new(); func.blocks.len()];
    for bi in 0..func.blocks.len() {
        let b = BlockId::from_usize(bi);
        for s in seh_ir_succs(func, b) {
            if s.index() < ir_preds_map.len() && !ir_preds_map[s.index()].contains(&b) {
                ir_preds_map[s.index()].push(b);
            }
        }
    }

    let emit_store_on_unwind_pred = |func: &mut Function,
                                     pred_bb: BlockId,
                                     storage: &DemoteStorage,
                                     in_val: ValueId,
                                     cs_phi_storage: &FxHashMap<ValueId, DemoteStorage>|
     -> Result<(), CodegenError> {
        let mut work = vec![pred_bb];
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        while let Some(b) = work.pop() {
            if !seen.insert(b) {
                continue;
            }
            if analysis.catch_switches.contains_key(&b) {
                for &p in &ir_preds_map[b.index()] {
                    work.push(p);
                }
                continue;
            }
            let term = func.blocks[b.index()].last_inst;
            if term.is_valid() {
                if let Some(src_storage) = cs_phi_storage.get(&in_val) {
                    let tmp = emit_demote_load_before(func, term, src_storage)?;
                    emit_demote_store_before(func, term, storage, tmp)?;
                } else {
                    emit_demote_store_before(func, term, storage, in_val)?;
                }
            }
        }
        Ok(())
    };

    let funclet_entry_set: FxHashSet<BlockId> =
        analysis.funclets.iter().map(|f| f.entry_bb).collect();

    let mut cs_raw: Vec<BlockId> = analysis
        .catch_switches
        .keys()
        .copied()
        .filter(|b| analysis.block_color[b.index()].is_some())
        .collect();
    cs_raw.sort_unstable_by_key(|b| b.raw());
    let mut cs_blocks: Vec<BlockId> = Vec::with_capacity(cs_raw.len());
    let mut cs_visited: FxHashSet<BlockId> = FxHashSet::default();
    for &start in &cs_raw {
        if cs_visited.contains(&start) {
            continue;
        }
        let mut stack: Vec<(BlockId, bool)> = vec![(start, false)];
        while let Some((b, expanded)) = stack.pop() {
            if expanded {
                cs_blocks.push(b);
                continue;
            }
            if !cs_visited.insert(b) {
                continue;
            }
            stack.push((b, true));
            for s in seh_ir_succs(func, b) {
                if analysis.catch_switches.contains_key(&s) && !cs_visited.contains(&s) {
                    stack.push((s, false));
                }
            }
        }
    }
    cs_blocks.reverse();

    let mut cs_phi_storage: FxHashMap<ValueId, DemoteStorage> = FxHashMap::default();
    for cs_bb in cs_blocks {
        let phis: Vec<InstId> = func
            .block_insts(cs_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            let phi_inst = func.insts[phi_id.index()];
            let phi_val = phi_inst.result;
            let ty = func.value_type(phi_val).unwrap_or(TypeId::VOID);
            if ty.is_void() || ty.is_token() {
                func.unlink_inst(phi_id);
                continue;
            }
            let storage = alloc_demote_storage(func, ty)?;
            for (pred_bb, in_val) in func.phi_incomings(&phi_inst) {
                emit_store_on_unwind_pred(func, pred_bb, &storage, in_val, &cs_phi_storage)?;
            }
            cs_phi_storage.insert(phi_val, storage.clone());
            func.unlink_inst(phi_id);
            let mut use_sites: Vec<(BlockId, InstId, UseSite, Option<BlockId>)> = Vec::new();
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    for (site, val, phi_pred) in iter_value_uses(func, &inst) {
                        if val == phi_val {
                            use_sites.push((bb, iid, site, phi_pred));
                        }
                    }
                }
            }
            let mut reloaded_in_bb: FxHashMap<BlockId, ValueId> = FxHashMap::default();
            let mut reloaded_on_edge: FxHashMap<BlockId, ValueId> = FxHashMap::default();
            for (use_bb, use_iid, site, phi_pred) in use_sites {
                if func.insts[use_iid.index()].op == Opcode::Phi {
                    if analysis.catch_switches.contains_key(&use_bb)
                        || funclet_entry_set.contains(&use_bb)
                    {
                        continue;
                    }
                    if let Some(pred) = phi_pred {
                        let loaded = if let Some(&v) = reloaded_on_edge.get(&pred) {
                            v
                        } else {
                            let term = func.blocks[pred.index()].last_inst;
                            let v = emit_demote_load_before(func, term, &storage)?;
                            reloaded_on_edge.insert(pred, v);
                            v
                        };
                        rewrite_inst_operand(func, use_iid, site, loaded);
                        continue;
                    }
                }
                let loaded = if let Some(&v) = reloaded_in_bb.get(&use_bb) {
                    v
                } else {
                    let pt = first_body_inst_of(func, use_bb);
                    let v = emit_demote_load_before(func, pt, &storage)?;
                    reloaded_in_bb.insert(use_bb, v);
                    v
                };
                rewrite_inst_operand(func, use_iid, site, loaded);
            }
        }
    }

    let mut entry_blocks: Vec<BlockId> = analysis.funclets.iter().map(|f| f.entry_bb).collect();
    entry_blocks.sort_unstable_by_key(|b| b.raw());
    entry_blocks.dedup();
    for pad_bb in entry_blocks {
        let phis: Vec<InstId> = func
            .block_insts(pad_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            let phi_inst = func.insts[phi_id.index()];
            let phi_val = phi_inst.result;
            let ty = func.value_type(phi_val).unwrap_or(TypeId::VOID);
            if ty.is_void() || ty.is_token() {
                func.unlink_inst(phi_id);
                continue;
            }
            let storage = alloc_demote_storage(func, ty)?;
            for (pred_bb, in_val) in func.phi_incomings(&phi_inst) {
                emit_store_on_unwind_pred(func, pred_bb, &storage, in_val, &cs_phi_storage)?;
            }
            func.unlink_inst(phi_id);
            let insert_pt = first_body_inst_of(func, pad_bb);
            let loaded = emit_demote_load_before(func, insert_pt, &storage)?;
            replace_all_uses(func, phi_val, loaded);
        }
    }
    Ok(())
}

fn demote_catchret_phis(
    func: &mut Function,
    analysis: &mut SehAnalysis,
) -> Result<(), CodegenError> {
    if analysis.catch_ret_targets.is_empty() {
        return Ok(());
    }
    let mut targets: Vec<BlockId> = analysis.catch_ret_targets.iter().copied().collect();
    targets.sort_unstable_by_key(|b| b.raw());

    let mut invoke_split_blocks: FxHashMap<(BlockId, BlockId), BlockId> = FxHashMap::default();

    for target_bb in targets {
        let phis: Vec<InstId> = func
            .block_insts(target_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            let phi_inst = func.insts[phi_id.index()];
            let phi_val = phi_inst.result;
            let ty = func.value_type(phi_val).unwrap_or(TypeId::VOID);
            if ty.is_void() || ty.is_token() {
                func.unlink_inst(phi_id);
                continue;
            }
            let storage = alloc_demote_storage(func, ty)?;
            let incomings = func.phi_incomings(&phi_inst);
            for (pred_bb, in_val) in incomings {
                let store_bb = if let Some(&existing_split) =
                    invoke_split_blocks.get(&(pred_bb, target_bb))
                {
                    existing_split
                } else {
                    let term = func.blocks[pred_bb.index()].last_inst;
                    let needs_invoke_split = term.is_valid()
                        && func.insts[term.index()].op == Opcode::Invoke
                        && func
                            .inst_raw_operands(&func.insts[term.index()])
                            .first()
                            .copied()
                            == Some(target_bb.raw());
                    if needs_invoke_split {
                        let split_bb = func.create_block();
                        let pred_color = analysis.block_color[pred_bb.index()];
                        analysis.block_color.push(pred_color);

                        let (j_start, j_len) = func.push_operands(&[target_bb.raw()]);
                        func.append_inst(
                            split_bb,
                            Inst {
                                op: Opcode::Jump,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start: j_start,
                                ops_len: j_len,
                                aux: 0,
                            },
                        );

                        let mut ops = func.inst_raw_operands(&func.insts[term.index()]).to_vec();
                        ops[0] = split_bb.raw();
                        let (new_start, new_len) = func.push_operands(&ops);
                        func.insts[term.index()].ops_start = new_start;
                        func.insts[term.index()].ops_len = new_len;

                        invoke_split_blocks.insert((pred_bb, target_bb), split_bb);
                        split_bb
                    } else {
                        pred_bb
                    }
                };
                let store_term = func.blocks[store_bb.index()].last_inst;
                if store_term.is_valid() {
                    emit_demote_store_before(func, store_term, &storage, in_val)?;
                }
            }
            func.unlink_inst(phi_id);
            let insert_pt = first_body_inst_of(func, target_bb);
            let loaded = emit_demote_load_before(func, insert_pt, &storage)?;
            replace_all_uses(func, phi_val, loaded);
        }
    }
    Ok(())
}

fn demote_cross_scope_values(
    func: &mut Function,
    analysis: &SehAnalysis,
    scope_succs_map: &FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>>,
) -> Result<(), CodegenError> {
    let num_blocks = func.blocks.len();
    let (scope_catchret_live_in, reachable_from_catchret, common_resume_dom) =
        compute_all_scope_catchret_info(func, analysis, scope_succs_map);
    let def_info = build_value_def_info(func, analysis);

    struct PendingUse {
        inst_id: InstId,
        use_site: UseSite,
        val: ValueId,
        load_bb: BlockId,
        before_term: bool,
    }

    let mut pending_uses: Vec<PendingUse> = Vec::new();
    let mut vals_to_demote: FxHashSet<ValueId> = FxHashSet::default();
    let mut pure_vals_to_clone: FxHashSet<ValueId> = FxHashSet::default();

    for bb_idx in 0..num_blocks {
        let Some(use_color) = analysis.block_color[bb_idx] else {
            continue;
        };
        let use_bb = BlockId::from_usize(bb_idx);
        if analysis.catch_switches.contains_key(&use_bb) {
            continue;
        }
        if let Some(pad_val) = use_color
            && !analysis.funclet_by_pad.contains_key(&pad_val)
        {
            continue;
        }

        let inst_ids: Vec<InstId> = func.block_insts(use_bb).collect();
        for iid in inst_ids {
            let inst = func.insts[iid.index()];
            for (use_site, val, phi_pred) in iter_value_uses(func, &inst) {
                let Some(vm) = func.value_meta(val) else {
                    continue;
                };
                if vm.ty.is_void() || vm.ty.is_token() {
                    continue;
                }
                let info = def_info[val.index()];
                let cross_color = info.def_color != use_color;
                let same_def_block = match phi_pred {
                    Some(pbb) => pbb == info.raw_def_block || pbb == info.effective_def_block,
                    None => use_bb == info.effective_def_block,
                };
                let check_bb = phi_pred.unwrap_or(use_bb);
                let in_resume_region = reachable_from_catchret[use_bb.index()]
                    || reachable_from_catchret[check_bb.index()];
                let catchret_boundary = in_resume_region
                    && scope_catchret_live_in
                        .get(&use_color)
                        .is_some_and(|li| li.contains(&val))
                    && !same_def_block;
                if !cross_color && !catchret_boundary {
                    continue;
                }

                let is_pure =
                    info.def_inst
                        .is_some_and(|di| is_pure_cloneable(func.insts[di.index()].op));
                if is_pure {
                    pure_vals_to_clone.insert(val);
                } else {
                    vals_to_demote.insert(val);
                }

                let (mut load_bb, mut before_term) = match phi_pred {
                    Some(pbb) => (pbb, true),
                    None => (use_bb, false),
                };
                if !cross_color
                    && !is_pure
                    && let Some(resume_bb) = common_resume_dom[load_bb.index()]
                    && resume_bb != info.effective_def_block
                    && resume_bb != info.raw_def_block
                {
                    load_bb = resume_bb;
                    before_term = false;
                }
                pending_uses.push(PendingUse {
                    inst_id: iid,
                    use_site,
                    val,
                    load_bb,
                    before_term,
                });
            }
        }
    }

    if pending_uses.is_empty() {
        return Ok(());
    }

    let orig_first_body: Vec<InstId> = (0..num_blocks)
        .map(|bi| first_body_inst_of(func, BlockId::from_usize(bi)))
        .collect();

    let mut demote_slots: FxHashMap<ValueId, DemoteStorage> = FxHashMap::default();
    let mut sorted_demote: Vec<ValueId> = vals_to_demote.into_iter().collect();
    sorted_demote.sort_unstable_by_key(|v| v.raw());

    for val in sorted_demote {
        let ty = func.value_type(val).unwrap_or(TypeId::VOID);
        let storage = alloc_demote_storage(func, ty)?;
        let info = def_info[val.index()];

        match info.def_inst {
            None => {
                emit_demote_store_before(func, orig_first_body[0], &storage, val)?;
            }
            Some(di) => {
                let d_op = func.insts[di.index()].op;
                if d_op == Opcode::Phi {
                    emit_demote_store_before(
                        func,
                        orig_first_body[info.raw_def_block.index()],
                        &storage,
                        val,
                    )?;
                } else if d_op == Opcode::Invoke {
                    emit_demote_store_before(
                        func,
                        orig_first_body[info.effective_def_block.index()],
                        &storage,
                        val,
                    )?;
                } else {
                    let next = func.inst_links[di.index()].next;
                    if next.is_valid() {
                        emit_demote_store_before(func, next, &storage, val)?;
                    } else {
                        let term = func.blocks[info.raw_def_block.index()].last_inst;
                        emit_demote_store_before(func, term, &storage, val)?;
                    }
                }
            }
        }
        demote_slots.insert(val, storage);
    }

    let mut local_cache: FxHashMap<(ValueId, BlockId, bool), ValueId> = FxHashMap::default();
    for pu in pending_uses {
        let replacement = if let Some(&cached) =
            local_cache.get(&(pu.val, pu.load_bb, pu.before_term))
        {
            cached
        } else {
            let insert_pt = if pu.before_term {
                func.blocks[pu.load_bb.index()].last_inst
            } else {
                orig_first_body[pu.load_bb.index()]
            };
            let new_val = if pure_vals_to_clone.contains(&pu.val) {
                let def_iid = def_info[pu.val.index()]
                    .def_inst
                    .expect("pure cloneable value must have defining instruction");
                clone_pure_inst_before(func, def_iid, insert_pt)
            } else {
                let storage = &demote_slots[&pu.val];
                emit_demote_load_before(func, insert_pt, storage)?
            };
            local_cache.insert((pu.val, pu.load_bb, pu.before_term), new_val);
            new_val
        };

        rewrite_inst_operand(func, pu.inst_id, pu.use_site, replacement);
    }

    Ok(())
}
