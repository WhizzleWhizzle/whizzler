//! Windows x64 MSVC `__CxxFrameHandler3` SEH funclet outlining (`07-wz-x86_64.md` §4.3).
//!
//! Transforms a Win64 PE/COFF `wz_ir::Function` using MSVC SEH pads
//! (`CleanupPad`, `CatchPad`, `CatchSwitch`, `CleanupRet`, `CatchRet`, `Invoke`)
//! into:
//! - One parent [`CompiledFunction`] establishing `rbp == EstablisherFrame`
//!   (`frame_reg = RBP, frame_offset = 0`), initializing `UnwindHelp = -2i64`,
//!   and carrying a complete PE/COFF [`MsvcSehFuncInfo`] table in `.xdata`.
//! - Zero or more outlined [`CompiledFunclet`]s (`?dtor$N@0@<fn>` / `?catch$N@0@<fn>`)
//!   placed in `.text` with standalone `.pdata`/`.xdata` unwind records and
//!   parent stack-slot addressing via `[rbp + parent_slot_off]`.
//!
//! Zero `unsafe` code.

use std::collections::{HashMap, VecDeque};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, DataId, EhAux, Function, Inst, InstFlags, InstId, Opcode, StackSlot,
    TypeId, ValueFlags, ValueId,
};
use wz_obj::{
    MSVC_EH_MAGIC_NUMBER, MsvcHandlerType, MsvcIpToStateEntry, MsvcSehFuncInfo,
    MsvcTryBlockMapEntry, MsvcUnwindMapEntry, ObjSymbolId,
};
use wz_regalloc::{AllocOutput, RegallocOptions};
use wz_target::{CallingConv, ObjectFormat};

use crate::abi::AbiKind;
use crate::cfg::{CfgError, MBlockInfo, MachCfg, ir_succs};
use crate::emit::{EmitConfig, emit_function_detailed};
use crate::enc::regs::SymRef;
use crate::frame::FrameLayout;
use crate::isel::{ModuleInfo, SehLowerMode, lower_function_with_cfg};
use crate::unwind::attach_msvc_seh_func_info;
use crate::{CodegenError, CompiledFunclet, CompiledFunction, ModuleCtx, regs};

/// Active funclet color of a basic block (`None` = root parent function, `Some(pad)` = funclet).
type Color = Option<ValueId>;

/// Returns `true` if `func` should be compiled through the Win64 MSVC SEH outlining pipeline.
pub(crate) fn uses_msvc_seh(mi: &ModuleInfo<'_>, func: &Function) -> bool {
    if !mi.module.target.uses_msvc_seh() {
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
    /// Enclosing funclet index in `SehAnalysis::funclets` (`None` = root parent function).
    enclosing_funclet: Option<usize>,
    /// `true` if any reachable nested `CleanupPad`, `CatchPad`, or `CatchSwitch` has
    /// `parent_pad == Some(self.pad_val)`.
    has_nested_eh: bool,
    sym: SymRef,
    name: String,
    /// For `CleanupPad`: the unwind continuation recorded on `CleanupRet` (if any).
    cleanup_unwind_dest: Option<BlockId>,
    /// For `CatchPad`: distinct enclosing-color `CatchRet` target blocks.
    catch_ret_targets: Vec<BlockId>,
}

/// Complete SEH analysis result over a function prior to outlining.
struct SehAnalysis {
    block_color: Vec<Option<Color>>,
    catch_switches: FxHashMap<BlockId, CatchSwitchInfo>,
    /// All reachable outlined funclets (root and nested) in topological parent-before-child order.
    funclets: Vec<FuncletInfo>,
    /// Maps funclet entry block -> index in `funclets`.
    funclet_by_entry: FxHashMap<BlockId, usize>,
    /// Maps funclet pad token -> index in `funclets`.
    funclet_by_pad: FxHashMap<ValueId, usize>,
    /// All `CatchRet` target blocks across root and enclosing funclets.
    catch_ret_targets: FxHashSet<BlockId>,
}

/// Compiles one Win64 MSVC SEH function into its parent [`CompiledFunction`] plus all
/// outlined [`CompiledFunclet`]s (`?dtor$N` / `?catch$N`), including arbitrarily nested
/// `CleanupPad`/`CatchPad` funclets.
pub(crate) fn compile_seh_function(
    mi: &mut ModuleInfo<'_>,
    orig_func: &Function,
    ctx: &ModuleCtx<'_>,
    ra_opts: &RegallocOptions,
    alloc: &mut AllocOutput,
) -> Result<(CompiledFunction, Vec<CompiledFunclet>), CodegenError> {
    let mut func = orig_func.clone();

    // 1. Analyze funclet coloring (root + nested), CatchPad descriptors, and unwind chains.
    let mut analysis = analyze_seh(mi, &func)?;

    // 2. Build the multi-domain MSVC `__CxxFrameHandler3` state plan (Domain 0 = root parent
    //    + nested CatchPads; Domains 1.. = isolated Cleanup Sub-Domains for CleanupPads with
    //    nested EH).
    let mut eh_plan = build_eh_plan(mi, &func, &analysis)?;

    // 3. Scalarize cross-scope/EH-boundary pairs & hoist multi-result/InlineAsm-token
    //    `ExtractResult`s, then demote `CatchSwitch`/`CleanupPad`/`CatchPad` entry Phis,
    //    `CatchRet`-target Phis, and all cross-scope / `CatchRet`-live-in SSA values across
    //    root and every enclosing funclet scope.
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

    // 4. Compile the parent function first so all parent IR stack slot offsets and parent
    //    `CatchRet` continuation block byte offsets are finalized.
    let parent_succs = &scope_succs_map[&None];
    let parent_cfg = build_subgraph_cfg(&func, BlockId::new(0), parent_succs, true)?;
    let mut parent_lowered = lower_function_with_cfg(
        mi,
        &func,
        parent_cfg.clone(),
        Some(SehLowerMode::Parent {
            invoke_states: eh_plan.domains[0].invoke_states.clone(),
        }),
    )?;
    if func.meta.opt_level.is_optimized() {
        crate::vcode_hoist::hoist_loop_movabs(&mut parent_lowered.vcode);
    }
    parent_lowered.vcode.sink_spills = matches!(
        func.meta.opt_level,
        wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
    ) && !func.meta.cold;
    if parent_lowered.abi != AbiKind::Win64 {
        return Err(CodegenError::unsupported(
            "MSVC SEH with non-Win64 calling convention",
        ));
    }

    let parent_cc = parent_lowered.func_abi.calling_conv;
    let parent_env =
        regs::env_for_func(parent_lowered.abi, parent_cc, parent_lowered.features, true);
    wz_regalloc::allocate_into(&parent_lowered.vcode, &parent_env, ra_opts, alloc)
        .map_err(|e| CodegenError::new(format!("wz-x86_64 SEH parent regalloc failed: {e}")))?;

    let parent_clobbered =
        crate::collect_clobbered_callee_saved(&parent_lowered, alloc, parent_cc, true);

    // Collect every IR stack slot referenced by the parent VCode, any live block in `func`
    // (including outlined funclets), any SEH catch-object descriptor, or any Cleanup Sub-Domain
    // `UnwindHelp` slot.
    let mut used_ir_slots = parent_lowered
        .vcode
        .collect_used_ir_slots(alloc, func.slots.len());
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && let Some(&raw) = func.inst_raw_operands(&inst).first()
                && let Some(u) = used_ir_slots.get_mut(raw as usize)
            {
                *u = true;
            }
        }
    }
    for domain in &eh_plan.domains {
        if let Some(slot) = domain.unwind_help_slot
            && let Some(u) = used_ir_slots.get_mut(slot as usize)
        {
            *u = true;
        }
        for tb in &domain.try_blocks {
            for h in &tb.handlers {
                if let Some(slot) = h.catch_obj_slot
                    && let Some(u) = used_ir_slots.get_mut(slot as usize)
                {
                    *u = true;
                }
            }
        }
    }

    let parent_frame = FrameLayout::compute_seh_parent_used_with_cc(
        parent_cc,
        &func.slots,
        &used_ir_slots,
        &alloc.spill_slots,
        parent_clobbered,
        parent_lowered.has_calls,
        parent_lowered.max_out_stack,
    );
    let parent_unwind_help_off = match parent_frame.seh_kind {
        crate::frame::SehFrameKind::Parent { unwind_help_off } => unwind_help_off,
        _ => unreachable!("compute_seh_parent always produces SehFrameKind::Parent"),
    };
    let parent_emit_cfg = EmitConfig {
        format: ObjectFormat::Coff,
        pic: ctx.pic,
        features: parent_lowered.features,
        patchable_min_prefix: ctx.patchable_min_prefix,
        chkstk_sym: if parent_frame.needs_chkstk {
            Some(mi.chkstk_sym())
        } else {
            None
        },
        returns_wide_avx: parent_lowered.returns_wide_avx,
        emit_debug: ctx.emit_debug,
        opt_size: func.meta.opt_level.optimize_for_size(),
        external_const_pool: false,
    };
    let parent_details =
        emit_function_detailed(&parent_lowered.vcode, alloc, &parent_frame, &parent_emit_cfg)?;

    let mut parent_block_offsets: FxHashMap<BlockId, u32> = FxHashMap::default();
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if let Some(mb) = parent_cfg.map_block(bb) {
            parent_block_offsets.insert(bb, parent_details.block_offsets[mb as usize]);
        }
    }

    let parent_sym = mi.func_sym(func.id)?;
    let mut scope_block_offsets: FxHashMap<Color, FxHashMap<BlockId, u32>> = FxHashMap::default();
    scope_block_offsets.insert(None, parent_block_offsets);

    // 5. Compile all outlined funclets (`?dtor$N` / `?catch$N`) in topological parent-before-child
    //    order so every enclosing funclet's block offsets are ready before compiling nested
    //    child `CatchPad`s targeting `CatchRet` continuations inside it.
    let mut raw_funclets = Vec::with_capacity(analysis.funclets.len());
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
        let mut f_lowered = lower_function_with_cfg(
            mi,
            &func,
            f_cfg.clone(),
            Some(SehLowerMode::Funclet {
                pad_val: fi.pad_val,
                parent_sym: enclosing_sym,
                parent_block_offsets: enclosing_offsets,
            }),
        )?;
        if let Some((d_idx, _)) = eh_plan.funclet_domain[f_idx] {
            populate_funclet_invoke_states(
                &func,
                &mut f_lowered.vcode,
                &eh_plan.domains[d_idx].invoke_states,
            );
        }

        let f_env = regs::win64_env(f_lowered.features, true);
        wz_regalloc::allocate_into(&f_lowered.vcode, &f_env, ra_opts, alloc).map_err(|e| {
            CodegenError::new(format!(
                "wz-x86_64 SEH funclet `{}` regalloc failed: {e}",
                fi.name
            ))
        })?;

        let f_clobbered =
            crate::collect_clobbered_callee_saved(&f_lowered, alloc, CallingConv::Win64, false);

        let f_frame = FrameLayout::compute_seh_funclet(
            &parent_frame.ir_slot_offsets,
            &parent_frame.ir_slot_aligns,
            &alloc.spill_slots,
            f_clobbered,
            f_lowered.has_calls,
            f_lowered.max_out_stack,
        );
        // `[entry_rsp + 16]` (where EstablisherFrame `rdx` is homed) sits at
        // `[post_prolog_rsp + rsp_to_ret_addr + 16]`.
        let disp_frame = u32::try_from(f_frame.rsp_to_ret_addr + 16).map_err(|_| {
            CodegenError::new(format!(
                "wz-x86_64: negative funclet disp_frame for `{}`",
                fi.name
            ))
        })?;
        funclet_disp_frames.insert(f_idx, disp_frame);

        let f_emit_cfg = EmitConfig {
            format: ObjectFormat::Coff,
            pic: ctx.pic,
            features: f_lowered.features,
            patchable_min_prefix: 0,
            chkstk_sym: if f_frame.needs_chkstk {
                Some(mi.chkstk_sym())
            } else {
                None
            },
            returns_wide_avx: false,
            emit_debug: false,
            opt_size: func.meta.opt_level.optimize_for_size(),
            external_const_pool: false,
        };
        let f_details = emit_function_detailed(&f_lowered.vcode, alloc, &f_frame, &f_emit_cfg)?;

        let mut f_block_offsets: FxHashMap<BlockId, u32> = FxHashMap::default();
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            if let Some(mb) = f_cfg.map_block(bb) {
                f_block_offsets.insert(bb, f_details.block_offsets[mb as usize]);
            }
        }
        scope_block_offsets.insert(Some(fi.pad_val), f_block_offsets);

        raw_funclets.push((f_idx, f_details.emitted, f_details.invoke_spans));
    }

    // 6. Finalize every EH domain's `TryBlockMap` and `disp_unwind_help`, then attach
    //    `MsvcSehFuncInfo` + `__CxxFrameHandler3` to the parent and to every `CatchPad` or
    //    nested-EH `CleanupPad` funclet.
    let mut final_try_blocks: Vec<Vec<MsvcTryBlockMapEntry>> =
        Vec::with_capacity(eh_plan.domains.len());
    let mut domain_unwind_help_offs: Vec<i32> = Vec::with_capacity(eh_plan.domains.len());
    for domain in &eh_plan.domains {
        final_try_blocks.push(finalize_domain_try_blocks(
            &domain.try_blocks,
            &parent_frame,
            &funclet_disp_frames,
        )?);
        let uh_off = match domain.unwind_help_slot {
            None => parent_unwind_help_off,
            Some(slot) => parent_frame
                .ir_slot_offsets
                .get(slot as usize)
                .copied()
                .ok_or_else(|| {
                    CodegenError::new(format!(
                        "wz-x86_64: SEH Cleanup Sub-Domain UnwindHelp slot {slot} out of bounds"
                    ))
                })?,
        };
        domain_unwind_help_offs.push(uh_off);
    }

    let handler_sym = ObjSymbolId(mi.cxx_frame_handler3_sym().0);

    let mut compiled_funclets = Vec::with_capacity(raw_funclets.len());
    for (f_idx, mut f_emitted, f_invoke_spans) in raw_funclets {
        let fi = &analysis.funclets[f_idx];
        if let Some((d_idx, base_state)) = eh_plan.funclet_domain[f_idx] {
            let domain = &eh_plan.domains[d_idx];
            let f_ip_to_state = build_ip_to_state_map_with_base(&f_invoke_spans, base_state);
            let f_info = MsvcSehFuncInfo {
                magic_number: MSVC_EH_MAGIC_NUMBER,
                max_state: domain.unwind_map.len() as i32,
                unwind_map: domain.unwind_map.clone(),
                try_blocks: final_try_blocks[d_idx].clone(),
                ip_to_state: f_ip_to_state,
                disp_unwind_help: domain_unwind_help_offs[d_idx],
                eh_flags: 1, // FUNC_INFO_EHS
            };
            attach_msvc_seh_func_info(&mut f_emitted.unwind, handler_sym, f_info);
        }
        compiled_funclets.push(CompiledFunclet {
            sym: fi.sym,
            name: fi.name.clone(),
            bytes: f_emitted.bytes,
            relocs: f_emitted.relocs,
            align: f_emitted.align,
            unwind: f_emitted.unwind,
            // Place funclets in `.text` (matching LLVM's x64 MSVC SEH emission) so their
            // `.pdata` `RUNTIME_FUNCTION` records stay strictly RVA-monotonic within `.pdata`.
            // MSVC `link.exe` merges `.pdata` in `$`-suffix order without re-sorting entries
            // across `.text` vs `.text$x`, so emitting `.text$x` into plain `.pdata` would
            // corrupt `RtlLookupFunctionEntry` binary search.
            section_override: None,
        });
    }

    let root_domain = &eh_plan.domains[0];
    let ip_to_state = build_ip_to_state_map_with_base(&parent_details.invoke_spans, -1);
    let func_info = MsvcSehFuncInfo {
        magic_number: MSVC_EH_MAGIC_NUMBER,
        max_state: root_domain.unwind_map.len() as i32,
        unwind_map: root_domain.unwind_map.clone(),
        try_blocks: final_try_blocks[0].clone(),
        ip_to_state,
        disp_unwind_help: domain_unwind_help_offs[0],
        eh_flags: 1, // FUNC_INFO_EHS
    };

    let mut parent_emitted = parent_details.emitted;
    attach_msvc_seh_func_info(&mut parent_emitted.unwind, handler_sym, func_info);

    let parent_cf = CompiledFunction {
        func: func.id,
        bytes: parent_emitted.bytes,
        relocs: parent_emitted.relocs,
        align: parent_emitted.align,
        unwind: parent_emitted.unwind,
        inst_offsets: parent_emitted.inst_offsets,
    };

    Ok((parent_cf, compiled_funclets))
}

// =============================================================================
// 1. Funclet Coloring & Pad Analysis
// =============================================================================

fn analyze_seh(mi: &mut ModuleInfo<'_>, func: &Function) -> Result<SehAnalysis, CodegenError> {
    let num_blocks = func.blocks.len();
    if num_blocks == 0 {
        return Err(CodegenError::new("wz-x86_64: SEH function has no blocks".into()));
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
                        "Itanium LandingPad/Resume on Win64 MSVC SEH",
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
                            "wz-x86_64: invalid CatchSwitch EhAux index".into(),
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
                            CodegenError::new("wz-x86_64: CatchPad missing switch token".into())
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

    // BFS coloring mirroring `wz-ir/src/verify.rs`.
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
            Opcode::InlineAsmBr => {
                for t in func.terminator_succs(&last) {
                    visit(t, cur, &mut block_color, &mut queue);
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

    // Collect all reachable funclets (root and nested) in topological parent-before-child order.
    let (funclets, funclet_by_entry, funclet_by_pad, catch_ret_targets) =
        collect_reachable_funclets(
            mi,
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

/// Inspects `CatchPad` operands `[switch_tok, type_desc, adjectives, catch_obj_ptr]`
/// to extract the MSVC `HandlerType` descriptor fields.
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
// 2. Subgraph CFG Builder (EH state-machine planning lives in `seh_nested.rs`)
// =============================================================================

/// Builds a critical-edge-split, RPO-numbered [`MachCfg`] over a single color subgraph
/// starting at `entry`.
fn build_subgraph_cfg(
    f: &Function,
    entry: BlockId,
    custom_succs: &FxHashMap<BlockId, Vec<BlockId>>,
    split_invoke_phi_edges: bool,
) -> Result<MachCfg, CodegenError> {
    let n = f.blocks.len();
    if entry.index() >= n {
        return Err(CodegenError::from(CfgError::new(format!(
            "wz-x86_64: SEH subgraph entry {entry} out of range"
        ))));
    }

    // 1. Reachability DFS from `entry`.
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    let mut reach = vec![false; n];
    let mut stack = vec![entry];
    reach[entry.index()] = true;
    while let Some(b) = stack.pop() {
        let s = custom_succs.get(&b).cloned().unwrap_or_default();
        for &t in &s {
            if t.index() >= n {
                return Err(CodegenError::from(CfgError::new(format!(
                    "wz-x86_64: branch to out-of-range block {t:?}"
                ))));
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
        return Err(CodegenError::from(CfgError::new(
            "wz-x86_64: SEH subgraph entry block has predecessors",
        )));
    }

    // 2. Synthesize critical-edge split blocks. Also split multi-successor `Invoke -> normal`
    //    when `normal` starts with a `Phi` so `Invoke` result `FixedDefs` strictly precede `Phi`.
    let mut node_ir: Vec<Option<BlockId>> = (0..n).map(|b| Some(BlockId::from_usize(b))).collect();
    let mut node_cold: Vec<bool> = (0..n)
        .map(|b| {
            if b == entry.index() {
                return false;
            }
            if f.blocks[b].cold {
                return true;
            }
            let last = f.blocks[b].last_inst;
            last.is_valid()
                && matches!(
                    f.insts[last.index()].op,
                    Opcode::Unreachable | Opcode::Trap | Opcode::Resume
                )
        })
        .collect();
    // Propagate coldness within this color subgraph so panic/bounds-check `Invoke -> Unreachable`
    // and `< 1%` branch-weight blocks are marked cold and sunk out of hot loops.
    crate::cfg::propagate_cold_blocks(f, entry.index(), &reach, &succs, &ir_preds, &mut node_cold);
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
                node_cold.push(node_cold[b] || node_cold[t.index()]);
                node_succs.push(vec![t.index()]);
                id
            } else {
                t.index()
            };
            node_succs[b].push(tgt);
            edge_node.insert((b as u32, t.raw()), tgt);
        }
    }

    // 3. Iterative DFS reverse post-order from `entry`.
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
            cold: node_cold[node],
        })
        .collect();

    for i in 0..blocks.len() {
        let ss = blocks[i].succs.clone();
        for s in ss {
            blocks[s as usize].preds.push(i as u32);
        }
    }

    // Compute natural loop depths (so `wz-regalloc` weights inner loops properly), keep
    // loop bodies/backedges contiguous in RPO, and sink cold panic blocks to the function tail.
    // Safe for MSVC SEH because `pending_invoke_spans` binds labels directly around each emitted
    // `Invoke` instruction and `parent_block_offsets` resolves `CatchRet` targets via `map_block`.
    let mut remap: Vec<u32> = (0..blocks.len() as u32).collect();
    crate::cfg::optimize_rpo_layout_for_func(f, &mut blocks, &mut remap);

    let mut ir_to_m = vec![None; n];
    for (b, slot) in ir_to_m.iter_mut().enumerate() {
        if reach[b] {
            *slot = Some(remap[order[b] as usize]);
        }
    }

    let edge_target = edge_node
        .into_iter()
        .map(|(k, v)| (k, remap[order[v] as usize]))
        .collect();

    Ok(MachCfg {
        blocks,
        ir_to_m,
        edge_target,
        ir_preds,
    })
}

// =============================================================================
// 4. Cross-Scope & CatchRet-Boundary SSA Demotion
// =============================================================================

/// Demotes any `Phi` nodes in a `CatchRet` target block into parent stack slots so that
/// Demotes `Phi` nodes on `CatchSwitch`, `CleanupPad`, and `CatchPad` blocks into
/// parent stack slots. Because Windows MSVC `__CxxFrameHandler3` invokes funclets as
/// standalone functions (with zero incoming CFG edges), any `Phi` placed on an EH pad
/// (e.g. a `mem2reg`-promoted Rust drop flag) must store its incoming values before
/// each unwinding `Invoke`/`CleanupRet` and reload inside the using block.
fn demote_funclet_entry_phis(
    func: &mut Function,
    analysis: &SehAnalysis,
) -> Result<(), CodegenError> {
    // Collect all real (non-CatchSwitch) unwinding predecessors of each block.
    let mut ir_preds_map: Vec<Vec<BlockId>> = vec![Vec::new(); func.blocks.len()];
    for bi in 0..func.blocks.len() {
        let b = BlockId::from_usize(bi);
        if let Ok(succs) = ir_succs(func, b) {
            for s in succs {
                if s.index() < ir_preds_map.len() && !ir_preds_map[s.index()].contains(&b) {
                    ir_preds_map[s.index()].push(b);
                }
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

    // Order reachable `CatchSwitch` blocks topologically along `CatchSwitch -> CatchSwitch`
    // unwind edges so an inner/earlier `CatchSwitch` Phi is always demoted before any outer
    // `CatchSwitch` Phi that references it.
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
            if let Ok(succs) = ir_succs(func, b) {
                for s in succs {
                    if analysis.catch_switches.contains_key(&s) && !cs_visited.contains(&s) {
                        stack.push((s, false));
                    }
                }
            }
        }
    }
    cs_blocks.reverse();

    // 1. Demote any Phi on a `CatchSwitch` block (which has no executable body for a Load):
    //    store incoming values before unwinding predecessors and reload in each using block
    //    (or before `phi_pred`'s terminator for normal-block Phi uses; EH-pad Phi uses are
    //    deferred via `cs_phi_storage` and resolved when that EH-pad Phi is demoted).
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
                        // Deferred: this downstream EH-pad / CatchSwitch Phi will read
                        // `cs_phi_storage[&phi_val]` when it is demoted.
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

    // 2. Demote all Phi nodes on `CleanupPad` / `CatchPad` funclet entry blocks.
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

/// Demotes `Phi` nodes on `CatchRet` target blocks into parent stack slots so that
/// resuming from a catch funclet never depends on register-level incoming Phi edges.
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
                        // Split the `pred_bb -> target_bb` normal edge into a fresh continuation
                        // block so storing the `Invoke` return value happens after the call returns.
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

/// Demotes all cross-scope SSA values (and all values live-in to any `CatchRet` target in root
/// or any enclosing funclet) into parent stack slots, and clones pure rematerializable defs
/// (`Const*`, `AddrOfSlot`, `AddrOfGlobal`) locally into each using block.
fn demote_cross_scope_values(
    func: &mut Function,
    analysis: &SehAnalysis,
    scope_succs_map: &FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>>,
) -> Result<(), CodegenError> {
    let num_blocks = func.blocks.len();

    // 1. Compute exact `live_in` sets and shared resume common regions at `CatchRet` target
    //    blocks across root AND every enclosing funclet scope so `live_in[T]` in lowered `VCode`
    //    is guaranteed empty (zero `EdgeIn` moves can ever be bypassed on `CatchRet`!).
    let (scope_catchret_live_in, reachable_from_catchret, common_resume_dom) =
        compute_all_scope_catchret_info(func, analysis, scope_succs_map);

    // 2. Map every ValueId -> (def_color, raw_def_block, effective_def_block, def_inst_opt).
    let def_info = build_value_def_info(func, analysis);

    // 3. Scan every reachable block's instructions for cross-scope or catchret-boundary uses.
    struct PendingUse {
        inst_id: InstId,
        use_site: UseSite,
        val: ValueId,
        /// Block where reload/clone should be placed (for Phi: incoming predecessor block;
        /// otherwise: the using instruction's block).
        load_bb: BlockId,
        /// `true` if reload/clone must go right before `load_bb`'s terminator (Phi incoming).
        before_term: bool,
    }

    let mut pending_uses: Vec<PendingUse> = Vec::new();
    let mut vals_to_demote: FxHashSet<ValueId> = FxHashSet::default();
    let mut val_use_colors: FxHashMap<ValueId, FxHashSet<Color>> = FxHashMap::default();
    let mut pure_vals_to_clone: FxHashSet<ValueId> = FxHashSet::default();

    for bb_idx in 0..num_blocks {
        let Some(use_color) = analysis.block_color[bb_idx] else {
            continue;
        };
        let use_bb = BlockId::from_usize(bb_idx);
        if analysis.catch_switches.contains_key(&use_bb) {
            continue;
        }
        // Only inspect root parent blocks and outlined funclets.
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
                    val_use_colors.entry(val).or_default().insert(use_color);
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

    // Capture each block's original first body instruction BEFORE Step 4 inserts any stores so
    // Step 5 reloads are guaranteed to land strictly AFTER Step 4's block-entry stores.
    let orig_first_body: Vec<InstId> = (0..num_blocks)
        .map(|bi| first_body_inst_of(func, BlockId::from_usize(bi)))
        .collect();

    // 4. Allocate parent stack slots and insert stores immediately after each demoted value's def
    //    (or sunk right before cold root `Invoke`s when the value is only needed on cold unwinds).
    let mut demote_slots: FxHashMap<ValueId, DemoteStorage> = FxHashMap::default();
    let mut sorted_demote: Vec<ValueId> = vals_to_demote.into_iter().collect();
    sorted_demote.sort_unstable_by_key(|v| v.raw());
    let cold_invoke_sinks = plan_cold_invoke_demote_sinks(
        func,
        analysis,
        scope_succs_map,
        &def_info,
        &sorted_demote,
        &val_use_colors,
    );

    for val in sorted_demote {
        let ty = func.value_type(val).unwrap_or(TypeId::VOID);
        let storage = alloc_demote_storage(func, ty)?;
        let info = def_info[val.index()];

        if let Some(inv_bbs) = cold_invoke_sinks.get(&val) {
            for &ib in inv_bbs {
                let inv_term = func.blocks[ib.index()].last_inst;
                emit_demote_store_before(func, inv_term, &storage, val)?;
            }
            demote_slots.insert(val, storage);
            continue;
        }

        match info.def_inst {
            None => {
                // Function parameter: store at very start of entry block `bb0`.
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
                    // Store invoke return value at the start of its `normal` destination block.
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

    // 5. Materialize per-(val, load_bb, before_term) reloads or pure clones and rewrite uses.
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

#[path = "seh_demote.rs"]
mod seh_demote;
use seh_demote::*;

#[path = "seh_nested.rs"]
mod seh_nested;
use seh_nested::*;

#[cfg(test)]
mod seh_cfg_tests {
    use super::*;
    use wz_ir::{FunctionBuilder, FunctionMeta, ICmpPred, Module, Signature};
    use wz_target::TargetSpec;

    #[test]
    fn seh_subgraph_cfg_computes_loop_depth_and_sinks_panic_invoke() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let panic_sig = Signature::new(vec![], vec![], CallingConv::Win64);
        let panic_fn = m.declare_extern_func("panic_bounds", panic_sig);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Win64);
        let fid = m.define_function("seh_loop", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb_entry = f.create_block();
        let bb_hdr = f.create_block();
        let bb_panic = f.create_block();
        let bb_unreach = f.create_block();
        let bb_latch = f.create_block();
        let bb_exit = f.create_block();
        let bb_cleanup = f.create_block();
        let n = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb_entry);
        let zero = b.const_int(TypeId::I64, 0);
        b.jump(bb_hdr);

        b.switch_to_block(bb_hdr);
        let (i_phi, i) = b.phi(TypeId::I64, &[(bb_entry, zero)]);
        let oob = b.icmp(ICmpPred::Uge, i, n);
        b.branch(oob, bb_panic, bb_latch);

        b.switch_to_block(bb_panic);
        b.invoke(panic_fn, &[], TypeId::VOID, bb_unreach, bb_cleanup, None, None);
        b.switch_to_block(bb_unreach);
        b.unreachable();

        b.switch_to_block(bb_latch);
        let one = b.const_int(TypeId::I64, 1);
        let next_i = b.add(i, one);
        let cont = b.icmp(ICmpPred::Slt, next_i, n);
        b.branch(cont, bb_hdr, bb_exit);
        b.add_phi_incoming(i_phi, bb_latch, next_i);

        b.switch_to_block(bb_exit);
        b.ret(&[next_i]);

        b.switch_to_block(bb_cleanup);
        let (_, pad) = b.cleanup_pad(None, &[]);
        b.cleanup_ret(pad, None);

        let f_ref = m.defined_func(fid).unwrap();
        let mut succs: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
        succs.insert(bb_entry, vec![bb_hdr]);
        succs.insert(bb_hdr, vec![bb_panic, bb_latch]);
        succs.insert(bb_panic, vec![bb_unreach]);
        succs.insert(bb_unreach, vec![]);
        succs.insert(bb_latch, vec![bb_hdr, bb_exit]);
        succs.insert(bb_exit, vec![]);

        let cfg = build_subgraph_cfg(f_ref, bb_entry, &succs, true).unwrap();
        let m_hdr = cfg.map_block(bb_hdr).unwrap();
        let m_latch = cfg.map_block(bb_latch).unwrap();
        let m_exit = cfg.map_block(bb_exit).unwrap();
        let m_panic = cfg.map_block(bb_panic).unwrap();
        assert!(cfg.blocks[m_hdr as usize].loop_depth >= 1);
        assert!(cfg.blocks[m_latch as usize].loop_depth >= 1);
        assert!(cfg.blocks[m_panic as usize].cold);
        assert!(
            m_panic > m_exit,
            "cold panic invoke block ({m_panic}) should be sunk after loop exit ({m_exit})"
        );
    }

    #[test]
    fn seh_sinks_funclet_only_demotion_stores_into_cold_invoke_block() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut m = Module::new(target);
        let grow_fn = m.declare_extern_func(
            "grow_one",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Win64),
        );
        let drop_fn = m.declare_extern_func(
            "drop_val",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Win64),
        );
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I1, TypeId::PTR],
            vec![],
            CallingConv::Win64,
        );
        let fid = m.define_function("push_fast", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb_hot = f.create_block();
        let bb_cold = f.create_block();
        let bb_fast = f.create_block();
        let bb_cleanup = f.create_block();
        f.blocks[bb_cold.index()].cold = true;
        f.blocks[bb_cleanup.index()].cold = true;
        let (vec_p, need_grow, val_p) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);

        b.switch_to_block(bb_hot);
        let v = b.load(val_p, TypeId::I64, 8);
        b.branch(need_grow, bb_cold, bb_fast);

        b.switch_to_block(bb_cold);
        b.invoke(grow_fn, &[vec_p], TypeId::VOID, bb_fast, bb_cleanup, None, None);

        b.switch_to_block(bb_fast);
        b.store(vec_p, v, 8);
        b.ret(&[]);

        b.switch_to_block(bb_cleanup);
        let (_, pad) = b.cleanup_pad(None, &[]);
        b.call(drop_fn, &[v], TypeId::VOID, None, Some(pad));
        b.cleanup_ret(pad, None);

        let mut func = m.defined_func(fid).unwrap().clone();
        let func_syms = vec![SymRef(0), SymRef(1), SymRef(2)];
        let mut mi = ModuleInfo::new(&m, func_syms, vec![], vec![], 3);
        let analysis = analyze_seh(&mut mi, &func).expect("seh analysis");
        let mut scope_map: FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>> =
            FxHashMap::default();
        scope_map.insert(None, compute_scope_succs(&func, &analysis, None));
        for fi in &analysis.funclets {
            let col = Some(fi.pad_val);
            scope_map.insert(col, compute_scope_succs(&func, &analysis, col));
        }
        demote_cross_scope_values(&mut func, &analysis, &scope_map).expect("demote");

        let hot_stores = func
            .block_insts(bb_hot)
            .filter(|&id| func.insts[id.index()].op == Opcode::Store)
            .count();
        let cold_stores = func
            .block_insts(bb_cold)
            .filter(|&id| func.insts[id.index()].op == Opcode::Store)
            .count();
        assert_eq!(hot_stores, 0, "hot block must have zero SEH demotion stores");
        assert_eq!(cold_stores, 1, "cold invoke block must hold the sunk demotion store");
    }
}
