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
use wz_regalloc::{AllocOutput, RegClass, RegallocOptions};
use wz_target::ObjectFormat;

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
    if mi.module.target.object_format() != ObjectFormat::Coff {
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
    sym: SymRef,
    name: String,
    /// For `CleanupPad`: the unwind continuation recorded on `CleanupRet` (if any).
    cleanup_unwind_dest: Option<BlockId>,
    /// For `CatchPad`: distinct parent-color `CatchRet` target blocks.
    catch_ret_targets: Vec<BlockId>,
}

/// Complete SEH analysis result over a function prior to outlining.
struct SehAnalysis {
    block_color: Vec<Option<Color>>,
    catch_switches: FxHashMap<BlockId, CatchSwitchInfo>,
    /// Root-level (`parent_pad == None`) outlined funclets in deterministic order.
    funclets: Vec<FuncletInfo>,
    /// Maps funclet entry block -> index in `funclets`.
    funclet_by_entry: FxHashMap<BlockId, usize>,
    /// Maps funclet pad token -> index in `funclets`.
    funclet_by_pad: FxHashMap<ValueId, usize>,
    /// All parent-color `CatchRet` target blocks.
    catch_ret_targets: FxHashSet<BlockId>,
}

/// Compiles one Win64 MSVC SEH function into its parent [`CompiledFunction`] plus all
/// outlined [`CompiledFunclet`]s (`?dtor$N` / `?catch$N`).
pub(crate) fn compile_seh_function(
    mi: &mut ModuleInfo<'_>,
    orig_func: &Function,
    ctx: &ModuleCtx<'_>,
    ra_opts: &RegallocOptions,
    alloc: &mut AllocOutput,
) -> Result<(CompiledFunction, Vec<CompiledFunclet>), CodegenError> {
    let mut func = orig_func.clone();

    // 1. Analyze funclet coloring, CatchPad descriptors, and unwind chains.
    let mut analysis = analyze_seh(mi, &func)?;

    // 2. Build the MSVC `__CxxFrameHandler3` state tree (UnwindMap + TryBlock skeleton +
    //    per-block EH state lookup for parent `Invoke`s).
    let eh_plan = build_eh_state_plan(mi, &func, &analysis)?;

    // 3. Demote `CatchSwitch`/`CleanupPad`/`CatchPad` entry Phis and `CatchRet`-target Phis
    //    (which may split `Invoke -> CatchRet-target` normal edges), then compute parent-color
    //    subgraph successors (mapping `Invoke` -> `[normal, catchret_targets...]`) and demote
    //    all cross-scope / `CatchRet`-live-in SSA values.
    demote_funclet_entry_phis(&mut func, &analysis)?;
    demote_catchret_phis(&mut func, &mut analysis)?;
    let parent_succs = compute_parent_succs(&func, &analysis);
    demote_cross_scope_values(&mut func, &analysis, &parent_succs)?;

    // 4. Compile the parent function first so all parent IR stack slot offsets and parent
    //    `CatchRet` continuation block byte offsets are finalized.
    let parent_cfg = build_subgraph_cfg(&func, BlockId::new(0), &parent_succs, true)?;
    let parent_lowered = lower_function_with_cfg(
        mi,
        &func,
        parent_cfg.clone(),
        Some(SehLowerMode::Parent {
            invoke_states: eh_plan.invoke_states.clone(),
        }),
    )?;
    if parent_lowered.abi != AbiKind::Win64 {
        return Err(CodegenError::unsupported(
            "MSVC SEH with non-Win64 calling convention",
        ));
    }

    let parent_env = regs::win64_env(parent_lowered.features, true);
    wz_regalloc::allocate_into(&parent_lowered.vcode, &parent_env, ra_opts, alloc)
        .map_err(|e| CodegenError::new(format!("wz-x86_64 SEH parent regalloc failed: {e}")))?;

    let mut parent_clobbered = alloc.clobbered_callee_saved;
    if parent_lowered
        .vcode
        .classes
        .iter()
        .any(|c| matches!(c, RegClass::Vec128 | RegClass::Vec256 | RegClass::Vec512))
    {
        parent_clobbered.insert(regs::preg_xmm(regs::SCRATCH_VEC_IDX));
    }

    let parent_frame = FrameLayout::compute_seh_parent(
        &func.slots,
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

    // 5. Compile each root-level outlined funclet (`?dtor$N` / `?catch$N`).
    let mut compiled_funclets = Vec::with_capacity(analysis.funclets.len());
    let mut funclet_disp_frames: FxHashMap<usize, u32> = FxHashMap::default();

    for (f_idx, fi) in analysis.funclets.iter().enumerate() {
        let f_succs = compute_funclet_succs(&func, &analysis, fi.pad_val);
        let f_cfg = build_subgraph_cfg(&func, fi.entry_bb, &f_succs, false)?;
        let f_lowered = lower_function_with_cfg(
            mi,
            &func,
            f_cfg,
            Some(SehLowerMode::Funclet {
                pad_val: fi.pad_val,
                parent_sym,
                parent_block_offsets: parent_block_offsets.clone(),
            }),
        )?;

        let f_env = regs::win64_env(f_lowered.features, true);
        wz_regalloc::allocate_into(&f_lowered.vcode, &f_env, ra_opts, alloc).map_err(|e| {
            CodegenError::new(format!(
                "wz-x86_64 SEH funclet `{}` regalloc failed: {e}",
                fi.name
            ))
        })?;

        let mut f_clobbered = alloc.clobbered_callee_saved;
        if f_lowered
            .vcode
            .classes
            .iter()
            .any(|c| matches!(c, RegClass::Vec128 | RegClass::Vec256 | RegClass::Vec512))
        {
            f_clobbered.insert(regs::preg_xmm(regs::SCRATCH_VEC_IDX));
        }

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
        };
        let f_details = emit_function_detailed(&f_lowered.vcode, alloc, &f_frame, &f_emit_cfg)?;

        compiled_funclets.push(CompiledFunclet {
            sym: fi.sym,
            name: fi.name.clone(),
            bytes: f_details.emitted.bytes,
            relocs: f_details.emitted.relocs,
            align: f_details.emitted.align,
            unwind: f_details.emitted.unwind,
            // Place funclets in `.text` (matching LLVM's x64 MSVC SEH emission) so their
            // `.pdata` `RUNTIME_FUNCTION` records stay strictly RVA-monotonic within `.pdata`.
            // MSVC `link.exe` merges `.pdata` in `$`-suffix order without re-sorting entries
            // across `.text` vs `.text$x`, so emitting `.text$x` into plain `.pdata` would
            // corrupt `RtlLookupFunctionEntry` binary search.
            section_override: None,
        });
    }

    // 6. Finalize the parent's `MsvcSehFuncInfo` (`UnwindMap`, `TryBlockMap`, `IPtoStateMap`,
    //    `disp_unwind_help`, `eh_flags`) and attach `__CxxFrameHandler3`.
    let try_blocks = eh_plan
        .try_blocks
        .into_iter()
        .map(|tb| {
            let handlers = tb
                .handlers
                .into_iter()
                .map(|h| {
                    let disp_frame = funclet_disp_frames.get(&h.funclet_idx).copied().unwrap_or(0);
                    let catch_obj_disp = match h.catch_obj_slot {
                        Some(slot) => parent_frame
                            .ir_slot_offsets
                            .get(slot as usize)
                            .copied()
                            .ok_or_else(|| {
                                CodegenError::new(format!(
                                    "wz-x86_64: CatchPad catch object slot {slot} out of bounds"
                                ))
                            })?,
                        None => 0,
                    };
                    Ok(MsvcHandlerType {
                        adjectives: h.adjectives,
                        type_desc: h.type_desc,
                        catch_obj_disp,
                        catch_handler: h.catch_handler,
                        disp_frame,
                    })
                })
                .collect::<Result<Vec<_>, CodegenError>>()?;
            Ok(MsvcTryBlockMapEntry {
                try_low: tb.try_low,
                try_high: tb.try_high,
                catch_high: tb.catch_high,
                handlers,
            })
        })
        .collect::<Result<Vec<_>, CodegenError>>()?;

    let ip_to_state = build_ip_to_state_map(&parent_details.invoke_spans);
    let func_info = MsvcSehFuncInfo {
        magic_number: MSVC_EH_MAGIC_NUMBER,
        max_state: eh_plan.unwind_map.len() as i32,
        unwind_map: eh_plan.unwind_map,
        try_blocks,
        ip_to_state,
        disp_unwind_help: parent_unwind_help_off,
        eh_flags: 1, // FUNC_INFO_EHS
    };

    let mut parent_emitted = parent_details.emitted;
    let handler_sym = ObjSymbolId(mi.cxx_frame_handler3_sym().0);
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
                        "Itanium LandingPad/Resume on Win64 COFF",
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

    // Collect reachable root-level (`parent_pad == None`) funclets in deterministic BlockId order.
    let mut funclets: Vec<FuncletInfo> = Vec::new();
    let mut funclet_by_entry: FxHashMap<BlockId, usize> = FxHashMap::default();
    let mut funclet_by_pad: FxHashMap<ValueId, usize> = FxHashMap::default();
    let safe_fn_name = func.name.replace('\0', "_");

    for bb_idx in 0..num_blocks {
        let bb = BlockId::from_usize(bb_idx);
        let Some(Some(pad_val)) = block_color[bb_idx] else {
            continue;
        };
        let Some(&(entry_bb, is_catch, catch_desc)) = pad_entry_info.get(&pad_val) else {
            continue;
        };
        if entry_bb != bb {
            continue;
        }
        let parent_pad = pad_parent.get(&pad_val).copied().flatten();
        if let Some(parent_tok) = parent_pad {
            // Nested pad inside a funclet: only allow nested terminate pads whose parent is a
            // `CleanupPad` (unwinding out of a destructor funclet aborts via `__CxxFrameHandler3`).
            // Fail closed for any nested pad inside a `CatchPad` or any non-terminate nested pad
            // containing `CleanupRet`/`CatchRet`.
            let parent_is_cleanup = pad_entry_info
                .get(&parent_tok)
                .is_some_and(|&(_, parent_is_catch, _)| !parent_is_catch);
            if !parent_is_cleanup {
                return Err(CodegenError::unsupported(
                    "nested SEH pad inside CatchPad funclet",
                ));
            }
            for (b2, &c2) in block_color.iter().enumerate() {
                if c2 == Some(Some(pad_val)) {
                    let last_id = func.blocks[b2].last_inst;
                    if last_id.is_valid()
                        && matches!(
                            func.insts[last_id.index()].op,
                            Opcode::CleanupRet | Opcode::CatchRet
                        )
                    {
                        return Err(CodegenError::unsupported(
                            "non-terminate nested SEH pad inside funclet",
                        ));
                    }
                }
            }
            continue;
        }

        let idx = funclets.len();
        let sym = mi.alloc_sym();
        let name = if is_catch {
            format!("?catch${idx}@0@{safe_fn_name}")
        } else {
            format!("?dtor${idx}@0@{safe_fn_name}")
        };
        funclets.push(FuncletInfo {
            pad_val,
            entry_bb,
            is_catch,
            catch_desc,
            parent_pad,
            sym,
            name,
            cleanup_unwind_dest: None,
            catch_ret_targets: Vec::new(),
        });
        funclet_by_entry.insert(entry_bb, idx);
        funclet_by_pad.insert(pad_val, idx);
    }

    // Record `CleanupRet` unwind destinations and `CatchRet` targets for every root-level funclet.
    let mut catch_ret_targets: FxHashSet<BlockId> = FxHashSet::default();
    for (bb_idx, &col) in block_color.iter().enumerate() {
        let Some(Some(pad_val)) = col else {
            continue;
        };
        let Some(&f_idx) = funclet_by_pad.get(&pad_val) else {
            continue;
        };
        let last_id = func.blocks[bb_idx].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let ops = func.inst_raw_operands(&last);
        match last.op {
            Opcode::CleanupRet if last.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
                if let Some(&u_raw) = ops.get(1) {
                    funclets[f_idx].cleanup_unwind_dest = Some(BlockId::new(u_raw));
                }
            }
            Opcode::CatchRet => {
                if let Some(&t_raw) = ops.get(1) {
                    let target = BlockId::new(t_raw);
                    if !funclets[f_idx].catch_ret_targets.contains(&target) {
                        funclets[f_idx].catch_ret_targets.push(target);
                    }
                    catch_ret_targets.insert(target);
                }
            }
            _ => {}
        }
    }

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
// 2. MSVC `__CxxFrameHandler3` State Machine Plan
// =============================================================================

struct PendingHandler {
    adjectives: u32,
    type_desc: Option<ObjSymbolId>,
    catch_obj_slot: Option<u32>,
    catch_handler: ObjSymbolId,
    funclet_idx: usize,
}

struct PendingTryBlock {
    try_low: i32,
    try_high: i32,
    catch_high: i32,
    handlers: Vec<PendingHandler>,
}

struct EhStatePlan {
    unwind_map: Vec<MsvcUnwindMapEntry>,
    try_blocks: Vec<PendingTryBlock>,
    /// Maps each parent IR block ending in `Invoke` to its MSVC EH state.
    invoke_states: FxHashMap<BlockId, i32>,
}

/// Builds the MSVC `__CxxFrameHandler3` `UnwindMap` and `TryBlockMap` tree in topological
/// parent-before-child DFS order (guaranteeing `to_state < state`, contiguous `[try_low, try_high]`
/// ranges, and inner-before-outer `TryBlockMap` ordering).
fn build_eh_state_plan(
    mi: &ModuleInfo<'_>,
    func: &Function,
    analysis: &SehAnalysis,
) -> Result<EhStatePlan, CodegenError> {
    // Collect all reachable root-level EH target blocks (`CleanupPad` entries and `CatchSwitch`es)
    // and their unwind parent link (`None` => base state `-1`).
    let mut eh_nodes: Vec<BlockId> = Vec::new();
    let mut unwind_parent: FxHashMap<BlockId, Option<BlockId>> = FxHashMap::default();
    let mut is_catch_switch: FxHashSet<BlockId> = FxHashSet::default();

    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if analysis.block_color[bb_idx].is_none() {
            continue;
        }
        if let Some(cs) = analysis.catch_switches.get(&bb)
            && cs.parent_pad.is_none()
        {
            eh_nodes.push(bb);
            unwind_parent.insert(bb, cs.unwind_dest);
            is_catch_switch.insert(bb);
        } else if let Some(&f_idx) = analysis.funclet_by_entry.get(&bb) {
            let fi = &analysis.funclets[f_idx];
            if !fi.is_catch && fi.parent_pad.is_none() {
                eh_nodes.push(bb);
                unwind_parent.insert(bb, fi.cleanup_unwind_dest);
            }
        }
    }

    // Build children adjacency list for the unwind tree.
    let mut children: FxHashMap<Option<BlockId>, Vec<BlockId>> = FxHashMap::default();
    for &node in &eh_nodes {
        let p = unwind_parent.get(&node).copied().flatten();
        children.entry(p).or_default().push(node);
    }

    let mut unwind_map: Vec<MsvcUnwindMapEntry> = Vec::new();
    let mut try_blocks: Vec<PendingTryBlock> = Vec::new();
    let mut block_state: FxHashMap<BlockId, i32> = FxHashMap::default();

    #[allow(clippy::too_many_arguments)]
    fn dfs_assign(
        node: BlockId,
        parent_state: i32,
        mi: &ModuleInfo<'_>,
        analysis: &SehAnalysis,
        is_catch_switch: &FxHashSet<BlockId>,
        children: &FxHashMap<Option<BlockId>, Vec<BlockId>>,
        unwind_map: &mut Vec<MsvcUnwindMapEntry>,
        try_blocks: &mut Vec<PendingTryBlock>,
        block_state: &mut FxHashMap<BlockId, i32>,
    ) -> Result<(), CodegenError> {
        if is_catch_switch.contains(&node) {
            let try_low = unwind_map.len() as i32;
            unwind_map.push(MsvcUnwindMapEntry {
                to_state: parent_state,
                action: None,
            });
            block_state.insert(node, try_low);

            if let Some(kids) = children.get(&Some(node)) {
                for &child in kids {
                    dfs_assign(
                        child,
                        try_low,
                        mi,
                        analysis,
                        is_catch_switch,
                        children,
                        unwind_map,
                        try_blocks,
                        block_state,
                    )?;
                }
            }

            let try_high = unwind_map.len() as i32 - 1;
            let catch_state = unwind_map.len() as i32;
            unwind_map.push(MsvcUnwindMapEntry {
                to_state: parent_state,
                action: None,
            });
            let catch_high = catch_state;

            let cs = &analysis.catch_switches[&node];
            let mut handlers = Vec::with_capacity(cs.handlers.len());
            for &hbb in &cs.handlers {
                let &f_idx = analysis.funclet_by_entry.get(&hbb).ok_or_else(|| {
                    CodegenError::new(format!(
                        "wz-x86_64: CatchSwitch handler {hbb} has no outlined CatchPad funclet"
                    ))
                })?;
                let fi = &analysis.funclets[f_idx];
                let desc = fi.catch_desc.unwrap_or(CatchPadDesc {
                    type_desc: None,
                    adjectives: 0x40,
                    catch_obj_slot: None,
                });
                let type_desc = match desc.type_desc {
                    Some(did) => {
                        let (sym, _) = mi.data_sym(did)?;
                        Some(ObjSymbolId(sym.0))
                    }
                    None => None,
                };
                handlers.push(PendingHandler {
                    adjectives: desc.adjectives,
                    type_desc,
                    catch_obj_slot: desc.catch_obj_slot,
                    catch_handler: ObjSymbolId(fi.sym.0),
                    funclet_idx: f_idx,
                });
            }

            // Push inner try blocks first (already pushed by child recursion), then outer.
            try_blocks.push(PendingTryBlock {
                try_low,
                try_high,
                catch_high,
                handlers,
            });
        } else {
            let state = unwind_map.len() as i32;
            let &f_idx = analysis.funclet_by_entry.get(&node).ok_or_else(|| {
                CodegenError::new(format!(
                    "wz-x86_64: CleanupPad block {node} missing outlined funclet"
                ))
            })?;
            let action_sym = ObjSymbolId(analysis.funclets[f_idx].sym.0);
            unwind_map.push(MsvcUnwindMapEntry {
                to_state: parent_state,
                action: Some(action_sym),
            });
            block_state.insert(node, state);

            if let Some(kids) = children.get(&Some(node)) {
                for &child in kids {
                    dfs_assign(
                        child,
                        state,
                        mi,
                        analysis,
                        is_catch_switch,
                        children,
                        unwind_map,
                        try_blocks,
                        block_state,
                    )?;
                }
            }
        }
        Ok(())
    }

    if let Some(roots) = children.get(&None) {
        for &root in roots {
            dfs_assign(
                root,
                -1,
                mi,
                analysis,
                &is_catch_switch,
                &children,
                &mut unwind_map,
                &mut try_blocks,
                &mut block_state,
            )?;
        }
    }

    // Map every parent-color `Invoke` block to the EH state of its unwind destination.
    let mut invoke_states: FxHashMap<BlockId, i32> = FxHashMap::default();
    for bb_idx in 0..func.blocks.len() {
        if analysis.block_color[bb_idx] != Some(None) {
            continue;
        }
        let bb = BlockId::from_usize(bb_idx);
        let last_id = func.blocks[bb_idx].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        if last.op == Opcode::Invoke {
            let ops = func.inst_raw_operands(&last);
            if let Some(&u_raw) = ops.get(1) {
                let unwind_bb = BlockId::new(u_raw);
                let state = block_state.get(&unwind_bb).copied().unwrap_or(-1);
                invoke_states.insert(bb, state);
            }
        }
    }

    Ok(EhStatePlan {
        unwind_map,
        try_blocks,
        invoke_states,
    })
}

/// Builds a sorted, coalesced MSVC `IPtoStateMap` from resolved `(start_off, end_off, state)`
/// invoke call-site spans.
fn build_ip_to_state_map(invoke_spans: &[(u32, u32, i32)]) -> Vec<MsvcIpToStateEntry> {
    // Shift each invoke span's start by +1 byte so a non-invoke `call` immediately preceding
    // this invoke (whose return address equals `s`) is strictly excluded from `[s + 1, e)` under
    // `__CxxFrameHandler3::StateFromIp`. Every x86-64 `call` is >= 2 bytes and followed by a
    // 1-byte NOP before `e`, so both `call_end - 1` and `call_end` stay strictly inside `[s + 1, e)`.
    let mut spans: Vec<(u32, u32, i32)> = invoke_spans
        .iter()
        .copied()
        .filter_map(|(s, e, st)| {
            let shifted_start = s.saturating_add(1);
            (e > shifted_start && st >= 0).then_some((shifted_start, e, st))
        })
        .collect();
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));

    let mut out = vec![MsvcIpToStateEntry {
        ip_offset: 0,
        state: -1,
    }];

    for (start_off, end_off, state) in spans {
        if let Some(last) = out.last_mut() {
            if last.ip_offset == start_off {
                last.state = state;
                if out.len() >= 2 && out[out.len() - 2].state == state {
                    out.pop();
                }
            } else if last.state != state {
                out.push(MsvcIpToStateEntry {
                    ip_offset: start_off,
                    state,
                });
            }
        }
        out.push(MsvcIpToStateEntry {
            ip_offset: end_off,
            state: -1,
        });
    }
    out
}

// =============================================================================
// 3. Subgraph Successors & CFG Builder
// =============================================================================

/// Collects all distinct parent-color `CatchRet` target blocks reachable by unwinding into `unwind_bb`.
fn collect_catchret_targets_for_unwind(
    unwind_bb: BlockId,
    analysis: &SehAnalysis,
) -> Vec<BlockId> {
    let mut out = Vec::new();
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut cur = Some(unwind_bb);
    while let Some(bb) = cur {
        if !visited.insert(bb) {
            break;
        }
        if let Some(cs) = analysis.catch_switches.get(&bb) {
            for &hbb in &cs.handlers {
                if let Some(&f_idx) = analysis.funclet_by_entry.get(&hbb) {
                    for &t in &analysis.funclets[f_idx].catch_ret_targets {
                        if !out.contains(&t) {
                            out.push(t);
                        }
                    }
                }
            }
            cur = cs.unwind_dest;
        } else if let Some(&f_idx) = analysis.funclet_by_entry.get(&bb) {
            cur = analysis.funclets[f_idx].cleanup_unwind_dest;
        } else {
            break;
        }
    }
    out
}

fn compute_parent_succs(
    func: &Function,
    analysis: &SehAnalysis,
) -> FxHashMap<BlockId, Vec<BlockId>> {
    let mut map: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    for bb_idx in 0..func.blocks.len() {
        if analysis.block_color[bb_idx] != Some(None) {
            continue;
        }
        let bb = BlockId::from_usize(bb_idx);
        if analysis.catch_switches.contains_key(&bb) {
            continue;
        }
        let last_id = func.blocks[bb_idx].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let succs = match last.op {
            Opcode::Invoke => {
                let ops = func.inst_raw_operands(&last);
                let normal_bb = BlockId::new(ops[0]);
                let unwind_bb = BlockId::new(ops[1]);
                let mut v = vec![normal_bb];
                for t in collect_catchret_targets_for_unwind(unwind_bb, analysis) {
                    if !v.contains(&t) {
                        v.push(t);
                    }
                }
                v
            }
            _ => ir_succs(func, bb).unwrap_or_default(),
        };
        map.insert(bb, succs);
    }
    map
}

fn compute_funclet_succs(
    func: &Function,
    analysis: &SehAnalysis,
    pad_val: ValueId,
) -> FxHashMap<BlockId, Vec<BlockId>> {
    let mut map: FxHashMap<BlockId, Vec<BlockId>> = FxHashMap::default();
    for bb_idx in 0..func.blocks.len() {
        if analysis.block_color[bb_idx] != Some(Some(pad_val)) {
            continue;
        }
        let bb = BlockId::from_usize(bb_idx);
        let last_id = func.blocks[bb_idx].last_inst;
        if last_id.is_invalid() {
            continue;
        }
        let last = func.insts[last_id.index()];
        let succs = match last.op {
            Opcode::CleanupRet | Opcode::CatchRet => Vec::new(),
            Opcode::Invoke => {
                let ops = func.inst_raw_operands(&last);
                vec![BlockId::new(ops[0])]
            }
            _ => ir_succs(func, bb)
                .unwrap_or_default()
                .into_iter()
                .filter(|t| analysis.block_color[t.index()] == Some(Some(pad_val)))
                .collect(),
        };
        map.insert(bb, succs);
    }
    map
}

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
            cold: node_ir[node].is_some_and(|b| f.blocks[b.index()].cold),
        })
        .collect();

    for i in 0..blocks.len() {
        let ss = blocks[i].succs.clone();
        for s in ss {
            blocks[s as usize].preds.push(i as u32);
        }
    }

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

    // Order `CatchSwitch` blocks topologically along `CatchSwitch -> CatchSwitch` unwind edges
    // so an inner/earlier `CatchSwitch` Phi is always demoted before any outer `CatchSwitch` Phi
    // that references it.
    let mut cs_raw: Vec<BlockId> = analysis.catch_switches.keys().copied().collect();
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

/// Demotes all cross-scope SSA values (and all parent values live-in to any `CatchRet` target)
/// into parent stack slots, and clones pure rematerializable defs (`Const*`, `AddrOfSlot`,
/// `AddrOfGlobal`) locally into each using block.
fn demote_cross_scope_values(
    func: &mut Function,
    analysis: &SehAnalysis,
    parent_succs: &FxHashMap<BlockId, Vec<BlockId>>,
) -> Result<(), CodegenError> {
    let num_blocks = func.blocks.len();

    // 1. Compute exact `live_in` sets at `CatchRet` target blocks over the parent CFG so that
    //    `live_in[T]` in the lowered parent `VCode` is guaranteed empty (zero `EdgeIn` moves
    //    can ever be bypassed when `__CxxFrameHandler3` jumps directly to `T`!).
    let catchret_live_in = compute_catchret_live_ins(func, analysis, parent_succs);

    // 2. Map every ValueId -> (def_color, raw_def_block, effective_def_block, def_inst_opt).
    //    For `Opcode::Invoke`, the result is defined upon entering `normal_bb`, so
    //    `effective_def_block` is `normal_bb` while `raw_def_block` is `invoke_bb`.
    let mut def_info: Vec<(Color, BlockId, BlockId, Option<InstId>)> =
        vec![(None, BlockId::new(0), BlockId::new(0), None); func.values.len()];
    for (vi, vm) in func.values.iter().enumerate() {
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            def_info[vi] = (None, BlockId::new(0), BlockId::new(0), None);
        } else {
            let iid = InstId::new(vm.def);
            if let Some(link) = func.inst_links.get(iid.index())
                && link.block.is_valid()
            {
                let bb = link.block;
                let inst = func.insts[iid.index()];
                let effective_bb = if inst.op == Opcode::Invoke {
                    func.inst_raw_operands(&inst)
                        .first()
                        .copied()
                        .map(BlockId::new)
                        .unwrap_or(bb)
                } else {
                    bb
                };
                let col = analysis.block_color[effective_bb.index()].flatten();
                def_info[vi] = (col, bb, effective_bb, Some(iid));
            }
        }
    }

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
    let mut pure_vals_to_clone: FxHashSet<ValueId> = FxHashSet::default();

    for bb_idx in 0..num_blocks {
        let Some(use_color) = analysis.block_color[bb_idx] else {
            continue;
        };
        let use_bb = BlockId::from_usize(bb_idx);
        if analysis.catch_switches.contains_key(&use_bb) {
            continue;
        }
        // Only inspect root-level parent blocks and root-level outlined funclets.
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
                let (def_color, raw_def_block, effective_def_block, def_inst) =
                    def_info[val.index()];
                let cross_color = def_color != use_color;
                let same_def_block = match phi_pred {
                    Some(pbb) => pbb == raw_def_block || pbb == effective_def_block,
                    None => use_bb == effective_def_block,
                };
                let catchret_boundary =
                    use_color.is_none() && catchret_live_in.contains(&val) && !same_def_block;
                if !cross_color && !catchret_boundary {
                    continue;
                }

                let is_pure =
                    def_inst.is_some_and(|di| is_pure_cloneable(func.insts[di.index()].op));
                if is_pure {
                    pure_vals_to_clone.insert(val);
                } else {
                    vals_to_demote.insert(val);
                }

                let (load_bb, before_term) = match phi_pred {
                    Some(pbb) => (pbb, true),
                    None => (use_bb, false),
                };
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

    // 4. Allocate parent stack slots and insert stores immediately after each demoted value's def.
    let mut demote_slots: FxHashMap<ValueId, DemoteStorage> = FxHashMap::default();
    let mut sorted_demote: Vec<ValueId> = vals_to_demote.into_iter().collect();
    sorted_demote.sort_unstable_by_key(|v| v.raw());

    for val in sorted_demote {
        let ty = func.value_type(val).unwrap_or(TypeId::VOID);
        let storage = alloc_demote_storage(func, ty)?;
        let (_, raw_def_block, effective_def_block, def_inst) = def_info[val.index()];

        match def_inst {
            None => {
                // Function parameter: store at very start of entry block `bb0`.
                emit_demote_store_before(func, orig_first_body[0], &storage, val)?;
            }
            Some(di) => {
                let d_op = func.insts[di.index()].op;
                if d_op == Opcode::Phi {
                    emit_demote_store_before(
                        func,
                        orig_first_body[raw_def_block.index()],
                        &storage,
                        val,
                    )?;
                } else if d_op == Opcode::Invoke {
                    // Store invoke return value at the start of its `normal` destination block.
                    emit_demote_store_before(
                        func,
                        orig_first_body[effective_def_block.index()],
                        &storage,
                        val,
                    )?;
                } else {
                    let next = func.inst_links[di.index()].next;
                    if next.is_valid() {
                        emit_demote_store_before(func, next, &storage, val)?;
                    } else {
                        let term = func.blocks[raw_def_block.index()].last_inst;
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
                    .3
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

fn compute_catchret_live_ins(
    func: &Function,
    analysis: &SehAnalysis,
    parent_succs: &FxHashMap<BlockId, Vec<BlockId>>,
) -> FxHashSet<ValueId> {
    if analysis.catch_ret_targets.is_empty() {
        return FxHashSet::default();
    }

    let parent_blocks: Vec<BlockId> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&bb| {
            analysis.block_color[bb.index()] == Some(None)
                && !analysis.catch_switches.contains_key(&bb)
        })
        .collect();

    let mut defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut phi_defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut uses: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut phi_edge_uses: FxHashMap<(BlockId, BlockId), Vec<ValueId>> = FxHashMap::default();

    for &bb in &parent_blocks {
        let mut b_defs = FxHashSet::default();
        let mut b_pdefs = FxHashSet::default();
        let mut b_uses = FxHashSet::default();
        if bb == BlockId::new(0) {
            for &p in &func.params {
                b_defs.insert(p);
            }
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                for (pred, v) in func.phi_incomings(&inst) {
                    phi_edge_uses.entry((pred, bb)).or_default().push(v);
                }
                if inst.result.is_valid() {
                    b_pdefs.insert(inst.result);
                    b_defs.insert(inst.result);
                }
            } else {
                for (_, v, _) in iter_value_uses(func, &inst) {
                    if !b_defs.contains(&v) {
                        b_uses.insert(v);
                    }
                }
                if inst.result.is_valid() {
                    b_defs.insert(inst.result);
                }
            }
        }
        defs.insert(bb, b_defs);
        phi_defs.insert(bb, b_pdefs);
        uses.insert(bb, b_uses);
    }

    let mut live_in: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    for &bb in &parent_blocks {
        live_in.insert(bb, uses[&bb].clone());
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bb in parent_blocks.iter().rev() {
            let mut new_in = uses[&bb].clone();
            let b_defs = &defs[&bb];
            if let Some(succs) = parent_succs.get(&bb) {
                for &s in succs {
                    if let Some(s_in) = live_in.get(&s) {
                        let s_pdefs = &phi_defs[&s];
                        for &v in s_in {
                            if !s_pdefs.contains(&v) && !b_defs.contains(&v) {
                                new_in.insert(v);
                            }
                        }
                    }
                    if let Some(p_uses) = phi_edge_uses.get(&(bb, s)) {
                        for &v in p_uses {
                            if !b_defs.contains(&v) {
                                new_in.insert(v);
                            }
                        }
                    }
                }
            }
            let cur = live_in.get_mut(&bb).unwrap();
            if new_in.len() != cur.len() || new_in.iter().any(|v| !cur.contains(v)) {
                *cur = new_in;
                changed = true;
            }
        }
    }

    let mut result = FxHashSet::default();
    for &t in &analysis.catch_ret_targets {
        if let Some(li) = live_in.get(&t) {
            result.extend(li.iter().copied());
        }
    }
    result
}

#[derive(Clone, Debug)]
struct DemoteStorage {
    slot: u32,
    ty: TypeId,
    align: u32,
}

fn scalar_size_align(ty: TypeId) -> Result<(u32, u32), CodegenError> {
    match ty {
        TypeId::I1 | TypeId::I8 => Ok((1, 1)),
        TypeId::I16 => Ok((2, 2)),
        TypeId::I32 | TypeId::F32 => Ok((4, 4)),
        TypeId::I64 | TypeId::F64 | TypeId::PTR => Ok((8, 8)),
        TypeId::I128 => Ok((16, 16)),
        other => {
            if let Some((w, _, _)) = other.vec_info() {
                match w {
                    wz_ir::VecWidth::V128 => Ok((16, 16)),
                    wz_ir::VecWidth::V256 => Ok((32, 32)),
                    wz_ir::VecWidth::V512 => Ok((64, 64)),
                }
            } else {
                Err(CodegenError::unsupported(&format!(
                    "cross-scope SEH demotion of type {other}"
                )))
            }
        }
    }
}

fn alloc_demote_storage(func: &mut Function, ty: TypeId) -> Result<DemoteStorage, CodegenError> {
    if ty.pair_elements().is_some() {
        return Err(CodegenError::unsupported(&format!(
            "cross-scope SEH demotion of pair type {ty}"
        )));
    }
    let (sz, al) = scalar_size_align(ty)?;
    let slot = func.slots.len() as u32;
    func.slots.push(StackSlot::new(sz, al));
    Ok(DemoteStorage {
        slot,
        ty,
        align: al,
    })
}

fn emit_demote_store_before(
    func: &mut Function,
    before: InstId,
    storage: &DemoteStorage,
    val: ValueId,
) -> Result<(), CodegenError> {
    let ptr = insert_addr_of_slot_before(func, before, storage.slot);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), storage.align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Ok(())
}

fn emit_demote_load_before(
    func: &mut Function,
    before: InstId,
    storage: &DemoteStorage,
) -> Result<ValueId, CodegenError> {
    let ptr = insert_addr_of_slot_before(func, before, storage.slot);
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), storage.ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), storage.align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Ok(vid)
}

fn insert_addr_of_slot_before(func: &mut Function, before: InstId, slot: u32) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), TypeId::PTR, ValueFlags::NON_NULL);
    let (ops_start, ops_len) = func.push_operands(&[slot]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::AddrOfSlot,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    vid
}

fn clone_pure_inst_before(func: &mut Function, orig_iid: InstId, before: InstId) -> ValueId {
    let orig = func.insts[orig_iid.index()];
    let orig_meta = func.values[orig.result.index()];
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), orig_meta.ty, orig_meta.flags);
    let (ops_start, ops_len) = if matches!(
        orig.op,
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec
    ) {
        // `ops_start` indexes `func.aux_consts` directly; `ops_len == 0`.
        (orig.ops_start, orig.ops_len)
    } else {
        let words = func.inst_raw_operands(&orig).to_vec();
        func.push_operands(&words)
    };
    func.insert_inst_before(
        before,
        Inst {
            op: orig.op,
            flags: orig.flags,
            result: vid,
            ops_start,
            ops_len,
            aux: orig.aux,
        },
    );
    vid
}

fn first_body_inst_of(func: &Function, bb: BlockId) -> InstId {
    for iid in func.block_insts(bb) {
        let op = func.insts[iid.index()].op;
        if !matches!(op, Opcode::Phi | Opcode::CleanupPad | Opcode::CatchPad) {
            return iid;
        }
    }
    func.blocks[bb.index()].last_inst
}

fn is_pure_cloneable(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
    )
}

#[derive(Copy, Clone, Debug)]
enum UseSite {
    RawOp(usize),
    InlineAsmOp(usize),
}

/// Yields `(use_site, ValueId, optional_phi_pred_block)` for every SSA value use in `inst`.
fn iter_value_uses(func: &Function, inst: &Inst) -> Vec<(UseSite, ValueId, Option<BlockId>)> {
    let ops = func.inst_raw_operands(inst);
    let mut out = Vec::new();
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::LandingPad
        | Opcode::CatchSwitch
        | Opcode::CleanupPad
        | Opcode::CatchPad
        | Opcode::CatchRet
        | Opcode::CleanupRet => {}
        Opcode::InlineAsm => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for (idx, op) in asm.operands.iter().enumerate() {
                    match *op {
                        AsmOperandKind::In { value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), value, None));
                        }
                        AsmOperandKind::InOut { in_value, .. }
                        | AsmOperandKind::InLateOut { in_value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), in_value, None));
                        }
                        _ => {}
                    }
                }
            }
        }
        Opcode::Phi => {
            let mut i = 0;
            while i + 1 < ops.len() {
                out.push((
                    UseSite::RawOp(i + 1),
                    ValueId::new(ops[i + 1]),
                    Some(BlockId::new(ops[i])),
                ));
                i += 2;
            }
        }
        Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w), None));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w), None));
            }
            if let Some(&w) = ops.get(1) {
                out.push((UseSite::RawOp(1), ValueId::new(w), None));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for (idx, &w) in ops.iter().enumerate().take(3) {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
        Opcode::Invoke => {
            for (idx, &w) in ops.iter().enumerate().skip(2) {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
        _ => {
            for (idx, &w) in ops.iter().enumerate() {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
    }
    out
}

fn rewrite_inst_operand(func: &mut Function, iid: InstId, site: UseSite, new_val: ValueId) {
    match site {
        UseSite::RawOp(op_index) => {
            let mut words = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
            if op_index < words.len() {
                words[op_index] = new_val.raw();
                let (ops_start, ops_len) = func.push_operands(&words);
                func.insts[iid.index()].ops_start = ops_start;
                func.insts[iid.index()].ops_len = ops_len;
            }
        }
        UseSite::InlineAsmOp(asm_op_idx) => {
            let aux = func.insts[iid.index()].aux as usize;
            if let Some(asm) = func.aux_asm.get_mut(aux)
                && let Some(op) = asm.operands.get_mut(asm_op_idx)
            {
                match op {
                    AsmOperandKind::In { value, .. } => *value = new_val,
                    AsmOperandKind::InOut { in_value, .. }
                    | AsmOperandKind::InLateOut { in_value, .. } => *in_value = new_val,
                    _ => {}
                }
            }
        }
    }
}

fn replace_all_uses(func: &mut Function, old: ValueId, new_val: ValueId) {
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        let inst_ids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in inst_ids {
            let inst = func.insts[iid.index()];
            let matches: Vec<UseSite> = iter_value_uses(func, &inst)
                .into_iter()
                .filter_map(|(site, v, _)| if v == old { Some(site) } else { None })
                .collect();
            for site in matches {
                rewrite_inst_operand(func, iid, site, new_val);
            }
        }
    }
}
