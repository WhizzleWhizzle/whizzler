//! Clean-room `CallingConv::Naked` instruction selection for `wz-x86_64`.
//!
//! Enforces the Rust `#[unsafe(naked)]` / `naked_asm!` contract:
//! - Emits zero incoming-parameter setup (`FixedDefs`, `InArg`, `sret`, or ABI extensions).
//! - Lowers only `Opcode::InlineAsm` (restricted to `const` / `sym` operands), trivial
//!   `Jump` / constant `Branch` control flow, zero-code metadata/constants, and `Return` /
//!   `Unreachable` terminators (suppressed during machine-code emission so zero compiler
//!   prologue, epilogue, `ret`, `ud2`, or patchable NOP padding is ever emitted).
//! - Fails closed with [`CodegenError::unsupported`] on any non-asm IR instruction, SEH,
//!   non-constant conditional branch, or register-allocated inline-asm operand.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{AsmOperandKind, BlockId, ConstData, Function, Inst, Opcode, ValueFlags, ValueId};
use wz_regalloc::Operand;
use wz_target::{CallingConv, X86_64Features};

use crate::CodegenError;
use crate::abi::plan_func_abi;
use crate::cfg::MachCfg;
use crate::vcode::{MBlock, MKind, VCode};

use super::{LowerCtx, LoweredFunc, ModuleInfo, SehLowerMode, ValRep};

/// Returns `true` if `func` is a `CallingConv::Naked` definition.
#[inline]
pub(super) fn is_naked_func(func: &Function) -> bool {
    func.meta.calling_conv == CallingConv::Naked || func.sig.calling_conv == CallingConv::Naked
}

/// Lowers a `CallingConv::Naked` function into a prologue-free, spill-free `VCode`.
pub(super) fn lower_naked_function(
    mi: &ModuleInfo<'_>,
    func: &Function,
    cfg: MachCfg,
    features: X86_64Features,
    seh: Option<SehLowerMode>,
) -> Result<LoweredFunc, CodegenError> {
    if seh.is_some() {
        return Err(CodegenError::unsupported("SEH in naked function"));
    }

    let mut func_abi = plan_func_abi(&mi.module.target, &func.sig)?;
    func_abi.calling_conv = CallingConv::Naked;
    let abi = func_abi.abi;

    // Walk reachable blocks from entry block 0 following `Jump` and trivial/constant `Branch`.
    // Because every visited block has out-degree <= 1 and entry block 0 has no predecessors
    // (already verified by `MachCfg::build`), the visit order is strictly valid RPO with zero
    // critical edges.
    let mut rpo_blocks: Vec<(BlockId, Option<BlockId>)> = Vec::new();
    let mut ir_to_mb: FxHashMap<BlockId, MBlock> = FxHashMap::default();
    let mut cur = Some(BlockId::new(0));
    while let Some(ir_bb) = cur {
        if ir_to_mb.contains_key(&ir_bb) {
            break;
        }
        let mb = rpo_blocks.len() as MBlock;
        ir_to_mb.insert(ir_bb, mb);
        let next = resolve_naked_succ(func, ir_bb)?;
        rpo_blocks.push((ir_bb, next));
        cur = next;
    }

    let mut ctx = LowerCtx {
        mi,
        func,
        cfg,
        vcode: VCode::new(),
        abi,
        features,
        func_abi,
        val_reps: vec![ValRep::None; func.values.len()],
        total_uses: vec![0; func.values.len()],
        mem_only_ptr_offsets: vec![false; func.values.len()],
        scalar_accessed_slots: None,
        sret_vreg: None,
        has_calls: false,
        max_out_stack: 0,
        has_inline_asm: false,
        has_dynamic_alloca: false,
        force_fp: false,
        returns_wide_avx: false,
        cur_ir_bb: BlockId::INVALID,
        cur_mblock: 0,
        fused_branch_cc: None,
        fused_branch_cc_pair: None,
        fused_select_conds: FxHashSet::default(),
        live_select_flags: None,
        live_overflow_flags: None,
        fp_cmp_mask_cache: FxHashMap::default(),
        sdiv_pow2_adj_cache: FxHashMap::default(),
        div_rem_cache: FxHashMap::default(),
        folded_cmp_loads: FxHashSet::default(),
        folded_fp_loads: FxHashSet::default(),
        folded_sext_loads: FxHashSet::default(),
        folded_trunc_stores: FxHashSet::default(),
        folded_rmw_mems: FxHashMap::default(),
        folded_rmw_loads: FxHashSet::default(),
        idom: Vec::new(),
        scaled_mul_cache: FxHashMap::default(),
        pending_carry: None,
        carry_vreg_ready: FxHashMap::default(),
        seh: None,
        pending_invoke_defs: FxHashMap::default(),
        pending_invoke_sret: FxHashMap::default(),
        split_lpad_phis: FxHashMap::default(),
        multi_results: FxHashMap::default(),
    };

    for (mb_idx, &(ir_bb, next_opt)) in rpo_blocks.iter().enumerate() {
        let mb = mb_idx as MBlock;
        let started = ctx.vcode.begin_block(0);
        debug_assert_eq!(started, mb);
        ctx.cur_ir_bb = ir_bb;
        ctx.cur_mblock = mb;

        for iid in func.block_insts(ir_bb) {
            let inst = func.insts[iid.index()];
            ctx.vcode.set_cur_ir_inst(Some(iid.raw()));
            match inst.op {
                Opcode::InlineAsm => {
                    lower_naked_inline_asm(&mut ctx, inst)?;
                }
                Opcode::Unreachable => {
                    ctx.vcode.push_inst(MKind::Ud2, &[]);
                }
                Opcode::Return => {
                    ctx.vcode.push_inst(MKind::Ret, &[]);
                }
                Opcode::Jump | Opcode::Branch => {
                    let target_ir = next_opt.ok_or_else(|| {
                        CodegenError::new(format!(
                            "wz-x86_64: missing resolved successor in naked block {ir_bb:?}"
                        ))
                    })?;
                    let target = ir_to_mb[&target_ir];
                    ctx.vcode.push_inst(MKind::Jmp { target }, &[]);
                }
                Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec => {
                    // Pure metadata / compile-time constants (e.g. dummy Return operand or
                    // constant Branch condition) emit zero machine instructions in naked functions.
                }
                other => {
                    return Err(CodegenError::unsupported(&format!(
                        "{} in naked function",
                        other.as_str()
                    )));
                }
            }
        }

        ctx.vcode.set_cur_ir_inst(None);
        if let Some(target_ir) = next_opt {
            let target = ir_to_mb[&target_ir];
            ctx.vcode.end_block(mb, &[target]);
        } else {
            ctx.vcode.end_block(mb, &[]);
        }
    }

    ctx.vcode.finalize_preds();

    Ok(LoweredFunc {
        vcode: ctx.vcode,
        abi: ctx.abi,
        features: ctx.features,
        has_calls: false,
        max_out_stack: 0,
        has_inline_asm: ctx.has_inline_asm,
        has_dynamic_alloca: false,
        force_fp: false,
        returns_wide_avx: false,
        func_abi: ctx.func_abi,
    })
}

fn lower_naked_inline_asm(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let asm = ctx
        .func
        .aux_asm
        .get(inst.aux as usize)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid InlineAsm index".to_owned()))?;
    for op in &asm.operands {
        match op {
            AsmOperandKind::Const(_) | AsmOperandKind::Sym(_) => {}
            _ => {
                return Err(CodegenError::unsupported(
                    "register operands in naked function inline asm",
                ));
            }
        }
    }

    let vregs_before = ctx.vcode.classes.len();
    let insts_before = ctx.vcode.insts.len();
    super::asm::lower_inline_asm(ctx, inst)?;

    // Naked `InlineAsm` carries only `const`/`sym` operands (zero SSA register operands).
    // Clear `noreturn` so emission never appends a trailing `ud2`, and strip synthetic
    // literal-register `EarlyClobber` guards and `CallClobberSet` so naked assembly can
    // freely touch every physical register (including scratch `r11` / `xmm15` and
    // callee-saved GPRs/XMMs) without triggering `wz-regalloc` fixed-register rejections.
    if ctx.vcode.insts.len() == insts_before + 1 {
        let mi = &mut ctx.vcode.insts[insts_before];
        if let MKind::InlineAsm(data) = &mut mi.kind {
            data.noreturn = false;
        }
        let ops_start = mi.ops_start as usize;
        let ops_end = ops_start + mi.ops_len as usize;
        let only_guards_or_clobbers = ctx.vcode.ops[ops_start..ops_end]
            .iter()
            .all(|o| matches!(o, Operand::EarlyClobber(..) | Operand::CallClobberSet(_)));
        if only_guards_or_clobbers && ops_end == ctx.vcode.ops.len() {
            ctx.vcode.ops.truncate(ops_start);
            mi.ops_len = 0;
            ctx.vcode.classes.truncate(vregs_before);
            ctx.vcode.remat.truncate(vregs_before);
            ctx.vcode.lea_remat.truncate(vregs_before);
        }
    }
    ctx.vcode.uses_wide_avx = false;
    Ok(())
}

fn resolve_naked_succ(func: &Function, bb: BlockId) -> Result<Option<BlockId>, CodegenError> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return Err(CodegenError::new(format!(
            "wz-x86_64: naked block {bb:?} has no terminator"
        )));
    }
    let term = func.insts[last.index()];
    let ops = func.inst_raw_operands(&term);
    match term.op {
        Opcode::Unreachable | Opcode::Return => Ok(None),
        Opcode::Jump => {
            let &raw = ops
                .first()
                .ok_or_else(|| CodegenError::new("wz-x86_64: jump missing target block".to_owned()))?;
            Ok(Some(BlockId::new(raw)))
        }
        Opcode::Branch => {
            if ops.len() < 3 {
                return Err(CodegenError::new(
                    "wz-x86_64: branch missing operands".to_owned(),
                ));
            }
            let cond = ValueId::new(ops[0]);
            let then_bb = BlockId::new(ops[1]);
            let else_bb = BlockId::new(ops[2]);
            if then_bb == else_bb {
                Ok(Some(then_bb))
            } else if let Some(val) = const_int_val_in(func, cond) {
                Ok(Some(if (val & 1) != 0 { then_bb } else { else_bb }))
            } else {
                Err(CodegenError::unsupported(
                    "non-constant conditional branch in naked function",
                ))
            }
        }
        other => Err(CodegenError::unsupported(&format!(
            "{} in naked function",
            other.as_str()
        ))),
    }
}

fn const_int_val_in(func: &Function, v: ValueId) -> Option<u128> {
    let vm = func.value_meta(v)?;
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(vm.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Int(val) => Some(*val),
            _ => None,
        },
        _ => None,
    }
}
