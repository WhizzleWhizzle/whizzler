//! SSA instruction builder (`WzBuilder`) implementing `BuilderMethods` and
//! `StaticBuilderMethods` for lowering Rust MIR directly into verified `wz-ir`.

use std::ops::Deref;

use rustc_abi::{Align, BackendRepr, HasDataLayout, Scalar, Size, TargetDataLayout, WrappingRange};
use rustc_ast::expand::typetree::FncTree;
use rustc_codegen_ssa::MemFlags;
use rustc_codegen_ssa::common::{
    AtomicRmwBinOp, IntPredicate, RealPredicate, SynchronizationScope,
};
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceRef;
use rustc_codegen_ssa::traits::{
    BackendTypes, BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods,
    LayoutTypeCodegenMethods, OverflowOp, ReturnSlot, StaticBuilderMethods,
};
use rustc_hir::def_id::DefId;
use rustc_middle::middle::codegen_fn_attrs::{CodegenFnAttrFlags, CodegenFnAttrs};
use rustc_middle::ty::layout::{
    FnAbiError, FnAbiOfHelpers, FnAbiRequest, HasTyCtxt, HasTypingEnv, LayoutError,
    LayoutOfHelpers, TyAndLayout,
};
use rustc_middle::ty::{AtomicOrdering, Instance, Ty, TyCtxt, TypingEnv};
use rustc_span::Span;
use rustc_target::callconv::FnAbi;
use rustc_target::spec::{HasTargetSpec, PanicStrategy, Target};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, AtomicOrder, BlockId, CallData, CallTarget, ConstData,
    EhAux, EhClause, FuncId, GlobalRef, ICmpPred, Inst, InstFlags, InstId, Opcode, ShuffleMask,
    Signature, StackSlot, SwitchData, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, Os};

use crate::abi::to_ir_align;
use crate::cx::{HoistedConstKey, WzCodegenCx, align_up};
use crate::repr::{
    AggTypeDef, ConstDef, RetAbi, WzBasicBlock, WzDebugLoc, WzDebugScope, WzDebugVar, WzFnSig,
    WzFunclet, WzType, WzValue,
};
use crate::rustc_compat::{
    atomic_order_from_rustc, atomic_rmw_op_from_rustc, fcmp_pred_from_rustc, icmp_pred_from_rustc,
};

/// SSA instruction builder for a single function within [`WzCodegenCx`].
pub struct WzBuilder<'a, 'tcx> {
    pub cx: &'a WzCodegenCx<'tcx>,
    pub func: FuncId,
    pub block: BlockId,
    pub cur_span: Span,
    pub cur_dbg_loc: Option<WzDebugLoc>,
}

impl<'a, 'tcx> Deref for WzBuilder<'a, 'tcx> {
    type Target = WzCodegenCx<'tcx>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.cx
    }
}

impl<'a, 'tcx> BackendTypes for WzBuilder<'a, 'tcx> {
    type Function = FuncId;
    type BasicBlock = WzBasicBlock;
    type Funclet = WzFunclet;
    type Value = WzValue;
    type Type = WzType;
    type FunctionSignature = WzFnSig;
    type DIScope = WzDebugScope;
    type DILocation = WzDebugLoc;
    type DIVariable = WzDebugVar;
}

impl<'a, 'tcx> HasTyCtxt<'tcx> for WzBuilder<'a, 'tcx> {
    fn tcx(&self) -> TyCtxt<'tcx> {
        self.cx.tcx
    }
}

impl<'a, 'tcx> HasTypingEnv<'tcx> for WzBuilder<'a, 'tcx> {
    fn typing_env(&self) -> TypingEnv<'tcx> {
        self.cx.typing_env()
    }
}

impl<'a, 'tcx> HasDataLayout for WzBuilder<'a, 'tcx> {
    fn data_layout(&self) -> &TargetDataLayout {
        self.cx.data_layout()
    }
}

impl<'a, 'tcx> HasTargetSpec for WzBuilder<'a, 'tcx> {
    fn target_spec(&self) -> &Target {
        self.cx.target_spec()
    }
}

impl<'a, 'tcx> LayoutOfHelpers<'tcx> for WzBuilder<'a, 'tcx> {
    type LayoutOfResult = TyAndLayout<'tcx>;

    fn handle_layout_err(&self, err: LayoutError<'tcx>, span: Span, ty: Ty<'tcx>) -> ! {
        self.cx.handle_layout_err(err, span, ty)
    }
}

impl<'a, 'tcx> FnAbiOfHelpers<'tcx> for WzBuilder<'a, 'tcx> {
    type FnAbiOfResult = &'tcx FnAbi<'tcx, Ty<'tcx>>;

    fn handle_fn_abi_err(
        &self,
        err: FnAbiError<'tcx>,
        span: Span,
        fn_abi_request: FnAbiRequest<'tcx>,
    ) -> ! {
        self.cx.handle_fn_abi_err(err, span, fn_abi_request)
    }
}

impl<'a, 'tcx> StaticBuilderMethods for WzBuilder<'a, 'tcx> {
    fn get_static(&mut self, def_id: DefId) -> Self::Value {
        let did = self.cx.get_or_declare_static(def_id);
        self.cx
            .state
            .borrow_mut()
            .intern_const(ConstDef::GlobalAddr {
                gref: GlobalRef::Data(did),
                offset: 0,
            })
    }
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
    /// Resolves the current writable block under an already-held `ModuleState` borrow,
    /// redirecting trailing dead instructions to a detached unreachable block so no block
    /// ever violates `wz-ir`'s terminator-last invariant.
    #[inline]
    fn writable_block_in(
        st: &mut crate::cx::ModuleState,
        func_id: FuncId,
        block: &mut BlockId,
    ) -> BlockId {
        let cur_bb = *block;
        let is_terminated = {
            let func = st.module.defined_func(func_id).expect("defined func");
            let last = func.blocks[cur_bb.index()].last_inst;
            last.is_valid() && func.insts[last.index()].op.is_terminator()
        };
        if is_terminated {
            let need_new = match st.func_build[&func_id].dead_sink_bb {
                Some(sink) => {
                    let f = st.module.defined_func(func_id).unwrap();
                    let l = f.blocks[sink.index()].last_inst;
                    l.is_valid() && f.insts[l.index()].op.is_terminator()
                }
                None => true,
            };
            if need_new {
                let sink = st
                    .module
                    .defined_func_mut(func_id)
                    .unwrap()
                    .create_block();
                st.func_build.get_mut(&func_id).unwrap().dead_sink_bb = Some(sink);
                *block = sink;
            } else {
                *block = st.func_build[&func_id].dead_sink_bb.unwrap();
            }
        }
        *block
    }

    /// Looks up a `likely`/`unlikely`/`expect` boolean outcome hint attached to `start`
    /// (peeling direct `Trunc`/`ZExt`/`Bitcast`/`Not`, boolean `Xor(_, 1)`, and `ICmp`
    /// comparisons against `0`/`1`). Returns `Some(true)` if `start` is expected to evaluate
    /// true/nonzero (`2000:1`) or `Some(false)` if expected false/zero (`1:2000`).
    fn lookup_branch_hint(&self, start: ValueId) -> Option<bool> {
        let st = self.cx.state.borrow();
        let fb = st.func_build.get(&self.func)?;
        if fb.branch_hints.is_empty() {
            return None;
        }
        let func = st.module.defined_func(self.func)?;
        let const_int_val = |v: ValueId| -> Option<u128> {
            let meta = func.value_meta(v)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = func.insts.get(meta.def as usize)?;
            match inst.op {
                Opcode::ConstZero => Some(0),
                Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
                    ConstData::Int(bits) => Some(*bits),
                    _ => None,
                },
                _ => None,
            }
        };

        let mut cur = start;
        let mut invert = false;
        for _ in 0..8 {
            if let Some(&expected) = fb.branch_hints.get(&cur) {
                return Some(expected ^ invert);
            }
            let meta = func.value_meta(cur)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = func.insts.get(meta.def as usize)?;
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::Trunc | Opcode::ZExt | Opcode::Bitcast => {
                    cur = ValueId::new(*ops.first()?);
                }
                Opcode::Not if meta.ty == TypeId::I1 => {
                    invert = !invert;
                    cur = ValueId::new(*ops.first()?);
                }
                Opcode::Xor if ops.len() >= 2 => {
                    let a = ValueId::new(ops[0]);
                    let b = ValueId::new(ops[1]);
                    if const_int_val(b) == Some(1) {
                        invert = !invert;
                        cur = a;
                    } else if const_int_val(a) == Some(1) {
                        invert = !invert;
                        cur = b;
                    } else {
                        return None;
                    }
                }
                Opcode::ICmp if ops.len() >= 2 => {
                    let pred = ICmpPred::from_u16(inst.aux)?;
                    let a = ValueId::new(ops[0]);
                    let b = ValueId::new(ops[1]);
                    let (var, imm) = if let Some(c) = const_int_val(b) {
                        (a, c)
                    } else if let Some(c) = const_int_val(a) {
                        (b, c)
                    } else {
                        return None;
                    };
                    match (pred, imm) {
                        (ICmpPred::Ne, 0) | (ICmpPred::Eq, 1) => {
                            cur = var;
                        }
                        (ICmpPred::Eq, 0) | (ICmpPred::Ne, 1) => {
                            invert = !invert;
                            cur = var;
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        None
    }

    pub fn writable_block(&mut self) -> BlockId {
        let mut st = self.cx.state.borrow_mut();
        Self::writable_block_in(&mut st, self.func, &mut self.block)
    }

    /// Returns `true` if `v` is an interned compile-time `undef` / `poison` constant.
    pub fn is_undef_or_poison_const(&self, v: WzValue) -> bool {
        let WzValue::Const(cid) = v else {
            return false;
        };
        matches!(
            self.cx.state.borrow().consts.get(cid.0 as usize),
            Some(ConstDef::Undef(_) | ConstDef::Poison(_))
        )
    }

    /// Returns `true` if `v` is statically known to be entirely `undef` / `poison`:
    /// either an interned undef/poison constant, or an SSA value of the current
    /// function defined directly by a `ConstUndef` / `ConstPoison` instruction.
    pub fn is_undef_or_poison_value(&self, v: WzValue) -> bool {
        if self.is_undef_or_poison_const(v) {
            return true;
        }
        let WzValue::Ssa { func, val, .. } = v else {
            return false;
        };
        if func != self.func {
            return false;
        }
        let st = self.cx.state.borrow();
        let Some(f) = st.module.defined_func(func) else {
            return false;
        };
        let Some(meta) = f.value_meta(val) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        matches!(
            f.insts.get(meta.def as usize).map(|i| i.op),
            Some(Opcode::ConstUndef | Opcode::ConstPoison)
        )
    }

    /// Materializes `v` for an ABI boundary (call argument, return value, packed
    /// cast value). A statically all-`undef`/`poison` scalar (e.g. the unused
    /// payload half of `E::A` passed as a scalar pair) is replaced by zero of the
    /// same type: any concrete value refines `undef`, and the callee/caller may
    /// spill it to memory, where a store of an undefined value is rejected by the
    /// `wz-ir` interpreter. Aggregate-typed values are materialized unchanged.
    fn materialize_abi_ir(&mut self, v: WzValue) -> ValueId {
        if self.is_undef_or_poison_value(v)
            && let WzType::Ir(ty) = self.cx.val_ty(v)
            && !ty.is_pair()
            && ty != TypeId::VOID
        {
            return self.hoist_const_zero(ty);
        }
        self.materialize_ir(v)
    }

    /// Records the current debug location (if any) for `inst` under an already-held
    /// `ModuleState` borrow. Every anchored `InstId` is recorded into the dense per-function
    /// table so exact `InstId -> WzDebugLoc` lookup in line-table emission never drops
    /// anchors after non-emitting IR instructions or inherits across unanchored gaps.
    #[inline]
    fn record_inst_dbg_loc_in(&self, st: &mut crate::cx::ModuleState, inst: InstId) {
        if self.cx.record_ir_dbg_anchors
            && let Some(loc) = self.cur_dbg_loc
            && loc.0 != 0
        {
            if !self.cx.debug_line_tables_only() {
                st.debug.record_inst_loc(self.func, inst, loc);
            } else {
                st.debug.record_inst_loc_indexed(self.func, inst, loc);
            }
        }
    }

    /// Emits a value-producing `wz-ir` instruction into the current writable block.
    pub fn emit_val(
        &mut self,
        op: Opcode,
        flags: InstFlags,
        ty: TypeId,
        val_flags: ValueFlags,
        words: &[u32],
        aux: u16,
    ) -> (InstId, ValueId) {
        let mut st = self.cx.state.borrow_mut();
        let bb = Self::writable_block_in(&mut st, self.func, &mut self.block);
        let func = st.module.defined_func_mut(self.func).expect("defined func");
        let inst_id = InstId::from_usize(func.insts.len());
        let val_id = func.alloc_value(inst_id.raw(), ty, val_flags);
        let (ops_start, ops_len) = func.push_operands(words);
        let actual = func.append_inst(
            bb,
            Inst {
                op,
                flags,
                result: val_id,
                ops_start,
                ops_len,
                aux,
            },
        );
        debug_assert_eq!(actual, inst_id);
        self.record_inst_dbg_loc_in(&mut st, actual);
        (actual, val_id)
    }

    /// Emits a void `wz-ir` instruction into the current writable block.
    pub fn emit_void(&mut self, op: Opcode, flags: InstFlags, words: &[u32], aux: u16) -> InstId {
        let mut st = self.cx.state.borrow_mut();
        let bb = Self::writable_block_in(&mut st, self.func, &mut self.block);
        let func = st.module.defined_func_mut(self.func).expect("defined func");
        let (ops_start, ops_len) = func.push_operands(words);
        let inst = func.append_inst(
            bb,
            Inst {
                op,
                flags,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux,
            },
        );
        if !matches!(op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            self.record_inst_dbg_loc_in(&mut st, inst);
        }
        inst
    }

    /// Emits a value-producing `wz-ir` instruction into the current writable block (convenience).
    #[inline]
    pub fn emit_inst(
        &mut self,
        op: Opcode,
        ty: TypeId,
        words: &[u32],
        aux: u16,
        flags: InstFlags,
    ) -> ValueId {
        self.emit_val(op, flags, ty, ValueFlags::NONE, words, aux).1
    }

    /// Emits a void `wz-ir` instruction into the current writable block (convenience).
    #[inline]
    pub fn emit_void_inst(&mut self, op: Opcode, words: &[u32], aux: u16, flags: InstFlags) {
        self.emit_void(op, flags, words, aux);
    }

    /// Materializes `v` and coerces it to the expected native `wz-ir` scalar/vector type.
    pub fn ensure_scalar(&mut self, v: WzValue, expected: TypeId) -> ValueId {
        let raw = self.materialize_ir(v);
        self.coerce_ir_value(raw, expected)
    }

    /// Coerces an integer `ValueId` from `from` to `to` with explicit signedness.
    pub fn coerce_int_width(
        &mut self,
        v: ValueId,
        from: TypeId,
        to: TypeId,
        signed: bool,
    ) -> ValueId {
        if from == to {
            return v;
        }
        if let (Some(sb), Some(db)) = (from.int_bits(), to.int_bits()) {
            if db > sb {
                let op = if signed { Opcode::SExt } else { Opcode::ZExt };
                return self.emit_inst(op, to, &[v.raw()], 0, InstFlags::NONE);
            }
            if db < sb {
                return self.emit_inst(Opcode::Trunc, to, &[v.raw()], 0, InstFlags::NONE);
            }
        }
        self.coerce_ir_value(v, to)
    }

    /// Hoists an integer constant of type `ty` into `bb0`.
    pub fn hoist_const_int(&mut self, ty: TypeId, bits: u64) -> ValueId {
        self.cx
            .state
            .borrow_mut()
            .materialize_hoisted_const(self.func, HoistedConstKey::Int(ty, u128::from(bits)))
    }

    /// Hoists an `I128` constant into `bb0`.
    pub fn hoist_const_i128(&mut self, bits: u128) -> ValueId {
        self.cx
            .state
            .borrow_mut()
            .materialize_hoisted_const(self.func, HoistedConstKey::Int(TypeId::I128, bits))
    }

    /// Hoists a zero constant of type `ty` into `bb0`.
    pub fn hoist_const_zero(&mut self, ty: TypeId) -> ValueId {
        self.cx
            .state
            .borrow_mut()
            .materialize_hoisted_const(self.func, HoistedConstKey::Zero(ty))
    }

    /// Hoists a zero-initialized SIMD vector constant of type `vty` into `bb0`.
    pub fn hoist_const_vec_zero(&mut self, vty: TypeId) -> ValueId {
        self.cx
            .state
            .borrow_mut()
            .materialize_hoisted_const(self.func, HoistedConstKey::Zero(vty))
    }

    /// Returns the native `wz-ir` scalar type of `val`, defaulting to `I64`.
    pub fn scalar_ir_ty_of(&self, val: WzValue) -> TypeId {
        match self.cx.val_ty(val) {
            WzType::Ir(t) => t,
            other => self.cx.flatten_type_to_ir(other),
        }
    }

    /// Emits a `Opcode::VecShuffle` with `mask` stored in `aux_shuffles`.
    pub fn emit_vec_shuffle(
        &mut self,
        vty: TypeId,
        a: ValueId,
        b: ValueId,
        mask: ShuffleMask,
    ) -> ValueId {
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let func = st.module.defined_func_mut(self.func).expect("defined func");
            let idx = func.aux_shuffles.len() as u16;
            func.aux_shuffles.push(mask);
            idx
        };
        self.emit_inst(
            Opcode::VecShuffle,
            vty,
            &[a.raw(), b.raw()],
            aux,
            InstFlags::NONE,
        )
    }

    /// Emits `Opcode::InlineAsm` storing `data` in `aux_asm`.
    pub fn emit_inline_asm(&mut self, res_ty: TypeId, data: AsmData) -> Option<ValueId> {
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let func = st.module.defined_func_mut(self.func).expect("defined func");
            let idx = func.aux_asm.len() as u16;
            func.aux_asm.push(data);
            idx
        };
        if res_ty.is_void() {
            self.emit_void(Opcode::InlineAsm, InstFlags::NONE, &[], aux);
            None
        } else {
            Some(self.emit_inst(Opcode::InlineAsm, res_ty, &[], aux, InstFlags::NONE))
        }
    }

    /// Emits a direct IR call returning a single SSA value (or void).
    pub fn emit_direct_ir_call(
        &mut self,
        callee: FuncId,
        sig: Signature,
        args: &[ValueId],
    ) -> ValueId {
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let func = st.module.defined_func_mut(self.func).expect("defined func");
            let idx = func.aux_calls.len() as u16;
            func.aux_calls.push(CallData {
                target: CallTarget::Direct(callee),
                fixed_arg_count: if sig.variadic {
                    Some(sig.params.len() as u16)
                } else {
                    None
                },
                funclet: None,
            });
            idx
        };
        let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
        let res_ty = sig.call_result_type().unwrap_or(TypeId::VOID);
        if res_ty.is_void() {
            self.emit_void(Opcode::Call, InstFlags::NONE, &words, aux);
            ValueId::INVALID
        } else {
            self.emit_inst(Opcode::Call, res_ty, &words, aux, InstFlags::NONE)
        }
    }

    /// Emits an indirect IR call (void result).
    pub fn emit_indirect_ir_call(&mut self, callee_ptr: ValueId, sig: Signature, args: &[ValueId]) {
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let func = st.module.defined_func_mut(self.func).expect("defined func");
            let idx = func.aux_calls.len() as u16;
            func.aux_calls.push(CallData {
                target: CallTarget::Indirect(sig.clone()),
                fixed_arg_count: if sig.variadic {
                    Some(sig.params.len() as u16)
                } else {
                    None
                },
                funclet: None,
            });
            idx
        };
        let mut words = Vec::with_capacity(1 + args.len());
        words.push(callee_ptr.raw());
        words.extend(args.iter().map(|v| v.raw()));
        let res_ty = sig.call_result_type().unwrap_or(TypeId::VOID);
        if res_ty.is_void() {
            self.emit_void(Opcode::IndirectCall, InstFlags::NONE, &words, aux);
        } else {
            let _ = self.emit_inst(Opcode::IndirectCall, res_ty, &words, aux, InstFlags::NONE);
        }
    }

    /// Wraps a raw `wz-ir` [`ValueId`] of type `ty` into [`WzValue::Ssa`].
    #[inline]
    pub fn ssa(&self, val: ValueId, ty: TypeId) -> WzValue {
        WzValue::Ssa {
            func: self.func,
            val,
            ty: WzType::Ir(ty),
        }
    }

    /// Materializes any scalar/pointer/vector [`WzValue`] into a dominating `wz-ir` [`ValueId`].
    pub fn materialize_ir(&mut self, v: WzValue) -> ValueId {
        match v {
            WzValue::Ssa { val, .. } => val,
            WzValue::SlotAddr { slot, .. } => self
                .cx
                .state
                .borrow_mut()
                .materialize_slot_addr(self.func, slot),
            WzValue::Const(cid) => {
                let def = self.cx.state.borrow().consts[cid.0 as usize].clone();
                match def {
                    ConstDef::Int { ty, bits } => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Int(ty, bits)),
                    ConstDef::Float { ty, bits } => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Float(ty, bits)),
                    ConstDef::Zero(WzType::Ir(ty)) => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Zero(ty)),
                    ConstDef::Undef(WzType::Ir(ty)) => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Undef(ty)),
                    ConstDef::Poison(WzType::Ir(ty)) => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Poison(ty)),
                    ConstDef::NullPtr => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Zero(TypeId::PTR)),
                    ConstDef::IntToPtr { addr } => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::IntToPtr(addr)),
                    ConstDef::GlobalAddr { gref, offset } => {
                        self.cx.state.borrow_mut().materialize_hoisted_const(
                            self.func,
                            HoistedConstKey::GlobalAddr(gref, offset),
                        )
                    }
                    ConstDef::Vec { ty, payload } => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Vec(ty, payload)),
                    ConstDef::Zero(other) | ConstDef::Undef(other) | ConstDef::Poison(other) => {
                        let ir = self.cx.flatten_type_to_ir(other);
                        self.cx
                            .state
                            .borrow_mut()
                            .materialize_hoisted_const(self.func, HoistedConstKey::Zero(ir))
                    }
                    ConstDef::SoftVec { ty, elems } => {
                        if elems.len() == 1 {
                            self.materialize_ir(elems[0])
                        } else if elems.is_empty() {
                            self.cx.state.borrow_mut().materialize_hoisted_const(
                                self.func,
                                HoistedConstKey::Int(TypeId::I64, 0),
                            )
                        } else {
                            let flat = self.cx.flatten_type_to_ir(ty);
                            if flat.is_int() {
                                self.pack_value_to_ir(v, flat)
                            } else {
                                self.materialize_ir(elems[0])
                            }
                        }
                    }
                    ConstDef::Struct { ty, fields, .. } => {
                        if fields.len() == 1 {
                            self.materialize_ir(fields[0])
                        } else if fields.is_empty() {
                            self.cx.state.borrow_mut().materialize_hoisted_const(
                                self.func,
                                HoistedConstKey::Int(TypeId::I64, 0),
                            )
                        } else {
                            let flat = self.cx.flatten_type_to_ir(ty);
                            if flat.is_int() {
                                self.pack_value_to_ir(v, flat)
                            } else {
                                self.materialize_ir(fields[0])
                            }
                        }
                    }
                    ConstDef::Zst => self
                        .cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Int(TypeId::I8, 0)),
                }
            }
            WzValue::Agg(aid) => {
                let (ty, elems) = {
                    let st = self.cx.state.borrow();
                    let def = &st.agg_vals[aid.0 as usize];
                    (def.ty, def.elems.clone())
                };
                if elems.len() == 1 {
                    self.materialize_ir(elems[0])
                } else if elems.is_empty() {
                    self.cx
                        .state
                        .borrow_mut()
                        .materialize_hoisted_const(self.func, HoistedConstKey::Int(TypeId::I64, 0))
                } else {
                    let flat = self.cx.flatten_type_to_ir(ty);
                    if flat.is_int() {
                        self.pack_value_to_ir(v, flat)
                    } else {
                        self.cx.state.borrow_mut().materialize_hoisted_const(
                            self.func,
                            HoistedConstKey::Int(TypeId::I64, 0),
                        )
                    }
                }
            }
            WzValue::Zst => self
                .cx
                .state
                .borrow_mut()
                .materialize_hoisted_const(self.func, HoistedConstKey::Int(TypeId::I8, 0)),
        }
    }

    /// Returns the `wz-ir` [`TypeId`] of an already-materialized [`ValueId`].
    pub fn ir_value_type(&self, val: ValueId) -> TypeId {
        let st = self.cx.state.borrow();
        st.module
            .defined_func(self.func)
            .and_then(|f| f.value_type(val))
            .unwrap_or(TypeId::INVALID)
    }

    /// Coerces an IR [`ValueId`] to `dst_ty` when widths/kinds need normalization
    /// (e.g. `I32 -> I64` for byte counts, `I1 -> I8` for stores, `PTR <-> I64`).
    pub fn coerce_ir_value(&mut self, val: ValueId, dst_ty: TypeId) -> ValueId {
        let src_ty = self.ir_value_type(val);
        if src_ty == dst_ty {
            return val;
        }
        if src_ty.is_int() && dst_ty.is_int() {
            let sb = src_ty.int_bits().unwrap();
            let db = dst_ty.int_bits().unwrap();
            if db > sb {
                return self
                    .emit_val(
                        Opcode::ZExt,
                        InstFlags::NONE,
                        dst_ty,
                        ValueFlags::NONE,
                        &[val.raw()],
                        0,
                    )
                    .1;
            }
            if db < sb {
                return self
                    .emit_val(
                        Opcode::Trunc,
                        InstFlags::NONE,
                        dst_ty,
                        ValueFlags::NONE,
                        &[val.raw()],
                        0,
                    )
                    .1;
            }
        }
        if src_ty.is_ptr() && dst_ty.is_int() {
            return self
                .emit_val(
                    Opcode::PtrToInt,
                    InstFlags::NONE,
                    dst_ty,
                    ValueFlags::NONE,
                    &[val.raw()],
                    0,
                )
                .1;
        }
        if src_ty.is_int() && dst_ty.is_ptr() {
            return self
                .emit_val(
                    Opcode::IntToPtr,
                    InstFlags::NONE,
                    dst_ty,
                    ValueFlags::NONE,
                    &[val.raw()],
                    0,
                )
                .1;
        }
        let ptr_bits = self.cx.target.pointer_bits() as u32;
        if src_ty.bit_width(ptr_bits).is_some()
            && src_ty.bit_width(ptr_bits) == dst_ty.bit_width(ptr_bits)
        {
            return self
                .emit_val(
                    Opcode::Bitcast,
                    InstFlags::NONE,
                    dst_ty,
                    ValueFlags::NONE,
                    &[val.raw()],
                    0,
                )
                .1;
        }
        val
    }

    /// Expands a compound (`Agg`, `Const::Struct`, `Const::SoftVec`, `Pair`, or zero/undef/poison
    /// aggregate) value into its constituent element [`WzValue`]s.
    pub fn unpack_agg_elements(&mut self, val: WzValue) -> Option<(WzType, Vec<WzValue>)> {
        match val {
            WzValue::Agg(aid) => {
                let def = self.cx.state.borrow().agg_vals[aid.0 as usize].clone();
                Some((def.ty, def.elems))
            }
            WzValue::Ssa { val: vid, ty, .. } => {
                if let WzType::Ir(ir) = ty
                    && let Some((t0, t1)) = ir.pair_elements()
                {
                    let e0 = self
                        .emit_val(
                            Opcode::ExtractResult,
                            InstFlags::NONE,
                            t0,
                            ValueFlags::NONE,
                            &[vid.raw()],
                            0,
                        )
                        .1;
                    let e1 = self
                        .emit_val(
                            Opcode::ExtractResult,
                            InstFlags::NONE,
                            t1,
                            ValueFlags::NONE,
                            &[vid.raw()],
                            1,
                        )
                        .1;
                    return Some((ty, vec![self.ssa(e0, t0), self.ssa(e1, t1)]));
                }
                if let WzType::Agg(agg_id) = ty {
                    let is_opaque = matches!(
                        self.cx.state.borrow().agg_types[agg_id.0 as usize],
                        AggTypeDef::Opaque { .. }
                    );
                    if !is_opaque {
                        let unpacked = self.unpack_ir_to_agg(vid, ty);
                        if let WzValue::Agg(aid) = unpacked {
                            let def = self.cx.state.borrow().agg_vals[aid.0 as usize].clone();
                            return Some((def.ty, def.elems));
                        }
                    }
                }
                None
            }
            WzValue::Const(cid) => {
                let def = self.cx.state.borrow().consts[cid.0 as usize].clone();
                match def {
                    ConstDef::Struct { ty, fields, .. } => Some((ty, fields)),
                    ConstDef::SoftVec { ty, elems } => Some((ty, elems)),
                    ConstDef::Zero(ty) => self.splat_const_agg(ty, |cx, t| cx.const_null(t)),
                    ConstDef::Undef(ty) => self.splat_const_agg(ty, |cx, t| cx.const_undef(t)),
                    ConstDef::Poison(ty) => self.splat_const_agg(ty, |cx, t| cx.const_poison(t)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn splat_const_agg(
        &self,
        ty: WzType,
        mk: impl Fn(&WzCodegenCx<'tcx>, WzType) -> WzValue,
    ) -> Option<(WzType, Vec<WzValue>)> {
        match ty {
            WzType::Ir(ir) => {
                let (t0, t1) = ir.pair_elements()?;
                Some((
                    ty,
                    vec![mk(self.cx, WzType::Ir(t0)), mk(self.cx, WzType::Ir(t1))],
                ))
            }
            WzType::Agg(id) => {
                let def = self.cx.state.borrow().agg_types[id.0 as usize].clone();
                match def {
                    AggTypeDef::Struct { fields, .. } => {
                        let elems = fields.into_iter().map(|(_, ft)| mk(self.cx, ft)).collect();
                        Some((ty, elems))
                    }
                    AggTypeDef::Array { elem, count } => {
                        let elems = (0..count).map(|_| mk(self.cx, elem)).collect();
                        Some((ty, elems))
                    }
                    AggTypeDef::SoftVec { elem, count } => {
                        let elems = (0..count).map(|_| mk(self.cx, WzType::Ir(elem))).collect();
                        Some((ty, elems))
                    }
                    AggTypeDef::Opaque { .. } => None,
                }
            }
            WzType::Void => None,
        }
    }

    /// Emits a binary same-type arithmetic/bitwise op supporting both native scalar/vector
    /// `TypeId` and `SoftVec` lane-wise fallback.
    fn emit_binop(&mut self, op: Opcode, flags: InstFlags, lhs: WzValue, rhs: WzValue) -> WzValue {
        if let Some((ty, le)) = self.unpack_agg_elements(lhs)
            && let Some((_, re)) = self.unpack_agg_elements(rhs)
        {
            let elems = le
                .into_iter()
                .zip(re)
                .map(|(a, b)| self.emit_binop(op, flags, a, b))
                .collect();
            return self.cx.state.borrow_mut().intern_agg_val(ty, elems);
        }
        let a = self.materialize_ir(lhs);
        let b_raw = self.materialize_ir(rhs);
        let ty = self.ir_value_type(a);
        let b = self.coerce_ir_value(b_raw, ty);
        let (_, res) = self.emit_val(op, flags, ty, ValueFlags::NONE, &[a.raw(), b.raw()], 0);
        self.ssa(res, ty)
    }

    /// Emits a unary same-type op supporting both native scalar/vector `TypeId` and `SoftVec`.
    fn emit_unop(&mut self, op: Opcode, flags: InstFlags, v: WzValue) -> WzValue {
        if let Some((ty, elems)) = self.unpack_agg_elements(v) {
            let out = elems
                .into_iter()
                .map(|e| self.emit_unop(op, flags, e))
                .collect();
            return self.cx.state.borrow_mut().intern_agg_val(ty, out);
        }
        let a = self.materialize_ir(v);
        let ty = self.ir_value_type(a);
        let (_, res) = self.emit_val(op, flags, ty, ValueFlags::NONE, &[a.raw()], 0);
        self.ssa(res, ty)
    }

    /// Emits a cast supporting scalar, native SIMD vector (lane-wise when needed), and `SoftVec`.
    fn emit_cast(&mut self, op: Opcode, val: WzValue, dest_ty: WzType) -> WzValue {
        let src_ty = self.cx.val_ty(val);
        if src_ty == dest_ty {
            return val;
        }
        // Handle SoftVec <-> SoftVec or NativeVec <-> SoftVec or NativeVec <-> NativeVec casts.
        if let Some((_, src_len)) = self.cx.vector_element_type_and_length(src_ty)
            && let Some((dst_elem_ty, dst_len)) = self.cx.vector_element_type_and_length(dest_ty)
            && src_len == dst_len
        {
            return self.emit_vec_lane_cast(op, val, dest_ty, dst_elem_ty, src_len);
        }
        let dst_ir = dest_ty.as_ir().expect("scalar cast target must be IR type");
        let a = self.materialize_ir(val);
        let a_ty = self.ir_value_type(a);
        if a_ty == dst_ir {
            return self.ssa(a, dst_ir);
        }
        match op {
            Opcode::Trunc => {
                if let (Some(sb), Some(db)) = (a_ty.int_bits(), dst_ir.int_bits()) {
                    if db == sb {
                        return self.ssa(a, dst_ir);
                    }
                    if db > sb {
                        let (_, r) = self.emit_val(
                            Opcode::ZExt,
                            InstFlags::NONE,
                            dst_ir,
                            ValueFlags::NONE,
                            &[a.raw()],
                            0,
                        );
                        return self.ssa(r, dst_ir);
                    }
                }
            }
            Opcode::ZExt | Opcode::SExt => {
                if let (Some(sb), Some(db)) = (a_ty.int_bits(), dst_ir.int_bits()) {
                    if db == sb {
                        return self.ssa(a, dst_ir);
                    }
                    if db < sb {
                        let (_, r) = self.emit_val(
                            Opcode::Trunc,
                            InstFlags::NONE,
                            dst_ir,
                            ValueFlags::NONE,
                            &[a.raw()],
                            0,
                        );
                        return self.ssa(r, dst_ir);
                    }
                }
            }
            Opcode::FPTrunc | Opcode::FPExt if a_ty == dst_ir => {
                return self.ssa(a, dst_ir);
            }
            _ => {}
        }
        let (_, res) = self.emit_val(op, InstFlags::NONE, dst_ir, ValueFlags::NONE, &[a.raw()], 0);
        self.ssa(res, dst_ir)
    }

    fn emit_vec_lane_cast(
        &mut self,
        op: Opcode,
        val: WzValue,
        dest_ty: WzType,
        dst_elem_ty: WzType,
        lanes: u64,
    ) -> WzValue {
        let mut cast_lanes = Vec::with_capacity(lanes as usize);
        for i in 0..lanes {
            let idx = self.cx.const_u32(i as u32);
            let lane_val = self.extract_element(val, idx);
            let cast_lane = self.emit_cast(op, lane_val, dst_elem_ty);
            cast_lanes.push(cast_lane);
        }
        self.build_vector_from_lanes(dest_ty, &cast_lanes)
    }

    /// Constructs either a native `wz-ir` vector (via `ConstZero` + `VecInsertLane`) or a `SoftVec`
    /// `WzValue::Agg` from a slice of scalar lane values.
    pub fn build_vector_from_lanes(&mut self, vec_ty: WzType, lanes: &[WzValue]) -> WzValue {
        match vec_ty {
            WzType::Ir(ir_vec) if ir_vec.is_vec() => {
                let mut cur = self
                    .cx
                    .state
                    .borrow_mut()
                    .materialize_hoisted_const(self.func, HoistedConstKey::Zero(ir_vec));
                let (_, lane_ty, _) = ir_vec.vec_info().unwrap();
                let scalar_ty = lane_ty.scalar_type();
                for (i, &lv) in lanes.iter().enumerate() {
                    let s = self.materialize_ir(lv);
                    let s = self.coerce_ir_value(s, scalar_ty);
                    cur = self
                        .emit_val(
                            Opcode::VecInsertLane,
                            InstFlags::NONE,
                            ir_vec,
                            ValueFlags::NONE,
                            &[cur.raw(), s.raw()],
                            i as u16,
                        )
                        .1;
                }
                self.ssa(cur, ir_vec)
            }
            _ => self
                .cx
                .state
                .borrow_mut()
                .intern_agg_val(vec_ty, lanes.to_vec()),
        }
    }

    /// Lowers a `Call`, `Invoke`, or `TailCall` uniformly with ABI argument flattening,
    /// `ReturnSlot::Indirect` / `synthetic_sret` prepending, direct-vs-indirect dispatch,
    /// and MSVC SEH funclet token propagation.
    #[allow(clippy::too_many_arguments)]
    fn try_lower_llvm_link_name_call(
        &mut self,
        name: &str,
        ir_args: &[ValueId],
        invoke_targets: Option<(WzBasicBlock, WzBasicBlock)>,
        is_tail: bool,
    ) -> Option<WzValue> {
        let finish_void = |bx: &mut Self| -> WzValue {
            if is_tail {
                bx.ret_void();
            } else if let Some((then_bb, _)) = invoke_targets {
                bx.br(then_bb);
            }
            WzValue::Zst
        };
        let finish_val = |bx: &mut Self, v: WzValue| -> WzValue {
            if is_tail {
                bx.ret(v);
            } else if let Some((then_bb, _)) = invoke_targets {
                bx.br(then_bb);
            }
            v
        };
        let emit_bare_asm = |bx: &mut Self, template: &str, nomem: bool| {
            let _ = bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: template.to_owned(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nomem,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
            );
        };
        match name {
            "llvm.x86.sse2.pause" => {
                emit_bare_asm(self, "pause", true);
                Some(finish_void(self))
            }
            "llvm.x86.sse2.mfence" => {
                emit_bare_asm(self, "mfence", false);
                Some(finish_void(self))
            }
            "llvm.x86.sse2.lfence" => {
                emit_bare_asm(self, "lfence", false);
                Some(finish_void(self))
            }
            "llvm.x86.sse2.sfence" => {
                emit_bare_asm(self, "sfence", false);
                Some(finish_void(self))
            }
            "llvm.x86.avx.vzeroupper" => {
                emit_bare_asm(self, "vzeroupper", true);
                Some(finish_void(self))
            }
            "llvm.x86.rdtsc" => {
                let pair_ty = TypeId::pair(TypeId::I32, TypeId::I32)?;
                let pair = self.emit_inline_asm(
                    pair_ty,
                    AsmData {
                        template: "rdtsc".to_owned(),
                        operands: vec![
                            AsmOperandKind::Out {
                                constraint: "eax".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "edx".to_owned(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                )?;
                let lo32 = self.emit_inst(Opcode::ExtractResult, TypeId::I32, &[pair.raw()], 0, InstFlags::NONE);
                let hi32 = self.emit_inst(Opcode::ExtractResult, TypeId::I32, &[pair.raw()], 1, InstFlags::NONE);
                let lo64 = self.emit_inst(Opcode::ZExt, TypeId::I64, &[lo32.raw()], 0, InstFlags::NONE);
                let hi64 = self.emit_inst(Opcode::ZExt, TypeId::I64, &[hi32.raw()], 0, InstFlags::NONE);
                let sh32 = self.hoist_const_int(TypeId::I64, 32);
                let hi_shifted = self.emit_inst(Opcode::Shl, TypeId::I64, &[hi64.raw(), sh32.raw()], 0, InstFlags::NONE);
                let combined = self.emit_inst(Opcode::Or, TypeId::I64, &[lo64.raw(), hi_shifted.raw()], 0, InstFlags::NONE);
                Some(finish_val(self, self.ssa(combined, TypeId::I64)))
            }
            "llvm.x86.xgetbv" if ir_args.len() == 1 => {
                let xcr = self.coerce_ir_value(ir_args[0], TypeId::I32);
                let pair_ty = TypeId::pair(TypeId::I32, TypeId::I32)?;
                let pair = self.emit_inline_asm(
                    pair_ty,
                    AsmData {
                        template: "xgetbv".to_owned(),
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "ecx".to_owned(),
                                value: xcr,
                            },
                            AsmOperandKind::Out {
                                constraint: "eax".to_owned(),
                                ty: TypeId::I32,
                            },
                            AsmOperandKind::Out {
                                constraint: "edx".to_owned(),
                                ty: TypeId::I32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                )?;
                let lo32 = self.emit_inst(Opcode::ExtractResult, TypeId::I32, &[pair.raw()], 0, InstFlags::NONE);
                let hi32 = self.emit_inst(Opcode::ExtractResult, TypeId::I32, &[pair.raw()], 1, InstFlags::NONE);
                let lo64 = self.emit_inst(Opcode::ZExt, TypeId::I64, &[lo32.raw()], 0, InstFlags::NONE);
                let hi64 = self.emit_inst(Opcode::ZExt, TypeId::I64, &[hi32.raw()], 0, InstFlags::NONE);
                let sh32 = self.hoist_const_int(TypeId::I64, 32);
                let hi_shifted = self.emit_inst(Opcode::Shl, TypeId::I64, &[hi64.raw(), sh32.raw()], 0, InstFlags::NONE);
                let combined = self.emit_inst(Opcode::Or, TypeId::I64, &[lo64.raw(), hi_shifted.raw()], 0, InstFlags::NONE);
                Some(finish_val(self, self.ssa(combined, TypeId::I64)))
            }
            "llvm.x86.ssse3.pshuf.b.128" if ir_args.len() == 2 => {
                let tbl = self.coerce_ir_value(ir_args[0], TypeId::V128_I8);
                let idx = self.coerce_ir_value(ir_args[1], TypeId::V128_I8);
                let res = self.emit_inline_asm(
                    TypeId::V128_I8,
                    AsmData {
                        template: "pshufb {0}, {1}".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "xmm_reg".to_owned(),
                                in_value: tbl,
                                out_ty: TypeId::V128_I8,
                            },
                            AsmOperandKind::In {
                                constraint: "xmm_reg".to_owned(),
                                value: idx,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                )?;
                Some(finish_val(self, self.ssa(res, TypeId::V128_I8)))
            }
            "llvm.x86.avx2.pshuf.b" if ir_args.len() == 2 => {
                let tbl = self.coerce_ir_value(ir_args[0], TypeId::V256_I8);
                let idx = self.coerce_ir_value(ir_args[1], TypeId::V256_I8);
                let res = self.emit_inline_asm(
                    TypeId::V256_I8,
                    AsmData {
                        template: "vpshufb {0}, {1}, {2}".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "ymm_reg".to_owned(),
                                ty: TypeId::V256_I8,
                            },
                            AsmOperandKind::In {
                                constraint: "ymm_reg".to_owned(),
                                value: tbl,
                            },
                            AsmOperandKind::In {
                                constraint: "ymm_reg".to_owned(),
                                value: idx,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    },
                )?;
                Some(finish_val(self, self.ssa(res, TypeId::V256_I8)))
            }
            "llvm.assume" | "llvm.prefetch" | "llvm.x86.sse.prefetch" => {
                Some(finish_void(self))
            }
            "llvm.trap" | "llvm.debugtrap" => {
                self.emit_void(Opcode::Trap, InstFlags::NONE, &[], 0);
                if name == "llvm.trap" {
                    self.emit_void(Opcode::Unreachable, InstFlags::NONE, &[], 0);
                    Some(WzValue::Zst)
                } else {
                    Some(finish_void(self))
                }
            }
            "llvm.aarch64.dmb" | "llvm.aarch64.dsb" | "llvm.aarch64.isb" => {
                self.emit_void(
                    Opcode::Fence,
                    InstFlags::NONE,
                    &[],
                    AtomicOrder::SeqCst as u16,
                );
                Some(finish_void(self))
            }
            "llvm.aarch64.hint" => {
                emit_bare_asm(self, "yield", true);
                Some(finish_void(self))
            }
            _ => None,
        }
    }

    fn emit_call_or_invoke(
        &mut self,
        llty: WzFnSig,
        fn_val: WzValue,
        return_slot: ReturnSlot<WzValue>,
        args: &[WzValue],
        invoke_targets: Option<(WzBasicBlock, WzBasicBlock)>,
        is_tail: bool,
        funclet: Option<&WzFunclet>,
        callee_instance: Option<Instance<'tcx>>,
    ) -> WzValue {
        let sig_def = self.cx.fn_sig_def(llty);
        let funclet_tok = funclet.map(|f| self.materialize_ir(f.pad_token));

        // 1. Prepare synthetic sret scratch buffer if callee returns >2 CastTarget units.
        let synthetic_sret_buf = if sig_def.synthetic_sret {
            if let RetAbi::MultiCastSret { size, align, .. } = &sig_def.ret_abi {
                let sz = Size::from_bytes(*size);
                let al = Align::from_bytes(u64::from(*align)).unwrap_or(Align::EIGHT);
                let buf = self.alloca(sz, al);
                Some((buf, al))
            } else {
                None
            }
        } else {
            None
        };

        // 2. Flatten arguments into exact `wz-ir` SSA `ValueId` list.
        let mut ir_args: Vec<ValueId> = Vec::with_capacity(args.len() + 2);
        if let Some((buf, _)) = synthetic_sret_buf {
            ir_args.push(self.materialize_ir(buf));
        }
        if let ReturnSlot::Indirect(sret_ptr) = return_slot {
            ir_args.push(self.materialize_ir(sret_ptr));
        }

        for &arg in args {
            if let Some((_, elems)) = self.unpack_agg_elements(arg) {
                for e in elems {
                    ir_args.push(self.materialize_abi_ir(e));
                }
            } else if arg != WzValue::Zst {
                ir_args.push(self.materialize_abi_ir(arg));
            }
        }

        // Coerce arguments against declared fixed signature parameter types so `verify_module`
        // never observes e.g. `i1` passed where `i8` is expected or vice versa.
        let direct_callee = self.try_direct_callee(fn_val);
        let expected_sig: Signature = if let Some(callee_fid) = direct_callee {
            let callee_sig = self
                .cx
                .state
                .borrow()
                .module
                .func_signature(callee_fid)
                .cloned();
            callee_sig.unwrap_or_else(|| sig_def.ir_sig.clone())
        } else {
            sig_def.ir_sig.clone()
        };

        // Decide whether we can use `CallTarget::Direct(callee_fid)` or must use `Indirect`.
        let use_direct = if let Some(callee_fid) = direct_callee {
            let count_ok = if expected_sig.variadic {
                ir_args.len() >= expected_sig.params.len()
            } else {
                ir_args.len() == expected_sig.params.len()
            };
            let ret_ok = expected_sig.returns == sig_def.ir_sig.returns;
            if count_ok && ret_ok {
                Some(callee_fid)
            } else {
                None
            }
        } else {
            None
        };

        let target_sig = if use_direct.is_some() {
            &expected_sig
        } else {
            &sig_def.ir_sig
        };
        for (idx, arg_vid) in ir_args.iter_mut().enumerate() {
            if let Some(&param_ty) = target_sig.params.get(idx) {
                *arg_vid = self.coerce_ir_value(*arg_vid, param_ty);
            }
        }

        // 2b. Intercept `#[link_name = "llvm.*"]` target intrinsics (e.g. `llvm.x86.sse2.pause`
        // from `core::hint::spin_loop`) before emitting an external call so they never leak to the linker.
        if let Some(callee_fid) = direct_callee {
            let callee_name = self
                .cx
                .state
                .borrow()
                .module
                .func_name(callee_fid)
                .map(str::to_owned);
            if let Some(ref name) = callee_name
                && name.starts_with("llvm.")
                && let Some(val) =
                    self.try_lower_llvm_link_name_call(name, &ir_args, invoke_targets, is_tail)
            {
                return val;
            }
        }

        // 3. Emit `TailCall`, `Invoke`, `Call`, or `IndirectCall`.
        // Mark the synthetic sret scratch slot live right before the call/invoke (after
        // any early `llvm.*` intrinsic interception) so `StackColoringPass` can pack it.
        if !is_tail
            && let Some((WzValue::SlotAddr { slot, .. }, _)) = synthetic_sret_buf
        {
            self.emit_void(Opcode::LifetimeStart, InstFlags::NONE, &[slot.raw()], 0);
        }
        // Propagate `#[cold]` from rustc's `CodegenFnAttrFlags::COLD` to the callee's
        // `FunctionMeta::cold` (when defined in this module) and mark non-entry blocks
        // calling cold/noreturn/panic functions (and invoke unwind targets) as `cold`
        // so downstream inlining and CFG layout keep hot paths tight.
        let callee_is_cold_attr = callee_instance.is_some_and(|inst| {
            self.tcx().def_kind(inst.def_id()).has_codegen_attrs()
                && self
                    .tcx()
                    .codegen_instance_attrs(inst.def)
                    .flags
                    .contains(CodegenFnAttrFlags::COLD)
        });
        if callee_is_cold_attr && let Some(callee_fid) = use_direct {
            let mut st = self.cx.state.borrow_mut();
            if let Some(df) = st.module.defined_func_mut(callee_fid) {
                df.meta.cold = true;
            }
        }
        if self.block.index() > 0 {
            let mut st = self.cx.state.borrow_mut();
            let is_cold_callee = callee_is_cold_attr
                || use_direct.is_some_and(|callee_fid| match st.module.defined_func(callee_fid) {
                    Some(df) => df.meta.cold || is_cold_or_panic_symbol(&df.name),
                    None => st
                        .module
                        .func_name(callee_fid)
                        .is_some_and(is_cold_or_panic_symbol),
                });
            if is_cold_callee && let Some(cur_f) = st.module.defined_func_mut(self.func) {
                cur_f.blocks[self.block.index()].cold = true;
            }
        }
        if let Some((_, catch_bb)) = invoke_targets
            && catch_bb.block.index() > 0
        {
            let mut st = self.cx.state.borrow_mut();
            if let Some(cur_f) = st.module.defined_func_mut(self.func) {
                cur_f.blocks[catch_bb.block.index()].cold = true;
            }
        }

        let ret_ir_ty = target_sig.call_result_type().unwrap_or(TypeId::VOID);

        if is_tail {
            let call_data = match use_direct {
                Some(fid) => CallData {
                    target: CallTarget::Direct(fid),
                    fixed_arg_count: sig_def.fixed_arg_count,
                    funclet: None,
                },
                None => CallData {
                    target: CallTarget::Indirect(sig_def.ir_sig.clone()),
                    fixed_arg_count: sig_def.fixed_arg_count,
                    funclet: None,
                },
            };
            let mut words = Vec::with_capacity(ir_args.len() + 1);
            if use_direct.is_none() {
                words.push(self.materialize_ir(fn_val).raw());
            }
            words.extend(ir_args.iter().map(|v| v.raw()));
            let aux = {
                let mut st = self.cx.state.borrow_mut();
                let f = st.module.defined_func_mut(self.func).unwrap();
                let aux = f.aux_calls.len() as u16;
                f.aux_calls.push(call_data);
                aux
            };
            self.emit_void(Opcode::TailCall, InstFlags::NONE, &words, aux);
            return WzValue::Zst;
        }

        let call_res_opt: Option<ValueId> = if let Some((then_bb, catch_bb)) = invoke_targets {
            let call_data = match use_direct {
                Some(fid) => CallData {
                    target: CallTarget::Direct(fid),
                    fixed_arg_count: sig_def.fixed_arg_count,
                    funclet: funclet_tok,
                },
                None => CallData {
                    target: CallTarget::Indirect(sig_def.ir_sig.clone()),
                    fixed_arg_count: sig_def.fixed_arg_count,
                    funclet: funclet_tok,
                },
            };
            let mut words = Vec::with_capacity(ir_args.len() + 3);
            words.push(then_bb.block.raw());
            words.push(catch_bb.block.raw());
            if use_direct.is_none() {
                words.push(self.materialize_ir(fn_val).raw());
            }
            words.extend(ir_args.iter().map(|v| v.raw()));
            let aux = {
                let mut st = self.cx.state.borrow_mut();
                let f = st.module.defined_func_mut(self.func).unwrap();
                let aux = f.aux_calls.len() as u16;
                f.aux_calls.push(call_data);
                aux
            };
            if ret_ir_ty.is_void() {
                self.emit_void(Opcode::Invoke, InstFlags::NONE, &words, aux);
                None
            } else {
                Some(
                    self.emit_val(
                        Opcode::Invoke,
                        InstFlags::NONE,
                        ret_ir_ty,
                        ValueFlags::NONE,
                        &words,
                        aux,
                    )
                    .1,
                )
            }
        } else {
            let (op, call_data, words) = match use_direct {
                Some(fid) => (
                    Opcode::Call,
                    CallData {
                        target: CallTarget::Direct(fid),
                        fixed_arg_count: sig_def.fixed_arg_count,
                        funclet: funclet_tok,
                    },
                    ir_args.iter().map(|v| v.raw()).collect::<Vec<_>>(),
                ),
                None => {
                    let mut w = Vec::with_capacity(ir_args.len() + 1);
                    w.push(self.materialize_ir(fn_val).raw());
                    w.extend(ir_args.iter().map(|v| v.raw()));
                    (
                        Opcode::IndirectCall,
                        CallData {
                            target: CallTarget::Indirect(sig_def.ir_sig.clone()),
                            fixed_arg_count: sig_def.fixed_arg_count,
                            funclet: funclet_tok,
                        },
                        w,
                    )
                }
            };
            let aux = {
                let mut st = self.cx.state.borrow_mut();
                let f = st.module.defined_func_mut(self.func).unwrap();
                let aux = f.aux_calls.len() as u16;
                f.aux_calls.push(call_data);
                aux
            };
            if ret_ir_ty.is_void() {
                self.emit_void(op, InstFlags::NONE, &words, aux);
                None
            } else {
                Some(
                    self.emit_val(
                        op,
                        InstFlags::NONE,
                        ret_ir_ty,
                        ValueFlags::NONE,
                        &words,
                        aux,
                    )
                    .1,
                )
            }
        };

        // 4. Reload synthetic sret result if >2-unit CastTarget return.
        if let Some((buf, al)) = synthetic_sret_buf {
            // Note: for `invoke`, `rustc_codegen_ssa` switches to `then_bb` immediately after `invoke`,
            // so reload in `then_bb` and end the scratch slot lifetime immediately after reloading.
            if let Some((then_bb, _)) = invoke_targets {
                let saved = self.block;
                self.block = then_bb.block;
                let loaded = self.load(sig_def.logical_ret_ty, buf, al);
                if let WzValue::SlotAddr { slot, .. } = buf {
                    self.emit_void(Opcode::LifetimeEnd, InstFlags::NONE, &[slot.raw()], 0);
                }
                self.block = saved;
                return loaded;
            }
            let loaded = self.load(sig_def.logical_ret_ty, buf, al);
            if let WzValue::SlotAddr { slot, .. } = buf {
                self.emit_void(Opcode::LifetimeEnd, InstFlags::NONE, &[slot.raw()], 0);
            }
            return loaded;
        }

        // 5. Wrap direct/pair return value matching `sig_def.logical_ret_ty`.
        let Some(res_vid) = call_res_opt else {
            return WzValue::Zst;
        };

        if let WzType::Agg(agg_id) = sig_def.logical_ret_ty {
            // 2-unit CastTarget struct returned as an IR pair `(u0, u1)`.
            if let Some((t0, t1)) = ret_ir_ty.pair_elements() {
                if let Some((then_bb, _)) = invoke_targets {
                    let saved = self.block;
                    self.block = then_bb.block;
                    let e0 = self
                        .emit_val(
                            Opcode::ExtractResult,
                            InstFlags::NONE,
                            t0,
                            ValueFlags::NONE,
                            &[res_vid.raw()],
                            0,
                        )
                        .1;
                    let e1 = self
                        .emit_val(
                            Opcode::ExtractResult,
                            InstFlags::NONE,
                            t1,
                            ValueFlags::NONE,
                            &[res_vid.raw()],
                            1,
                        )
                        .1;
                    self.block = saved;
                    return self.cx.state.borrow_mut().intern_agg_val(
                        sig_def.logical_ret_ty,
                        vec![self.ssa(e0, t0), self.ssa(e1, t1)],
                    );
                }
                let e0 = self
                    .emit_val(
                        Opcode::ExtractResult,
                        InstFlags::NONE,
                        t0,
                        ValueFlags::NONE,
                        &[res_vid.raw()],
                        0,
                    )
                    .1;
                let e1 = self
                    .emit_val(
                        Opcode::ExtractResult,
                        InstFlags::NONE,
                        t1,
                        ValueFlags::NONE,
                        &[res_vid.raw()],
                        1,
                    )
                    .1;
                return self.cx.state.borrow_mut().intern_agg_val(
                    sig_def.logical_ret_ty,
                    vec![self.ssa(e0, t0), self.ssa(e1, t1)],
                );
            }

            // Direct-returned SoftVec / non-opaque aggregate packed into a single IR scalar (`I8..I128`).
            let is_opaque = matches!(
                self.cx.state.borrow().agg_types[agg_id.0 as usize],
                AggTypeDef::Opaque { .. }
            );
            if !is_opaque && ret_ir_ty.is_memory_type() {
                if let Some((then_bb, _)) = invoke_targets {
                    let saved = self.block;
                    self.block = then_bb.block;
                    let unpacked = self.unpack_ir_to_agg(res_vid, sig_def.logical_ret_ty);
                    self.block = saved;
                    return unpacked;
                }
                return self.unpack_ir_to_agg(res_vid, sig_def.logical_ret_ty);
            }
        }

        WzValue::Ssa {
            func: self.func,
            val: res_vid,
            ty: sig_def.logical_ret_ty,
        }
    }

    fn try_direct_callee(&self, fn_val: WzValue) -> Option<FuncId> {
        let WzValue::Const(cid) = fn_val else {
            return None;
        };
        let st = self.cx.state.borrow();
        match st.consts[cid.0 as usize] {
            ConstDef::GlobalAddr {
                gref: GlobalRef::Func(fid),
                offset: 0,
            } => Some(fid),
            _ => None,
        }
    }
}

impl<'a, 'tcx> BuilderMethods<'a, 'tcx> for WzBuilder<'a, 'tcx> {
    type CodegenCx = WzCodegenCx<'tcx>;

    fn build(cx: &'a Self::CodegenCx, llbb: Self::BasicBlock) -> Self {
        Self {
            cx,
            func: llbb.func,
            block: llbb.block,
            cur_span: rustc_span::DUMMY_SP,
            cur_dbg_loc: None,
        }
    }

    fn cx(&self) -> &Self::CodegenCx {
        self.cx
    }

    fn llbb(&self) -> Self::BasicBlock {
        WzBasicBlock {
            func: self.func,
            block: self.block,
        }
    }

    fn set_span(&mut self, span: Span) {
        self.cur_span = span;
    }

    fn append_block(
        cx: &'a Self::CodegenCx,
        llfn: Self::Function,
        _name: &str,
    ) -> Self::BasicBlock {
        let block = cx.state.borrow_mut().append_block(llfn);
        WzBasicBlock { func: llfn, block }
    }

    fn append_sibling_block(&mut self, _name: &str) -> Self::BasicBlock {
        let block = self.cx.state.borrow_mut().append_block(self.func);
        WzBasicBlock {
            func: self.func,
            block,
        }
    }

    fn switch_to_block(&mut self, llbb: Self::BasicBlock) {
        debug_assert_eq!(llbb.func, self.func);
        self.block = llbb.block;
    }

    fn ret_void(&mut self) {
        self.emit_void(Opcode::Return, InstFlags::NONE, &[], 0);
    }

    fn ret(&mut self, v: Self::Value) {
        let (expected_returns, synthetic_sret_param, ret_abi) = {
            let st = self.cx.state.borrow();
            let sig_id = st.func_sig_map[&self.func];
            let def = &st.fn_sigs[sig_id.0 as usize];
            let sret_p = st.func_build[&self.func].synthetic_sret_param;
            (def.ir_sig.returns.clone(), sret_p, def.ret_abi.clone())
        };

        if let Some(sret_ptr) = synthetic_sret_param {
            let align = match ret_abi {
                RetAbi::MultiCastSret { align, .. } => {
                    Align::from_bytes(u64::from(align)).unwrap_or(Align::EIGHT)
                }
                _ => Align::EIGHT,
            };
            let ptr_val = self.ssa(sret_ptr, TypeId::PTR);
            self.store(v, ptr_val, align);
            self.emit_void(Opcode::Return, InstFlags::NONE, &[], 0);
            return;
        }

        if expected_returns.is_empty() {
            self.emit_void(Opcode::Return, InstFlags::NONE, &[], 0);
            return;
        }

        if expected_returns.len() == 2 {
            let (e0, e1) = if let Some((_, elems)) = self.unpack_agg_elements(v)
                && elems.len() >= 2
            {
                (
                    self.materialize_abi_ir(elems[0]),
                    self.materialize_abi_ir(elems[1]),
                )
            } else {
                let raw = self.materialize_ir(v);
                let ty = self.ir_value_type(raw);
                if ty.is_pair() {
                    let a = self
                        .emit_val(
                            Opcode::ExtractResult,
                            InstFlags::NONE,
                            expected_returns[0],
                            ValueFlags::NONE,
                            &[raw.raw()],
                            0,
                        )
                        .1;
                    let b = self
                        .emit_val(
                            Opcode::ExtractResult,
                            InstFlags::NONE,
                            expected_returns[1],
                            ValueFlags::NONE,
                            &[raw.raw()],
                            1,
                        )
                        .1;
                    (a, b)
                } else {
                    let z = self.cx.state.borrow_mut().materialize_hoisted_const(
                        self.func,
                        HoistedConstKey::Zero(expected_returns[1]),
                    );
                    (raw, z)
                }
            };
            let e0 = self.coerce_ir_value(e0, expected_returns[0]);
            let e1 = self.coerce_ir_value(e1, expected_returns[1]);
            self.emit_void(Opcode::Return, InstFlags::NONE, &[e0.raw(), e1.raw()], 0);
            return;
        }

        let expected_ty = expected_returns[0];
        let val = self.pack_value_to_ir(v, expected_ty);
        let val = self.coerce_ir_value(val, expected_ty);
        self.emit_void(Opcode::Return, InstFlags::NONE, &[val.raw()], 0);
    }

    fn br(&mut self, dest: Self::BasicBlock) {
        self.emit_void(Opcode::Jump, InstFlags::NONE, &[dest.block.raw()], 0);
    }

    fn cond_br(
        &mut self,
        cond: Self::Value,
        then_llbb: Self::BasicBlock,
        else_llbb: Self::BasicBlock,
    ) {
        let c = self.materialize_ir(cond);
        let c = self.coerce_ir_value(c, TypeId::I1);
        let hint = self.lookup_branch_hint(c);
        let bb = self.writable_block();
        self.emit_void(
            Opcode::Branch,
            InstFlags::NONE,
            &[c.raw(), then_llbb.block.raw(), else_llbb.block.raw()],
            0,
        );
        if let Some(expected_true) = hint {
            let (tw, fw) = if expected_true { (2000, 1) } else { (1, 2000) };
            let mut st = self.cx.state.borrow_mut();
            if let Some(f) = st.module.defined_func_mut(self.func) {
                f.set_branch_weight(bb, tw, fw);
            }
        }
    }

    fn switch(
        &mut self,
        v: Self::Value,
        else_llbb: Self::BasicBlock,
        cases: impl ExactSizeIterator<Item = (u128, Self::BasicBlock)>,
    ) {
        let scrut = self.materialize_ir(v);
        let scrut_ty = self.ir_value_type(scrut);
        let mask = match scrut_ty.int_bits() {
            Some(128) => u128::MAX,
            Some(w) => (1u128 << w) - 1,
            None => u128::MAX,
        };
        let mut seen = rustc_hash::FxHashSet::default();
        let mut case_vec = Vec::with_capacity(cases.len());
        for (val, bb) in cases {
            let masked = val & mask;
            if seen.insert(masked) {
                case_vec.push((masked, bb.block));
            }
        }
        if case_vec.len() == 1
            && case_vec[0].0 <= 1
            && scrut_ty.int_bits().is_some_and(|w| w <= 64)
            && let Some(expected_true) = self.lookup_branch_hint(scrut)
        {
            let (case_val, case_bb) = case_vec[0];
            let cmp = if scrut_ty == TypeId::I1 {
                if case_val == 1 {
                    scrut
                } else {
                    let c0 = self.hoist_const_int(TypeId::I1, 0);
                    self.emit_inst(
                        Opcode::ICmp,
                        TypeId::I1,
                        &[scrut.raw(), c0.raw()],
                        ICmpPred::Eq as u16,
                        InstFlags::NONE,
                    )
                }
            } else {
                let k = self.hoist_const_int(scrut_ty, case_val as u64);
                self.emit_inst(
                    Opcode::ICmp,
                    TypeId::I1,
                    &[scrut.raw(), k.raw()],
                    ICmpPred::Eq as u16,
                    InstFlags::NONE,
                )
            };
            let bb = self.writable_block();
            self.emit_void(
                Opcode::Branch,
                InstFlags::NONE,
                &[cmp.raw(), case_bb.raw(), else_llbb.block.raw()],
                0,
            );
            let case_expected = (case_val != 0) == expected_true;
            let (tw, fw) = if case_expected { (2000, 1) } else { (1, 2000) };
            let mut st = self.cx.state.borrow_mut();
            if let Some(f) = st.module.defined_func_mut(self.func) {
                f.set_branch_weight(bb, tw, fw);
            }
            return;
        }
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let f = st.module.defined_func_mut(self.func).unwrap();
            let aux = f.aux_switches.len() as u16;
            f.aux_switches.push(SwitchData { cases: case_vec });
            aux
        };
        self.emit_void(
            Opcode::Switch,
            InstFlags::NONE,
            &[scrut.raw(), else_llbb.block.raw()],
            aux,
        );
    }

    fn invoke(
        &mut self,
        llty: Self::FunctionSignature,
        _fn_attrs: Option<&CodegenFnAttrs>,
        fn_abi: Option<&FnAbi<'tcx, Ty<'tcx>>>,
        llfn: Self::Value,
        return_slot: ReturnSlot<Self::Value>,
        args: &[Self::Value],
        then: Self::BasicBlock,
        catch: Self::BasicBlock,
        funclet: Option<&Self::Funclet>,
        instance: Option<Instance<'tcx>>,
    ) -> Self::Value {
        // `rustc_codegen_ssa` passes `caller_attrs` in `_fn_attrs`, never callee attrs;
        // inspect `fn_abi.can_unwind` and the callee `instance`'s `NEVER_UNWIND` flag instead.
        let cannot_unwind = fn_abi.is_some_and(|abi| !abi.can_unwind)
            || instance.is_some_and(|inst| {
                self.tcx().def_kind(inst.def_id()).has_codegen_attrs()
                    && self
                        .tcx()
                        .codegen_instance_attrs(inst.def)
                        .flags
                        .contains(CodegenFnAttrFlags::NEVER_UNWIND)
            });
        if cannot_unwind {
            let ret = self.emit_call_or_invoke(
                llty,
                llfn,
                return_slot,
                args,
                None,
                false,
                funclet,
                instance,
            );
            self.br(then);
            return ret;
        }
        self.emit_call_or_invoke(
            llty,
            llfn,
            return_slot,
            args,
            Some((then, catch)),
            false,
            funclet,
            instance,
        )
    }

    fn unreachable(&mut self) {
        self.emit_void(Opcode::Unreachable, InstFlags::NONE, &[], 0);
    }

    fn unreachable_nonterminator(&mut self) {
        self.emit_void(
            Opcode::Trap,
            InstFlags::NONE,
            &[],
            wz_ir::TrapCode::Unreachable as u16,
        );
    }

    fn add(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Add, InstFlags::NONE, lhs, rhs)
    }
    fn unchecked_sadd(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Add, InstFlags::NSW, lhs, rhs)
    }
    fn unchecked_uadd(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Add, InstFlags::NUW, lhs, rhs)
    }
    fn fadd(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FAdd, InstFlags::NONE, lhs, rhs)
    }
    fn fadd_fast(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(
            Opcode::FAdd,
            InstFlags::FM_NNAN
                .union(InstFlags::FM_NINF)
                .union(InstFlags::FM_NSZ),
            lhs,
            rhs,
        )
    }
    fn fadd_algebraic(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FAdd, InstFlags::FM_CONTRACT, lhs, rhs)
    }
    fn sub(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Sub, InstFlags::NONE, lhs, rhs)
    }
    fn unchecked_ssub(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Sub, InstFlags::NSW, lhs, rhs)
    }
    fn unchecked_usub(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Sub, InstFlags::NUW, lhs, rhs)
    }
    fn fsub(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FSub, InstFlags::NONE, lhs, rhs)
    }
    fn fsub_fast(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(
            Opcode::FSub,
            InstFlags::FM_NNAN
                .union(InstFlags::FM_NINF)
                .union(InstFlags::FM_NSZ),
            lhs,
            rhs,
        )
    }
    fn fsub_algebraic(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FSub, InstFlags::FM_CONTRACT, lhs, rhs)
    }
    fn mul(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Mul, InstFlags::NONE, lhs, rhs)
    }
    fn unchecked_smul(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Mul, InstFlags::NSW, lhs, rhs)
    }
    fn unchecked_umul(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Mul, InstFlags::NUW, lhs, rhs)
    }
    fn fmul(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FMul, InstFlags::NONE, lhs, rhs)
    }
    fn fmul_fast(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(
            Opcode::FMul,
            InstFlags::FM_NNAN
                .union(InstFlags::FM_NINF)
                .union(InstFlags::FM_NSZ),
            lhs,
            rhs,
        )
    }
    fn fmul_algebraic(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FMul, InstFlags::FM_CONTRACT, lhs, rhs)
    }
    fn udiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::UDiv, InstFlags::NONE, lhs, rhs)
    }
    fn exactudiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::UDiv, InstFlags::EXACT, lhs, rhs)
    }
    fn sdiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::SDiv, InstFlags::NONE, lhs, rhs)
    }
    fn exactsdiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::SDiv, InstFlags::EXACT, lhs, rhs)
    }
    fn fdiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FDiv, InstFlags::NONE, lhs, rhs)
    }
    fn fdiv_fast(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(
            Opcode::FDiv,
            InstFlags::FM_NNAN
                .union(InstFlags::FM_NINF)
                .union(InstFlags::FM_NSZ)
                .union(InstFlags::FM_ARCP),
            lhs,
            rhs,
        )
    }
    fn fdiv_algebraic(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FDiv, InstFlags::FM_CONTRACT, lhs, rhs)
    }
    fn urem(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::URem, InstFlags::NONE, lhs, rhs)
    }
    fn srem(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::SRem, InstFlags::NONE, lhs, rhs)
    }
    fn frem(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FRem, InstFlags::NONE, lhs, rhs)
    }
    fn frem_fast(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(
            Opcode::FRem,
            InstFlags::FM_NNAN
                .union(InstFlags::FM_NINF)
                .union(InstFlags::FM_NSZ),
            lhs,
            rhs,
        )
    }
    fn frem_algebraic(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::FRem, InstFlags::FM_CONTRACT, lhs, rhs)
    }
    fn shl(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Shl, InstFlags::NONE, lhs, rhs)
    }
    fn lshr(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::LShr, InstFlags::NONE, lhs, rhs)
    }
    fn ashr(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::AShr, InstFlags::NONE, lhs, rhs)
    }
    fn and(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::And, InstFlags::NONE, lhs, rhs)
    }
    fn or(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Or, InstFlags::NONE, lhs, rhs)
    }
    fn xor(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.emit_binop(Opcode::Xor, InstFlags::NONE, lhs, rhs)
    }
    fn neg(&mut self, v: Self::Value) -> Self::Value {
        self.emit_unop(Opcode::Neg, InstFlags::NONE, v)
    }
    fn fneg(&mut self, v: Self::Value) -> Self::Value {
        self.emit_unop(Opcode::FNeg, InstFlags::NONE, v)
    }
    fn not(&mut self, v: Self::Value) -> Self::Value {
        self.emit_unop(Opcode::Not, InstFlags::NONE, v)
    }

    fn checked_binop(
        &mut self,
        oop: OverflowOp,
        ty: Ty<'tcx>,
        lhs: Self::Value,
        rhs: Self::Value,
    ) -> (Self::Value, Self::Value) {
        let signed = ty.is_signed();
        let op = match oop {
            OverflowOp::Add => Opcode::AddOverflow,
            OverflowOp::Sub => Opcode::SubOverflow,
            OverflowOp::Mul => Opcode::MulOverflow,
        };
        let a = self.materialize_ir(lhs);
        let b_raw = self.materialize_ir(rhs);
        let vty = self.ir_value_type(a);
        let b = self.coerce_ir_value(b_raw, vty);
        let pair_ty = TypeId::pair(vty, TypeId::I1).expect("overflow pair type");
        let flags = if signed {
            InstFlags::SIGNED
        } else {
            InstFlags::NONE
        };
        let (_, pair) = self.emit_val(op, flags, pair_ty, ValueFlags::NONE, &[a.raw(), b.raw()], 0);
        let (_, res) = self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            vty,
            ValueFlags::NONE,
            &[pair.raw()],
            0,
        );
        let (_, ovf) = self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            TypeId::I1,
            ValueFlags::NONE,
            &[pair.raw()],
            1,
        );
        (self.ssa(res, vty), self.ssa(ovf, TypeId::I1))
    }

    fn from_immediate(&mut self, val: Self::Value) -> Self::Value {
        if self.cx.val_ty(val) == WzType::Ir(TypeId::I1) {
            self.zext(val, self.cx.type_i8())
        } else {
            val
        }
    }

    fn to_immediate_scalar(&mut self, val: Self::Value, scalar: Scalar) -> Self::Value {
        if scalar.is_bool() {
            if self.cx.val_ty(val) == WzType::Ir(TypeId::I1) {
                return val;
            }
            return self.trunc(val, WzType::Ir(TypeId::I1));
        }
        val
    }

    fn alloca(&mut self, size: Size, align: Align) -> Self::Value {
        let ir_align = to_ir_align(align);
        let sz = size.bytes().min(u32::MAX as u64) as u32;
        let slot = {
            let mut st = self.cx.state.borrow_mut();
            let f = st.module.defined_func_mut(self.func).expect("defined func");
            f.create_slot(StackSlot::new(sz, ir_align.bytes()))
        };
        WzValue::SlotAddr {
            func: self.func,
            slot,
            align: ir_align,
        }
    }

    fn alloca_with_ty(&mut self, layout: TyAndLayout<'tcx>) -> Self::Value {
        self.alloca(layout.size, layout.align)
    }

    fn load(&mut self, ty: Self::Type, ptr: Self::Value, align: Align) -> Self::Value {
        self.load_with_flags(ty, ptr, align, InstFlags::NONE)
    }

    fn volatile_load(&mut self, ty: Self::Type, ptr: Self::Value, align: Align) -> Self::Value {
        self.load_with_flags(ty, ptr, align, InstFlags::VOLATILE)
    }

    fn atomic_load(
        &mut self,
        ty: Self::Type,
        ptr: Self::Value,
        order: AtomicOrdering,
        _volatile: bool,
        size: Size,
    ) -> Self::Value {
        let ir_ty = ty.as_ir().unwrap_or(TypeId::I64);
        let ptr_v = self.materialize_ir(ptr);
        let align = (size.bytes() as u32).max(1).next_power_of_two();
        let ord = match atomic_order_from_rustc(order) {
            AtomicOrder::Relaxed => AtomicOrder::Relaxed,
            AtomicOrder::Acquire | AtomicOrder::AcqRel | AtomicOrder::Release => {
                AtomicOrder::Acquire
            }
            AtomicOrder::SeqCst => AtomicOrder::SeqCst,
        };
        let (_, res) = self.emit_val(
            Opcode::AtomicLoad,
            InstFlags::NONE,
            ir_ty,
            ValueFlags::NONE,
            &[ptr_v.raw(), align],
            ord as u16,
        );
        self.ssa(res, ir_ty)
    }

    fn load_operand(
        &mut self,
        place: PlaceRef<'tcx, Self::Value>,
    ) -> OperandRef<'tcx, Self::Value> {
        if place.layout.is_zst() {
            return OperandRef::zero_sized(place.layout);
        }
        let val = match place.layout.backend_repr {
            BackendRepr::Scalar(scalar) => {
                let llty = self.cx.backend_type(place.layout);
                let loaded = self.load_from_place(llty, place.val);
                if !scalar.is_always_valid(self.cx) {
                    if matches!(scalar.primitive(), rustc_abi::Primitive::Pointer(_))
                        && !scalar.valid_range(self.cx).contains(0)
                    {
                        self.nonnull_metadata(loaded);
                    } else if matches!(scalar.primitive(), rustc_abi::Primitive::Int(..)) {
                        self.range_metadata(loaded, scalar.valid_range(self.cx));
                    }
                }
                OperandValue::Immediate(self.to_immediate_scalar(loaded, scalar))
            }
            BackendRepr::SimdVector { .. } | BackendRepr::SimdScalableVector { .. } => {
                let llty = self.cx.backend_type(place.layout);
                let loaded = self.load_from_place(llty, place.val);
                OperandValue::Immediate(loaded)
            }
            BackendRepr::ScalarPair { a, b, b_offset } => {
                let a_ty = self
                    .cx
                    .scalar_pair_element_backend_type(place.layout, 0, false);
                let b_ty = self
                    .cx
                    .scalar_pair_element_backend_type(place.layout, 1, false);
                let a_raw = self.load(a_ty, place.val.llval, place.val.align);
                let a_imm = self.to_immediate_scalar(a_raw, a);

                let b_ptr =
                    self.inbounds_ptradd(place.val.llval, self.cx.const_usize(b_offset.bytes()));
                let b_align = place.val.align.restrict_for_offset(b_offset);
                let b_raw = self.load(b_ty, b_ptr, b_align);
                let b_imm = self.to_immediate_scalar(b_raw, b);
                OperandValue::Pair(a_imm, b_imm)
            }
            BackendRepr::Memory { .. } => OperandValue::Ref(place.val),
        };
        OperandRef {
            val,
            layout: place.layout,
            move_annotation: None,
        }
    }

    fn write_operand_repeatedly(
        &mut self,
        elem: OperandRef<'tcx, Self::Value>,
        count: u64,
        dest: PlaceRef<'tcx, Self::Value>,
    ) {
        if count == 0 || elem.layout.is_zst() {
            return;
        }
        let stride = elem.layout.size;
        if count <= 8 {
            for i in 0..count {
                let off = Size::from_bytes(i * stride.bytes());
                let elem_ptr = if i == 0 {
                    dest.val.llval
                } else {
                    self.inbounds_ptradd(dest.val.llval, self.cx.const_usize(off.bytes()))
                };
                let elem_align = dest.val.align.restrict_for_offset(off);
                let elem_place = PlaceRef::new_sized_aligned(elem_ptr, elem.layout, elem_align);
                elem.val.store(self, elem_place);
            }
            return;
        }

        // Emit an SSA loop using a local counter stack slot (`mem2reg`-friendly).
        let usize_ty = self.cx.type_isize();
        let idx_slot = self.alloca(Size::from_bytes(8), Align::EIGHT);
        let zero = self.cx.const_usize(0);
        let one = self.cx.const_usize(1);
        let total = self.cx.const_usize(count);
        self.store(zero, idx_slot, Align::EIGHT);

        let header_bb = self.append_sibling_block("repeat_hdr");
        let body_bb = self.append_sibling_block("repeat_body");
        let exit_bb = self.append_sibling_block("repeat_exit");

        self.br(header_bb);
        self.switch_to_block(header_bb);
        let cur = self.load(usize_ty, idx_slot, Align::EIGHT);
        let cond = self.icmp(IntPredicate::IntULT, cur, total);
        self.cond_br(cond, body_bb, exit_bb);

        self.switch_to_block(body_bb);
        let elem_ptr = self.inbounds_gep(stride, dest.val.llval, cur);
        let elem_align = dest.val.align.restrict_for_offset(stride);
        let elem_place = PlaceRef::new_sized_aligned(elem_ptr, elem.layout, elem_align);
        elem.val.store(self, elem_place);
        let next = self.add(cur, one);
        self.store(next, idx_slot, Align::EIGHT);
        self.br(header_bb);

        self.switch_to_block(exit_bb);
    }

    fn range_metadata(&mut self, _load: Self::Value, _range: WrappingRange) {}

    fn nonnull_metadata(&mut self, load: Self::Value) {
        if let WzValue::Ssa { func, val, .. } = load {
            let mut st = self.cx.state.borrow_mut();
            if let Some(f) = st.module.defined_func_mut(func)
                && let Some(meta) = f.values.get_mut(val.index())
            {
                meta.flags = meta.flags.union(ValueFlags::NON_NULL);
            }
        }
    }

    fn store_with_flags(
        &mut self,
        val: Self::Value,
        ptr: Self::Value,
        align: Align,
        flags: MemFlags,
    ) {
        let mut ir_flags = InstFlags::NONE;
        if flags.contains(MemFlags::VOLATILE) {
            ir_flags = ir_flags.union(InstFlags::VOLATILE);
        }
        if flags.contains(MemFlags::NONTEMPORAL) {
            ir_flags = ir_flags.union(InstFlags::NONTEMPORAL);
        }
        self.store_value_with_flags(val, ptr, align, ir_flags);
    }

    fn atomic_store(
        &mut self,
        val: Self::Value,
        ptr: Self::Value,
        order: AtomicOrdering,
        _volatile: bool,
        size: Size,
    ) {
        let v = self.materialize_ir(val);
        let p = self.materialize_ir(ptr);
        let align = (size.bytes() as u32).max(1).next_power_of_two();
        let ord = match atomic_order_from_rustc(order) {
            AtomicOrder::Relaxed => AtomicOrder::Relaxed,
            AtomicOrder::Release | AtomicOrder::AcqRel | AtomicOrder::Acquire => {
                AtomicOrder::Release
            }
            AtomicOrder::SeqCst => AtomicOrder::SeqCst,
        };
        self.emit_void(
            Opcode::AtomicStore,
            InstFlags::NONE,
            &[p.raw(), v.raw(), align],
            ord as u16,
        );
    }

    fn gep(&mut self, stride: Size, ptr: Self::Value, index: Self::Value) -> Self::Value {
        let base = self.materialize_ir(ptr);
        let idx_raw = self.materialize_ir(index);
        let idx_ty = self.ir_value_type(idx_raw);
        let idx64 = match idx_ty.int_bits() {
            Some(64) => idx_raw,
            Some(w) if w < 64 => {
                self.emit_val(
                    Opcode::SExt,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[idx_raw.raw()],
                    0,
                )
                .1
            }
            Some(_) => {
                self.emit_val(
                    Opcode::Trunc,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[idx_raw.raw()],
                    0,
                )
                .1
            }
            None => self.coerce_ir_value(idx_raw, TypeId::I64),
        };
        let stride_bytes = stride.bytes();
        if stride_bytes == 0 {
            return self.ssa(base, TypeId::PTR);
        }
        let byte_off = if stride_bytes == 1 {
            idx64
        } else if stride_bytes.is_power_of_two() {
            let shift = self.cx.state.borrow_mut().materialize_hoisted_const(
                self.func,
                HoistedConstKey::Int(TypeId::I64, u128::from(stride_bytes.trailing_zeros())),
            );
            self.emit_val(
                Opcode::Shl,
                InstFlags::NONE,
                TypeId::I64,
                ValueFlags::NONE,
                &[idx64.raw(), shift.raw()],
                0,
            )
            .1
        } else {
            let s = self.cx.state.borrow_mut().materialize_hoisted_const(
                self.func,
                HoistedConstKey::Int(TypeId::I64, u128::from(stride_bytes)),
            );
            self.emit_val(
                Opcode::Mul,
                InstFlags::NONE,
                TypeId::I64,
                ValueFlags::NONE,
                &[idx64.raw(), s.raw()],
                0,
            )
            .1
        };
        let (_, res) = self.emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[base.raw(), byte_off.raw()],
            0,
        );
        self.ssa(res, TypeId::PTR)
    }

    fn trunc(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::Trunc, val, dest_ty)
    }

    fn sext(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::SExt, val, dest_ty)
    }

    fn zext(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::ZExt, val, dest_ty)
    }

    fn fptoui_sat(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::FPToUISat, val, dest_ty)
    }

    fn fptosi_sat(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::FPToSISat, val, dest_ty)
    }

    fn fptoui(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::FPToUI, val, dest_ty)
    }

    fn fptosi(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::FPToSI, val, dest_ty)
    }

    fn uitofp(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::UIToFP, val, dest_ty)
    }

    fn sitofp(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::SIToFP, val, dest_ty)
    }

    fn fptrunc(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::FPTrunc, val, dest_ty)
    }

    fn fpext(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        self.emit_cast(Opcode::FPExt, val, dest_ty)
    }

    fn ptrtoint(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        let a = self.materialize_ir(val);
        let dst = dest_ty.as_ir().unwrap_or(TypeId::I64);
        let res = self.coerce_ir_value(a, dst);
        self.ssa(res, dst)
    }

    fn inttoptr(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        let a = self.materialize_ir(val);
        let dst = dest_ty.as_ir().unwrap_or(TypeId::PTR);
        let res = self.coerce_ir_value(a, dst);
        self.ssa(res, dst)
    }

    fn bitcast(&mut self, val: Self::Value, dest_ty: Self::Type) -> Self::Value {
        let src_ty = self.cx.val_ty(val);
        if src_ty == dest_ty {
            return val;
        }
        if let (WzType::Ir(s_ir), WzType::Ir(d_ir)) = (src_ty, dest_ty) {
            let ptr_bits = self.cx.target.pointer_bits() as u32;
            if s_ir.is_ptr() && d_ir.is_int() {
                return self.ptrtoint(val, dest_ty);
            }
            if s_ir.is_int() && d_ir.is_ptr() {
                return self.inttoptr(val, dest_ty);
            }
            if s_ir.bit_width(ptr_bits).is_some()
                && s_ir.bit_width(ptr_bits) == d_ir.bit_width(ptr_bits)
            {
                let a = self.materialize_ir(val);
                let (_, r) = self.emit_val(
                    Opcode::Bitcast,
                    InstFlags::NONE,
                    d_ir,
                    ValueFlags::NONE,
                    &[a.raw()],
                    0,
                );
                return self.ssa(r, d_ir);
            }
        }
        // Keep 64-bit integer/float SoftVec bitcasts packed in `I64` without stack
        // temps or unnecessary lane unpack/repack sequences (e.g. NEON `vreinterpret`),
        // while preserving `ty: dest_ty` so ABI call flattening, `extract_element`,
        // `select`, and `emit_binop` keep exact `SoftVec` type information.
        if self.is_packed_64bit_soft_vec(dest_ty) {
            if src_ty == WzType::Ir(TypeId::I64) {
                let vid = self.materialize_ir(val);
                return WzValue::Ssa {
                    func: self.func,
                    val: vid,
                    ty: dest_ty,
                };
            }
            if src_ty == WzType::Ir(TypeId::F64) {
                let a = self.materialize_ir(val);
                let (_, r) = self.emit_val(
                    Opcode::Bitcast,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[a.raw()],
                    0,
                );
                return WzValue::Ssa {
                    func: self.func,
                    val: r,
                    ty: dest_ty,
                };
            }
            if self.is_packed_64bit_soft_vec(src_ty) {
                if let WzValue::Ssa { val: vid, .. } = val
                    && self.ir_value_type(vid) == TypeId::I64
                {
                    return WzValue::Ssa {
                        func: self.func,
                        val: vid,
                        ty: dest_ty,
                    };
                }
                let packed = self.pack_value_to_ir(val, TypeId::I64);
                return WzValue::Ssa {
                    func: self.func,
                    val: packed,
                    ty: dest_ty,
                };
            }
        }
        if self.is_packed_64bit_soft_vec(src_ty)
            && matches!(dest_ty, WzType::Ir(TypeId::I64 | TypeId::F64))
        {
            let packed = self.pack_value_to_ir(val, TypeId::I64);
            if dest_ty == WzType::Ir(TypeId::I64) {
                return self.ssa(packed, TypeId::I64);
            }
            let (_, r) = self.emit_val(
                Opcode::Bitcast,
                InstFlags::NONE,
                TypeId::F64,
                ValueFlags::NONE,
                &[packed.raw()],
                0,
            );
            return self.ssa(r, TypeId::F64);
        }
        // Fallback through stack temporary for aggregate / SoftVec bitcasts.
        let (src_sz, src_al) = self.cx.state.borrow().type_size_align(src_ty);
        let (dst_sz, dst_al) = self.cx.state.borrow().type_size_align(dest_ty);
        let sz = src_sz.max(dst_sz).max(1);
        let al = Align::from_bytes(u64::from(src_al.max(dst_al))).unwrap_or(Align::EIGHT);
        let tmp = self.alloca(Size::from_bytes(sz), al);
        if src_sz < dst_sz {
            let ptr_v = self.materialize_ir(tmp);
            let zero_b = self.hoist_const_int(TypeId::I8, 0);
            let len_v = self.hoist_const_int(TypeId::I64, sz);
            self.emit_void(
                Opcode::Memset,
                InstFlags::NONE,
                &[ptr_v.raw(), zero_b.raw(), len_v.raw(), al.bytes() as u32],
                0,
            );
        }
        self.store(val, tmp, al);
        self.load(dest_ty, tmp, al)
    }

    fn intcast(&mut self, val: Self::Value, dest_ty: Self::Type, is_signed: bool) -> Self::Value {
        let src_ty = self.cx.val_ty(val);
        if src_ty == dest_ty {
            return val;
        }
        let a = self.materialize_ir(val);
        let a_ty = self.ir_value_type(a);
        let d_ty = dest_ty.as_ir().unwrap_or(TypeId::I64);
        if a_ty == d_ty {
            return self.ssa(a, d_ty);
        }
        match (a_ty.int_bits(), d_ty.int_bits()) {
            (Some(sb), Some(db)) if db > sb => {
                let op = if is_signed {
                    Opcode::SExt
                } else {
                    Opcode::ZExt
                };
                self.emit_cast(op, val, dest_ty)
            }
            (Some(sb), Some(db)) if db < sb => self.emit_cast(Opcode::Trunc, val, dest_ty),
            _ => self.bitcast(val, dest_ty),
        }
    }

    fn pointercast(&mut self, val: Self::Value, _dest_ty: Self::Type) -> Self::Value {
        // Opaque pointers in wz-ir require no cast between pointer types.
        val
    }

    fn icmp(&mut self, op: IntPredicate, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        let pred = icmp_pred_from_rustc(op);
        if let Some((ty, le)) = self.unpack_agg_elements(lhs)
            && let Some((_, re)) = self.unpack_agg_elements(rhs)
        {
            let count = le.len() as u64;
            let elem_bits = self
                .cx
                .vector_element_type_and_length(ty)
                .and_then(|(e, _)| self.cx.int_width(e))
                .unwrap_or(32);
            let mask_elem = match elem_bits {
                8 => TypeId::I8,
                16 => TypeId::I16,
                32 => TypeId::I32,
                64 => TypeId::I64,
                _ => TypeId::I32,
            };
            let mask_ty = self.cx.vector_type(mask_elem, count);
            let mut out = Vec::with_capacity(le.len());
            for (a, b) in le.into_iter().zip(re) {
                let cmp = self.icmp(op, a, b);
                let ext = self.sext(cmp, WzType::Ir(mask_elem));
                out.push(ext);
            }
            return self.build_vector_from_lanes(mask_ty, &out);
        }
        let a = self.materialize_ir(lhs);
        let b_raw = self.materialize_ir(rhs);
        let a_ty = self.ir_value_type(a);
        let b = self.coerce_ir_value(b_raw, a_ty);
        let res_ty = a_ty.vec_mask_type().unwrap_or(TypeId::I1);
        let (_, res) = self.emit_val(
            Opcode::ICmp,
            InstFlags::NONE,
            res_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            pred as u16,
        );
        self.ssa(res, res_ty)
    }

    fn fcmp(&mut self, op: RealPredicate, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        let pred = match fcmp_pred_from_rustc(op) {
            Ok(p) => p,
            Err(const_val) => {
                let lhs_ty = self.cx.val_ty(lhs);
                if let WzType::Ir(vty) = lhs_ty
                    && let Some(mask_vty) = vty.vec_mask_type()
                {
                    if !const_val {
                        return self.cx.const_null(WzType::Ir(mask_vty));
                    }
                    let (width, _, _) = mask_vty.vec_info().unwrap();
                    let mut bytes = [0u8; 64];
                    let len = width.bytes() as usize;
                    bytes[..len].fill(0xFF);
                    return self.cx.state.borrow_mut().intern_const(ConstDef::Vec {
                        ty: mask_vty,
                        payload: Box::new((bytes, len as u8)),
                    });
                }
                if let Some((elem_ty, count)) = self.cx.vector_element_type_and_length(lhs_ty) {
                    let mask_elem = match elem_ty.as_ir().and_then(TypeId::float_bits) {
                        Some(16) => TypeId::I16,
                        Some(32) => TypeId::I32,
                        Some(64) => TypeId::I64,
                        _ => TypeId::I32,
                    };
                    let lane_val = if const_val {
                        self.cx.const_int(WzType::Ir(mask_elem), -1)
                    } else {
                        self.cx.const_null(WzType::Ir(mask_elem))
                    };
                    return self.vector_splat(count, lane_val);
                }
                return self.cx.const_bool(const_val);
            }
        };
        if let Some((ty, le)) = self.unpack_agg_elements(lhs)
            && let Some((_, re)) = self.unpack_agg_elements(rhs)
        {
            let count = le.len() as u64;
            let mask_elem = match self
                .cx
                .vector_element_type_and_length(ty)
                .and_then(|(e, _)| e.as_ir())
                .and_then(TypeId::float_bits)
            {
                Some(16) => TypeId::I16,
                Some(32) => TypeId::I32,
                Some(64) => TypeId::I64,
                _ => TypeId::I32,
            };
            let mask_ty = self.cx.vector_type(mask_elem, count);
            let mut out = Vec::with_capacity(le.len());
            for (a, b) in le.into_iter().zip(re) {
                let cmp = self.fcmp(op, a, b);
                let ext = self.sext(cmp, WzType::Ir(mask_elem));
                out.push(ext);
            }
            return self.build_vector_from_lanes(mask_ty, &out);
        }
        let a = self.materialize_ir(lhs);
        let b_raw = self.materialize_ir(rhs);
        let a_ty = self.ir_value_type(a);
        let b = self.coerce_ir_value(b_raw, a_ty);
        let res_ty = a_ty.vec_mask_type().unwrap_or(TypeId::I1);
        let (_, res) = self.emit_val(
            Opcode::FCmp,
            InstFlags::NONE,
            res_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            pred as u16,
        );
        self.ssa(res, res_ty)
    }

    fn memcpy(
        &mut self,
        dst: Self::Value,
        dst_align: Align,
        src: Self::Value,
        src_align: Align,
        size: Self::Value,
        flags: MemFlags,
        _tt: Option<FncTree>,
    ) {
        let d = self.materialize_ir(dst);
        let s = self.materialize_ir(src);
        let len_raw = self.materialize_ir(size);
        let len = self.coerce_ir_value(len_raw, TypeId::I64);
        let align = (dst_align.min(src_align).bytes() as u32).max(1);
        let ir_flags = if flags.contains(MemFlags::VOLATILE) {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        self.emit_void(
            Opcode::Memcpy,
            ir_flags,
            &[d.raw(), s.raw(), len.raw(), align],
            0,
        );
    }

    fn memmove(
        &mut self,
        dst: Self::Value,
        dst_align: Align,
        src: Self::Value,
        src_align: Align,
        size: Self::Value,
        flags: MemFlags,
    ) {
        let d = self.materialize_ir(dst);
        let s = self.materialize_ir(src);
        let len_raw = self.materialize_ir(size);
        let len = self.coerce_ir_value(len_raw, TypeId::I64);
        let align = (dst_align.min(src_align).bytes() as u32).max(1);
        let ir_flags = if flags.contains(MemFlags::VOLATILE) {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        self.emit_void(
            Opcode::Memmove,
            ir_flags,
            &[d.raw(), s.raw(), len.raw(), align],
            0,
        );
    }

    fn memset(
        &mut self,
        ptr: Self::Value,
        fill_byte: Self::Value,
        size: Self::Value,
        align: Align,
        flags: MemFlags,
    ) {
        // `[MaybeUninit::uninit(); N]` (and other all-uninit repeat constants) reach
        // here as `memset(dst, undef, len)`. Writing "undefined" bytes leaves the
        // destination's contents unspecified, which is exactly what not writing at
        // all does, so a non-volatile undef/poison fill is elided instead of being
        // materialized as a use of an undefined value.
        if !flags.contains(MemFlags::VOLATILE) && self.is_undef_or_poison_value(fill_byte) {
            return;
        }
        let p = self.materialize_ir(ptr);
        let b_raw = self.materialize_ir(fill_byte);
        let b = self.coerce_ir_value(b_raw, TypeId::I8);
        let len_raw = self.materialize_ir(size);
        let len = self.coerce_ir_value(len_raw, TypeId::I64);
        let al = (align.bytes() as u32).max(1);
        let ir_flags = if flags.contains(MemFlags::VOLATILE) {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        self.emit_void(
            Opcode::Memset,
            ir_flags,
            &[p.raw(), b.raw(), len.raw(), al],
            0,
        );
    }

    fn vscale(&mut self, ty: Self::Type) -> Self::Value {
        self.cx.const_uint(ty, 1)
    }

    fn select(
        &mut self,
        cond: Self::Value,
        then_val: Self::Value,
        else_val: Self::Value,
    ) -> Self::Value {
        let cond_ty = self.cx.val_ty(cond);
        // Vector select (`select <N x mask>, then_vec, else_vec`)
        if self.cx.vector_element_type_and_length(cond_ty).is_some() {
            let tv_ty = self.cx.val_ty(then_val);
            if let (WzType::Ir(c_ir), WzType::Ir(t_ir)) = (cond_ty, tv_ty)
                && c_ir.is_vec()
                && t_ir.is_vec()
                && c_ir.vec_info().map(|(w, _, _)| w) == t_ir.vec_info().map(|(w, _, _)| w)
            {
                let c = self.materialize_ir(cond);
                let t = self.materialize_ir(then_val);
                let e = self.materialize_ir(else_val);
                let (_, r) = self.emit_val(
                    Opcode::VecSelect,
                    InstFlags::MSB_SELECT,
                    t_ir,
                    ValueFlags::NONE,
                    &[c.raw(), t.raw(), e.raw()],
                    0,
                );
                return self.ssa(r, t_ir);
            }
            if let Some((_, lanes)) = self.cx.vector_element_type_and_length(tv_ty) {
                let mut out = Vec::with_capacity(lanes as usize);
                for i in 0..lanes {
                    let idx = self.cx.const_u32(i as u32);
                    let cm = self.extract_element(cond, idx);
                    let zero = self.cx.const_null(self.cx.val_ty(cm));
                    let bit = self.icmp(IntPredicate::IntNE, cm, zero);
                    let tv = self.extract_element(then_val, idx);
                    let ev = self.extract_element(else_val, idx);
                    out.push(self.select(bit, tv, ev));
                }
                return self.build_vector_from_lanes(tv_ty, &out);
            }
        }

        // Scalar condition selecting aggregate / pair / SoftVec element-wise.
        if let Some((ty, te)) = self.unpack_agg_elements(then_val)
            && let Some((_, ee)) = self.unpack_agg_elements(else_val)
        {
            let elems = te
                .into_iter()
                .zip(ee)
                .map(|(t, e)| self.select(cond, t, e))
                .collect();
            return self.cx.state.borrow_mut().intern_agg_val(ty, elems);
        }

        let c = self.materialize_ir(cond);
        let c = self.coerce_ir_value(c, TypeId::I1);
        let t = self.materialize_ir(then_val);
        let e_raw = self.materialize_ir(else_val);
        let ty = self.ir_value_type(t);
        let e = self.coerce_ir_value(e_raw, ty);
        let (_, res) = self.emit_val(
            Opcode::Select,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[c.raw(), t.raw(), e.raw()],
            0,
        );
        self.ssa(res, ty)
    }

    fn va_arg(&mut self, list: Self::Value, ty: Self::Type) -> Self::Value {
        let list_ptr = self.materialize_ir(list);
        let (sz, al) = self.cx.state.borrow().type_size_align(ty);
        if sz == 0 {
            return WzValue::Zst;
        }

        match (self.cx.target.arch, self.cx.target.os) {
            // Apple ARM64 (`AppleAapcs64`): `va_list` is a simple `char*` pointing to
            // 8-byte-aligned stack slots (or naturally aligned for >8B alignments).
            (Arch::AArch64, Os::MacOs) => {
                let cur_ptr = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), 8],
                        0,
                    )
                    .1;
                let aligned_ptr = if al > 8 {
                    let cur_int = self
                        .emit_val(
                            Opcode::PtrToInt,
                            InstFlags::NONE,
                            TypeId::I64,
                            ValueFlags::NONE,
                            &[cur_ptr.raw()],
                            0,
                        )
                        .1;
                    let neg_int = self
                        .emit_val(
                            Opcode::Neg,
                            InstFlags::NONE,
                            TypeId::I64,
                            ValueFlags::NONE,
                            &[cur_int.raw()],
                            0,
                        )
                        .1;
                    let mask = self.hoist_const_int(TypeId::I64, u64::from(al - 1));
                    let delta = self
                        .emit_val(
                            Opcode::And,
                            InstFlags::NONE,
                            TypeId::I64,
                            ValueFlags::NONE,
                            &[neg_int.raw(), mask.raw()],
                            0,
                        )
                        .1;
                    self.emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[cur_ptr.raw(), delta.raw()],
                        0,
                    )
                    .1
                } else {
                    cur_ptr
                };
                let load_align = Align::from_bytes(u64::from(al.max(8))).unwrap_or(Align::EIGHT);
                let aligned_val = self.ssa(aligned_ptr, TypeId::PTR);
                let loaded = self.load(ty, aligned_val, load_align);
                let step = align_up(sz.max(8), 8);
                let step_v = self.hoist_const_int(TypeId::I64, step);
                let next_ptr = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[aligned_ptr.raw(), step_v.raw()],
                        0,
                    )
                    .1;
                self.emit_void(
                    Opcode::Store,
                    InstFlags::NONE,
                    &[list_ptr.raw(), next_ptr.raw(), 8],
                    0,
                );
                loaded
            }

            // Windows x64 / ARM64 (`Win64`): `va_list` is a `char*` walking 8-byte slots;
            // arguments > 8 bytes are passed by pointer in the 8-byte slot.
            (_, Os::Windows) => {
                let cur_ptr = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), 8],
                        0,
                    )
                    .1;
                let step_v = self.hoist_const_int(TypeId::I64, 8);
                let next_ptr = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[cur_ptr.raw(), step_v.raw()],
                        0,
                    )
                    .1;
                self.emit_void(
                    Opcode::Store,
                    InstFlags::NONE,
                    &[list_ptr.raw(), next_ptr.raw(), 8],
                    0,
                );
                if sz > 8 {
                    let indirect_ptr = self
                        .emit_val(
                            Opcode::Load,
                            InstFlags::NONE,
                            TypeId::PTR,
                            ValueFlags::NONE,
                            &[cur_ptr.raw(), 8],
                            0,
                        )
                        .1;
                    let load_align =
                        Align::from_bytes(u64::from(al.max(1))).unwrap_or(Align::EIGHT);
                    self.load(ty, self.ssa(indirect_ptr, TypeId::PTR), load_align)
                } else {
                    let load_align =
                        Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);
                    self.load(ty, self.ssa(cur_ptr, TypeId::PTR), load_align)
                }
            }

            // System V AMD64 (`SysV64` on Linux/macOS x86_64): 24-byte `struct __va_list_tag`:
            //   { u32 gp_offset (0), u32 fp_offset (4), *mut u8 overflow_arg_area (8),
            //     *mut u8 reg_save_area (16) }.
            (Arch::X86_64, Os::Linux | Os::MacOs) => {
                let Some(ir_ty) = ty.as_ir() else {
                    self.cx.tcx.dcx().span_fatal(
                        self.cur_span,
                        format!("wz-mir: unsupported aggregate SysV64 `va_arg` (size {sz} bytes)"),
                    );
                };
                let is_fp = matches!(ir_ty, TypeId::F32 | TypeId::F64);
                let is_gp = (ir_ty.is_int() || ir_ty.is_ptr()) && sz <= 8;
                if !is_fp && !is_gp {
                    self.cx.tcx.dcx().span_fatal(
                        self.cur_span,
                        format!("wz-mir: unsupported SysV64 `va_arg` type `{ir_ty}`"),
                    );
                }

                let (off_field_byte, max_off, reg_step) = if is_fp {
                    (4u64, 160u64, 16u64)
                } else {
                    (0u64, 40u64, 8u64)
                };
                let ptr_slot = self.alloca(Size::from_bytes(8), Align::EIGHT);
                let off_ptr = if off_field_byte == 0 {
                    list_ptr
                } else {
                    let off_c = self.hoist_const_int(TypeId::I64, off_field_byte);
                    self.emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), off_c.raw()],
                        0,
                    )
                    .1
                };
                let cur_off = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::I32,
                        ValueFlags::NONE,
                        &[off_ptr.raw(), 4],
                        0,
                    )
                    .1;
                let max_off_v = self.hoist_const_int(TypeId::I32, max_off);
                let in_regs = self
                    .emit_val(
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        ValueFlags::NONE,
                        &[cur_off.raw(), max_off_v.raw()],
                        ICmpPred::Ule as u16,
                    )
                    .1;

                let reg_bb = self.append_sibling_block("va_sysv_reg");
                let ovf_bb = self.append_sibling_block("va_sysv_ovf");
                let merge_bb = self.append_sibling_block("va_sysv_merge");
                let in_regs_val = self.ssa(in_regs, TypeId::I1);
                self.cond_br(in_regs_val, reg_bb, ovf_bb);

                self.switch_to_block(reg_bb);
                let rsa_off_c = self.hoist_const_int(TypeId::I64, 16);
                let rsa_field = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), rsa_off_c.raw()],
                        0,
                    )
                    .1;
                let rsa = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[rsa_field.raw(), 8],
                        0,
                    )
                    .1;
                let cur_off_64 = self
                    .emit_val(
                        Opcode::ZExt,
                        InstFlags::NONE,
                        TypeId::I64,
                        ValueFlags::NONE,
                        &[cur_off.raw()],
                        0,
                    )
                    .1;
                let reg_arg_ptr = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[rsa.raw(), cur_off_64.raw()],
                        0,
                    )
                    .1;
                let step32 = self.hoist_const_int(TypeId::I32, reg_step);
                let next_off = self
                    .emit_val(
                        Opcode::Add,
                        InstFlags::NONE,
                        TypeId::I32,
                        ValueFlags::NONE,
                        &[cur_off.raw(), step32.raw()],
                        0,
                    )
                    .1;
                self.emit_void(
                    Opcode::Store,
                    InstFlags::NONE,
                    &[off_ptr.raw(), next_off.raw(), 4],
                    0,
                );
                let reg_arg_val = self.ssa(reg_arg_ptr, TypeId::PTR);
                self.store(reg_arg_val, ptr_slot, Align::EIGHT);
                self.br(merge_bb);

                self.switch_to_block(ovf_bb);
                let ovf_off_c = self.hoist_const_int(TypeId::I64, 8);
                let ovf_field = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), ovf_off_c.raw()],
                        0,
                    )
                    .1;
                let ovf_ptr = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[ovf_field.raw(), 8],
                        0,
                    )
                    .1;
                let step8 = self.hoist_const_int(TypeId::I64, 8);
                let next_ovf = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[ovf_ptr.raw(), step8.raw()],
                        0,
                    )
                    .1;
                self.emit_void(
                    Opcode::Store,
                    InstFlags::NONE,
                    &[ovf_field.raw(), next_ovf.raw(), 8],
                    0,
                );
                let ovf_val = self.ssa(ovf_ptr, TypeId::PTR);
                self.store(ovf_val, ptr_slot, Align::EIGHT);
                self.br(merge_bb);

                self.switch_to_block(merge_bb);
                let chosen_ptr = self.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
                let load_align = Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);
                self.load(ty, chosen_ptr, load_align)
            }

            // Standard ARM64 AAPCS64 (`Aapcs64` on Linux): 32-byte `struct __va_list`:
            //   { *mut u8 __stack (0), *mut u8 __gr_top (8), *mut u8 __vr_top (16),
            //     i32 __gr_offs (24), i32 __vr_offs (28) }.
            (Arch::AArch64, Os::Linux) => {
                let Some(ir_ty) = ty.as_ir() else {
                    self.cx.tcx.dcx().span_fatal(
                        self.cur_span,
                        format!("wz-mir: unsupported aggregate Aapcs64 `va_arg` (size {sz} bytes)"),
                    );
                };
                let is_fp = matches!(ir_ty, TypeId::F32 | TypeId::F64);
                let is_gp = (ir_ty.is_int() || ir_ty.is_ptr()) && sz <= 8;
                if !is_fp && !is_gp {
                    self.cx.tcx.dcx().span_fatal(
                        self.cur_span,
                        format!("wz-mir: unsupported Aapcs64 `va_arg` type `{ir_ty}`"),
                    );
                }

                let (top_field_byte, offs_field_byte, reg_step) = if is_fp {
                    (16u64, 28u64, 16u64)
                } else {
                    (8u64, 24u64, 8u64)
                };
                let ptr_slot = self.alloca(Size::from_bytes(8), Align::EIGHT);
                let offs_off_c = self.hoist_const_int(TypeId::I64, offs_field_byte);
                let offs_ptr = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), offs_off_c.raw()],
                        0,
                    )
                    .1;
                let cur_offs = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::I32,
                        ValueFlags::NONE,
                        &[offs_ptr.raw(), 4],
                        0,
                    )
                    .1;
                let zero32 = self.hoist_const_int(TypeId::I32, 0);
                let is_neg = self
                    .emit_val(
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        ValueFlags::NONE,
                        &[cur_offs.raw(), zero32.raw()],
                        ICmpPred::Slt as u16,
                    )
                    .1;
                let step32 = self.hoist_const_int(TypeId::I32, reg_step);
                let next_offs = self
                    .emit_val(
                        Opcode::Add,
                        InstFlags::NONE,
                        TypeId::I32,
                        ValueFlags::NONE,
                        &[cur_offs.raw(), step32.raw()],
                        0,
                    )
                    .1;
                let fits = self
                    .emit_val(
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        ValueFlags::NONE,
                        &[next_offs.raw(), zero32.raw()],
                        ICmpPred::Sle as u16,
                    )
                    .1;
                let in_regs = self
                    .emit_val(
                        Opcode::And,
                        InstFlags::NONE,
                        TypeId::I1,
                        ValueFlags::NONE,
                        &[is_neg.raw(), fits.raw()],
                        0,
                    )
                    .1;

                let reg_bb = self.append_sibling_block("va_aapcs_reg");
                let stk_bb = self.append_sibling_block("va_aapcs_stk");
                let merge_bb = self.append_sibling_block("va_aapcs_merge");
                let in_regs_val = self.ssa(in_regs, TypeId::I1);
                self.cond_br(in_regs_val, reg_bb, stk_bb);

                self.switch_to_block(reg_bb);
                let top_off_c = self.hoist_const_int(TypeId::I64, top_field_byte);
                let top_field = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), top_off_c.raw()],
                        0,
                    )
                    .1;
                let top_ptr = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[top_field.raw(), 8],
                        0,
                    )
                    .1;
                let cur_offs_64 = self
                    .emit_val(
                        Opcode::SExt,
                        InstFlags::NONE,
                        TypeId::I64,
                        ValueFlags::NONE,
                        &[cur_offs.raw()],
                        0,
                    )
                    .1;
                let reg_arg_ptr = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[top_ptr.raw(), cur_offs_64.raw()],
                        0,
                    )
                    .1;
                self.emit_void(
                    Opcode::Store,
                    InstFlags::NONE,
                    &[offs_ptr.raw(), next_offs.raw(), 4],
                    0,
                );
                let reg_arg_val = self.ssa(reg_arg_ptr, TypeId::PTR);
                self.store(reg_arg_val, ptr_slot, Align::EIGHT);
                self.br(merge_bb);

                self.switch_to_block(stk_bb);
                let stk_ptr = self
                    .emit_val(
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[list_ptr.raw(), 8],
                        0,
                    )
                    .1;
                let step8 = self.hoist_const_int(TypeId::I64, 8);
                let next_stk = self
                    .emit_val(
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NONE,
                        &[stk_ptr.raw(), step8.raw()],
                        0,
                    )
                    .1;
                self.emit_void(
                    Opcode::Store,
                    InstFlags::NONE,
                    &[list_ptr.raw(), next_stk.raw(), 8],
                    0,
                );
                let stk_val = self.ssa(stk_ptr, TypeId::PTR);
                self.store(stk_val, ptr_slot, Align::EIGHT);
                self.br(merge_bb);

                self.switch_to_block(merge_bb);
                let chosen_ptr = self.load(WzType::Ir(TypeId::PTR), ptr_slot, Align::EIGHT);
                let load_align = Align::from_bytes(u64::from(al.clamp(1, 8))).unwrap_or(Align::ONE);
                self.load(ty, chosen_ptr, load_align)
            }
        }
    }

    fn extract_element(&mut self, vec: Self::Value, idx: Self::Value) -> Self::Value {
        let vec_ty = self.cx.val_ty(vec);
        if let Some((_, elems)) = self.unpack_agg_elements(vec) {
            if let Some(i) = self.cx.const_to_opt_uint(idx) {
                return elems
                    .get(i as usize)
                    .copied()
                    .unwrap_or_else(|| self.cx.const_undef(self.cx.val_ty(elems[0])));
            }
            // Dynamic index on SoftVec: spill to stack and load at `idx * elem_size`.
            let elem_ty = self
                .cx
                .vector_element_type(vec_ty)
                .unwrap_or(WzType::Ir(TypeId::I32));
            let (sz, al) = self.cx.state.borrow().type_size_align(vec_ty);
            let align = Align::from_bytes(u64::from(al)).unwrap_or(Align::EIGHT);
            let tmp = self.alloca(Size::from_bytes(sz.max(1)), align);
            self.store(vec, tmp, align);
            let (esz, eal) = self.cx.state.borrow().type_size_align(elem_ty);
            let eptr = self.inbounds_gep(Size::from_bytes(esz), tmp, idx);
            return self.load(
                elem_ty,
                eptr,
                Align::from_bytes(u64::from(eal)).unwrap_or(Align::ONE),
            );
        }
        if let WzType::Ir(ir_vec) = vec_ty
            && let Some((_, lane_ty, count)) = ir_vec.vec_info()
        {
            if let Some(i) = self.cx.const_to_opt_uint(idx)
                && i < u64::from(count)
            {
                let v = self.materialize_ir(vec);
                let res_ty = lane_ty.scalar_type();
                let (_, r) = self.emit_val(
                    Opcode::VecExtractLane,
                    InstFlags::NONE,
                    res_ty,
                    ValueFlags::NONE,
                    &[v.raw()],
                    i as u16,
                );
                return self.ssa(r, res_ty);
            }
            // Dynamic lane index: spill native vector to stack and load lane dynamically.
            let (sz, al) = self.cx.state.borrow().type_size_align(vec_ty);
            let align = Align::from_bytes(u64::from(al)).unwrap_or(Align::from_bytes(16).unwrap());
            let tmp = self.alloca(Size::from_bytes(sz), align);
            self.store(vec, tmp, align);
            let esz = u64::from(lane_ty.bytes());
            let eptr = self.inbounds_gep(Size::from_bytes(esz), tmp, idx);
            return self.load(
                WzType::Ir(lane_ty.scalar_type()),
                eptr,
                Align::from_bytes(esz).unwrap_or(Align::ONE),
            );
        }
        vec
    }

    fn vector_splat(&mut self, num_elts: u64, elt: Self::Value) -> Self::Value {
        let elt_ty = self.cx.val_ty(elt);
        let elem_ir = elt_ty.as_ir().unwrap_or(TypeId::I32);
        let vec_ty = self.cx.vector_type(elem_ir, num_elts);
        if let WzType::Ir(ir_vec) = vec_ty
            && ir_vec.is_vec()
        {
            let s = self.materialize_ir(elt);
            let (_, r) = self.emit_val(
                Opcode::VecSplat,
                InstFlags::NONE,
                ir_vec,
                ValueFlags::NONE,
                &[s.raw()],
                0,
            );
            return self.ssa(r, ir_vec);
        }
        let elems = vec![elt; num_elts as usize];
        self.cx.state.borrow_mut().intern_agg_val(vec_ty, elems)
    }

    fn extract_value(&mut self, agg_val: Self::Value, idx: u64) -> Self::Value {
        if let Some((_, elems)) = self.unpack_agg_elements(agg_val) {
            return elems[idx as usize];
        }
        let v = self.materialize_ir(agg_val);
        let vty = self.ir_value_type(v);
        if let Some((t0, t1)) = vty.pair_elements() {
            let res_ty = if idx == 0 { t0 } else { t1 };
            let (_, r) = self.emit_val(
                Opcode::ExtractResult,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[v.raw()],
                idx as u16,
            );
            return self.ssa(r, res_ty);
        }
        agg_val
    }

    fn insert_value(&mut self, agg_val: Self::Value, elt: Self::Value, idx: u64) -> Self::Value {
        let ty = self.cx.val_ty(agg_val);
        let mut elems = match self.unpack_agg_elements(agg_val) {
            Some((_, e)) => e,
            None => vec![elt],
        };
        let i = idx as usize;
        if i >= elems.len() {
            elems.resize(i + 1, WzValue::Zst);
        }
        elems[i] = elt;
        self.cx.state.borrow_mut().intern_agg_val(ty, elems)
    }

    fn set_personality_fn(&mut self, personality: Self::Function) {
        if self.cx.tcx.sess.panic_strategy() == PanicStrategy::Abort {
            return;
        }
        let mut st = self.cx.state.borrow_mut();
        if let Some(f) = st.module.defined_func_mut(self.func) {
            f.meta.personality = Some(personality);
        }
    }

    fn cleanup_landing_pad(&mut self, pers_fn: Self::Function) -> (Self::Value, Self::Value) {
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).expect("landingpad pair");
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let f = st.module.defined_func_mut(self.func).unwrap();
            let aux = f.aux_eh.len() as u16;
            f.aux_eh.push(EhAux::LandingPad {
                personality: pers_fn,
                is_cleanup: true,
                clauses: Vec::new(),
            });
            aux
        };
        let (_, lp) = self.emit_val(
            Opcode::LandingPad,
            InstFlags::NONE,
            lp_ty,
            ValueFlags::NONE,
            &[],
            aux,
        );
        let (_, exn) = self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[lp.raw()],
            0,
        );
        let (_, sel) = self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            TypeId::I32,
            ValueFlags::NONE,
            &[lp.raw()],
            1,
        );
        (self.ssa(exn, TypeId::PTR), self.ssa(sel, TypeId::I32))
    }

    fn filter_landing_pad(&mut self, pers_fn: Self::Function) {
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).expect("landingpad pair");
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let f = st.module.defined_func_mut(self.func).unwrap();
            let aux = f.aux_eh.len() as u16;
            f.aux_eh.push(EhAux::LandingPad {
                personality: pers_fn,
                is_cleanup: false,
                clauses: vec![EhClause::Filter(Vec::new())],
            });
            aux
        };
        self.emit_val(
            Opcode::LandingPad,
            InstFlags::NONE,
            lp_ty,
            ValueFlags::NONE,
            &[],
            aux,
        );
    }

    fn resume(&mut self, exn0: Self::Value, _exn1: Self::Value) {
        let e = self.materialize_ir(exn0);
        self.emit_void(Opcode::Resume, InstFlags::NONE, &[e.raw()], 0);
    }

    fn cleanup_pad(&mut self, parent: Option<Self::Value>, args: &[Self::Value]) -> Self::Funclet {
        let mut flags = InstFlags::NONE;
        let mut words = Vec::with_capacity(args.len() + usize::from(parent.is_some()));
        if let Some(p) = parent {
            flags = InstFlags::HAS_PARENT_PAD;
            words.push(self.materialize_ir(p).raw());
        }
        for &a in args {
            words.push(self.materialize_ir(a).raw());
        }
        let (_, tok) = self.emit_val(
            Opcode::CleanupPad,
            flags,
            TypeId::TOKEN,
            ValueFlags::NONE,
            &words,
            0,
        );
        WzFunclet {
            pad_token: self.ssa(tok, TypeId::TOKEN),
        }
    }

    fn cleanup_ret(&mut self, funclet: &Self::Funclet, unwind: Option<Self::BasicBlock>) {
        let tok = self.materialize_ir(funclet.pad_token);
        if let Some(u) = unwind {
            self.emit_void(
                Opcode::CleanupRet,
                InstFlags::HAS_UNWIND_DEST,
                &[tok.raw(), u.block.raw()],
                0,
            );
        } else {
            self.emit_void(Opcode::CleanupRet, InstFlags::NONE, &[tok.raw()], 0);
        }
    }

    fn catch_pad(&mut self, parent: Self::Value, args: &[Self::Value]) -> Self::Funclet {
        let sw = self.materialize_ir(parent);
        let mut words = Vec::with_capacity(1 + args.len());
        words.push(sw.raw());
        for &a in args {
            words.push(self.materialize_ir(a).raw());
        }
        let (_, tok) = self.emit_val(
            Opcode::CatchPad,
            InstFlags::NONE,
            TypeId::TOKEN,
            ValueFlags::NONE,
            &words,
            0,
        );
        WzFunclet {
            pad_token: self.ssa(tok, TypeId::TOKEN),
        }
    }

    fn catch_switch(
        &mut self,
        parent: Option<Self::Value>,
        unwind: Option<Self::BasicBlock>,
        handlers: &[Self::BasicBlock],
    ) -> Self::Value {
        let parent_pad = parent.map(|p| self.materialize_ir(p));
        let aux = {
            let mut st = self.cx.state.borrow_mut();
            let f = st.module.defined_func_mut(self.func).unwrap();
            let aux = f.aux_eh.len() as u16;
            f.aux_eh.push(EhAux::CatchSwitch {
                parent_pad,
                handlers: handlers.iter().map(|b| b.block).collect(),
                unwind_dest: unwind.map(|b| b.block),
            });
            aux
        };
        let (_, tok) = self.emit_val(
            Opcode::CatchSwitch,
            InstFlags::NONE,
            TypeId::TOKEN,
            ValueFlags::NONE,
            &[],
            aux,
        );
        self.ssa(tok, TypeId::TOKEN)
    }

    fn get_funclet_cleanuppad(&self, funclet: &Self::Funclet) -> Self::Value {
        funclet.pad_token
    }

    fn atomic_cmpxchg(
        &mut self,
        dst: Self::Value,
        cmp: Self::Value,
        src: Self::Value,
        order: AtomicOrdering,
        failure_order: AtomicOrdering,
        weak: bool,
    ) -> (Self::Value, Self::Value) {
        let ptr = self.materialize_ir(dst);
        let exp = self.materialize_ir(cmp);
        let des_raw = self.materialize_ir(src);
        let vty = self.ir_value_type(exp);
        let des = self.coerce_ir_value(des_raw, vty);
        let ptr_bytes = self.cx.target.pointer_bytes() as u32;
        let align = vty
            .byte_size(ptr_bytes)
            .unwrap_or(4)
            .max(1)
            .next_power_of_two();
        let mut succ = atomic_order_from_rustc(order);
        let mut fail = atomic_order_from_rustc(failure_order);
        if !AtomicOrder::is_valid_cmpxchg_pair(succ, fail) {
            // C++17 / Rust allow `failure > success`. Never downgrade `fail`; instead
            // strengthen `succ` to the minimal valid ordering >= `fail` that preserves
            // all `succ` semantics.
            match fail {
                AtomicOrder::SeqCst => {
                    succ = AtomicOrder::SeqCst;
                }
                AtomicOrder::Acquire => {
                    succ = match succ {
                        AtomicOrder::Relaxed => AtomicOrder::Acquire,
                        AtomicOrder::Release => AtomicOrder::AcqRel,
                        other => other,
                    };
                }
                AtomicOrder::Relaxed => {}
                AtomicOrder::Release | AtomicOrder::AcqRel => {
                    fail = AtomicOrder::SeqCst;
                    succ = AtomicOrder::SeqCst;
                }
            }
        }
        let pair_ty = TypeId::pair(vty, TypeId::I1).expect("cmpxchg pair");
        let aux = (succ as u16) | ((fail as u16) << 8);
        let flags = if weak {
            InstFlags::WEAK
        } else {
            InstFlags::NONE
        };
        let (_, pair) = self.emit_val(
            Opcode::AtomicCmpXchg,
            flags,
            pair_ty,
            ValueFlags::NONE,
            &[ptr.raw(), exp.raw(), des.raw(), align],
            aux,
        );
        let (_, old) = self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            vty,
            ValueFlags::NONE,
            &[pair.raw()],
            0,
        );
        let (_, ok) = self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            TypeId::I1,
            ValueFlags::NONE,
            &[pair.raw()],
            1,
        );
        (self.ssa(old, vty), self.ssa(ok, TypeId::I1))
    }

    fn atomic_rmw(
        &mut self,
        op: AtomicRmwBinOp,
        dst: Self::Value,
        src: Self::Value,
        order: AtomicOrdering,
        ret_ptr: bool,
    ) -> Self::Value {
        let ptr = self.materialize_ir(dst);
        let val = self.materialize_ir(src);
        let rmw_op = atomic_rmw_op_from_rustc(op);
        let ord = atomic_order_from_rustc(order);
        let vty = self.ir_value_type(val);
        let ptr_bytes = self.cx.target.pointer_bytes() as u32;
        let align = vty
            .byte_size(ptr_bytes)
            .unwrap_or(8)
            .max(1)
            .next_power_of_two();

        // wz-ir AtomicRmw non-Xchg ops require integer (non-Ptr) operands.
        let (op_val, op_ty, cast_back_ptr) = if vty.is_ptr() && rmw_op != wz_ir::AtomicRmwOp::Xchg {
            let iv = self.coerce_ir_value(val, TypeId::I64);
            (iv, TypeId::I64, true)
        } else {
            (val, vty, ret_ptr && !vty.is_ptr())
        };

        let flags = InstFlags::NONE.with_atomic_order(ord);
        let (_, res) = self.emit_val(
            Opcode::AtomicRmw,
            flags,
            op_ty,
            ValueFlags::NONE,
            &[ptr.raw(), op_val.raw(), align],
            rmw_op as u16,
        );
        if cast_back_ptr {
            let p = self.coerce_ir_value(res, TypeId::PTR);
            self.ssa(p, TypeId::PTR)
        } else {
            self.ssa(res, op_ty)
        }
    }

    fn atomic_fence(&mut self, order: AtomicOrdering, scope: SynchronizationScope) {
        let ord = atomic_order_from_rustc(order);
        if !ord.is_valid_fence() {
            return;
        }
        let flags = if matches!(scope, SynchronizationScope::SingleThread) {
            InstFlags::SINGLE_THREAD
        } else {
            InstFlags::NONE
        };
        self.emit_void(Opcode::Fence, flags, &[], ord as u16);
    }

    fn set_invariant_load(&mut self, _load: Self::Value) {}

    fn lifetime_start(&mut self, ptr: Self::Value, size: Size) {
        if let WzValue::SlotAddr { slot, align, .. } = ptr {
            self.emit_void(Opcode::LifetimeStart, InstFlags::NONE, &[slot.raw()], 0);
            let sz = size.bytes();
            if sz > 0 && self.cx.state.borrow().zero_init_slots {
                let ptr_v = self.materialize_ir(ptr);
                let zero_b = self.hoist_const_int(TypeId::I8, 0);
                let len_v = self.hoist_const_int(TypeId::I64, sz);
                self.emit_void(
                    Opcode::Memset,
                    InstFlags::NONE,
                    &[ptr_v.raw(), zero_b.raw(), len_v.raw(), align.bytes()],
                    0,
                );
            }
        }
    }

    fn lifetime_end(&mut self, ptr: Self::Value, _size: Size) {
        if let WzValue::SlotAddr { slot, .. } = ptr {
            self.emit_void(Opcode::LifetimeEnd, InstFlags::NONE, &[slot.raw()], 0);
        }
    }

    fn call(
        &mut self,
        llty: Self::FunctionSignature,
        _caller_attrs: Option<&CodegenFnAttrs>,
        _fn_abi: Option<&FnAbi<'tcx, Ty<'tcx>>>,
        fn_val: Self::Value,
        return_slot: ReturnSlot<Self::Value>,
        args: &[Self::Value],
        funclet: Option<&Self::Funclet>,
        callee_instance: Option<Instance<'tcx>>,
    ) -> Self::Value {
        self.emit_call_or_invoke(
            llty,
            fn_val,
            return_slot,
            args,
            None,
            false,
            funclet,
            callee_instance,
        )
    }

    fn tail_call(
        &mut self,
        llty: Self::FunctionSignature,
        _caller_attrs: Option<&CodegenFnAttrs>,
        _fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
        llfn: Self::Value,
        return_slot: ReturnSlot<Self::Value>,
        args: &[Self::Value],
        funclet: Option<&Self::Funclet>,
        callee_instance: Option<Instance<'tcx>>,
    ) {
        self.emit_call_or_invoke(
            llty,
            llfn,
            return_slot,
            args,
            None,
            true,
            funclet,
            callee_instance,
        );
    }

    fn apply_attrs_to_cleanup_callsite(&mut self, _llret: Self::Value) {}
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
    fn load_with_flags(
        &mut self,
        ty: WzType,
        ptr: WzValue,
        align: Align,
        flags: InstFlags,
    ) -> WzValue {
        match ty {
            WzType::Void => WzValue::Zst,
            WzType::Ir(ir_ty) if ir_ty.is_memory_type() => {
                let p = self.materialize_ir(ptr);
                let al = to_ir_align(align).bytes();
                let (_, res) = self.emit_val(
                    Opcode::Load,
                    flags,
                    ir_ty,
                    ValueFlags::NONE,
                    &[p.raw(), al],
                    0,
                );
                self.ssa(res, ir_ty)
            }
            WzType::Ir(pair_ty) if pair_ty.is_pair() => {
                let (t0, t1) = pair_ty.pair_elements().unwrap();
                let (s0, _) = self.cx.state.borrow().type_size_align(WzType::Ir(t0));
                let (_, a1) = self.cx.state.borrow().type_size_align(WzType::Ir(t1));
                let off1 = align_up(s0, u64::from(a1));
                let v0 = self.load_with_flags(WzType::Ir(t0), ptr, align, flags);
                let p1 = self.inbounds_ptradd(ptr, self.cx.const_usize(off1));
                let al1 = align.restrict_for_offset(Size::from_bytes(off1));
                let v1 = self.load_with_flags(WzType::Ir(t1), p1, al1, flags);
                self.cx.state.borrow_mut().intern_agg_val(ty, vec![v0, v1])
            }
            WzType::Agg(id) => {
                let def = self.cx.state.borrow().agg_types[id.0 as usize].clone();
                match def {
                    AggTypeDef::Struct { fields, .. } => {
                        let mut elems = Vec::with_capacity(fields.len());
                        for (off, ft) in fields {
                            let fp = if off == 0 {
                                ptr
                            } else {
                                self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                            };
                            let fal = align.restrict_for_offset(Size::from_bytes(off));
                            elems.push(self.load_with_flags(ft, fp, fal, flags));
                        }
                        self.cx.state.borrow_mut().intern_agg_val(ty, elems)
                    }
                    AggTypeDef::Array { elem, count } => {
                        let (esz, eal) = self.cx.state.borrow().type_size_align(elem);
                        let stride = align_up(esz, u64::from(eal));
                        let mut elems = Vec::with_capacity(count as usize);
                        for i in 0..count {
                            let off = i * stride;
                            let fp = if off == 0 {
                                ptr
                            } else {
                                self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                            };
                            let fal = align.restrict_for_offset(Size::from_bytes(off));
                            elems.push(self.load_with_flags(elem, fp, fal, flags));
                        }
                        self.cx.state.borrow_mut().intern_agg_val(ty, elems)
                    }
                    AggTypeDef::SoftVec { elem, count } => {
                        let esz = elem
                            .byte_size(self.cx.target.pointer_bytes() as u32)
                            .unwrap_or(1) as u64;
                        let mut elems = Vec::with_capacity(count as usize);
                        for i in 0..count {
                            let off = i * esz;
                            let fp = if off == 0 {
                                ptr
                            } else {
                                self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                            };
                            let fal = align.restrict_for_offset(Size::from_bytes(off));
                            elems.push(self.load_with_flags(WzType::Ir(elem), fp, fal, flags));
                        }
                        self.cx.state.borrow_mut().intern_agg_val(ty, elems)
                    }
                    AggTypeDef::Opaque { size: 0, .. } => WzValue::Zst,
                    AggTypeDef::Opaque { size, .. } => {
                        // Opaque aggregate load: only reached for tiny single-scalar-width casts.
                        let scalar = match size {
                            1 => TypeId::I8,
                            2 => TypeId::I16,
                            4 => TypeId::I32,
                            8 => TypeId::I64,
                            16 => TypeId::I128,
                            _ => return WzValue::Zst,
                        };
                        self.load_with_flags(WzType::Ir(scalar), ptr, align, flags)
                    }
                }
            }
            WzType::Ir(_) => WzValue::Zst,
        }
    }

    fn store_value_with_flags(
        &mut self,
        val: WzValue,
        ptr: WzValue,
        align: Align,
        flags: InstFlags,
    ) {
        if val == WzValue::Zst {
            return;
        }
        // Storing an all-`undef`/`poison` value leaves the destination bytes
        // unspecified, which is exactly what not storing does, so a non-volatile
        // store of such a value (e.g. the unused payload byte of `Err(E::A)` at
        // -O0) is elided instead of materializing a use of an undefined value.
        // This check runs at every recursion level, so pair halves and aggregate
        // fields that are undef are skipped individually while defined ones are
        // still written. Volatile stores are kept; atomic stores never reach here.
        if !flags.contains(InstFlags::VOLATILE) && self.is_undef_or_poison_value(val) {
            return;
        }
        let val_ty = self.cx.val_ty(val);
        match val_ty {
            WzType::Void => {}
            WzType::Ir(ir_ty) if ir_ty.is_memory_type() => {
                let p = self.materialize_ir(ptr);
                let v = self.materialize_ir(val);
                let v = self.coerce_ir_value(v, ir_ty);
                let al = to_ir_align(align).bytes();
                self.emit_void(Opcode::Store, flags, &[p.raw(), v.raw(), al], 0);
            }
            WzType::Ir(pair_ty) if pair_ty.is_pair() => {
                let (t0, t1) = pair_ty.pair_elements().unwrap();
                let (s0, _) = self.cx.state.borrow().type_size_align(WzType::Ir(t0));
                let (_, a1) = self.cx.state.borrow().type_size_align(WzType::Ir(t1));
                let off1 = align_up(s0, u64::from(a1));
                let e0 = self.extract_value(val, 0);
                let e1 = self.extract_value(val, 1);
                self.store_value_with_flags(e0, ptr, align, flags);
                let p1 = self.inbounds_ptradd(ptr, self.cx.const_usize(off1));
                let al1 = align.restrict_for_offset(Size::from_bytes(off1));
                self.store_value_with_flags(e1, p1, al1, flags);
            }
            WzType::Agg(id) => {
                if let WzValue::Ssa { val: vid, .. } = val
                    && self.is_packed_64bit_soft_vec(val_ty)
                    && self.ir_value_type(vid) == TypeId::I64
                {
                    let p = self.materialize_ir(ptr);
                    let al = to_ir_align(align).bytes();
                    self.emit_void(Opcode::Store, flags, &[p.raw(), vid.raw(), al], 0);
                    return;
                }
                let def = self.cx.state.borrow().agg_types[id.0 as usize].clone();
                if let Some((_, elems)) = self.unpack_agg_elements(val) {
                    match def {
                        AggTypeDef::Struct { fields, .. } => {
                            for ((off, _), elem) in fields.into_iter().zip(elems) {
                                let fp = if off == 0 {
                                    ptr
                                } else {
                                    self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                                };
                                let fal = align.restrict_for_offset(Size::from_bytes(off));
                                self.store_value_with_flags(elem, fp, fal, flags);
                            }
                        }
                        AggTypeDef::Array { elem, .. } => {
                            let (esz, eal) = self.cx.state.borrow().type_size_align(elem);
                            let stride = align_up(esz, u64::from(eal));
                            for (i, ev) in elems.into_iter().enumerate() {
                                let off = (i as u64) * stride;
                                let fp = if off == 0 {
                                    ptr
                                } else {
                                    self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                                };
                                let fal = align.restrict_for_offset(Size::from_bytes(off));
                                self.store_value_with_flags(ev, fp, fal, flags);
                            }
                        }
                        AggTypeDef::SoftVec { elem, .. } => {
                            let esz = elem
                                .byte_size(self.cx.target.pointer_bytes() as u32)
                                .unwrap_or(1) as u64;
                            for (i, ev) in elems.into_iter().enumerate() {
                                let off = (i as u64) * esz;
                                let fp = if off == 0 {
                                    ptr
                                } else {
                                    self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                                };
                                let fal = align.restrict_for_offset(Size::from_bytes(off));
                                self.store_value_with_flags(ev, fp, fal, flags);
                            }
                        }
                        AggTypeDef::Opaque { .. } => {}
                    }
                    return;
                }
                if let AggTypeDef::Opaque { size, .. } = def
                    && size > 0
                {
                    if let WzValue::Const(cid) = val
                        && matches!(
                            self.cx.state.borrow().consts[cid.0 as usize],
                            ConstDef::Zero(_)
                        )
                    {
                        let z = self.cx.const_u8(0);
                        let len = self.cx.const_usize(size);
                        let mflags = if flags.contains(InstFlags::VOLATILE) {
                            MemFlags::VOLATILE
                        } else {
                            MemFlags::empty()
                        };
                        self.memset(ptr, z, len, align, mflags);
                    } else if let WzValue::Ssa { val: vid, .. } = val {
                        let ir_ty = self.ir_value_type(vid);
                        if ir_ty.is_memory_type() {
                            let p = self.materialize_ir(ptr);
                            let al = to_ir_align(align).bytes();
                            self.emit_void(Opcode::Store, flags, &[p.raw(), vid.raw(), al], 0);
                        }
                    }
                }
            }
            WzType::Ir(_) => {}
        }
    }

    /// Returns `true` when `ty` is a 64-bit byte-addressed `SoftVec` (`8x8`, `4x16`,
    /// `2x32`, or `1x64` integer/float lanes) that can live packed in `TypeId::I64`.
    fn is_packed_64bit_soft_vec(&self, ty: WzType) -> bool {
        let WzType::Agg(id) = ty else {
            return false;
        };
        let st = self.cx.state.borrow();
        let Some(AggTypeDef::SoftVec { elem, count }) = st.agg_types.get(id.0 as usize) else {
            return false;
        };
        let ptr_bits = self.cx.target.pointer_bits() as u32;
        (elem.is_int() || elem.is_float())
            && elem
                .bit_width(ptr_bits)
                .is_some_and(|eb| eb >= 8 && u64::from(eb).saturating_mul(*count) == 64)
    }

    /// Packs any `WzValue` (including `SoftVec` / `Agg` / `ConstDef::SoftVec`) into a single
    /// native `wz-ir` scalar value of type `dst_ty` (e.g. `I8..I128` for direct ABI returns).
    pub fn pack_value_to_ir(&mut self, v: WzValue, dst_ty: TypeId) -> ValueId {
        if v == WzValue::Zst {
            return self.hoist_const_zero(dst_ty);
        }
        if let WzValue::Ssa { .. } = v {
            let raw = self.materialize_abi_ir(v);
            return self.coerce_ir_value(raw, dst_ty);
        }
        let val_ty = self.cx.val_ty(v);
        let WzType::Agg(agg_id) = val_ty else {
            let raw = self.materialize_abi_ir(v);
            return self.coerce_ir_value(raw, dst_ty);
        };

        let agg_def = self.cx.state.borrow().agg_types[agg_id.0 as usize].clone();
        let ptr_bits = self.cx.target.pointer_bits() as u32;
        if let AggTypeDef::SoftVec { elem, count } = agg_def
            && dst_ty.is_int()
            && (elem.is_int() || elem.is_float())
            && let (Some(eb), Some(db)) = (elem.bit_width(ptr_bits), dst_ty.int_bits())
            && let Some(lane_int_ty) = int_ty_for_bits(eb)
            && count.saturating_mul(u64::from(eb)) <= u64::from(db)
            && let Some((_, elems)) = self.unpack_agg_elements(v)
            && elems.len() == count as usize
        {
            if elems.is_empty() {
                return self.hoist_const_zero(dst_ty);
            }
            let mut acc: Option<ValueId> = None;
            for (i, e) in elems.into_iter().enumerate() {
                let raw_e = self.materialize_ir(e);
                let coerced_e = self.coerce_ir_value(raw_e, elem);
                let lane_int = if elem.is_float() {
                    self.emit_inst(
                        Opcode::Bitcast,
                        lane_int_ty,
                        &[coerced_e.raw()],
                        0,
                        InstFlags::NONE,
                    )
                } else {
                    coerced_e
                };
                let lane_wide = self.coerce_int_width(lane_int, lane_int_ty, dst_ty, false);
                let shifted = if i == 0 {
                    lane_wide
                } else {
                    let sh = self.hoist_const_int(dst_ty, (i as u64) * u64::from(eb));
                    self.emit_inst(
                        Opcode::Shl,
                        dst_ty,
                        &[lane_wide.raw(), sh.raw()],
                        0,
                        InstFlags::NONE,
                    )
                };
                acc = Some(match acc {
                    None => shifted,
                    Some(prev) => self.emit_inst(
                        Opcode::Or,
                        dst_ty,
                        &[prev.raw(), shifted.raw()],
                        0,
                        InstFlags::NONE,
                    ),
                });
            }
            return acc.unwrap_or_else(|| self.hoist_const_zero(dst_ty));
        }

        // General stack-slot fallback (handles PTR lanes, Struct, Array, or non-int dst_ty).
        let (src_sz, src_al) = self.cx.state.borrow().type_size_align(val_ty);
        let (dst_sz, dst_al) = self.cx.state.borrow().type_size_align(WzType::Ir(dst_ty));
        let sz = src_sz.max(dst_sz).max(1);
        let al = Align::from_bytes(u64::from(src_al.max(dst_al))).unwrap_or(Align::EIGHT);
        let slot = self.alloca(Size::from_bytes(sz), al);
        if src_sz < dst_sz {
            let ptr_v = self.materialize_ir(slot);
            let zero_b = self.hoist_const_int(TypeId::I8, 0);
            let len_v = self.hoist_const_int(TypeId::I64, sz);
            self.emit_void(
                Opcode::Memset,
                InstFlags::NONE,
                &[ptr_v.raw(), zero_b.raw(), len_v.raw(), al.bytes() as u32],
                0,
            );
        }
        self.store_value_with_flags(v, slot, al, InstFlags::NONE);
        let loaded = self.load_with_flags(WzType::Ir(dst_ty), slot, al, InstFlags::NONE);
        self.materialize_ir(loaded)
    }

    /// Unpacks a packed direct-return IR scalar (`I8..I128`, etc.) back into a `SoftVec` /
    /// aggregate `WzValue::Agg` matching `target_ty`.
    pub fn unpack_ir_to_agg(&mut self, vid: ValueId, target_ty: WzType) -> WzValue {
        let WzType::Agg(agg_id) = target_ty else {
            return self.ssa(vid, self.ir_value_type(vid));
        };
        let src_ty = self.ir_value_type(vid);
        let agg_def = self.cx.state.borrow().agg_types[agg_id.0 as usize].clone();
        let ptr_bits = self.cx.target.pointer_bits() as u32;

        match agg_def {
            AggTypeDef::SoftVec { elem, count } => {
                if src_ty.is_int()
                    && (elem.is_int() || elem.is_float())
                    && let (Some(eb), Some(sb)) = (elem.bit_width(ptr_bits), src_ty.int_bits())
                    && let Some(lane_int_ty) = int_ty_for_bits(eb)
                    && count.saturating_mul(u64::from(eb)) <= u64::from(sb)
                {
                    let mut lanes = Vec::with_capacity(count as usize);
                    for i in 0..count {
                        let shifted = if i == 0 {
                            vid
                        } else {
                            let sh = self.hoist_const_int(src_ty, i * u64::from(eb));
                            self.emit_inst(
                                Opcode::LShr,
                                src_ty,
                                &[vid.raw(), sh.raw()],
                                0,
                                InstFlags::NONE,
                            )
                        };
                        let lane_int = if lane_int_ty == src_ty {
                            shifted
                        } else {
                            self.emit_inst(
                                Opcode::Trunc,
                                lane_int_ty,
                                &[shifted.raw()],
                                0,
                                InstFlags::NONE,
                            )
                        };
                        let lane_val = if elem.is_float() {
                            self.emit_inst(
                                Opcode::Bitcast,
                                elem,
                                &[lane_int.raw()],
                                0,
                                InstFlags::NONE,
                            )
                        } else {
                            lane_int
                        };
                        lanes.push(self.ssa(lane_val, elem));
                    }
                    return self.cx.state.borrow_mut().intern_agg_val(target_ty, lanes);
                }

                let (src_sz, src_al) = self.cx.state.borrow().type_size_align(WzType::Ir(src_ty));
                let (dst_sz, dst_al) = self.cx.state.borrow().type_size_align(target_ty);
                let sz = src_sz.max(dst_sz).max(1);
                let al = Align::from_bytes(u64::from(src_al.max(dst_al))).unwrap_or(Align::EIGHT);
                let slot = self.alloca(Size::from_bytes(sz), al);
                if src_sz < dst_sz {
                    let ptr_v = self.materialize_ir(slot);
                    let zero_b = self.hoist_const_int(TypeId::I8, 0);
                    let len_v = self.hoist_const_int(TypeId::I64, sz);
                    self.emit_void(
                        Opcode::Memset,
                        InstFlags::NONE,
                        &[ptr_v.raw(), zero_b.raw(), len_v.raw(), al.bytes() as u32],
                        0,
                    );
                }
                let src_val = self.ssa(vid, src_ty);
                self.store_value_with_flags(src_val, slot, al, InstFlags::NONE);
                self.load_with_flags(target_ty, slot, al, InstFlags::NONE)
            }
            AggTypeDef::Struct { .. } | AggTypeDef::Array { .. } => {
                let (src_sz, src_al) = self.cx.state.borrow().type_size_align(WzType::Ir(src_ty));
                let (dst_sz, dst_al) = self.cx.state.borrow().type_size_align(target_ty);
                let sz = src_sz.max(dst_sz).max(1);
                let al = Align::from_bytes(u64::from(src_al.max(dst_al))).unwrap_or(Align::EIGHT);
                let slot = self.alloca(Size::from_bytes(sz), al);
                if src_sz < dst_sz {
                    let ptr_v = self.materialize_ir(slot);
                    let zero_b = self.hoist_const_int(TypeId::I8, 0);
                    let len_v = self.hoist_const_int(TypeId::I64, sz);
                    self.emit_void(
                        Opcode::Memset,
                        InstFlags::NONE,
                        &[ptr_v.raw(), zero_b.raw(), len_v.raw(), al.bytes() as u32],
                        0,
                    );
                }
                let src_val = self.ssa(vid, src_ty);
                self.store_value_with_flags(src_val, slot, al, InstFlags::NONE);
                self.load_with_flags(target_ty, slot, al, InstFlags::NONE)
            }
            AggTypeDef::Opaque { .. } => WzValue::Ssa {
                func: self.func,
                val: vid,
                ty: target_ty,
            },
        }
    }
}

#[inline]
const fn int_ty_for_bits(bits: u32) -> Option<TypeId> {
    match bits {
        1 => Some(TypeId::I1),
        8 => Some(TypeId::I8),
        16 => Some(TypeId::I16),
        32 => Some(TypeId::I32),
        64 => Some(TypeId::I64),
        128 => Some(TypeId::I128),
        _ => None,
    }
}

/// Returns `true` for standard panic / assert / abort / OOM symbol names whose
/// call blocks should be marked `cold` during MIR lowering.
fn is_cold_or_panic_symbol(name: &str) -> bool {
    name.contains("panicking")
        || name.contains("panic_bounds_check")
        || name.contains("panic_fmt")
        || name.contains("panic_const")
        || name.contains("panic_nounwind")
        || name.contains("panic_in_cleanup")
        || name.contains("begin_unwind")
        || name.contains("rust_panic")
        || name.contains("capacity_overflow")
        || name.contains("slice_index_fail")
        || name.contains("slice_end_index_len_fail")
        || name.contains("slice_start_index_len_fail")
        || name.contains("unwrap_failed")
        || name.contains("expect_failed")
        || name.contains("unreachable_default_msg")
        || name.contains("drop_slow")
        || name.contains("handle_alloc_error")
        || ((name.contains("raw_vec") || name.contains("RawVec")) && name.contains("handle_error"))
        || matches!(name, "abort" | "_abort" | "__rust_start_panic")
}
